from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from openai import OpenAIError
from pydantic import ValidationError

from agents.classifier import classifier_agent
from agents.common import AgentError, EvidenceError
from agents.extractor import extractor_agent
from agents.orchestrator import assemble_answer, delegate_task, plan_request
from agents.verifier import verifier_agent
from app.llm import LLMBudget, LLMCallLimitError
from app.mcp_client import MCPClient, MCPToolError
from app.state import CaseInput, CaseState
from utils.rules import IST
from utils.security import public_id, redact_aadhaar
from utils.tracing import TraceLogger


@dataclass(frozen=True)
class CaseContext:
    llm: BaseChatModel
    mcp: MCPClient
    budget: LLMBudget
    tracer: TraceLogger | None


async def _plan(state: CaseState, runtime: Runtime[CaseContext]) -> CaseState:
    context = runtime.context
    return await plan_request(state, context.llm, context.budget, context.tracer)


def _route_after_plan(state: CaseState) -> Literal["verify", "finish"]:
    return "finish" if state.get("status") else "verify"


async def _classify(state: CaseState, runtime: Runtime[CaseContext]) -> CaseState:
    context = runtime.context
    run = partial(
        classifier_agent,
        llm=context.llm,
        mcp=context.mcp,
        budget=context.budget,
        tracer=context.tracer,
    )
    return await delegate_task(state, "classifier_agent", run, context.tracer)


async def _extract(state: CaseState, runtime: Runtime[CaseContext]) -> CaseState:
    context = runtime.context
    run = partial(
        extractor_agent, llm=context.llm, budget=context.budget, tracer=context.tracer
    )
    return await delegate_task(state, "extractor_agent", run, context.tracer)


async def _verify(state: CaseState, runtime: Runtime[CaseContext]) -> CaseState:
    context = runtime.context
    run = partial(
        verifier_agent,
        llm=context.llm,
        mcp=context.mcp,
        budget=context.budget,
        tracer=context.tracer,
    )
    return await delegate_task(state, "verifier_agent", run, context.tracer)


def _finalize(state: CaseState, runtime: Runtime[CaseContext]) -> CaseState:
    return assemble_answer(state, runtime.context.tracer)


def _failure_reason(error: BaseException) -> tuple[str, str]:
    if isinstance(error, MCPToolError):
        return "tool_failure", "A required evidence lookup failed after retrying."
    if isinstance(error, LLMCallLimitError):
        return "llm_budget_exhausted", "Verification reached the 10-call model limit."
    if isinstance(error, EvidenceError):
        return "insufficient_evidence", "Available evidence was incomplete or invalid."
    if isinstance(error, OpenAIError):
        return "model_failure", "The model provider failed to complete the request."
    if isinstance(error, (AgentError, ValidationError)):
        return (
            "invalid_agent_output",
            "An agent could not produce a valid result for this case.",
        )
    return "internal_error", "Verification could not complete due to an internal error."


def _abstain(
    _state: CaseState, error: NodeError, runtime: Runtime[CaseContext]
) -> CaseState:
    context = runtime.context
    code, reason = _failure_reason(error.error)
    if context.tracer:
        try:
            context.tracer.log(
                agent="orchestrator" if error.node == "finalize" else error.node,
                event="error",
                args={"code": code, "llm_calls": context.budget.calls},
                status="failed",
            )
            context.tracer.log(
                agent="orchestrator",
                event="final",
                args={"code": code, "reason": reason},
                status="abstained",
            )
        except OSError:
            code, reason = (
                "trace_failure",
                "Verification could not write the required case trace.",
            )
    return {
        "status": "abstained",
        "final_answer": {"reason": reason},
        "citations": [],
        "error": code,
        "llm_calls": context.budget.calls,
    }


builder = StateGraph(CaseState, input_schema=CaseInput, context_schema=CaseContext)
builder.set_node_defaults(error_handler=_abstain)
builder.add_node("orchestrator", _plan)
builder.add_node("classifier_agent", _classify)
builder.add_node("extractor_agent", _extract)
builder.add_node("verifier_agent", _verify)
builder.add_node("finalize", _finalize)
builder.add_edge(START, "orchestrator")
builder.add_conditional_edges(
    "orchestrator", _route_after_plan, {"verify": "classifier_agent", "finish": END}
)
builder.add_edge("classifier_agent", "extractor_agent")
builder.add_edge("extractor_agent", "verifier_agent")
builder.add_edge("verifier_agent", "finalize")
builder.add_edge("finalize", END)
case_graph = builder.compile()


async def run_case(
    case: CaseInput,
    llm: BaseChatModel,
    mcp: MCPClient,
    tracer: TraceLogger | None = None,
) -> CaseState:
    """Run one case with fresh state and a shared per-case model budget."""
    public_id(case["case_id"])
    if "as_of" not in case:
        case = {**case, "as_of": datetime.now(IST).isoformat()}
    case = {**case, "user_input": redact_aadhaar(case["user_input"])}
    context = CaseContext(llm=llm, mcp=mcp, budget=LLMBudget(), tracer=tracer)
    with tracing_context(enabled=False):
        return await case_graph.ainvoke(case, context=context)
