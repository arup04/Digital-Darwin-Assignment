from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from agents.classifier import classifier_agent
from agents.extractor import extractor_agent
from agents.orchestrator import assemble_answer, delegate_task, plan_request
from agents.verifier import verifier_agent
from app.llm import LLMBudget
from app.mcp_client import MCPClient
from app.state import CaseInput, CaseState
from utils.rules import IST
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


builder = StateGraph(CaseState, input_schema=CaseInput, context_schema=CaseContext)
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
    if "as_of" not in case:
        case = {**case, "as_of": datetime.now(IST).isoformat()}
    context = CaseContext(llm=llm, mcp=mcp, budget=LLMBudget(), tracer=tracer)
    return await case_graph.ainvoke(case, context=context)
