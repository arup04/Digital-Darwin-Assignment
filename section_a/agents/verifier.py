import json
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from openai import BadRequestError

from agents.common import AgentError, EvidenceError, tool_request
from app.llm import LLMBudget
from app.schemas import VerificationResult
from app.state import CaseState
from utils.rules import IST, evaluate_rules, parse_datetime

VERIFIER_PROMPT = """
You are verifier_agent for Kosh Finance. Gather evidence for the supplied case.
Use the available tools to obtain the case record, registered applicant, applicant
history, and product document requirements. Use only the supplied identifiers.
Prefer case_get_context to gather the case, applicant, and history in one call.
For product requirements, choose one of required_docs or product_get.
When multiple independent records are still needed, request them in the same turn.
Always issue tool calls while evidence remains. The application applies the rules.
"""


def _collect_documents(state: CaseState) -> list[dict]:
    sources = state["documents"]
    types = state["doc_types"]
    extracted = state["extracted_documents"]
    if (
        len(extracted) != len(sources)
        or {doc["doc_id"] for doc in extracted} != sources.keys()
        or types.keys() != sources.keys()
    ):
        raise EvidenceError("Incomplete verification document evidence")

    documents = []
    for doc in extracted:
        doc_id = doc["doc_id"]
        flagged = sources[doc_id].get("has_unmasked_aadhaar")
        if not isinstance(flagged, bool):
            raise EvidenceError("Document privacy flag unavailable")
        documents.append(
            {**doc, "doc_type": types[doc_id], "has_unmasked_aadhaar": flagged}
        )
    return documents


def _validate_record(tool: str, arguments: dict, result):
    if tool == "case_get":
        if (
            not isinstance(result, dict)
            or result.get("case_id") != arguments["case_id"]
            or not all(
                isinstance(result.get(key), str) and result[key].strip()
                for key in ("applicant_id", "product_code")
            )
        ):
            raise EvidenceError("Invalid case record")
    elif tool == "applicant_get":
        if (
            not isinstance(result, dict)
            or result.get("applicant_id") != arguments["applicant_id"]
            or not isinstance(result.get("name"), str)
            or not result["name"].strip()
        ):
            raise EvidenceError("Invalid applicant record")
    elif tool == "case_history":
        if not isinstance(result, list) or not all(
            isinstance(row, dict)
            and row.get("applicant_id") == arguments["applicant_id"]
            and isinstance(row.get("case_id"), str)
            and isinstance(row.get("status"), str)
            for row in result
        ):
            raise EvidenceError("Invalid applicant history")
    else:
        if tool == "product_get":
            if (
                not isinstance(result, dict)
                or result.get("product_code") != arguments["product_code"]
            ):
                raise EvidenceError("Invalid product record")
            result = result.get("required_docs")
        if not isinstance(result, list) or not all(
            isinstance(doc_type, str) and doc_type.strip() for doc_type in result
        ):
            raise EvidenceError("Invalid product requirements")
    return result


def _validate_context(arguments: dict, result) -> dict:
    if not isinstance(result, dict):
        raise EvidenceError("Invalid case context")
    case = _validate_record("case_get", arguments, result.get("case"))
    owner = {"applicant_id": case["applicant_id"]}
    return {
        "case": case,
        "applicant": _validate_record("applicant_get", owner, result.get("applicant")),
        "history": _validate_record("case_history", owner, result.get("history")),
    }


async def verifier_agent(
    state: CaseState,
    llm,
    mcp,
    budget: LLMBudget,
    tracer=None,
) -> dict:
    agent = "verifier_agent"
    case_id = state["case_id"]
    documents = _collect_documents(state)
    as_of = state["as_of"] if "as_of" in state else datetime.now(IST).isoformat()
    try:
        parse_datetime(as_of)
    except (AttributeError, ValueError):
        raise EvidenceError("Invalid verification reference date") from None

    messages = [SystemMessage(content=VERIFIER_PROMPT)]
    evidence = {}
    recovered = False
    for _ in range(5):
        if "case" not in evidence:
            case_args = {"case_id": case_id}
            tools = {
                "case_get_context": ("context", case_args),
                "case_get": ("case", case_args),
            }
        else:
            case = evidence["case"]
            applicant_args = {"applicant_id": case["applicant_id"]}
            product_args = {"product_code": case["product_code"]}
            tools = {
                "applicant_get": ("applicant", applicant_args),
                "case_history": ("history", applicant_args),
                "required_docs": ("required", product_args),
                "product_get": ("required", product_args),
            }
            tools = {
                tool: target
                for tool, target in tools.items()
                if target[0] not in evidence
            }
        if not tools:
            break

        messages.append(
            HumanMessage(
                content=json.dumps(
                    {
                        "allowed_tool_arguments": {
                            tool: args for tool, (_, args) in tools.items()
                        },
                    }
                )
            )
        )
        model = llm.bind_tools(mcp.get_tool_schemas(allowed_tools=list(tools)))
        try:
            response = await budget.invoke(model, messages)
        except BadRequestError as exc:
            if exc.code != "tool_use_failed" or recovered:
                raise AgentError("Verifier model request rejected") from None
        else:
            if response.tool_calls and not response.invalid_tool_calls:
                for call in response.tool_calls:
                    allowed = tools.get(call["name"])
                    if allowed is None or call["args"] != allowed[1] or not call["id"]:
                        raise AgentError(
                            "Unauthorized or malformed verification tool call"
                        )

                messages.append(tool_request(response.tool_calls))
                for call in response.tool_calls:
                    tool = call["name"]
                    field, arguments = tools[tool]
                    if field not in evidence:
                        result = await mcp.call_tool(
                            tool, arguments, agent=agent, tracer=tracer
                        )
                        if field == "context":
                            evidence.update(_validate_context(arguments, result))
                        else:
                            evidence[field] = _validate_record(tool, arguments, result)
                    # The receipt keeps personal fields in application state.
                    messages.append(
                        ToolMessage(
                            content="Evidence available", tool_call_id=call["id"]
                        )
                    )
                continue

        if recovered:
            raise AgentError("Verification model did not request valid evidence")
        recovered = True
        messages.append(
            HumanMessage(
                content="Request the outstanding tools with the supplied arguments."
            )
        )

    if set(evidence) != {"case", "applicant", "history", "required"}:
        raise EvidenceError("Incomplete verification case evidence")

    try:
        result = VerificationResult.model_validate(
            evaluate_rules(**evidence, documents=documents, as_of=as_of)
        ).model_dump()
    except (KeyError, TypeError, ValueError):
        raise EvidenceError("Verification evidence is incomplete or invalid") from None

    citations = set(state.get("citations", []))
    citations.update(state["documents"])
    citations.update(
        {
            f"cases:{case_id}",
            f"applicants:{evidence['case']['applicant_id']}",
            f"products:{evidence['case']['product_code']}",
        }
    )
    citations.update(
        f"cases:{row['case_id']}"
        for row in evidence["history"]
        if row["case_id"] != case_id and row["status"] == "rejected"
    )
    citations = sorted(citations)
    if tracer:
        tracer.log(agent=agent, event="final", args={**result, "citations": citations})

    return {
        **result,
        "citations": citations,
        "shared_notes": {**state.get("shared_notes", {}), "verification": result},
        "llm_calls": budget.calls,
    }
