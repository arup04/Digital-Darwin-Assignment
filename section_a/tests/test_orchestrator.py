import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from agents.common import AgentError
from agents.orchestrator import assemble_answer, delegate_task, plan_request
from app.llm import LLMBudget
from utils.tracing import TraceLogger


def planner(content):
    return AsyncMock(ainvoke=AsyncMock(return_value=AIMessage(content=content)))


@pytest.mark.asyncio
async def test_plan_delegation_and_answer_follow_section_a_contract(tmp_path):
    state = {
        "case_id": "fixture",
        "user_input": "Verify this application",
        "as_of": "2026-12-01T10:00:00+05:30",
    }
    trace = TraceLogger("fixture", tmp_path)
    budget = LLMBudget()
    state.update(
        await plan_request(state, planner('{"intent":"verify"}'), budget, trace)
    )
    ids = {"address": "address_proof", "id": "id_card"}
    classification = AsyncMock(return_value={"doc_types": ids})
    extraction = AsyncMock(
        return_value={
            "extracted_documents": [
                {
                    "doc_id": "id",
                    "name": "Arjun Sharma",
                    "dob": "1982-05-04",
                    "monthly_income_inr": 36000,
                },
                {"doc_id": "address", "name": " arjun sharma ", "dob": "1982-05-04"},
            ]
        }
    )
    verification = AsyncMock(
        return_value={
            "decision": "escalate",
            "reason_codes": ["K01"],
            "missing_docs": ["salary_slip"],
            "citations": ["id", "cases:fixture", "address"],
        }
    )

    state.update(await delegate_task(state, "classifier_agent", classification, trace))
    state.update(await delegate_task(state, "extractor_agent", extraction, trace))
    state.update(await delegate_task(state, "verifier_agent", verification, trace))
    result = assemble_answer(state, trace)

    assert state["llm_calls"] == 1
    assert classification.await_args.args[0]["agent_messages"][-1] == {
        "from": "orchestrator",
        "to": "classifier_agent",
        "goal": "Classify documents",
        "inputs": {"case_id": "fixture"},
    }
    assert (
        extraction.await_args.args[0]["agent_messages"][-1]["inputs"]["doc_types"]
        == ids
    )
    assert verification.await_args.args[0]["agent_messages"][-1]["inputs"] == {
        "case_id": "fixture",
        "document_ids": ["id", "address"],
        "as_of": state["as_of"],
    }
    assert state["agent_messages"][-1]["from"] == "verifier_agent"
    assert state["agent_messages"][-1]["to"] == "orchestrator"
    assert result["status"] == "answered"
    assert set(result["final_answer"]) == {
        "decision",
        "reason_codes",
        "doc_types",
        "extracted",
        "missing_docs",
        "officer_note",
    }
    assert result["final_answer"]["decision"] == "escalate"
    assert result["final_answer"]["reason_codes"] == ["K01"]
    assert result["final_answer"]["extracted"] == {
        "name": "arjun sharma",
        "dob": "1982-05-04",
        "monthly_income_inr": 36000,
    }
    assert len(result["final_answer"]["officer_note"].split()) <= 100
    assert result["citations"] == ["address", "cases:fixture", "id"]
    entries = [
        json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()
    ]
    assert [entry["event"] for entry in entries] == [
        "plan",
        "delegate",
        "delegate",
        "delegate",
        "final",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "intent", "status", "answer_key", "calls"),
    [
        (" ", "", "needs_clarification", "question", 0),
        ("Check this", "unclear", "needs_clarification", "question", 1),
        ("Verify case other", "case_conflict", "needs_clarification", "question", 1),
        ("Write a song", "unsupported", "abstained", "reason", 1),
    ],
)
async def test_terminal_request_plans(text, intent, status, answer_key, calls):
    state = {"case_id": "fixture", "user_input": text}
    result = await plan_request(
        state, planner(json.dumps({"intent": intent})), LLMBudget()
    )
    assert result["status"] == status
    assert result["final_answer"][answer_key]
    assert result["citations"] == []
    assert result["plan"] == []
    assert result["llm_calls"] == calls


@pytest.mark.asyncio
async def test_invalid_plan_counts_call_and_keeps_aadhaar_out_of_prompt():
    number = "1234 5678 9012"
    state = {"case_id": "fixture", "user_input": f"Verify application for {number}"}
    llm = planner(f'{{"intent":"verify","extra":"{number}"}}')
    budget = LLMBudget()

    with pytest.raises(AgentError, match="could not interpret") as error:
        await plan_request(state, llm, budget)

    assert budget.calls == 1
    assert number not in llm.ainvoke.await_args.args[0][-1].content
    assert number not in str(error.value)


@pytest.mark.asyncio
async def test_out_of_order_delegation_never_runs_specialist():
    run = AsyncMock()
    with pytest.raises(AgentError, match="does not match the case plan"):
        await delegate_task(
            {"plan": ["classifier_agent"], "agent_messages": []}, "verifier_agent", run
        )
    run.assert_not_awaited()


def test_answer_omits_conflicting_fields_and_redacts_aadhaar_like_income():
    state = {
        "doc_types": {"id": "id_card", "address": "address_proof"},
        "extracted_documents": [
            {"doc_id": "id", "dob": "1982-05-04", "monthly_income_inr": 123456789012.0},
            {"doc_id": "address", "dob": "1982-05-05"},
        ],
        "citations": ["id", "address"],
        "decision": "reject",
        "reason_codes": ["K04"],
        "missing_docs": [],
    }
    result = assemble_answer(state)
    assert result["final_answer"]["extracted"] == {
        "name": None,
        "dob": None,
        "monthly_income_inr": None,
    }
