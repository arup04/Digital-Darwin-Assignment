import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from app import run


def line(case_id, text, **fields):
    return json.dumps({"case_id": case_id, "input": {"text": text, **fields}}).encode()


def rows(path):
    return [json.loads(item) for item in path.read_text(encoding="utf-8").splitlines()]


def test_cli_streams_invalid_lines_and_runs_later_cases(tmp_path, monkeypatch):
    source = tmp_path / "requests.jsonl"
    output = tmp_path / "out"
    private_number = "1234 5678 9012"
    source.write_bytes(
        b"\n".join(
            [
                b"\xef\xbb\xbf" + line("bad-date", "Verify", as_of=None),
                b'{"incomplete":',
                b"\xff",
                line("../outside", ""),
                line("CON.txt", ""),
                line(private_number, ""),
                line(
                    "unknown-case",
                    "Verify my application",
                    as_of="2026-12-01T10:00:00+05:30",
                ),
                line("UNKNOWN-CASE", ""),
                line("clarify", " "),
            ]
        )
        + b"\n"
    )
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content='{"intent":"verify"}'),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "case_docs",
                        "args": {"case_id": "unknown-case"},
                        "id": "discover",
                    }
                ],
            ),
            AIMessage(content='{"doc_types":{}}'),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "case_get_context",
                        "args": {"case_id": "unknown-case"},
                        "id": "verify",
                    }
                ],
            ),
        ]
    )
    monkeypatch.setattr(run, "get_llm", lambda: llm)

    assert run.main(["--input", str(source), "--output", str(output)]) == 0

    result = rows(output / "results.jsonl")
    assert len(result) == 9
    assert [item["status"] for item in result] == ["abstained"] * 8 + [
        "needs_clarification"
    ]
    assert result[0]["case_id"] == "bad-date"
    assert "valid as_of" in result[0]["final_answer"]["reason"]
    assert result[6]["case_id"] == "unknown-case"
    assert "retrying" in result[6]["final_answer"]["reason"]
    assert result[7]["case_id"].startswith("invalid-line-8-")
    assert result[8]["case_id"] == "clarify"
    assert result[8]["final_answer"]["question"]
    assert llm.ainvoke.await_count == 4
    for item in result:
        assert set(item) == {"case_id", "status", "final_answer", "citations"}
        trace = rows(output / "traces" / f"{item['case_id']}.jsonl")
        assert trace[-1]["event"] == "final"
        assert trace[-1]["status"] == item["status"]
        assert private_number not in json.dumps(trace)
    assert private_number not in json.dumps(result)
    assert not (output / "outside.jsonl").exists()


def test_cli_projects_answer_and_continues_after_unexpected_case_failure(
    tmp_path, monkeypatch
):
    source = tmp_path / "requests.jsonl"
    output = tmp_path / "out"
    source.write_bytes(
        b"\n".join([line("broken", "Verify"), line("approved", "Verify")])
    )
    mock_context = AsyncMock()
    make_client = Mock(return_value=mock_context)
    monkeypatch.setattr(run, "MCPClient", make_client)
    monkeypatch.setattr(run, "get_llm", Mock())
    answer = {
        "decision": "approve",
        "reason_codes": [],
        "doc_types": {"doc": "id_card"},
        "extracted": {
            "name": "Applicant",
            "dob": "1982-05-04",
            "monthly_income_inr": None,
        },
        "missing_docs": [],
        "officer_note": "Verification found no applicable KYC reason codes.",
    }
    diagnostic = "private provider diagnostic"

    async def approved(case, llm, mcp, trace):
        if case["case_id"] == "broken":
            raise RuntimeError(diagnostic)
        trace.log("orchestrator", "final", status="answered")
        return {
            "status": "answered",
            "final_answer": answer,
            "citations": ["doc"],
            "shared_notes": {"internal": diagnostic},
            "llm_calls": 7,
        }

    monkeypatch.setattr(run, "run_case", approved)
    assert run.main(["--input", str(source), "--output", str(output)]) == 0

    result = rows(output / "results.jsonl")
    assert result[0]["status"] == "abstained"
    assert result[1] == {
        "case_id": "approved",
        "status": "answered",
        "final_answer": answer,
        "citations": ["doc"],
    }
    assert diagnostic not in json.dumps(result)
    assert diagnostic not in json.dumps(rows(output / "traces" / "broken.jsonl"))
    make_client.assert_called_once()
    mock_context.__aenter__.assert_awaited_once()


def test_cli_preserves_input_that_conflicts_with_output(tmp_path, capsys):
    source = tmp_path / "results.jsonl"
    original = line("fixture", "Verify")
    source.write_bytes(original)

    assert run.main(["--input", str(source), "--output", str(tmp_path)]) == 1

    assert source.read_bytes() == original
    assert "Batch failed" in capsys.readouterr().err


def test_argument_errors_do_not_echo_supplied_values(capsys):
    private_value = "1234 5678 9012"
    with pytest.raises(SystemExit) as error:
        run.main(["--input", "cases", "--output", "out", private_value])
    assert error.value.code == 2
    assert private_value not in capsys.readouterr().err
