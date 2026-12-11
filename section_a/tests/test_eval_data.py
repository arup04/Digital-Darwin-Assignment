import json
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path

import pytest

from data.eval_fixtures import DATA_DIR, LOANS, install_fixtures
from data.generate_data import create_tables, generate_products
from utils.rules import evaluate_rules
from utils.security import contains_unmasked_aadhaar


def read_jsonl(name: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (DATA_DIR / name).read_text(encoding="utf-8").splitlines()
    ]


def test_eval_cases_match_independent_expected_outcomes():
    inputs = read_jsonl("eval_cases.jsonl")
    expected = read_jsonl("eval_expected.jsonl")
    assert len(inputs) == len(expected) == 20
    assert len({case["case_id"] for case in inputs}) == 20
    assert [case["case_id"] for case in inputs] == [
        case["case_id"] for case in expected
    ]
    assert {case["status"] for case in expected} == {
        "answered",
        "abstained",
        "needs_clarification",
    }
    assert {
        code
        for case in expected
        if case["status"] == "answered"
        for code in case["final_answer"]["reason_codes"]
    } == {"K01", "K02", "K03", "K04", "K05", "K06", "K07"}
    fixtures = {loan.case_id: loan for loan in LOANS}

    uri = (DATA_DIR / "kosh_finance.db").as_uri()
    with closing(sqlite3.connect(f"{uri}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        for request, outcome in zip(inputs, expected, strict=True):
            case_id = request["case_id"]
            case = db.execute(
                "SELECT * FROM cases WHERE case_id = ?", (case_id,)
            ).fetchone()
            if case_id not in fixtures:
                assert case is None
                assert outcome["failure"] == "tool_failure"
                continue

            loan = fixtures[case_id]
            applicant = db.execute(
                "SELECT * FROM applicants WHERE applicant_id = ?",
                (case["applicant_id"],),
            ).fetchone()
            history = db.execute(
                "SELECT * FROM cases WHERE applicant_id = ?", (case["applicant_id"],)
            ).fetchall()
            required = (
                db.execute(
                    "SELECT required_docs FROM products WHERE product_code = ?",
                    (case["product_code"],),
                )
                .fetchone()[0]
                .split(",")
            )
            actual_ids = {
                row[0]
                for row in db.execute(
                    "SELECT doc_id FROM documents WHERE case_id = ?", (case_id,)
                )
            }
            assert actual_ids == {loan.document_id(doc) for doc in loan.documents}
            assert {
                doc_id
                for doc_id in actual_ids
                if not (DATA_DIR / "docs" / f"{doc_id}.txt").is_file()
            } == {
                loan.document_id(doc) for doc in loan.documents if not doc.file_exists
            }
            for doc in loan.documents:
                if doc.file_exists:
                    path = DATA_DIR / "docs" / f"{loan.document_id(doc)}.txt"
                    detected = contains_unmasked_aadhaar(
                        path.read_text(encoding="utf-8")
                    )
                    assert detected == doc.unmasked, path.name

            if (
                outcome["status"] == "needs_clarification"
                or outcome.get("failure") == "tool_failure"
            ):
                assert outcome["citations"] == []
                continue
            evidence = [
                {
                    "doc_type": doc.kind,
                    "name": None if doc.kind == "other" else doc.name or loan.name,
                    "dob": doc.dob,
                    "issue_date": doc.issued,
                    "monthly_income_inr": doc.income,
                    "has_unmasked_aadhaar": doc.unmasked,
                }
                for doc in loan.documents
            ]
            args = {
                "case": dict(case),
                "applicant": dict(applicant),
                "history": [dict(row) for row in history],
                "documents": evidence,
                "required": required,
                "as_of": request["input"]["as_of"],
            }
            if outcome["status"] == "abstained":
                assert outcome["failure"] == "insufficient_evidence"
                with pytest.raises(ValueError, match="issue date unavailable"):
                    evaluate_rules(**args)
                continue
            result = evaluate_rules(**args)
            answer = outcome["final_answer"]
            assert {
                key: result[key] for key in ("decision", "reason_codes", "missing_docs")
            } == {
                key: answer[key] for key in ("decision", "reason_codes", "missing_docs")
            }, case_id
            assert answer["doc_types"] == {
                loan.document_id(doc): doc.kind for doc in loan.documents
            }
            assert actual_ids <= set(outcome["citations"])


def test_eval_fixtures_reproduce_committed_files_without_overwriting_existing_rows(
    tmp_path: Path,
):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    baseline = docs_dir / "baseline.txt"
    baseline.write_text("Existing document", encoding="utf-8")
    database = tmp_path / "kosh_finance.db"
    with closing(sqlite3.connect(database)) as db, db:
        create_tables(db)
        generate_products(db)
        db.execute(
            "INSERT INTO applicants VALUES (?, ?, ?)",
            ("base", "Original Applicant", "1995-01-01"),
        )

    install_fixtures(tmp_path)
    first_pass = database.read_bytes()
    install_fixtures(tmp_path)
    assert database.read_bytes() == first_pass
    assert baseline.read_text(encoding="utf-8") == "Existing document"
    assert {
        file.name: sha256(file.read_bytes()).digest()
        for file in docs_dir.glob("EVD*.txt")
    } == {
        file.name: sha256(file.read_bytes()).digest()
        for file in (DATA_DIR / "docs").glob("EVD*.txt")
    }
    with closing(sqlite3.connect(database)) as db, db:
        assert db.execute(
            "SELECT name FROM applicants WHERE applicant_id = 'base'"
        ).fetchone() == ("Original Applicant",)
        db.execute(
            "UPDATE applicants SET name = 'Edited Fixture' WHERE applicant_id = 'EAP19'"
        )
    with pytest.raises(ValueError, match="Conflicting fixture record"):
        install_fixtures(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        assert db.execute(
            "SELECT name FROM applicants WHERE applicant_id = 'EAP19'"
        ).fetchone() == ("Edited Fixture",)
