import pytest

from utils.rules import evaluate_rules


@pytest.fixture
def evidence():

    return {
        "case": {
            "case_id": "TEST001",
            "applicant_id": "TEST_A001",
            "product_code": "PL",
            "emi_inr": 10000,
        },
        "applicant": {
            "applicant_id": "TEST_A001",
            "name": "Rahul Sharma",
            "dob": "1999-05-12",
        },
        "history": [],
        "documents": [
            {
                "doc_id": "D1",
                "doc_type": "id_card",
                "name": "Rahul Sharma",
                "dob": "1999-05-12",
                "has_unmasked_aadhaar": False,
            },
            {
                "doc_id": "D2",
                "doc_type": "address_proof",
                "name": "Rahul Sharma",
                "dob": "1999-05-12",
                "issue_date": "2026-11-15",
                "has_unmasked_aadhaar": False,
            },
            {
                "doc_id": "D3",
                "doc_type": "salary_slip",
                "name": "Rahul Sharma",
                "monthly_income_inr": 45000,
                "has_unmasked_aadhaar": False,
            },
        ],
        "required": [
            "id_card",
            "address_proof",
            "salary_slip",
        ],
        "as_of": "2026-12-01T10:00:00+05:30",
    }

def test_approve(evidence):

    result = evaluate_rules(**evidence)

    assert result["decision"] == "approve"
    assert result["reason_codes"] == []


def test_k01_missing_document(evidence):

    evidence["documents"].pop()

    result = evaluate_rules(**evidence)

    assert result["decision"] == "escalate"
    assert result["reason_codes"] == ["K01"]
    assert result["missing_docs"] == ["salary_slip"]


def test_k02_previous_rejection(evidence):

    evidence["history"].append({
        "case_id": "OLD001",
        "status": "rejected",
        "decided_at": "2026-11-15",
    })

    result = evaluate_rules(**evidence)

    assert result["decision"] == "escalate"
    assert result["reason_codes"] == ["K02"]


def test_k03_old_address(evidence):

    evidence["documents"][1]["issue_date"] = "2026-07-01"

    result = evaluate_rules(**evidence)

    assert result["decision"] == "escalate"
    assert result["reason_codes"] == ["K03"]


def test_k04_dob_mismatch(evidence):

    evidence["documents"][1]["dob"] = "1998-05-12"

    result = evaluate_rules(**evidence)

    assert result["decision"] == "reject"
    assert result["reason_codes"] == ["K04"]


def test_k05_low_income(evidence):

    evidence["documents"][2]["monthly_income_inr"] = 25000

    result = evaluate_rules(**evidence)

    assert result["decision"] == "reject"
    assert result["reason_codes"] == ["K05"]


def test_k06_name_mismatch(evidence):

    evidence["documents"][1]["name"] = "Vikram Patel"

    result = evaluate_rules(**evidence)

    assert result["decision"] == "reject"
    assert result["reason_codes"] == ["K06"]


def test_k07_unmasked_aadhaar(evidence):

    evidence["documents"][0]["has_unmasked_aadhaar"] = True

    result = evaluate_rules(**evidence)

    assert result["decision"] == "reject"
    assert result["reason_codes"] == ["K07"]


def test_multiple_rules(evidence):

    evidence["documents"][1]["issue_date"] = "2026-07-01"
    evidence["documents"][2]["monthly_income_inr"] = 25000
    evidence["documents"][0]["has_unmasked_aadhaar"] = True

    result = evaluate_rules(**evidence)

    assert result["decision"] == "reject"

    assert result["reason_codes"] == [
        "K03", "K05", "K07"
    ]


def test_income_boundary(evidence):

    evidence["documents"][2]["monthly_income_inr"] = 30000

    result = evaluate_rules(**evidence)

    assert result["decision"] == "approve"


def test_fractional_income_boundary(evidence):
    evidence["case"]["emi_inr"] = 0.1
    evidence["documents"][2]["monthly_income_inr"] = 0.3
    assert evaluate_rules(**evidence)["reason_codes"] == []

    evidence["documents"][2]["monthly_income_inr"] = 0.29
    assert evaluate_rules(**evidence)["reason_codes"] == ["K05"]


def test_date_boundaries(evidence):
    evidence["history"].append({
        "case_id": "past",
        "status": "rejected",
        "decided_at": "2026-10-02T04:30:00Z",
    })
    evidence["documents"][1]["issue_date"] = "2026-09-02"
    assert evaluate_rules(**evidence)["reason_codes"] == ["K02"]

    evidence["history"][0]["decided_at"] = "2026-10-02T04:29:59Z"
    evidence["documents"][1]["issue_date"] = "2026-09-01"
    assert evaluate_rules(**evidence)["reason_codes"] == ["K03"]


def test_name_score_boundary(evidence):
    evidence["applicant"]["name"] = "abcdefghijklmnopqrst"
    for doc in evidence["documents"]:
        doc["name"] = "abcdefghijklmnopqxyz"
    assert evaluate_rules(**evidence)["reason_codes"] == []

    evidence["documents"][0]["name"] = "abcdefghijklmnopyzyz"
    assert evaluate_rules(**evidence)["reason_codes"] == ["K06"]


def test_old_rejection_ignored(evidence):

    evidence["history"].append({
        "case_id": "OLD002",
        "status": "rejected",
        "decided_at": "2026-08-01",
    })

    result = evaluate_rules(**evidence)

    assert "K02" not in result["reason_codes"]


def test_future_rejection_ignored(evidence):

    evidence["history"].append({
        "case_id": "OLD003",
        "status": "rejected",
        "decided_at": "2026-12-15",
    })

    result = evaluate_rules(**evidence)

    assert "K02" not in result["reason_codes"]


def test_missing_income_evidence(evidence):

    evidence["documents"][2]["monthly_income_inr"] = None

    with pytest.raises(ValueError):
        evaluate_rules(**evidence)


def test_gold_loan_income_rule_not_applicable(evidence):

    evidence["case"]["product_code"] = "GL"
    evidence["documents"][2]["monthly_income_inr"] = 1000

    result = evaluate_rules(**evidence)

    assert "K05" not in result["reason_codes"]
