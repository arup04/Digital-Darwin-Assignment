import unicodedata
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from itertools import combinations

from rapidfuzz import fuzz

IST = timezone(timedelta(hours=5, minutes=30))


def normalize_name(name: str) -> str:
    name = unicodedata.normalize("NFKC", name)
    return " ".join(name.casefold().split())


def calculate_name_score(name1: str, name2: str) -> float:
    return fuzz.ratio(
        normalize_name(name1),
        normalize_name(name2),
    ) / 100.0


def parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=IST)

    return parsed


def age_days(value: str, as_of: str) -> float:
    reference = parse_datetime(as_of)

    # Date-only records use calendar days.
    if len(value) == 10:
        return (
            reference.date() - date.fromisoformat(value)
        ).days

    # Timestamp records use elapsed time.
    recorded = parse_datetime(value)

    return (
        reference.astimezone(UTC)
        - recorded.astimezone(UTC)
    ).total_seconds() / 86400


def evaluate_rules(
    case: dict,
    applicant: dict,
    history: list[dict],
    documents: list[dict],
    required: list[str],
    as_of: str,
) -> dict:

    reason_codes = set()

    # K01: Missing required documents
    available_types = {
        doc["doc_type"] for doc in documents
    }

    missing_docs = sorted(
        set(required) - available_types
    )

    if missing_docs:
        reason_codes.add("K01")

    # K02: Previous rejection within 60 days
    for previous_case in history:

        if previous_case["case_id"] == case["case_id"]:
            continue

        if previous_case["status"] != "rejected":
            continue

        decided_at = previous_case.get("decided_at")

        if not decided_at:
            raise ValueError(
                "Rejection date unavailable"
            )

        days = age_days(decided_at, as_of)

        if 0 <= days <= 60:
            reason_codes.add("K02")

    # K03: Address proof older than 90 days
    for doc in documents:

        if doc["doc_type"] != "address_proof":
            continue

        issue_date = doc.get("issue_date")

        if not issue_date:
            raise ValueError(
                "Address proof issue date unavailable"
            )

        days = age_days(issue_date, as_of)

        if days < 0:
            raise ValueError(
                "Address proof has a future issue date"
            )

        if days > 90:
            reason_codes.add("K03")

    # K04: DOB mismatch across documents
    dobs = set()

    for doc in documents:
        dob = doc.get("dob")

        if dob:
            dobs.add(date.fromisoformat(dob).isoformat())

        elif doc["doc_type"] == "id_card":
            raise ValueError("ID card DOB unavailable")

    if len(dobs) > 1:
        reason_codes.add("K04")

    # K05: Income less than 3 times EMI
    if case["product_code"] == "PL":

        salary_docs = [
            doc for doc in documents
            if doc["doc_type"] == "salary_slip"
        ]

        if not salary_docs and "salary_slip" not in missing_docs:
            raise ValueError("Income evidence unavailable")

        for doc in salary_docs:

            income = doc.get("monthly_income_inr")

            if income is None:
                raise ValueError(
                    "Monthly income unavailable"
                )

            try:
                monthly_income = Decimal(str(income))
                emi = Decimal(str(case["emi_inr"]))
            except InvalidOperation:
                raise ValueError("Invalid monthly income or EMI") from None

            if any(not amount.is_finite() or amount < 0 for amount in (monthly_income, emi)):
                raise ValueError("Invalid monthly income or EMI")

            if monthly_income < 3 * emi:
                reason_codes.add("K05")

    # K06: Name similarity
    names = [applicant["name"]]

    for doc in documents:

        name = doc.get("name")

        if name:
            names.append(name)

        elif doc["doc_type"] != "other":
            raise ValueError("Document name unavailable")

    scores = [
        calculate_name_score(first, second)
        for first, second in combinations(names, 2)
    ]

    minimum_score = min(scores, default=1.0)

    if minimum_score < 0.85:
        reason_codes.add("K06")

    # K07: Unmasked Aadhaar detected
    for doc in documents:

        if doc["has_unmasked_aadhaar"]:
            reason_codes.add("K07")

    # Apply decision precedence
    reject_codes = {"K04", "K05", "K06", "K07"}
    escalate_codes = {"K01", "K02", "K03"}

    if reason_codes.intersection(reject_codes):
        decision = "reject"

    elif reason_codes.intersection(escalate_codes):
        decision = "escalate"

    else:
        decision = "approve"

    return {
        "decision": decision,
        "reason_codes": sorted(reason_codes),
        "missing_docs": missing_docs,
        "minimum_name_score": round(minimum_score, 4),
    }
