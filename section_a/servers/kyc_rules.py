import re
from typing import Any

from servers.safe_server import SafeMCPServer
from utils.database import get_connection
from utils.rules import (
    calculate_name_score,
    evaluate_rules,
)
from utils.security import contains_unmasked_aadhaar, sanitize

mcp = SafeMCPServer("kyc_rules", log_level="WARNING")


@mcp.tool(structured_output=True)
def validate_id_format(text: str) -> dict[str, Any]:
    """Check Aadhaar masking without returning identifier values."""

    unmasked = contains_unmasked_aadhaar(text)

    masked = bool(
        re.search(
            r"[Xx*]{4}[\s-]?[Xx*]{4}[\s-]?\d{4}",
            text,
        )
    )

    return {
        "has_unmasked_aadhaar": unmasked,
        "has_masked_aadhaar": masked,
        "valid_masked_format": masked and not unmasked,
    }


@mcp.tool(structured_output=True)
def name_match_score(
    name1: str,
    name2: str,
) -> dict[str, Any]:
    """Calculate normalized name similarity from zero to one."""

    score = calculate_name_score(name1, name2)

    return {
        "score": score,
        "threshold": 0.85,
        "matches": score >= 0.85,
    }


def fetch_required_docs(product_code: str) -> list[str]:

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT required_docs
            FROM products
            WHERE product_code = ?
            """,
            (product_code,),
        ).fetchone()

    if row is None:
        raise ValueError("Unknown loan product")

    return sanitize(
        [doc.strip() for doc in row["required_docs"].split(",") if doc.strip()]
    )


@mcp.tool()
def required_docs(product_code: str) -> list[str]:
    """Return required document types for a loan product."""

    return fetch_required_docs(product_code)


@mcp.tool(structured_output=True)
def evaluate_case(
    case: dict,
    applicant: dict,
    history: list[dict],
    documents: list[dict],
    as_of: str,
) -> dict[str, Any]:
    """Evaluate all K01-K07 rules using retrieved case evidence.

    Documents contain doc_id, doc_type, name, dob,
    issue_date, monthly_income_inr and
    has_unmasked_aadhaar. Unavailable optional fields
    may be null. Aadhaar numbers must never be included.
    """

    required = fetch_required_docs(case["product_code"])

    try:
        result = evaluate_rules(
            case=case,
            applicant=applicant,
            history=history,
            documents=documents,
            required=required,
            as_of=as_of,
        )
    except (KeyError, TypeError, ValueError):
        raise ValueError("Incomplete or invalid case evidence") from None
    return sanitize(result)


if __name__ == "__main__":
    mcp.run(transport="stdio")
