from typing import Any

from servers.safe_server import SafeMCPServer
from utils.database import get_connection
from utils.security import public_id, sanitize

mcp = SafeMCPServer("case_db", log_level="WARNING")


def serialize_case(row) -> dict[str, Any]:
    """Convert a database case record into structured data."""

    case = dict(row)
    for identifier in ("case_id", "applicant_id", "product_code"):
        public_id(case[identifier])

    case["reason_codes"] = [
        code.strip()
        for code in (case["reason_codes"] or "").split(",")
        if code.strip()
    ]

    return sanitize(case)


@mcp.tool()
def applicant_get(applicant_id: str) -> dict[str, Any]:
    """Retrieve an applicant's registered name and date of birth."""

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT applicant_id, name, dob
            FROM applicants
            WHERE applicant_id = ?
            """,
            (applicant_id,),
        ).fetchone()

    if row is None:
        raise ValueError("Applicant not found")

    public_id(row["applicant_id"])
    return sanitize(dict(row))


@mcp.tool()
def case_get(case_id: str) -> dict[str, Any]:
    """Retrieve loan application details including EMI and status."""

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT *
            FROM cases
            WHERE case_id = ?
            """,
            (case_id,),
        ).fetchone()

    if row is None:
        raise ValueError("Case not found")

    return serialize_case(row)


@mcp.tool()
def case_history(applicant_id: str) -> list[dict[str, Any]]:
    """Retrieve all loan applications belonging to an applicant."""

    with get_connection() as conn:

        applicant = conn.execute(
            """
            SELECT applicant_id
            FROM applicants
            WHERE applicant_id = ?
            """,
            (applicant_id,),
        ).fetchone()

        if applicant is None:
            raise ValueError("Applicant not found")

        rows = conn.execute(
            """
            SELECT *
            FROM cases
            WHERE applicant_id = ?
            ORDER BY case_id
            """,
            (applicant_id,),
        ).fetchall()

    return [serialize_case(row) for row in rows]


@mcp.tool()
def case_get_context(case_id: str) -> dict[str, Any]:
    """Retrieve the case, its registered applicant, and that applicant's history together."""
    case = case_get(case_id)
    applicant_id = case["applicant_id"]
    return {
        "case": case,
        "applicant": applicant_get(applicant_id),
        "history": case_history(applicant_id),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
