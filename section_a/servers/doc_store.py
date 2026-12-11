from typing import Any

from app.config import get_docs_dir
from servers.safe_server import SafeMCPServer
from utils.database import get_connection
from utils.security import (
    contains_unmasked_aadhaar,
    public_id,
    redact_aadhaar,
    sanitize,
    validate_file_id,
)

mcp = SafeMCPServer("doc_store", log_level="WARNING")


@mcp.tool()
def case_docs(case_id: str) -> list[str]:
    """Return document IDs associated with a loan case."""

    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT doc_id
            FROM documents
            WHERE case_id = ?
            ORDER BY doc_id
            """,
            (case_id,),
        ).fetchall()

    return [public_id(row["doc_id"]) for row in rows]


@mcp.tool()
def doc_get_text(doc_id: str) -> dict[str, Any]:
    """Retrieve a document's sanitized text and Aadhaar flag."""

    validate_file_id(doc_id, ".txt")
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT doc_id
            FROM documents
            WHERE doc_id = ?
            """,
            (doc_id,),
        ).fetchone()

    if row is None:
        raise ValueError("Document not found")

    docs_dir = get_docs_dir()
    file_path = docs_dir / f"{doc_id}.txt"
    try:
        if (
            file_path.is_symlink()
            or file_path.resolve() != file_path
            or not file_path.is_file()
        ):
            raise ValueError("Invalid or unavailable document file")
        raw_text = file_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, RuntimeError):
        raise ValueError("Could not read document text") from None

    return {
        "doc_id": doc_id,
        "text": redact_aadhaar(raw_text),
        "has_unmasked_aadhaar": contains_unmasked_aadhaar(raw_text),
    }


@mcp.tool()
def case_docs_get_text(case_id: str) -> list[dict[str, Any]]:
    """Retrieve all sanitized document texts and flags for the specified case."""
    return [doc_get_text(doc_id) for doc_id in case_docs(case_id)]


@mcp.tool()
def product_get(product_code: str) -> dict[str, Any]:
    """Return loan product details and required document types."""

    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT product_code, required_docs
            FROM products
            WHERE product_code = ?
            """,
            (product_code,),
        ).fetchone()

    if row is None:
        raise ValueError("Product not found")

    return sanitize(
        {
            "product_code": public_id(row["product_code"]),
            "required_docs": [
                doc.strip() for doc in row["required_docs"].split(",") if doc.strip()
            ],
        }
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
