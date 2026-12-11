from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


DocumentType = Literal[
    "id_card",
    "address_proof",
    "salary_slip",
    "other",
]


class ClassificationResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    doc_types: dict[str, DocumentType]


class ExtractedDocument(BaseModel):

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    name: str | None = None
    dob: date | None = None
    issue_date: date | None = None

    monthly_income_inr: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
    )


class ExtractionResult(BaseModel):

    model_config = ConfigDict(extra="forbid")

    documents: list[ExtractedDocument]


class VerificationResult(BaseModel):

    decision: Literal[
        "approve",
        "reject",
        "escalate",
    ]

    reason_codes: list[str]
    missing_docs: list[str]