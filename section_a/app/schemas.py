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

    reason_codes: list[Literal["K01", "K02", "K03", "K04", "K05", "K06", "K07"]] = Field(
        max_length=7
    )
    missing_docs: list[str]


Specialist = Literal["classifier_agent", "extractor_agent", "verifier_agent"]


class RequestPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["verify", "unclear", "case_conflict", "unsupported"]


class AgentMessage(BaseModel):
    sender: Specialist | Literal["orchestrator"] = Field(alias="from")
    to: Specialist | Literal["orchestrator"]
    goal: str
    inputs: dict


class ExtractedFields(BaseModel):
    name: str | None
    dob: date | None
    monthly_income_inr: float | None = Field(ge=0, allow_inf_nan=False)


class AnsweredResult(VerificationResult):
    doc_types: dict[str, DocumentType]
    extracted: ExtractedFields
    officer_note: str
