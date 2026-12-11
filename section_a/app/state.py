from typing import TypedDict


class CaseState(TypedDict, total=False):

    # Input
    case_id: str
    user_input: str
    as_of: str

    # Orchestrator
    plan: list[str]
    shared_notes: dict

    # Classifier
    documents: dict[str, dict]
    doc_types: dict[str, str]

    # Extractor
    extracted_documents: list[dict]
    extracted: dict

    # Verifier
    reason_codes: list[str]
    missing_docs: list[str]
    decision: str

    # Execution
    citations: list[str]
    llm_calls: int
    status: str
    error: str

    # Output
    final_answer: dict