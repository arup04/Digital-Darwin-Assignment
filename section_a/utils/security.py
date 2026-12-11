import re


AADHAAR_PATTERN = re.compile(
    r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)"
)


def contains_unmasked_aadhaar(text: str) -> bool:
    return bool(AADHAAR_PATTERN.search(text))


def redact_aadhaar(text: str) -> str:
    return AADHAAR_PATTERN.sub(
        "[REDACTED_AADHAAR]",
        text,
    )