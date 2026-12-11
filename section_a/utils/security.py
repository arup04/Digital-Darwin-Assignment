import re
from pathlib import PureWindowsPath
from typing import Any

SEPARATORS = r"[\s.\-‐‑‒–—\u200b\u200c\u200d\u2060\ufeff]*"
AADHAAR_PATTERN = re.compile(
    rf"(?<!\d)\d{{4}}{SEPARATORS}\d{{4}}{SEPARATORS}\d{{4}}(?!\d)"
)


def contains_unmasked_aadhaar(text: str) -> bool:
    return bool(AADHAAR_PATTERN.search(text))


def redact_aadhaar(text: str) -> str:
    return AADHAAR_PATTERN.sub(
        "[REDACTED_AADHAAR]",
        text,
    )


def sanitize(value: Any) -> Any:
    """Redact strings and discard Aadhaar-shaped values in numeric fields."""
    if isinstance(value, str):
        return redact_aadhaar(value)
    if isinstance(value, dict):
        return {redact_aadhaar(str(key)): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, (int, float)) and contains_unmasked_aadhaar(str(value)):
        return None
    return value


def public_id(value: str) -> str:
    """Keep citation IDs unchanged, or reject IDs that cannot be disclosed."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or contains_unmasked_aadhaar(value)
    ):
        raise ValueError("Invalid public record identifier")
    return value


def validate_file_id(value: object, suffix: str) -> None:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value in {".", ".."}
        or any(char in '/\\:*?"<>|' or ord(char) < 32 for char in value)
        or contains_unmasked_aadhaar(value)
        or PureWindowsPath(value + suffix).is_reserved()
        or len((value + suffix).encode()) > 255
    ):
        raise ValueError("Invalid file identifier")
