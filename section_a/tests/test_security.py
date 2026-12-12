import os
from pathlib import Path

import pytest

from app import config
from servers import doc_store
from utils.security import (
    contains_unmasked_aadhaar,
    public_id,
    sanitize,
    validate_file_id,
)


@pytest.mark.parametrize(
    "number", ["123456789012", "1234  5678 – 9012", "१२३४\u200b५६७८.९०१२"]
)
def test_redacts_unmasked_aadhaar_formats_without_removing_masked_id(number):
    assert contains_unmasked_aadhaar(number)
    assert sanitize(f"Aadhaar: {number}") == "Aadhaar: [REDACTED_AADHAAR]"
    assert sanitize("Aadhaar: XXXX XXXX 9012") == "Aadhaar: XXXX XXXX 9012"
    with pytest.raises(ValueError, match="Invalid public"):
        public_id(number)


def test_numeric_redaction_preserves_safe_values_and_types():
    assert sanitize({"numbers": [123456789012, 123456789012.0, 36000, False]}) == {
        "numbers": [None, None, 36000, False]
    }


@pytest.mark.parametrize(
    "identifier", ["nested/document", "NUL", "name:stream", "\x00"]
)
def test_document_identifier_validation_requires_a_portable_filename(identifier):
    with pytest.raises(ValueError, match="Invalid file identifier"):
        validate_file_id(identifier, ".txt")
    validate_file_id("loan-हिंदी-7", ".txt")


def test_data_config_does_not_export_model_credentials(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "BASE_DIR", tmp_path)
    monkeypatch.delenv("DATA_DB", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "DATA_DB=test.db\nLLM_API_KEY=placeholder\n", encoding="utf-8"
    )
    assert config.get_data_db() == tmp_path / "test.db"
    assert "LLM_API_KEY" not in os.environ


def test_document_rejects_a_resolved_alias_inside_the_same_directory(
    tmp_path, monkeypatch
):
    filename = tmp_path / "D0001.txt"
    other_file = tmp_path / "other.txt"
    other_file.write_text("Synthetic fixture", encoding="utf-8")
    resolve = Path.resolve

    def resolve_alias(path, *args, **kwargs):
        if path == filename:
            return other_file
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(doc_store, "get_docs_dir", lambda: tmp_path)
    monkeypatch.setattr(Path, "resolve", resolve_alias)
    with pytest.raises(ValueError, match="Invalid or unavailable document file"):
        doc_store.doc_get_text("D0001")
