import os
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parents[1]


def _data_path(variable: str) -> Path:
    value = os.environ.get(variable)
    if value is None:
        value = dotenv_values(BASE_DIR / ".env").get(variable)
    if not value:
        raise ValueError(f"Missing environment variable: {variable}")
    return (BASE_DIR / value).resolve()


def get_data_db() -> Path:
    return _data_path("DATA_DB")


def get_docs_dir() -> Path:
    return _data_path("DOCS_DIR")
