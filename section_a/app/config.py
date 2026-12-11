import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]

load_dotenv(BASE_DIR / ".env")


def get_data_db() -> Path:
    return (BASE_DIR / os.environ["DATA_DB"]).resolve()


def get_docs_dir() -> Path:
    return (BASE_DIR / os.environ["DOCS_DIR"]).resolve()