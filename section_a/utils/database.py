import sqlite3
from contextlib import contextmanager

from app.config import get_data_db


@contextmanager
def get_connection():
    db_path = get_data_db()

    conn = sqlite3.connect(
        f"{db_path.as_uri()}?mode=ro",
        uri=True,
    )

    conn.row_factory = sqlite3.Row

    try:
        yield conn
    finally:
        conn.close()