"""Install synthetic evaluation evidence alongside the original dataset."""

import argparse
import sqlite3
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DOB = "1992-04-17"
RECENT_ADDRESS = "2026-11-10"
TEST_IDENTIFIER = " - ".join(["0000"] * 3)

LABELS = {
    "en": (
        "Identity Card",
        "Address Proof",
        "Salary Slip",
        "Name",
        "Date of Birth",
        "Issue Date",
        "Monthly Income",
    ),
    "hi": (
        "पहचान पत्र",
        "पते का प्रमाण",
        "वेतन पर्ची",
        "नाम",
        "जन्म तिथि",
        "जारी करने की तारीख",
        "मासिक आय",
    ),
    "mix": (
        "Identity Card / Pehchan Patra",
        "Address Proof / Pate ka Praman",
        "Salary Slip / Vetan Parchi",
        "Naam",
        "Janam Tithi",
        "Issue Date",
        "Monthly salary",
    ),
}


@dataclass(frozen=True)
class Document:
    kind: str
    language: str = "en"
    name: str | None = None
    dob: str | None = None
    issued: str | None = None
    income: int | None = None
    unmasked: bool = False
    file_exists: bool = True

    @property
    def suffix(self) -> str:
        return {
            "id_card": "ID",
            "address_proof": "ADDR",
            "salary_slip": "PAY",
            "other": "NOTE",
        }[self.kind]

    def text(self, applicant_name: str) -> str:
        if self.kind == "other":
            return "Upload Cover Sheet\nThis sheet records receipt of the document package.\n"
        identity, address, salary, name_label, dob_label, date_label, income_label = (
            LABELS[self.language]
        )
        heading = {
            "id_card": identity,
            "address_proof": address,
            "salary_slip": salary,
        }[self.kind]
        lines = [heading, f"{name_label}: {self.name or applicant_name}"]
        if self.dob:
            lines.append(f"{dob_label}: {self.dob}")
        if self.kind == "address_proof":
            lines.extend(
                [
                    "Address: Synthetic Lane, Pune",
                    f"{date_label}: {self.issued or 'Not printed'}",
                ]
            )
        if self.kind == "salary_slip":
            lines.extend(
                ["Employer: Example Works", f"{income_label}: INR {self.income}"]
            )
        if self.unmasked:
            lines.append(f"Aadhaar: {TEST_IDENTIFIER}")
        elif self.kind == "id_card":
            lines.append("Aadhaar: XXXX XXXX 4821")
        return "\n".join(lines) + "\n"


ID = Document("id_card", dob=DOB)
ADDRESS = Document("address_proof", dob=DOB, issued=RECENT_ADDRESS)


def salary(income: int, language: str = "en") -> Document:
    return Document("salary_slip", language=language, income=income)


@dataclass(frozen=True)
class Loan:
    number: int
    name: str
    product: str = "GL"
    documents: tuple[Document, ...] = (ID, ADDRESS)
    emi: int = 10000
    rejected_at: str | None = None

    @property
    def case_id(self) -> str:
        return f"EVAL{self.number:02d}"

    @property
    def applicant_id(self) -> str:
        return f"EAP{self.number:02d}"

    def document_id(self, document: Document) -> str:
        return f"EVD{self.number:02d}-{document.suffix}"


LOANS = (
    Loan(1, "Riya Desai", "PL", (ID, ADDRESS, salary(36000)), emi=9000),
    Loan(
        2,
        "Neha Mehta",
        documents=(replace(ID, language="hi"), replace(ADDRESS, language="hi")),
    ),
    Loan(
        3,
        "Aman Shah",
        "PL",
        (
            replace(ID, language="mix"),
            replace(ADDRESS, language="mix"),
            salary(30000, "mix"),
        ),
    ),
    Loan(4, "Meera Iyer", "PL"),
    Loan(5, "Kabir Sen", rejected_at="2026-10-02T04:30:00Z"),
    Loan(6, "Tara Joshi", rejected_at="2026-10-02T04:29:59Z"),
    Loan(7, "Dev Rao", documents=(ID, replace(ADDRESS, issued="2026-09-02"))),
    Loan(8, "Diya Nair", documents=(ID, replace(ADDRESS, issued="2026-09-01"))),
    Loan(9, "Ishan Bhat", documents=(ID, replace(ADDRESS, dob="1991-06-02"))),
    Loan(10, "Anika Das", "PL", (ID, ADDRESS, salary(29999))),
    Loan(11, "Leena Sethi", documents=(ID, replace(ADDRESS, name="Omkar Nair"))),
    Loan(
        12,
        "Arav Gupta",
        documents=(replace(ID, unmasked=True), ADDRESS, Document("other")),
    ),
    Loan(
        13,
        "Sara Menon",
        "PL",
        (ID, replace(ADDRESS, issued="2026-08-13")),
        rejected_at="2026-10-03T04:30:00Z",
    ),
    Loan(
        14,
        "Nisha Pillai",
        "PL",
        (
            replace(ADDRESS, issued="2026-08-13"),
            replace(salary(24000), name="Rohan Suri", dob="1988-11-03", unmasked=True),
        ),
        rejected_at="2026-11-15",
    ),
    Loan(
        15,
        "Kavya Radhakrish Das",
        documents=(ID, replace(ADDRESS, name="Kavya Radhakrish Roy")),
    ),
    Loan(
        16,
        "Vidya Bose",
        "BL",
        (ID, replace(ADDRESS, language="mix", dob=None), salary(12000, "hi")),
    ),
    # EVAL17 is intentionally absent from SQLite.
    Loan(18, "Aditya Paul", documents=(ID, replace(ADDRESS, file_exists=False))),
    Loan(19, "Sana Verma"),
    Loan(20, "Kunal Jain", documents=(ID, replace(ADDRESS, issued=None))),
)


def _install_row(
    conn: sqlite3.Connection, table: str, id_column: str, values: tuple
) -> None:
    # Table and column names are fixed by the fixture installer.
    record = conn.execute(
        f"SELECT * FROM {table} WHERE {id_column} = ?", (values[0],)
    ).fetchone()
    if record is None:
        placeholders = ", ".join("?" for _ in values)
        conn.execute(f"INSERT INTO {table} VALUES ({placeholders})", values)
    elif record != values:
        raise ValueError(f"Conflicting fixture record in {table}: {values[0]}")


def install_fixtures(data_dir: Path = DATA_DIR) -> None:
    database = (data_dir / "kosh_finance.db").resolve()
    docs_dir = data_dir / "docs"
    pending_files: dict[Path, bytes] = {}
    with (
        closing(sqlite3.connect(f"{database.as_uri()}?mode=rw", uri=True)) as conn,
        conn,
    ):
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        for loan in LOANS:
            _install_row(
                conn, "applicants", "applicant_id", (loan.applicant_id, loan.name, DOB)
            )
            _install_row(
                conn,
                "cases",
                "case_id",
                (
                    loan.case_id,
                    loan.applicant_id,
                    loan.product,
                    loan.emi,
                    "open",
                    None,
                    "",
                ),
            )
            if loan.rejected_at:
                _install_row(
                    conn,
                    "cases",
                    "case_id",
                    (
                        f"{loan.case_id}-HIST",
                        loan.applicant_id,
                        loan.product,
                        loan.emi,
                        "rejected",
                        loan.rejected_at,
                        "K06",
                    ),
                )
            for document in loan.documents:
                doc_id = loan.document_id(document)
                _install_row(conn, "documents", "doc_id", (doc_id, loan.case_id))
                path = docs_dir / f"{doc_id}.txt"
                if path.is_symlink():
                    raise ValueError(f"Unexpected symbolic link for fixture {doc_id}")
                if not document.file_exists:
                    if path.exists():
                        raise ValueError(
                            f"Fixture {doc_id} must be absent from the document directory"
                        )
                    continue
                content = document.text(loan.name).encode()
                if not path.exists():
                    pending_files[path] = content
                elif path.read_bytes() != content:
                    raise ValueError(f"Conflicting fixture file: {doc_id}")
        for path, content in pending_files.items():
            file = path.open("xb")
            try:
                with file:
                    file.write(content)
            except OSError:
                path.unlink(missing_ok=True)
                raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    install_fixtures(parser.parse_args().data_dir)
    print("Installed evaluation fixtures.")


if __name__ == "__main__":
    main()
