import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "kosh_finance.db"
DOCS_DIR = DATA_DIR / "docs"

DOCS_DIR.mkdir(parents=True, exist_ok=True)

AS_OF = date(2026, 12, 1)


def create_tables(conn):
    conn.executescript("""
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS applicants (
            applicant_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            dob TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS products (
            product_code TEXT PRIMARY KEY,
            required_docs TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS cases (
            case_id TEXT PRIMARY KEY,
            applicant_id TEXT NOT NULL,
            product_code TEXT NOT NULL,
            emi_inr REAL NOT NULL,
            status TEXT NOT NULL,
            decided_at TEXT,
            reason_codes TEXT,
            FOREIGN KEY (applicant_id)
                REFERENCES applicants(applicant_id),
            FOREIGN KEY (product_code)
                REFERENCES products(product_code)
        );

        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            FOREIGN KEY (case_id)
                REFERENCES cases(case_id)
        );
    """)

def generate_products(conn):
    products = [
        ("PL", "id_card,address_proof,salary_slip"),
        ("BL", "id_card,address_proof"),
        ("GL", "id_card,address_proof"),
    ]

    conn.executemany(
        "INSERT INTO products VALUES (?, ?)",
        products,
    )

def generate_applicants(conn):
    first_names = [
        "Rahul", "Arjun", "Priya", "Ananya",
        "Rohan", "Sneha", "Vikram", "Neha",
        "Amit", "Kavya",
    ]

    last_names = [
        "Sharma", "Patel", "Das", "Verma",
        "Gupta", "Singh", "Mehta", "Shah",
        "Joshi", "Roy",
    ]

    applicants = []

    for i in range(1, 201):
        applicant_id = f"A{i:04d}"

        name = (
            f"{random.choice(first_names)} "
            f"{random.choice(last_names)}"
        )

        dob = date(1970, 1, 1) + timedelta(
            days=random.randint(0, 12000)
        )

        applicants.append(
            (applicant_id, name, dob.isoformat())
        )

    conn.executemany(
        "INSERT INTO applicants VALUES (?, ?, ?)",
        applicants,
    )

    return applicants

def generate_cases(conn, applicants):
    cases = []

    for i, applicant in enumerate(applicants, start=1):
        applicant_id = applicant[0]

        cases.append((
            f"C{i:04d}",
            applicant_id,
            random.choice(["PL", "BL", "GL"]),
            random.randint(5, 20) * 1000,
            "open",
            None,
            "",
        ))

    # Historical applications
    for i in range(201, 301):
        applicant = random.choice(applicants)

        decided_at = AS_OF - timedelta(
            days=random.randint(61, 365)
        )

        cases.append((
            f"C{i:04d}",
            applicant[0],
            random.choice(["PL", "BL", "GL"]),
            random.randint(5, 20) * 1000,
            "approved",
            decided_at.isoformat(),
            "",
        ))

    conn.executemany(
        """
        INSERT INTO cases
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        cases,
    )

    return cases

def generate_documents(conn, applicants, cases):
    applicant_map = {
        row[0]: row for row in applicants
    }

    document_id = 1

    for case in cases:
        case_id, applicant_id, _, emi, status, _, _ = case

        if status != "open":
            continue

        _, name, dob = applicant_map[applicant_id]

        income = int(emi * 4)

        issue_date = (
            AS_OF - timedelta(
                days=random.randint(1, 60)
            )
        ).isoformat()

        language = random.choice(
            ["english", "hindi", "hinglish"]
        )

        if language == "english":
            texts = [
                f"""Identity Card
Name: {name}
Date of Birth: {dob}
Aadhaar: XXXX XXXX 4821""",

                f"""Address Proof
Name: {name}
Date of Birth: {dob}
Address: Synthetic Residence, Gujarat
Issue Date: {issue_date}""",

                f"""Salary Slip
Employee Name: {name}
Monthly Income: INR {income}
Employer: Example Technologies""",
            ]

        elif language == "hindi":
            texts = [
                f"""पहचान पत्र
नाम: {name}
जन्म तिथि: {dob}
आधार: XXXX XXXX 4821""",

                f"""पते का प्रमाण
नाम: {name}
जन्म तिथि: {dob}
पता: काल्पनिक निवास, गुजरात
जारी करने की तारीख: {issue_date}""",

                f"""वेतन पर्ची
कर्मचारी का नाम: {name}
मासिक आय: INR {income}
कंपनी: Example Technologies""",
            ]

        else:
            texts = [
                f"""Identity Card / Pehchan Patra
Naam: {name}
Janam Tithi: {dob}
Aadhaar: XXXX XXXX 4821""",

                f"""Address Proof / Pate ka Praman
Naam: {name}
DOB: {dob}
Address: Synthetic Residence, Gujarat
Issue Date: {issue_date}""",

                f"""Salary Slip / Vetan Parchi
Employee ka naam: {name}
Monthly salary: INR {income}
Company: Example Technologies""",
            ]

        for text in texts:
            doc_id = f"D{document_id:04d}"

            file_path = DOCS_DIR / f"{doc_id}.txt"
            file_path.write_text(text, encoding="utf-8")

            conn.execute(
                "INSERT INTO documents VALUES (?, ?)",
                (doc_id, case_id),
            )

            document_id += 1

def main():
    if DB_PATH.exists():
        raise FileExistsError(
            f"{DB_PATH} already exists. "
            "Remove it intentionally before regenerating."
        )

    conn = sqlite3.connect(DB_PATH)

    try:
        with conn:
            create_tables(conn)
            generate_products(conn)

            applicants = generate_applicants(conn)
            cases = generate_cases(conn, applicants)

            generate_documents(conn, applicants, cases)

        total = 0

        print("\nDataset generated successfully!\n")

        for table in [
            "applicants",
            "cases",
            "products",
            "documents",
        ]:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            total += count
            print(f"{table}: {count}")

        print(f"\nTotal database rows: {total}")
        print(f"Text documents: {len(list(DOCS_DIR.glob('*.txt')))}")

    finally:
        conn.close()


if __name__ == "__main__":
    main()