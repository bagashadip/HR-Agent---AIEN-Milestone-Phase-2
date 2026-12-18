"""Database setup: connection, schema, and employee seed (pattern from W2D5: psycopg + %s)."""
import hashlib
import json
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env", override=True)

DATABASE_URL = os.environ["DATABASE_URL"]

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS employees (
    employee_id TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    token_hash  TEXT NOT NULL UNIQUE           -- store only the hash, never the raw token
);

CREATE TABLE IF NOT EXISTS leave_balances (
    employee_id TEXT NOT NULL REFERENCES employees,
    leave_type  TEXT NOT NULL,
    days        INT  NOT NULL CHECK (days >= 0),
    PRIMARY KEY (employee_id, leave_type)
);

-- One table for the whole leave flow (like the OTP log in W2D5):
-- 'proposed' = waiting for the user's confirmation, 'pending_manager_review' = confirmed.
CREATE TABLE IF NOT EXISTS leave_requests (
    request_id  TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES employees,
    leave_type  TEXT NOT NULL,
    start_date  DATE NOT NULL,
    end_date    DATE NOT NULL,
    days        INT  NOT NULL CHECK (days > 0),
    reason      TEXT,
    status      TEXT NOT NULL CHECK (status IN ('proposed', 'pending_manager_review')),
    expires_at  TIMESTAMPTZ NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS hr_tickets (
    ticket_id   TEXT PRIMARY KEY,
    employee_id TEXT NOT NULL REFERENCES employees,
    category    TEXT NOT NULL,
    summary     TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Policy text + its vector. tsv is filled by Postgres itself, for keyword (lexical) search.
CREATE TABLE IF NOT EXISTS policy_chunks (
    chunk_id    TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    title       TEXT NOT NULL,
    section     TEXT NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(1536) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', title || ' ' || section || ' ' || content)
    ) STORED
);
"""


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_schema() -> None:
    with psycopg.connect(DATABASE_URL) as conn:  # leaving the "with" block commits
        conn.execute(SCHEMA)


def seed_employees() -> None:
    employees = json.loads((ROOT / "data/employees.json").read_text())
    with psycopg.connect(DATABASE_URL) as conn:
        for emp in employees:
            # ON CONFLICT = upsert, so running the seed twice does not fail or duplicate rows
            conn.execute(
                """INSERT INTO employees (employee_id, name, token_hash) VALUES (%s, %s, %s)
                   ON CONFLICT (employee_id) DO UPDATE
                   SET name = EXCLUDED.name, token_hash = EXCLUDED.token_hash""",
                (emp["employee_id"], emp["display_name"], token_hash(emp["token"])),
            )
            for leave_type, days in emp["balances"].items():
                conn.execute(
                    """INSERT INTO leave_balances (employee_id, leave_type, days) VALUES (%s, %s, %s)
                       ON CONFLICT (employee_id, leave_type) DO UPDATE SET days = EXCLUDED.days""",
                    (emp["employee_id"], leave_type, days),
                )


def find_employee(token: str) -> dict | None:
    """Token -> employee. The API uses this to decide who is logged in."""
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            "SELECT employee_id, name FROM employees WHERE token_hash = %s", (token_hash(token),)
        ).fetchone()
    return {"employee_id": row[0], "name": row[1]} if row else None


if __name__ == "__main__":
    # python db.py -> create tables, seed employees, then chunk + embed the policies
    from rag import ingest_policies

    create_schema()
    seed_employees()
    print("schema + employees ok")
    print(f"policy chunks stored: {ingest_policies()}")
