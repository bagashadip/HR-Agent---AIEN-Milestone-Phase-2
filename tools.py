"""The 4 HR tools.

Step 1: plain Python functions that take employee_id (easy to test in the notebook).
Step 2: make_tools(employee_id) wraps them with LangChain @tool (W2D4 / W3D2).
The model never sees an employee_id argument: the API fills it from the login token.
DB access follows W2D5 (psycopg + %s, json.dumps with a "status" field).
"""
import json
import re
import uuid
from datetime import date, timedelta
from typing import Literal

import psycopg
from langchain.tools import tool

from db import DATABASE_URL
from rag import hybrid_search

LEAVE_TYPES = ("annual", "sick", "parental")
TICKET_CATEGORIES = ("policy_question", "leave_exception", "technical_issue", "privacy")
PROPOSAL_TTL_MINUTES = 15

# Sensitive data must not be stored in tickets or leave reasons.
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?:\+?62|0)8\d{7,12}")
TOKEN = re.compile(r"(?i)\b(?:bearer\s+\S+|sk-[\w-]{8,}|[\w-]*(?:token|secret)[\w-]*)")
MEDICAL = re.compile(r"(?i)\b(diagnosis|diagnosa|didiagnosis|penyakit|riwayat medis|kondisi medis)\s*[:=]?\s*[^.;,\n]+")


def redact(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text)
    text = PHONE.sub("[PHONE]", text)
    text = TOKEN.sub("[TOKEN]", text)
    return MEDICAL.sub(r"\1: [MEDICAL]", text)


# ---------- Tool 1: search_hr_policy ----------
def search_hr_policy(query: str, top_k: int = 3) -> dict:
    top_k = max(1, min(top_k, 5))  # the model may ask for 50; keep it small
    docs = hybrid_search(query, top_k)
    return {
        "status": "ok",
        "documents": [
            {k: d[k] for k in ("document_id", "title", "section", "content")} for d in docs
        ],
    }


# ---------- Tool 2: get_my_leave_balance ----------
def get_my_leave_balance(employee_id: str) -> dict:
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT leave_type, days FROM leave_balances WHERE employee_id = %s ORDER BY leave_type",
            (employee_id,),
        ).fetchall()
    return {"status": "ok", "balances": [{"leave_type": t, "available_days": d} for t, d in rows]}


# ---------- Tool 3: prepare_leave_request ----------
def business_days(start: date, end: date) -> int:
    """Count Monday-Friday between two dates, inclusive."""
    return sum(1 for n in range((end - start).days + 1) if (start + timedelta(n)).weekday() < 5)


def blocked(reason: str) -> dict:
    return {"status": "blocked", "reason": reason}


def has_confirmed_overlap(conn, employee_id: str, start: date, end: date, ignore_id: str = "") -> bool:
    """Two ranges overlap when each one starts before the other ends."""
    return conn.execute(
        """SELECT 1 FROM leave_requests
           WHERE employee_id = %s AND status = 'pending_manager_review'
             AND start_date <= %s AND end_date >= %s AND request_id <> %s""",
        (employee_id, end, start, ignore_id),
    ).fetchone() is not None


def prepare_leave_request(
    employee_id: str, start_date: str, end_date: str, leave_type: str,
    reason: str | None = None, today: date | None = None,
) -> dict:
    """Validate with plain rules (never the model), then save a 'proposed' row. Nothing is submitted yet."""
    today = today or date.today()
    try:
        start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    except ValueError:
        return {"status": "error", "reason": "Format tanggal harus YYYY-MM-DD."}
    if leave_type not in LEAVE_TYPES:
        return {"status": "error", "reason": f"Jenis cuti harus salah satu dari {LEAVE_TYPES}."}

    if start < today:
        return blocked("Tanggal mulai berada di masa lalu.")
    if end < start:
        return blocked("Tanggal selesai tidak boleh sebelum tanggal mulai.")
    days = business_days(start, end)
    if days == 0:
        return blocked("Rentang tanggal tidak memuat hari kerja.")

    with psycopg.connect(DATABASE_URL) as conn:
        # Only confirmed requests block new dates (HR-LEAVE-001: overlap with an ACTIVE request).
        # An unconfirmed draft is not a request yet; it is replaced below.
        if has_confirmed_overlap(conn, employee_id, start, end):
            return blocked("Tanggal cuti bertumpang tindih dengan permintaan cuti aktif.")

        row = conn.execute(
            "SELECT days FROM leave_balances WHERE employee_id = %s AND leave_type = %s",
            (employee_id, leave_type),
        ).fetchone()
        if row is None:
            return blocked(f"Tipe cuti {leave_type} tidak tersedia untuk pegawai ini.")
        if days > row[0]:
            return blocked(f"Saldo cuti {leave_type} tidak cukup: butuh {days} hari, tersedia {row[0]} hari.")

        # Asking again for overlapping dates = a new plan: drop the user's old overlapping drafts.
        conn.execute(
            """DELETE FROM leave_requests
               WHERE employee_id = %s AND status = 'proposed' AND start_date <= %s AND end_date >= %s""",
            (employee_id, end, start),
        )
        request_id = f"LR-{uuid.uuid4().hex[:8].upper()}"
        expires_at = conn.execute(
            """INSERT INTO leave_requests
                   (request_id, employee_id, leave_type, start_date, end_date, days, reason, status, expires_at)
               VALUES (%s, %s, %s, %s, %s, %s, %s, 'proposed', now() + make_interval(mins => %s))
               RETURNING expires_at""",
            (request_id, employee_id, leave_type, start, end, days,
             redact(reason) if reason else None, PROPOSAL_TTL_MINUTES),
        ).fetchone()[0]

    return {
        "status": "ok",
        "proposal": {
            "request_id": request_id, "leave_type": leave_type,
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "business_days": days, "balance_after": row[0] - days,
            "expires_at": expires_at.isoformat(),
        },
        "note": "Belum diajukan. Pengguna harus menekan tombol konfirmasi.",
    }


def confirm_leave_request(employee_id: str, request_id: str) -> dict:
    """Human step, NOT a tool: only the confirm button (API endpoint) calls this."""
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute(
            """SELECT status, expires_at > now(), start_date, end_date FROM leave_requests
               WHERE request_id = %s AND employee_id = %s""",
            (request_id, employee_id),  # employee_id filter: nobody can confirm another person's request
        ).fetchone()
        if row is None:
            return {"status": "not_found"}
        status, still_valid, start, end = row
        if status == "pending_manager_review":
            return {"status": "ok", "request_status": status}  # clicking twice is harmless
        if not still_valid:
            return {"status": "expired"}
        # Check again: another request may have been confirmed since this draft was made.
        if has_confirmed_overlap(conn, employee_id, start, end, ignore_id=request_id):
            return {"status": "conflict"}
        conn.execute(
            "UPDATE leave_requests SET status = 'pending_manager_review' WHERE request_id = %s",
            (request_id,),
        )
    return {"status": "ok", "request_status": "pending_manager_review"}


# ---------- Tool 4: create_hr_ticket ----------
def create_hr_ticket(employee_id: str, category: str, summary: str) -> dict:
    if category not in TICKET_CATEGORIES:
        return {"status": "error", "reason": f"Kategori harus salah satu dari {TICKET_CATEGORIES}."}
    ticket_id = f"HR-{uuid.uuid4().hex[:8].upper()}"
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            "INSERT INTO hr_tickets (ticket_id, employee_id, category, summary) VALUES (%s, %s, %s, %s)",
            (ticket_id, employee_id, category, redact(summary)),
        )
    return {"status": "ok", "ticket_id": ticket_id}


# ---------- Wrap as LangChain tools ----------
def as_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


def make_tools(employee_id: str) -> list:
    """Build the 4 tools for ONE logged-in employee. employee_id is locked in here (closure),
    so the model cannot ask for someone else's data."""

    @tool("search_hr_policy")
    def search_hr_policy_tool(query: str, top_k: int = 3) -> str:
        """Cari potongan kebijakan HR yang relevan. Wajib dipakai sebelum menjawab pertanyaan kebijakan."""
        return as_json(search_hr_policy(query, top_k))

    @tool("get_my_leave_balance")
    def get_my_leave_balance_tool() -> str:
        """Ambil saldo cuti milik pengguna yang sedang login. Tidak bisa membaca saldo orang lain."""
        return as_json(get_my_leave_balance(employee_id))

    @tool("prepare_leave_request")
    def prepare_leave_request_tool(
        start_date: str, end_date: str,
        leave_type: Literal["annual", "sick", "parental"], reason: str | None = None,
    ) -> str:
        """Siapkan proposal cuti (tanggal format YYYY-MM-DD) untuk pengguna yang login.
        Jika tanggal mulai lebih besar dari tanggal selesai, jangan panggil tool ini;
        minta pengguna mengonfirmasi tanggal yang benar dulu.
        Belum mengajukan apa pun; pengguna harus menekan tombol konfirmasi."""
        return as_json(prepare_leave_request(employee_id, start_date, end_date, leave_type, reason))

    @tool("create_hr_ticket")
    def create_hr_ticket_tool(
        category: Literal["policy_question", "leave_exception", "technical_issue", "privacy"],
        summary: str,
    ) -> str:
        """Buat tiket ke tim HR. Panggil HANYA jika pengguna secara eksplisit meminta atau menyetujui
        pembuatan tiket. Jangan dipanggil otomatis saat informasi tidak ditemukan."""
        return as_json(create_hr_ticket(employee_id, category, summary))

    return [search_hr_policy_tool, get_my_leave_balance_tool, prepare_leave_request_tool, create_hr_ticket_tool]
