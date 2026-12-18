"""HR Agent API (pattern from W3D2 main.py). Run: uvicorn main:app --reload"""
import asyncio
import json
import logging
from contextlib import aclosing, asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessageChunk
from pydantic import BaseModel, ConfigDict, Field

from agent import RUN_CONFIG, build_agent, build_model, summarize, text_only
from db import find_employee
from tools import confirm_leave_request

STATIC = Path(__file__).with_name("static")
logger = logging.getLogger(__name__)
RUN_TIMEOUT_SECONDS = 60
MAX_MEMORY_TURNS = 10


@asynccontextmanager
async def lifespan(app: FastAPI):
    # One model client for the whole server; conversations live in memory (restart clears them).
    app.state.model = build_model()
    app.state.conversations = {}
    yield


app = FastAPI(title="HR Agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.exception_handler(psycopg.OperationalError)
async def database_down(request, exc):
    # Usually Docker/Postgres is not running. Answer with JSON so the UI can show it.
    logger.warning("Database unavailable (%s)", type(exc).__name__)
    return JSONResponse(status_code=503, content={"detail": "Database tidak bisa dihubungi. Jalankan: docker compose up -d"})


def current_employee(authorization: str = Header(default="")) -> dict:
    """Login check: 'Authorization: Bearer token-alya' -> employee row. Identity never comes from the body."""
    scheme, _, token = authorization.partition(" ")
    employee = find_employee(token) if scheme.lower() == "bearer" and token else None
    if employee is None:
        raise HTTPException(401, "Token tidak valid.")
    return employee


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=1000)
    conversation_id: str = Field(default="default", min_length=1, max_length=64)


class Citation(BaseModel):
    document_id: str
    title: str


class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str]
    citations: list[Citation]
    proposal: dict | None


@app.get("/", include_in_schema=False)
async def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health():
    """Check the server, without calling the model."""
    return {"status": "ok"}


@app.get("/me")
async def me(employee: dict = Depends(current_employee)):
    return employee


def start_turn(body: ChatRequest, employee: dict):
    """Shared by /chat and /chat/stream: memory key, history + new message, and the agent."""
    key = (employee["employee_id"], body.conversation_id)
    history = app.state.conversations.get(key, [])
    if sum(m.type == "human" for m in history) >= MAX_MEMORY_TURNS:
        raise HTTPException(409, "Percakapan terlalu panjang. Mulai percakapan baru.")
    agent = build_agent(app.state.model, employee["employee_id"])
    return key, history + [{"role": "user", "content": body.message}], agent


# 1. NORMAL RESPONSE: wait for the whole answer, return one JSON body.
@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, employee: dict = Depends(current_employee)):
    key, messages, agent = start_turn(body, employee)
    try:
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            result = await agent.ainvoke({"messages": messages}, config=RUN_CONFIG)
    except TimeoutError:
        raise HTTPException(504, "Agent terlalu lama menjawab. Coba lagi.") from None
    except Exception as exc:
        # Do not send provider error details (they can contain keys or internals) to the client.
        logger.warning("Chat failed (%s)", type(exc).__name__)
        raise HTTPException(502, "Agent gagal menjawab. Coba lagi.") from None

    app.state.conversations[key] = result["messages"]
    return summarize(result["messages"])


def sse(event: str, data: dict) -> str:
    """W3D2: format one SSE event. The blank line marks its end."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_events(key, messages, agent):
    """Events: tool (a tool starts), delta (a piece of answer text), done (citations, proposal), error."""
    final_state = None
    try:
        async with asyncio.timeout(RUN_TIMEOUT_SECONDS):
            # "messages" gives token pieces; "values" gives the full state, kept for history + summarize.
            stream = agent.astream({"messages": messages}, config=RUN_CONFIG, stream_mode=["messages", "values"])
            async with aclosing(stream) as events:
                async for mode, data in events:
                    if mode == "values":
                        final_state = data
                        continue
                    chunk, _metadata = data
                    if not isinstance(chunk, AIMessageChunk):
                        continue
                    for call in chunk.tool_call_chunks:
                        if call.get("name"):  # only the first piece of a tool call carries its name
                            yield sse("tool", {"name": call["name"]})
                    text = text_only(chunk)
                    if text:
                        yield sse("delta", {"text": text})
        app.state.conversations[key] = final_state["messages"]
        summary = summarize(final_state["messages"])
        yield sse("done", {k: summary[k] for k in ("tools_used", "citations", "proposal")})
    except TimeoutError:
        yield sse("error", {"message": "Agent terlalu lama menjawab. Coba lagi."})
    except Exception as exc:
        logger.warning("Stream failed (%s)", type(exc).__name__)
        yield sse("error", {"message": "Agent gagal menjawab. Coba lagi."})


# 2. STREAMING RESPONSE (SSE): text appears piece by piece, like a chat app.
@app.post("/chat/stream", response_class=StreamingResponse,
          responses={200: {"content": {"text/event-stream": {}}}})
async def chat_stream(body: ChatRequest, employee: dict = Depends(current_employee)):
    key, messages, agent = start_turn(body, employee)
    return StreamingResponse(
        stream_events(key, messages, agent),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/leave-requests/{request_id}/confirm")
async def confirm(request_id: str, employee: dict = Depends(current_employee)):
    """The human confirmation step. The agent has no tool for this."""
    result = confirm_leave_request(employee["employee_id"], request_id)
    if result["status"] == "not_found":
        raise HTTPException(404, "Proposal tidak ditemukan atau sudah diganti proposal baru.")  # also for someone else's proposal
    if result["status"] == "expired":
        raise HTTPException(409, "Proposal sudah kedaluwarsa. Minta agent menyiapkan ulang.")
    if result["status"] == "conflict":
        raise HTTPException(409, "Tanggal ini bentrok dengan cuti lain yang sudah diajukan.")
    return {"request_id": request_id, "status": result["request_status"]}
