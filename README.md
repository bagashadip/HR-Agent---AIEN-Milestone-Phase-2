# HR Agent

HR policy and leave assistant: notebook first, then API, then UI.
Built from the phase 2 hands-on labs (W1D3, W2D2, W2D4, W2D5, W3D2); see the map at the top of the notebook.

## Files

| File | Content |
|---|---|
| `notebooks/hr_agent.ipynb` | Every step, tested one by one: DB, chunk, embed, search, 4 tools, agent, evaluation |
| `db.py` | Schema, employee seed, token login (`python db.py` = full setup) |
| `rag.py` | Read + chunk policies, OpenAI embeddings, pgvector + full-text hybrid search (RRF) |
| `tools.py` | The 4 tools + `confirm_leave_request` (human step, not a tool) |
| `agent.py` | System prompt, `build_agent`, `summarize` |
| `main.py` | FastAPI: `/health`, `/me`, `/chat`, `/chat/stream` (SSE), `/leave-requests/{id}/confirm`, serves the UI |
| `static/` | Mobile-style chat UI with streaming (HTML + CSS + JS, `sse.mjs` from W3D2) |

Only Postgres (with pgvector) runs in Docker. No Redis.

## Run

```bash
cp .env.example .env          # fill OPENAI_API_KEY
docker compose up -d          # Postgres + pgvector on port 5435
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python db.py        # schema + seed + embed the policies
.venv/bin/uvicorn main:app --port 8010
```

Open http://localhost:8010 and pick a user (Alya / Bima). API docs: http://localhost:8010/docs.

Every API call needs `Authorization: Bearer token-alya` (or `token-bima`). The employee comes from the token, never from the request body, so nobody can read or confirm someone else's data.
