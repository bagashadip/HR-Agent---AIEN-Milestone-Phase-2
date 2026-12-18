"""Policy RAG: read -> chunk -> embed -> store in pgvector -> hybrid search.

Functions come from the hands-on labs and are modified for Postgres:
- load_corpus, passage_per_section, rrf, hybrid_search: W2D2 (lab-kasus-rag / rag_helpers)
- embed_texts, vector_search (query_similar): W1D3 (Pinecone -> pgvector)
"""
import os
import re
from pathlib import Path

import openai
import psycopg

from db import DATABASE_URL, ROOT

EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
openai_client = openai.OpenAI()


def load_corpus(corpus_dir: Path = ROOT / "data/policies") -> list[dict]:
    """Read every policy Markdown file with its front matter metadata."""
    documents = []
    for path in sorted(corpus_dir.glob("*.md")):
        # File layout: "---", "key: value" lines, "---", then "## " sections.
        _, front, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = {}
        for line in front.strip().splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
        documents.append({
            "document_id": meta["document_id"],
            "title": meta["title"],
            "version": meta["version"],
            "body": body.strip(),
        })
    return documents


def passage_per_section(documents: list[dict]) -> list[dict]:
    """One passage per "## " section. Title + heading stay in the text so the vector knows the context."""
    passages = []
    for doc in documents:
        sections = re.split(r"(?m)^## ", doc["body"])[1:]  # element 0 is text before the first heading
        for number, section in enumerate(sections, start=1):
            heading, _, content = section.partition("\n")
            passages.append({
                "chunk_id": f"{doc['document_id']}:s{number}",
                "document_id": doc["document_id"],
                "title": doc["title"],
                "section": heading.strip(),
                "content": " ".join(content.split()),
            })
    return passages


def embed_texts(texts: list[str]) -> list[list[float]]:
    """W1D3 embed_text, but one API call for the whole batch."""
    response = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def to_pgvector(vector: list[float]) -> str:
    # pgvector reads the text form "[0.1,0.2,...]"; we cast it with ::vector in SQL.
    return "[" + ",".join(str(x) for x in vector) + "]"


def ingest_policies() -> int:
    """Chunk + embed every policy and upsert it into policy_chunks (W1D3 upsert, Pinecone -> SQL)."""
    passages = passage_per_section(load_corpus())
    vectors = embed_texts([f"{p['title']}. {p['section']}. {p['content']}" for p in passages])
    with psycopg.connect(DATABASE_URL) as conn:
        for p, vector in zip(passages, vectors):
            conn.execute(
                """INSERT INTO policy_chunks (chunk_id, document_id, title, section, content, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s::vector)
                   ON CONFLICT (chunk_id) DO UPDATE SET content = EXCLUDED.content,
                       title = EXCLUDED.title, section = EXCLUDED.section, embedding = EXCLUDED.embedding""",
                (p["chunk_id"], p["document_id"], p["title"], p["section"], p["content"], to_pgvector(vector)),
            )
    return len(passages)


COLUMNS = "chunk_id, document_id, title, section, content"


def _rows_to_dicts(rows) -> list[dict]:
    keys = ["chunk_id", "document_id", "title", "section", "content", "score"]
    return [dict(zip(keys, row)) for row in rows]


def vector_search(query: str, top_k: int = 5) -> list[dict]:
    """W1D3 query_similar: <=> is cosine distance, so 1 - distance = similarity."""
    vector = to_pgvector(embed_texts([query])[0])
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            f"""SELECT {COLUMNS}, 1 - (embedding <=> %s::vector) AS score
                FROM policy_chunks ORDER BY embedding <=> %s::vector LIMIT %s""",
            (vector, vector, top_k),
        ).fetchall()
    return _rows_to_dicts(rows)


def keyword_search(query: str, top_k: int = 5) -> list[dict]:
    """Lexical search with Postgres full text (replaces Pinecone BM25 from W2D2)."""
    words = re.findall(r"\w+", query.lower())
    if not words:
        return []
    # "cuti | tahunan" = match any word; ts_rank scores rows with more matching words higher.
    tsquery = " | ".join(words)
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            f"""SELECT {COLUMNS}, ts_rank(tsv, to_tsquery('simple', %s)) AS score
                FROM policy_chunks WHERE tsv @@ to_tsquery('simple', %s)
                ORDER BY score DESC LIMIT %s""",
            (tsquery, tsquery, top_k),
        ).fetchall()
    return _rows_to_dicts(rows)


def rrf(dense: list[dict], lexical: list[dict], constant: int = 60) -> list[dict]:
    """W2D2 rrf: combine two ranked lists by rank, not by raw score."""
    scores, by_id = {}, {}
    for results in (dense, lexical):
        for rank, item in enumerate(results, 1):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1 / (constant + rank)
            by_id[cid] = item
    ids = sorted(scores, key=lambda cid: (-scores[cid], cid))
    return [{**by_id[cid], "score": round(scores[cid], 4)} for cid in ids]


def hybrid_search(query: str, top_k: int = 3) -> list[dict]:
    """W2D2 hybrid_search: dense (pgvector) + lexical (tsvector), fused with RRF."""
    return rrf(vector_search(query, top_k=5), keyword_search(query, top_k=5))[:top_k]
