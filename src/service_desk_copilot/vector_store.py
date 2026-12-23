"""Postgres + pgvector store for handbook chunks.

The embedding column starts empty (NULL); embed.py fills it. HNSW index for search.
Needs: docker compose up -d
Run:   uv run python -m service_desk_copilot.vector_store   (rebuilds the chunks table)
"""

import logging
import os
from collections.abc import Callable

import psycopg

from service_desk_copilot.chunks import MAX_TOKENS, Chunk, chunk_all
from service_desk_copilot.handbook import load_sections

log = logging.getLogger(__name__)

DEFAULT_URL = "postgresql://copilot:copilot@127.0.0.1:5433/copilot"  # docker-compose.yml
EMBED_DIM = 1536  # size of an OpenAI text-embedding-3-small vector

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    url          text    NOT NULL,              -- page URL with #anchor, for citations
    heading_path text[]  NOT NULL,              -- {{IT, Laptops, Refreshes}}
    text         text    NOT NULL,
    token_count  int     NOT NULL CHECK (token_count <= {MAX_TOKENS}),
    embedding    vector({EMBED_DIM})            -- NULL until embedded
);
-- HNSW: a layered graph of near neighbours, so search skips most rows (approximate).
-- vector_cosine_ops serves ORDER BY embedding <=> ... only; other operators fall back to a scan.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
"""


# Top-k nearest chunks by cosine. <=> is pgvector's cosine *distance* (0 = same direction).
SEARCH_SQL = """
SELECT url, heading_path, text, 1 - (embedding <=> %(q)s::vector) AS similarity
FROM chunks
WHERE embedding IS NOT NULL
ORDER BY embedding <=> %(q)s::vector
LIMIT %(k)s
"""


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_URL)


def create_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)


def replace_chunks(conn: psycopg.Connection, chunks: list[Chunk]) -> int:
    """Empty the table and load chunks in one transaction; returns rows written."""
    with conn.transaction():
        conn.execute("TRUNCATE chunks RESTART IDENTITY")
        with conn.cursor().copy(
            "COPY chunks (url, heading_path, text, token_count) FROM STDIN"
        ) as copy:
            for c in chunks:
                copy.write_row((c.url, list(c.heading_path), c.text, c.token_count))
    log.info("wrote %d chunks", len(chunks))
    return len(chunks)


def to_pgvector(v: list[float]) -> str:
    """pgvector's text format, '[0.1,0.2,...]': lets us skip a client-side adapter."""
    if len(v) != EMBED_DIM:
        raise ValueError(f"expected {EMBED_DIM} dims, got {len(v)}")
    return "[" + ",".join(map(str, v)) + "]"


def search(conn: psycopg.Connection, query_vec: list[float], k: int = 5) -> list[dict]:
    """The k chunks nearest the query vector, best first, as plain dicts for the model."""
    rows = conn.execute(SEARCH_SQL, {"q": to_pgvector(query_vec), "k": k}).fetchall()
    return [
        {"source": " › ".join(path), "url": url, "similarity": round(sim, 3), "text": text}
        for url, path, text, sim in rows
    ]


def make_handbook_search(
    conn: psycopg.Connection, embed: Callable[[list[str]], list[list[float]]]
) -> Callable[[str, int], list[dict]]:
    """question -> embed it -> nearest chunks. What kb_lookup calls."""

    def handbook_search(question: str, k: int) -> list[dict]:
        return search(conn, embed([question])[0], k)

    return handbook_search


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    chunks = chunk_all(load_sections())
    with psycopg.connect(database_url(), autocommit=True) as conn:
        create_schema(conn)
        replace_chunks(conn, chunks)
        row = conn.execute(
            "SELECT count(*), max(token_count), count(*) FILTER (WHERE embedding IS NULL)"
            " FROM chunks"
        ).fetchone()
    print(f"rows={row[0]}  biggest={row[1]} tokens  waiting for embedding={row[2]}")


if __name__ == "__main__":
    main()
