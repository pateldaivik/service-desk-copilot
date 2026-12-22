"""Fill chunks.embedding with OpenAI text-embedding-3-small vectors, in batches.

Prints the expected cost first, then embeds only rows still NULL, so a crashed run just resumes.
Needs: docker compose up -d, and the chunks table (python -m service_desk_copilot.vector_store)
Run:   uv run python -m service_desk_copilot.embed
"""

import logging
import sys
from collections.abc import Callable

import psycopg

from service_desk_copilot.vector_store import EMBED_DIM, database_url

log = logging.getLogger(__name__)

EMBED_MODEL = "text-embedding-3-small"
USD_PER_M_TOKENS = 0.02  # text-embedding-3-small list price per 1M input tokens
BATCH = 256  # texts per API call: ~40k tokens at our ~150-token average, far under the limits
MAX_USD = 1.0  # refuse bigger runs unless --yes

Embedder = Callable[[list[str]], list[list[float]]]  # texts in, one vector per text out


def openai_embedder(client, model: str = EMBED_MODEL) -> Embedder:
    def embed(texts: list[str]) -> list[list[float]]:
        resp = client.embeddings.create(model=model, input=texts)
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]  # keep input order

    return embed


def to_pgvector(v: list[float]) -> str:
    """pgvector's text format, '[0.1,0.2,...]': lets us skip a client-side adapter."""
    if len(v) != EMBED_DIM:
        raise ValueError(f"expected {EMBED_DIM} dims, got {len(v)}")
    return "[" + ",".join(map(str, v)) + "]"


def pending_cost(conn: psycopg.Connection) -> tuple[int, int, float]:
    """(rows, tokens, USD) still waiting for an embedding."""
    rows, tokens = conn.execute(
        "SELECT count(*), coalesce(sum(token_count), 0) FROM chunks WHERE embedding IS NULL"
    ).fetchone()
    return rows, tokens, tokens / 1_000_000 * USD_PER_M_TOKENS


def embed_pending(conn: psycopg.Connection, embed: Embedder, batch: int = BATCH) -> int:
    """Embed every NULL row, one transaction per batch. Returns rows embedded."""
    rows = conn.execute(
        "SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id"
    ).fetchall()
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        vectors = embed([text for _id, text in part])
        if len(vectors) != len(part):
            raise RuntimeError(f"asked for {len(part)} embeddings, got {len(vectors)}")
        with conn.transaction():  # a batch lands whole or not at all
            conn.cursor().executemany(
                "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                [(to_pgvector(v), id_) for (id_, _text), v in zip(part, vectors, strict=True)],
            )
        log.info("embedded %d/%d", start + len(part), len(rows))
    return len(rows)


def main() -> None:
    from openai import OpenAI

    from service_desk_copilot.config import Settings

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is noise
    settings = Settings()
    with psycopg.connect(database_url(), autocommit=True) as conn:
        rows, tokens, usd = pending_cost(conn)
        print(f"to embed: {rows} chunks, {tokens:,} tokens, about ${usd:.4f} ({EMBED_MODEL})")
        if usd > MAX_USD and "--yes" not in sys.argv:
            sys.exit(f"over ${MAX_USD:.2f}: rerun with --yes to go ahead")
        client = OpenAI(api_key=settings.openai_api_key)
        done = embed_pending(conn, openai_embedder(client, settings.embed_model))
        left = conn.execute("SELECT count(*) FROM chunks WHERE embedding IS NULL").fetchone()[0]
    print(f"embedded {done} chunks; still NULL: {left}")


if __name__ == "__main__":
    main()
