"""Runs against the docker compose Postgres (the `pg` fixture); skipped if it isn't up."""

import psycopg
import pytest

from service_desk_copilot.chunks import Chunk
from service_desk_copilot.vector_store import (
    EMBED_DIM,
    SEARCH_SQL,
    create_schema,
    replace_chunks,
    search,
    to_pgvector,
)


def chunk(text: str, tokens: int = 3) -> Chunk:
    return Chunk("https://x/it/#vpn", ("IT", "Network", "VPN"), text, tokens)


def test_replace_chunks_round_trip(pg):
    create_schema(pg)
    replace_chunks(pg, [chunk("a"), chunk("b")])
    replace_chunks(pg, [chunk("c")])  # second load replaces, not appends
    rows = pg.execute("SELECT url, heading_path, text, embedding FROM chunks").fetchall()
    assert rows == [("https://x/it/#vpn", ["IT", "Network", "VPN"], "c", None)]


def test_token_limit_is_enforced(pg):
    create_schema(pg)
    with pytest.raises(psycopg.errors.CheckViolation):
        replace_chunks(pg, [chunk("too big", tokens=501)])


def test_schema_has_cosine_hnsw_index(pg):
    create_schema(pg)
    create_schema(pg)  # idempotent
    defs = [r[0] for r in pg.execute("SELECT indexdef FROM pg_indexes WHERE tablename='chunks'")]
    assert any("hnsw" in d and "vector_cosine_ops" in d for d in defs)


def axis_vec(x: float, y: float) -> list[float]:
    """A 1536-d vector that only uses its first two dims, so distances are easy by hand."""
    return [x, y] + [0.0] * (EMBED_DIM - 2)


def load_with_vectors(pg, rows):
    create_schema(pg)
    replace_chunks(pg, [chunk(text) for text, _vec in rows])
    for i, (_text, vec) in enumerate(rows, start=1):
        if vec is not None:
            pg.execute(
                "UPDATE chunks SET embedding = %s::vector WHERE id = %s", (to_pgvector(vec), i)
            )


def test_search_returns_nearest_first(pg):
    # cosine to the query (1, 0): same=1.0, diagonal=0.707, sideways=0.0
    load_with_vectors(pg, [("sideways", axis_vec(0, 1)), ("same", axis_vec(1, 0)),
                           ("diagonal", axis_vec(1, 1)), ("not embedded", None)])  # fmt: skip
    hits = search(pg, axis_vec(1, 0), k=2)
    assert [h["text"] for h in hits] == ["same", "diagonal"]  # top-k: only the 2 nearest
    assert [h["similarity"] for h in hits] == [1.0, 0.707]
    assert hits[0]["source"] == "IT › Network › VPN" and hits[0]["url"] == "https://x/it/#vpn"


def test_search_query_can_use_the_hnsw_index(pg):
    load_with_vectors(pg, [("same", axis_vec(1, 0))])
    pg.execute("SET enable_seqscan = off")  # tiny table: force the planner to show its options
    plan = pg.execute(
        "EXPLAIN " + SEARCH_SQL, {"q": to_pgvector(axis_vec(1, 0)), "k": 5}
    ).fetchall()
    assert "chunks_embedding_hnsw" in " ".join(r[0] for r in plan)
