"""Runs against the docker compose Postgres (the `pg` fixture); skipped if it isn't up."""

import psycopg
import pytest

from service_desk_copilot.chunks import Chunk
from service_desk_copilot.vector_store import create_schema, replace_chunks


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
