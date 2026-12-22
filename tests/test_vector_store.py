"""Runs against the docker compose Postgres in a throwaway schema; skipped if it isn't up."""

import psycopg
import pytest

from service_desk_copilot.chunks import Chunk
from service_desk_copilot.vector_store import create_schema, database_url, replace_chunks


@pytest.fixture
def conn():
    try:
        c = psycopg.connect(database_url(), autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres not running (docker compose up -d)")
    c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    c.execute("DROP SCHEMA IF EXISTS test_chunks CASCADE; CREATE SCHEMA test_chunks")
    c.execute("SET search_path TO test_chunks, public")
    yield c
    c.execute("DROP SCHEMA test_chunks CASCADE")
    c.close()


def chunk(text: str, tokens: int = 3) -> Chunk:
    return Chunk("https://x/it/#vpn", ("IT", "Network", "VPN"), text, tokens)


def test_replace_chunks_round_trip(conn):
    create_schema(conn)
    replace_chunks(conn, [chunk("a"), chunk("b")])
    replace_chunks(conn, [chunk("c")])  # second load replaces, not appends
    rows = conn.execute("SELECT url, heading_path, text, embedding FROM chunks").fetchall()
    assert rows == [("https://x/it/#vpn", ["IT", "Network", "VPN"], "c", None)]


def test_token_limit_is_enforced(conn):
    create_schema(conn)
    with pytest.raises(psycopg.errors.CheckViolation):
        replace_chunks(conn, [chunk("too big", tokens=501)])
