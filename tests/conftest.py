import psycopg
import pytest

from service_desk_copilot.config import Settings
from service_desk_copilot.db import connect, load_tickets
from service_desk_copilot.vector_store import database_url


@pytest.fixture
def seeded():
    """In-memory DB with the 200 seed tickets."""
    conn = connect(":memory:")
    load_tickets(conn, "data/tickets.csv")
    return conn


@pytest.fixture
def settings(tmp_path):
    return Settings(openai_api_key="test", max_steps=3, trace_path=str(tmp_path / "t.jsonl"))


@pytest.fixture
def pg():
    """The docker compose Postgres, in a throwaway schema; skips if it isn't up."""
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
