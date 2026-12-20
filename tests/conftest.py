import pytest

from service_desk_copilot.config import Settings
from service_desk_copilot.db import connect, load_tickets


@pytest.fixture
def seeded():
    """In-memory DB with the 200 seed tickets."""
    conn = connect(":memory:")
    load_tickets(conn, "data/tickets.csv")
    return conn


@pytest.fixture
def settings(tmp_path):
    return Settings(openai_api_key="test", max_steps=3, trace_path=str(tmp_path / "t.jsonl"))
