"""The agent's tools. Each one takes a validated Pydantic args model and returns plain JSON data."""

import sqlite3
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, Field

Queue = Literal[
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
]

SNIPPET = 250  # chars of body per search hit: enough to judge relevance, cheap on tokens


class SearchTicketsArgs(BaseModel):
    """Find tickets whose subject or body mentions a keyword."""

    query: str = Field(min_length=2, description="Keyword or phrase, e.g. 'VPN'")
    limit: int = Field(5, ge=1, le=20, description="Max tickets to return")


def search_tickets(conn: sqlite3.Connection, args: SearchTicketsArgs) -> list[dict]:
    like = f"%{args.query}%"  # the value is passed as a ? parameter, never pasted into the SQL
    rows = conn.execute(
        "SELECT id, subject, queue, priority, status, substr(body, 1, ?) AS snippet "
        "FROM tickets WHERE subject LIKE ? OR body LIKE ? ORDER BY id LIMIT ?",
        (SNIPPET, like, like, args.limit),
    ).fetchall()
    return [dict(r) for r in rows]


class GetTicketArgs(BaseModel):
    """Fetch one ticket in full, by id."""

    ticket_id: int = Field(ge=1, description="The ticket's id, e.g. 42")


def get_ticket(conn: sqlite3.Connection, args: GetTicketArgs) -> dict:
    row = conn.execute("SELECT * FROM tickets WHERE id = ?", (args.ticket_id,)).fetchone()
    if row is None:  # an error the model can act on, not an exception
        return {"found": False, "ticket_id": args.ticket_id}
    return dict(row)


class CreateTicketArgs(BaseModel):
    """Open a new ticket."""

    subject: str = Field(min_length=3, max_length=120)
    body: str = Field(min_length=10)
    queue: Queue
    priority: Literal["low", "medium", "high"] = "medium"


def create_ticket(conn: sqlite3.Connection, args: CreateTicketArgs) -> dict:
    with conn:
        cur = conn.execute(
            "INSERT INTO tickets (subject, body, queue, priority) VALUES (?, ?, ?, ?)",
            (args.subject, args.body, args.queue, args.priority),
        )
    return {"id": cur.lastrowid, "status": "open"}


class AskUserArgs(BaseModel):
    """Ask the user one clarifying question. Use it when the request is ambiguous."""

    question: str = Field(min_length=5, description="One short question, e.g. 'Which ticket?'")


def ask_user(args: AskUserArgs) -> dict:
    return {"asked": args.question}  # the loop ends the run and shows this to the user


TOP_K = 5  # handbook chunks per lookup: enough to find the answer, ~2.5k tokens at most

HandbookSearch = Callable[[str, int], list[dict]]  # (question, k) -> nearest chunks, best first


class KbLookupArgs(BaseModel):
    """Search the company handbook (IT, Security, People) by meaning, for how-to and policy
    questions. Returns the 5 closest sections with their source and url."""

    question: str = Field(
        min_length=3,
        description="The question in plain words, e.g. 'lost my phone, can't log in'",
    )


def kb_lookup(search: HandbookSearch | None, args: KbLookupArgs) -> dict:
    if search is None:  # Postgres was down at startup: tell the model, don't crash
        return {"error": "handbook search is unavailable (Postgres not connected)"}
    return {"results": search(args.question, TOP_K)}
