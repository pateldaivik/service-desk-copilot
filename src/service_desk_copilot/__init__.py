"""A support-ticket agent: an LLM that calls tools in a loop until it can answer.

uv run service-desk-copilot "find tickets about VPN"
"""

import sys


def main() -> None:
    import psycopg
    from openai import OpenAI

    from service_desk_copilot import registry
    from service_desk_copilot.agent import run_agent
    from service_desk_copilot.config import Settings
    from service_desk_copilot.db import connect, load_tickets
    from service_desk_copilot.embed import openai_embedder
    from service_desk_copilot.vector_store import database_url, make_handbook_search

    question = " ".join(sys.argv[1:]) or "find tickets about VPN"
    settings = Settings()
    conn = connect(settings.db_path)
    load_tickets(conn, "data/tickets.csv")  # no-op once loaded
    client = OpenAI(api_key=settings.openai_api_key)
    try:  # the handbook lives in Postgres; without it the agent still handles tickets
        pg = psycopg.connect(database_url(), autocommit=True, connect_timeout=2)
        embed = openai_embedder(client, settings.embed_model)
        registry.handbook_search = make_handbook_search(pg, embed)
    except psycopg.OperationalError:
        print("(handbook search off: Postgres not running, try docker compose up -d)")
    print(f"> {question}")
    print("\n" + run_agent(question, conn, client, settings, log=print))
