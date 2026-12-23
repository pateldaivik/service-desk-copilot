"""Embed a question and some phrases, print each phrase's cosine distance to the question.

uv run python scripts/compare_meanings.py "lost my phone, can't log in" "2FA recovery codes" ...
The first argument is the question; the rest are compared with it. Costs a tiny fraction of a cent.
"""

import sys

import psycopg
from openai import OpenAI

from service_desk_copilot.config import Settings
from service_desk_copilot.embed import openai_embedder
from service_desk_copilot.vector_store import database_url, to_pgvector

DEFAULT = [
    "lost my phone, can't log in",
    "2FA recovery codes",
    "expensing your phone bill",
    "setting up the VPN",
]


def main() -> None:
    question, *phrases = sys.argv[1:] or DEFAULT
    settings = Settings()
    embed = openai_embedder(OpenAI(api_key=settings.openai_api_key), settings.embed_model)
    q, *vecs = embed([question, *phrases])
    with psycopg.connect(database_url()) as conn:  # let pgvector do the maths: same <=> as search
        rows = [
            (conn.execute("SELECT %s::vector <=> %s::vector", (to_pgvector(q), to_pgvector(v)))
             .fetchone()[0], p)
            for p, v in zip(phrases, vecs, strict=True)
        ]  # fmt: skip
    print(f"question: {question!r}\n")
    for dist, phrase in sorted(rows):
        print(f"  distance {dist:.3f}   {phrase}")


if __name__ == "__main__":
    main()
