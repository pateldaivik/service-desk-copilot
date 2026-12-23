# service-desk-copilot

A support-ticket agent built without a framework: an LLM calls tools
(`search_tickets`, `get_ticket`, `create_ticket`, `kb_lookup`) in a loop until it can answer.

```
uv sync
cp .env.example .env   # add OPENAI_API_KEY
uv run pytest
```

## Data

`data/tickets.csv` holds 200 tickets from the ticket-triage dataset: 190 random ones plus 10
that mention VPN, added on purpose so the "find tickets about VPN" demo has hits
(a random 200 contained none). Built by `scripts/make_seed.py`.

```
uv run python -m service_desk_copilot.db          # build data/tickets.db
uv run service-desk-copilot "find tickets about VPN"
```

## Handbook search (`kb_lookup`)

`kb_lookup` searches GitLab handbook pages (IT, Security, People) by meaning, not keywords.
Each chunk is embedded with OpenAI `text-embedding-3-small` (1,536 numbers) and stored in
Postgres with pgvector. A search embeds the question and runs one SQL query:
`ORDER BY embedding <=> query LIMIT 5` (cosine distance, served by an HNSW index).

```
bash scripts/fetch_handbook.sh                     # copy handbook pages into data/handbook/
docker compose up -d                               # Postgres + pgvector on localhost:5433
uv run python -m service_desk_copilot.vector_store # load chunks (embedding NULL)
uv run python -m service_desk_copilot.embed        # embed them: prints cost first (~$0.02)
uv run service-desk-copilot "How do I set up 2FA?"
uv run python scripts/compare_meanings.py "lost my phone" "2FA recovery codes" "phone bill"
```

Finance pages (expenses) aren't fetched, so the agent can't answer expense questions yet.
