# Service Desk Copilot

A support-ticket agent built without a framework: an LLM calls tools
(`search_tickets`, `get_ticket`, `create_ticket`, `kb_lookup` = handbook search by meaning) in a loop until it can answer.

## Stack
- Python 3.12, managed with uv
- OpenAI API (key in `.env`, see `.env.example`), httpx
- Pydantic + pydantic-settings for tool args and config
- SQLite for the ticket store; Postgres 17 + pgvector (docker compose, localhost:5433) for handbook chunks
- pytest, ruff, pre-commit; GitHub Actions CI (`.github/workflows/ci.yml`)

## Folder map
- `src/service_desk_copilot/`
  - `agent.py`: the loop (call model, run tools, append results, repeat), with timeout, circuit breaker and JSONL trace
  - `tools.py`: the tools; each takes a Pydantic args model and returns JSON data
  - `registry.py`: tool name -> (args model, function); schemas and dispatch come from it
  - `db.py`: SQLite ticket store; `python -m service_desk_copilot.db` builds `data/tickets.db`
  - `handbook.py`: loads handbook pages and splits them at headings into `Section`s (URL with #anchor, heading path, text)
  - `chunks.py`: cuts sections into chunks of at most 500 tokens (paragraphs, then lines, then a hard token cut) and packs small pieces back together
  - `vector_store.py`: Postgres + pgvector `chunks` table (url, heading_path, text, token_count, embedding), HNSW cosine index, `search()` for top-k by `<=>`
  - `embed.py`: fills NULL embeddings with text-embedding-3-small in batches of 256; prints cost first, resumable
  - `config.py`: settings from env / `.env`
  - `__init__.py`: CLI entry point (`main`)
- `tests/`: unit tests and scenarios; `fakes.py` holds a fake model client
- `scripts/make_seed.py`: builds `data/tickets.csv` (200 tickets, 10 about VPN on purpose)
- `scripts/compare_meanings.py`: prints real cosine distances between a question and phrases
- `scripts/fetch_handbook.sh`: copies GitLab handbook folders into `data/handbook/` (gitignored)
- `data/`: `tickets.csv`, `tickets.db`, `handbook/`
- `traces/`: JSONL traces of agent runs

## Commands
```
uv sync                                            # install
uv run python -m service_desk_copilot.db           # build data/tickets.db
uv run service-desk-copilot "find tickets about VPN"
bash scripts/fetch_handbook.sh                     # fetch handbook pages (IT=eta, Security, People)
uv run python -m service_desk_copilot.handbook     # split into sections, print 3 samples
uv run python -m service_desk_copilot.chunks       # chunk count + 3 biggest chunks
docker compose up -d                               # Postgres + pgvector on localhost:5433
uv run python -m service_desk_copilot.vector_store # rebuild the chunks table (clears embeddings)
uv run python -m service_desk_copilot.embed        # embed NULL rows; prints cost first (~$0.02)
uv run pytest                                      # tests (live API tests skipped)
uv run pytest -m live                              # tests that call the real OpenAI API
uv run ruff check .
uv run ruff format .
```
