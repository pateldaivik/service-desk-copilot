"""embed_pending against the real Postgres, with a fake embedder (no API calls)."""

import pytest

from service_desk_copilot.chunks import Chunk
from service_desk_copilot.embed import embed_pending, pending_cost
from service_desk_copilot.vector_store import (
    EMBED_DIM,
    create_schema,
    replace_chunks,
    to_pgvector,
)


class FakeEmbedder:
    """Vector = [len(text), 0, 0, ...]; records each batch it was asked for."""

    def __init__(self):
        self.batches: list[list[str]] = []

    def __call__(self, texts):
        self.batches.append(texts)
        return [[float(len(t))] + [0.0] * (EMBED_DIM - 1) for t in texts]


def load(pg, texts):
    create_schema(pg)
    replace_chunks(pg, [Chunk("https://x/#a", ("IT",), t, 10) for t in texts])


def test_cost_counts_only_null_rows(pg):
    load(pg, ["a", "bb", "ccc"])
    assert pending_cost(pg) == (3, 30, pytest.approx(30 / 1e6 * 0.02))


def test_embeds_in_batches_and_resumes(pg):
    load(pg, ["a", "bb", "ccc", "dddd", "eeeee"])
    fake = FakeEmbedder()
    assert embed_pending(pg, fake, batch=2) == 5
    assert [len(b) for b in fake.batches] == [2, 2, 1]
    firsts = pg.execute("SELECT (embedding::real[])[1] FROM chunks ORDER BY id").fetchall()
    assert [r[0] for r in firsts] == [1, 2, 3, 4, 5]  # each vector went to its own row
    assert embed_pending(pg, fake) == 0  # nothing NULL left: a rerun is free
    assert pending_cost(pg)[0] == 0


def test_short_response_is_an_error_not_a_silent_gap(pg):
    load(pg, ["a", "bb"])
    with pytest.raises(RuntimeError, match="asked for 2"):
        embed_pending(pg, lambda texts: [[0.0] * EMBED_DIM])


def test_to_pgvector_checks_dimensions():
    assert to_pgvector([0.5] * EMBED_DIM).startswith("[0.5,0.5")
    with pytest.raises(ValueError):
        to_pgvector([0.5, 0.5])
