"""Cut handbook sections into chunks (index cards) of at most MAX_TOKENS tokens.

Sections already end at headings. A section that is too big is cut at blank lines
(paragraphs); a paragraph that is still too big is cut at lines; a line that is still
too big is cut at a token boundary. Then small pieces are packed back together.
Run: uv run python -m service_desk_copilot.chunks
"""

import logging
from dataclasses import dataclass
from functools import cache

import tiktoken

from service_desk_copilot.handbook import Section, load_sections

log = logging.getLogger(__name__)

MAX_TOKENS = 500
SEP = "\n\n"  # what goes between pieces packed onto one card


@cache
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")  # the encoding OpenAI's embedding models use


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


@dataclass(frozen=True)
class Chunk:
    url: str
    heading_path: tuple[str, ...]
    text: str
    token_count: int


def _hard_cut(text: str, max_tokens: int) -> list[str]:
    """Last resort: cut every max_tokens tokens."""
    ids = _encoder().encode(text)
    return [_encoder().decode(ids[i : i + max_tokens]) for i in range(0, len(ids), max_tokens)]


def pieces(text: str, max_tokens: int = MAX_TOKENS) -> list[str]:
    """Paragraphs, each at most max_tokens: big ones are cut at lines, then at tokens."""
    out: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if count_tokens(para) <= max_tokens:
            out.append(para)
            continue
        for line in (ln for ln in para.splitlines() if ln.strip()):
            if count_tokens(line) <= max_tokens:
                out.append(line)
            else:
                out.extend(_hard_cut(line, max_tokens))
    return out


def pack(parts: list[str], max_tokens: int = MAX_TOKENS) -> list[str]:
    """Greedily put parts, in order, onto as few cards as possible.

    Each card is its parts joined with SEP and must stay at most max_tokens.
    Every part is already at most max_tokens on its own.
    """
    cards: list[str] = []
    current: list[str] = []
    for part in parts:
        tokens = count_tokens(SEP.join(current + [part]))
        if current and tokens > max_tokens:
            cards.append(SEP.join(current))
            current = []
        current.append(part)
    if current:
        cards.append(SEP.join(current))
    return cards


def chunk_section(section: Section, max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    """One chunk if the section fits, else several, all with the section's URL and path."""
    if count_tokens(section.text) <= max_tokens:
        texts = [section.text]
    else:
        texts = pack(pieces(section.text, max_tokens), max_tokens)
    return [Chunk(section.url, section.heading_path, t, count_tokens(t)) for t in texts]


def chunk_all(sections: list[Section], max_tokens: int = MAX_TOKENS) -> list[Chunk]:
    chunks = [c for s in sections for c in chunk_section(s, max_tokens)]
    log.info("%d sections -> %d chunks", len(sections), len(chunks))
    return chunks


def main() -> None:
    """Print how many chunks there are and the 3 biggest, so you can read one."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    chunks = chunk_all(load_sections())
    over = [c for c in chunks if c.token_count > MAX_TOKENS]
    print(f"{len(chunks)} chunks, {len(over)} over {MAX_TOKENS} tokens")
    for c in sorted(chunks, key=lambda c: c.token_count, reverse=True)[:3]:
        print(f"\n=== {c.token_count} tokens | {' › '.join(c.heading_path)}\n{c.url}\n")
        print(c.text[:800])


if __name__ == "__main__":
    main()
