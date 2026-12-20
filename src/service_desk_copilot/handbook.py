"""Load GitLab handbook pages and split them into sections at their headings.

Each section keeps its page URL and heading path, so the agent can cite it.
Run: uv run python -m service_desk_copilot.handbook
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

HANDBOOK_DIR = Path("data/handbook")
BASE_URL = "https://handbook.gitlab.com/handbook"
AREAS = {"eta": "IT", "security": "Security", "people-group": "People"}

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)


@dataclass(frozen=True)
class Page:
    url: str
    area: str  # IT, Security or People
    title: str
    body: str  # Markdown without the front matter


def page_url(path: Path, root: Path = HANDBOOK_DIR) -> str:
    """data/handbook/eta/x/_index.md -> .../handbook/eta/x/ ; eta/x/y.md -> .../eta/x/y/"""
    rel = path.relative_to(root)
    parts = rel.parts[:-1] if rel.name == "_index.md" else (*rel.parts[:-1], rel.stem)
    return f"{BASE_URL}/{'/'.join(parts)}/"


def parse_page(text: str) -> tuple[dict, str]:
    """Split a page into (front matter dict, Markdown body)."""
    m = FRONT_MATTER.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), text[m.end() :]


HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Section:
    url: str  # page URL plus #anchor of the nearest heading
    heading_path: tuple[str, ...]  # (area, page title, h2, h3, ...)
    text: str

    @property
    def breadcrumb(self) -> str:
        return " › ".join(self.heading_path)


def slugify(heading: str) -> str:
    """'Laptop Refreshes' -> 'laptop-refreshes', the anchor the handbook site uses."""
    s = re.sub(r"[^\w\s-]", "", heading.lower())
    return re.sub(r"\s+", "-", s.strip())


def split_sections(page: Page) -> list[Section]:
    """One Section per heading; text before the first heading is the page intro."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading) of the headings above this line
    lines: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(lines).strip()
        if text:
            anchor = f"#{slugify(stack[-1][1])}" if stack else ""
            path = (page.area, page.title, *(h for _, h in stack))
            sections.append(Section(url=page.url + anchor, heading_path=path, text=text))
        lines.clear()

    for line in page.body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING.match(line)
        if not m:
            lines.append(line)
            continue
        flush()
        level, heading = len(m.group(1)), m.group(2)
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))

    flush()
    return sections


def load_page(path: Path, root: Path = HANDBOOK_DIR) -> Page:
    meta, body = parse_page(path.read_text(encoding="utf-8"))
    area = AREAS.get(path.relative_to(root).parts[0], "Other")
    fallback = path.parent.name if path.name == "_index.md" else path.stem
    title = str(meta.get("title") or fallback.replace("-", " ").title())
    return Page(url=page_url(path, root), area=area, title=title, body=body)


def load_sections(root: Path = HANDBOOK_DIR) -> list[Section]:
    """Every section of every page under root, in file order."""
    sections = [s for p in sorted(root.rglob("*.md")) for s in split_sections(load_page(p, root))]
    log.info("loaded %d sections from %s", len(sections), root)
    return sections


def main() -> None:
    """Print 3 sample sections, one per area, so you can read them."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sections = load_sections()
    for area in AREAS.values():
        picks = [s for s in sections if s.heading_path[0] == area and len(s.text) > 300]
        s = picks[len(picks) // 2]  # one from the middle, not just the first page
        print(f"\n=== {s.breadcrumb}\n{s.url}\n\n{s.text[:600]}")


if __name__ == "__main__":
    main()
