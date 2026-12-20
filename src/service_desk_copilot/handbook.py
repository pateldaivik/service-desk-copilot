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


def load_page(path: Path, root: Path = HANDBOOK_DIR) -> Page:
    meta, body = parse_page(path.read_text(encoding="utf-8"))
    area = AREAS.get(path.relative_to(root).parts[0], "Other")
    fallback = path.parent.name if path.name == "_index.md" else path.stem
    title = str(meta.get("title") or fallback.replace("-", " ").title())
    return Page(url=page_url(path, root), area=area, title=title, body=body)
