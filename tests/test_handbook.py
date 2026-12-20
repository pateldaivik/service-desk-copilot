from pathlib import Path

from service_desk_copilot.handbook import BASE_URL, load_page, page_url, parse_page

ROOT = Path("data/handbook")


def test_page_url_for_index_page():
    p = ROOT / "eta/corporate-it/laptop-ordering/_index.md"
    assert page_url(p, ROOT) == f"{BASE_URL}/eta/corporate-it/laptop-ordering/"


def test_page_url_for_plain_page():
    p = ROOT / "people-group/anti-harassment.md"
    assert page_url(p, ROOT) == f"{BASE_URL}/people-group/anti-harassment/"


def test_parse_page_reads_front_matter():
    meta, body = parse_page("---\ntitle: Laptop Ordering\n---\n\n## Refreshes\nEvery 3 years.\n")
    assert meta == {"title": "Laptop Ordering"}
    assert body.strip().startswith("## Refreshes")


def test_parse_page_without_front_matter():
    assert parse_page("## Hi\n") == ({}, "## Hi\n")


def test_load_page_sets_area_and_title(tmp_path):
    f = tmp_path / "security" / "passwords.md"
    f.parent.mkdir()
    f.write_text("---\ntitle: Passwords\n---\nUse 1Password.\n")
    page = load_page(f, tmp_path)
    assert (page.area, page.title, page.body) == ("Security", "Passwords", "Use 1Password.\n")
