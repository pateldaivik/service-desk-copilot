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


PAGE = """Intro line.

## Shipping
Ships fast.

```bash
# not a heading
```

## Exception Processes

### Self procurement
Buy it yourself.

## Laptop Refreshes
Every 4 years.
"""


def _split():
    from service_desk_copilot.handbook import Page, split_sections

    page = Page(url=f"{BASE_URL}/eta/laptops/", area="IT", title="Laptops", body=PAGE)
    return split_sections(page)


def test_split_sections_heading_paths():
    paths = [s.heading_path[2:] for s in _split()]
    assert paths == [
        (),
        ("Shipping",),
        ("Exception Processes", "Self procurement"),
        ("Laptop Refreshes",),
    ]


def test_split_sections_keeps_code_comment_inside_section():
    shipping = _split()[1]
    assert "# not a heading" in shipping.text


def test_section_url_and_breadcrumb():
    refresh = _split()[-1]
    assert refresh.url == f"{BASE_URL}/eta/laptops/#laptop-refreshes"
    assert refresh.breadcrumb == "IT › Laptops › Laptop Refreshes"
    assert refresh.text == "Every 4 years."
