from service_desk_copilot.chunks import SEP, chunk_section, count_tokens, pack, pieces
from service_desk_copilot.handbook import Section


def words(n: int, w: str = "cat") -> str:
    return " ".join([w] * n)  # "cat cat cat" -> one token per word


def test_count_tokens():
    assert count_tokens(words(10)) == 10


def test_pieces_cuts_at_paragraphs_then_lines_then_tokens():
    text = f"{words(5)}\n\n{words(30)}\n{words(30)}\n\n{words(120)}"
    ps = pieces(text, max_tokens=50)
    assert [count_tokens(p) for p in ps] == [5, 30, 30, 50, 50, 20]


def test_pack_fills_cards_in_order():
    a, b, c = words(20, "a"), words(20, "b"), words(20, "c")
    assert pack([a, b, c], max_tokens=45) == [a + SEP + b, c]


def test_pack_keeps_every_card_under_the_limit():
    parts = [words(n) for n in (10, 30, 25, 5, 40, 1)]
    cards = pack(parts, max_tokens=50)
    assert all(count_tokens(c) <= 50 for c in cards)
    assert SEP.join(cards) == SEP.join(parts)  # nothing lost, order kept


def test_pack_empty():
    assert pack([], max_tokens=50) == []


def test_chunk_section_small_stays_whole_and_keeps_labels():
    s = Section(url="u#vpn", heading_path=("IT", "Page", "VPN"), text=words(10))
    [c] = chunk_section(s, max_tokens=50)
    assert (c.url, c.heading_path, c.token_count) == ("u#vpn", ("IT", "Page", "VPN"), 10)


def test_chunk_section_big_is_split_under_limit():
    s = Section(url="u", heading_path=("IT",), text=SEP.join([words(30)] * 5))
    cs = chunk_section(s, max_tokens=50)
    assert len(cs) == 5 and all(c.token_count <= 50 for c in cs)
    assert all(c.url == "u" for c in cs)
