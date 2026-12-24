"""The show helpers: right results, and never a line beyond WIDTH."""

from __future__ import annotations

import pytest

from lantern import data, show

LONG = ("Larch & Lantern ships from Quarry Falls, Oregon. " * 6
        + "Averyveryveryverylongwordthatcannotbreakanywhereatallreally" * 2)


def widest(out: str) -> int:
    return max((len(x) for x in out.splitlines()), default=0)


class FakeTokenizer:
    def tokenize(self, text):
        return [chr(0x120) + w if i else w for i, w in enumerate(text.split())]


def test_nothing_prints_beyond_width(capsys):
    show.say(LONG)
    show.say(LONG, indent="    ")
    show.say("a\n\nb")
    show.table([{"name": "x" * 90, "score": 0.123456, "n": 1234567}])
    show.table([[1, 2.5, "abc"]] * 3, headers=["id", "value", "text"])
    show.kv({"model": "x" * 200, "params": 134515008, "acc": 0.8666,
             "a_very_long_key_name_that_goes_on": "value"})
    show.rule("A title " * 20)
    show.rule()
    show.tokens(FakeTokenizer(), LONG)
    show.tokens(FakeTokenizer(), ("caf" + chr(0xE9) + " " + chr(0x4E2D)
                                  + chr(0x6587) + " ") * 20)
    for r in data.tickets("test")[:50]:
        show.say(r["text"])
    for c in data.chats("test")[:20]:
        show.say(c["messages"][-1]["content"])
    out = capsys.readouterr().out
    assert widest(out) <= show.WIDTH


def test_wrap_and_say_keep_newlines(capsys):
    assert show.wrap("a\nb") == "a\nb"
    show.say("one\ntwo")
    assert capsys.readouterr().out == "one\ntwo\n"
    assert all(len(x) <= 30 for x in show.wrap(LONG, 30).splitlines())
    assert show.wrap("hello world", indent="  ") == "  hello world"


def test_table(capsys):
    show.table([{"a": 1, "b": 2.0}, {"a": 10, "b": 0.5}], floats=2)
    lines = capsys.readouterr().out.splitlines()
    assert lines == [" a     b", "--  ----", " 1  2.00", "10  0.50"]
    show.table([["x" * 80, "y"]], headers=["long", "s"], width=40)
    out = capsys.readouterr().out
    assert ".." in out and widest(out) <= 40
    with pytest.raises(ValueError):
        show.table([list(range(20))], width=40)
    with pytest.raises(ValueError):
        show.table([[1, 2]], align="l")


def test_small_helpers():
    assert show.cut("abcdef", 4) == "ab.."
    assert show.cut("a\nb") == "a b"
    assert show.cut("short") == "short"
    raw = "caf" + chr(0xE9) + " " + chr(0x2014) + " " + chr(0x4E2D) + "\tx"
    assert show.safe(raw) == "caf" + chr(0xE9) + " <U+2014> <U+4E2D>    x"
    assert show.num(134515008) == "134.5M"
    assert show.num(1234) == "1,234"
    assert show.num(7_600_000_000) == "7.60B"
    assert show.num(0.8732) == "0.873"
    assert show.size(269_030_016) == "269 MB"
    assert show.size(1.5e9) == "1.50 GB"
    assert show.size(812) == "812 B"


def test_tokens_marks(capsys):
    show.tokens(FakeTokenizer(), "where is my order")
    out = capsys.readouterr().out
    assert out == "where|_is|_my|_order\n(4 tokens)\n"


def test_tensor_line(capsys):
    np = pytest.importorskip("numpy")
    show.tensor("ids", np.arange(14).reshape(2, 7))
    out = capsys.readouterr().out
    assert out.startswith("ids: shape=(2, 7) dtype=int")
    assert widest(out) <= show.WIDTH and out.count("\n") == 1
