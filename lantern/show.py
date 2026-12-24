"""Printing inside the book's 66 columns.

    from lantern import show
    show.say(long_text)                  # wrapped at word boundaries
    show.table(rows, headers)            # a plain-text table
    show.kv({"model": name, "params": show.num(n)})
    show.tensor("input_ids", batch["input_ids"])
    show.tokens(tokenizer, "Where is my order LL-48213?")

Every function prints and returns None unless it says otherwise, and
no printed line is ever longer than WIDTH. Model output can contain
any character: safe() keeps printable ASCII and Latin-1 letters.
"""

from __future__ import annotations

import textwrap
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

WIDTH = 66

_MARKERS = {chr(0x120): "_", chr(0x2581): "_", chr(0x10A): "\\n",
            chr(0x109): "\\t"}  # byte-level BPE and SentencePiece marks


def safe(text: Any) -> str:
    """text with printable ASCII and Latin-1 letters kept, tabs as
    spaces, newlines kept, and any other character as <U+XXXX>."""
    out = []
    for ch in str(text).expandtabs(4):
        o = ord(ch)
        if 32 <= o < 127 or ch == "\n" or (
                0xC0 <= o <= 0xFF and o not in (0xD7, 0xF7)):
            out.append(ch)
        else:
            out.append(f"<U+{o:04X}>")
    return "".join(out)


def wrap(text: Any, width: int = WIDTH, indent: str = "") -> str:
    """text wrapped at word boundaries to width (existing newlines
    kept, every line starting with indent), returned as a string."""
    lines: list[str] = []
    room = max(8, width - len(indent))
    for line in str(text).expandtabs(4).split("\n"):
        if not line.strip():
            lines.append("")
            continue
        lead = line[: len(line) - len(line.lstrip(" "))]
        lead = lead[: room // 2]
        parts = textwrap.wrap(line.strip(), width=room - len(lead),
                              break_long_words=True,
                              break_on_hyphens=False)
        lines.extend(indent + lead + p for p in parts)
    return "\n".join(lines)


def say(text: Any, width: int = WIDTH, indent: str = "") -> None:
    """Print text wrapped at word boundaries; existing newlines kept."""
    print(wrap(text, width, indent))


def cut(text: Any, n: int = 60) -> str:
    """At most n characters of text, ending in '..' when cut; newlines
    shown as a space. Returned, not printed."""
    flat = " ".join(str(text).replace("\r", "").split("\n"))
    return flat if len(flat) <= n else flat[: max(0, n - 2)] + ".."


def rule(title: str = "", width: int = WIDTH) -> None:
    """Print a line of dashes, with a title if given."""
    if not title:
        print("-" * width)
        return
    head = f"-- {cut(title, width - 4)} "
    print(head + "-" * (width - len(head)))


def num(x: Any) -> str:
    """A number for print: 1,234 / 12.3M / 7.62B / 0.873.

    Integers below a million get thousands separators; a million and
    more get an M, B or T suffix; smaller floats keep two decimals (or
    three significant digits below 1). num(134515008) -> "134.5M".
    """
    if isinstance(x, bool):
        return str(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    a = abs(v)
    if a >= 1e12:
        return f"{v / 1e12:.2f}T"
    if a >= 1e9:
        return f"{v / 1e9:.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:.1f}M"
    if isinstance(x, int) or (v.is_integer() and a >= 1000):
        return f"{int(v):,}"
    if a >= 100:
        return f"{v:,.1f}"
    if a >= 1:
        return f"{v:.2f}"
    return f"{v:.3g}" if v else "0"


def size(n_bytes: Any) -> str:
    """A byte count for print: 812 B, 54 KB, 269 MB, 1.50 GB (powers
    of 1000)."""
    n = float(n_bytes)
    if n >= 1e12:
        return f"{n / 1e12:.2f} TB"
    if n >= 1e9:
        return f"{n / 1e9:.2f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.0f} MB"
    if n >= 1e3:
        return f"{n / 1e3:.0f} KB"
    return f"{int(n)} B"


def _cell(x: Any, floats: int) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        return f"{x:.{floats}f}"
    if hasattr(x, "item") and getattr(x, "ndim", 1) == 0:  # numpy, torch
        return _cell(x.item(), floats)
    return safe(" ".join(str(x).split()))


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def table_lines(rows: Iterable[Any], headers: Sequence[str] | None = None,
                align: str | Sequence[str] | None = None,
                width: int = WIDTH, floats: int = 3) -> list[str]:
    """The lines that table() prints."""
    rows = list(rows)
    if rows and isinstance(rows[0], Mapping):
        keys = list(headers) if headers else list(rows[0].keys())
        raw = [[r.get(k) for k in keys] for r in rows]
        headers = [str(k) for k in keys]
    else:
        raw = [list(r) for r in rows]
    ncol = max([len(r) for r in raw] + [len(headers or [])] or [0])
    if ncol == 0:
        return []
    raw = [r + [None] * (ncol - len(r)) for r in raw]
    cells = [[_cell(x, floats) for x in r] for r in raw]
    head = [safe(h) for h in headers] if headers else None
    if head is not None:
        head = head + [""] * (ncol - len(head))
    if align is None:
        al = ["r" if raw and all(_is_num(r[j]) or r[j] is None
                                 for r in raw) and
              any(_is_num(r[j]) for r in raw) else "l"
              for j in range(ncol)]
    else:
        al = list(align)
        if len(al) != ncol or any(a not in "lr" for a in al):
            raise ValueError(f"align needs one 'l' or 'r' per column "
                             f"({ncol}), got {align!r}")
    natural = [max([len(c[j]) for c in cells] +
                   [len(head[j]) if head else 0]) for j in range(ncol)]
    widths = list(natural)
    floor = [min(n, 6) for n in natural]
    budget = width - 2 * (ncol - 1)
    if sum(floor) > budget:
        raise ValueError(f"{ncol} columns cannot fit in {width} "
                         "characters; drop columns or shorten them")
    while sum(widths) > budget:
        j = max(range(ncol), key=lambda k: (widths[k] - floor[k] > 0,
                                            widths[k]))
        widths[j] -= 1

    def fit(text: str, j: int) -> str:
        w = widths[j]
        if len(text) > w:
            text = text[: w - 2] + ".."
        return text.rjust(w) if al[j] == "r" else text.ljust(w)

    out = []
    if head:
        out.append("  ".join(fit(h, j) for j, h in
                             enumerate(head)).rstrip())
        out.append("  ".join("-" * w for w in widths))
    for c in cells:
        out.append("  ".join(fit(x, j) for j, x in enumerate(c)).rstrip())
    return out


def table(rows: Iterable[Any], headers: Sequence[str] | None = None,
          align: str | Sequence[str] | None = None, width: int = WIDTH,
          floats: int = 3) -> None:
    """Print rows (lists, tuples or dicts) as a plain-text table.

    Columns are separated by two spaces, a rule of dashes sits under
    the header, floats are rounded to `floats` decimals, numeric
    columns are right-aligned (align="lrr" overrides), and cells too
    long for the width are cut with "..". Dict rows give the headers.
    Raises ValueError when the columns cannot fit in width.
    """
    for line in table_lines(rows, headers, align, width, floats):
        print(line)


def kv(mapping: Mapping[str, Any], width: int = WIDTH) -> None:
    """Print aligned "key  value" lines; long values wrap under
    themselves."""
    keys = [safe(k) for k in mapping]
    kw = min(max([len(k) for k in keys] or [0]), width // 3)
    for key, value in zip(keys, mapping.values()):
        text = (f"{value:,}" if isinstance(value, int)
                and not isinstance(value, bool) else _cell(value, 3))
        key = cut(key, kw) if len(key) > kw else key
        body = wrap(text, width - kw - 2) or ""
        lines = body.split("\n")
        print(f"{key.ljust(kw)}  {lines[0]}".rstrip())
        for line in lines[1:]:
            print(" " * (kw + 2) + line)


def tensor(name: str, t: Any, values: int = 6) -> None:
    """Print one line: name: shape=(2, 7) dtype=int64 device=cpu [101,
    7592, ...] for a torch tensor or a NumPy array."""
    shape = tuple(int(s) for s in getattr(t, "shape", ()))
    dims = "(" + ", ".join(map(str, shape)) + ("," if len(shape) == 1
                                               else "") + ")"
    dtype = str(getattr(t, "dtype", type(t).__name__)).replace("torch.", "")
    device = str(getattr(t, "device", "cpu"))
    try:
        flat = t.detach().reshape(-1)[:values + 1].cpu().tolist() \
            if hasattr(t, "detach") else list(t.reshape(-1)[:values + 1])
    except Exception:  # noqa: BLE001
        flat = []

    def fmt(v: Any) -> str:
        if hasattr(v, "item"):
            v = v.item()
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    total = 1
    for s in shape:
        total *= s
    head = f"{safe(name)}: shape={dims} dtype={dtype} device={device}"
    for k in range(min(values, len(flat)), -1, -1):
        shown = [fmt(v) for v in flat[:k]]
        more = ", ..." if total > k and k > 0 else ""
        body = f" [{', '.join(shown)}{more}]" if k else ""
        if len(head) + len(body) <= WIDTH:
            print(head + body)
            return
    print(cut(head, WIDTH))


def tokens(tokenizer: Any, text: str, width: int = WIDTH) -> None:
    """Print the tokens of text separated by "|", wrapped, then the
    count. Works with any Hugging Face tokenizer (tokenizer.tokenize).
    The space marks of byte-level BPE (U+0120) and SentencePiece
    (U+2581) print as "_", a newline mark as "\\n"; any other
    non-Latin-1 character as <U+XXXX>."""
    pieces = []
    for tok in tokenizer.tokenize(text):
        tok = "".join(_MARKERS.get(ch, ch) for ch in str(tok))
        pieces.append(safe(tok).replace("\n", "\\n"))
    line = ""
    for p in pieces:
        p = p if len(p) < width else p[: width - 3] + ".."
        add = p if not line else "|" + p
        if len(line) + len(add) > width:
            print(line + "|" if len(line) < width else line)
            line = p
        else:
            line += add
    if line:
        print(line)
    print(f"({len(pieces)} tokens)")
