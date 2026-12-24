"""House style for the book's charts: matplotlib, black and white.

    from lantern import plots
    fig, ax = plots.fig()
    plots.bars(ax, ["TF-IDF", "BERT", "ModernBERT"], [0.86, 0.93, 0.94],
               value_fmt="{:.2f}")
    ax.set_ylabel("test accuracy")
    plots.save(fig, 38, "ticket-accuracy")   # ch38-ticket-accuracy.png

Charts print 4.1 inches wide in black and white (the paperback has
no color), so series are told apart by line style, marker and hatch,
never by a color that carries meaning; text is at least 7.5 pt; axes
are thin and the grid is a light gray hairline. Figures use the Agg
canvas directly, so importing this module never touches pyplot's
backend; matplotlib itself is imported only when a function runs.
"""

from __future__ import annotations

import re
import sys
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MIN_PT = 7.5
FILLS = ("#555555", "#bbbbbb", "#ffffff", "#888888", "#e6e6e6")
HATCHES = ("", "////", "", "\\\\\\\\", "....")
INKS = ("#000000", "#444444", "#777777", "#000000", "#444444")
STYLES = ("-", "--", ":", "-.", (0, (5, 1.5, 1, 1.5)))
MARKERS = ("o", "s", "^", "D", "v")

STYLE: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": MIN_PT,
    "ytick.labelsize": MIN_PT,
    "legend.fontsize": MIN_PT,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#000000",
    "axes.labelcolor": "#000000",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#d0d0d0",
    "grid.linewidth": 0.4,
    "grid.linestyle": "-",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "hatch.linewidth": 0.6,
    "hatch.color": "#000000",
    "image.cmap": "gray_r",
    "savefig.dpi": 300,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "figure.figsize": (4.1, 2.4),
}


def style() -> None:
    """Set the house style in matplotlib.rcParams (also for pyplot)."""
    import matplotlib
    from cycler import cycler
    rc = dict(STYLE)  # plus a cycle of black and grays, never colors
    rc["axes.prop_cycle"] = (cycler(color=list(INKS)) +
                             cycler(linestyle=list(STYLES)) +
                             cycler(marker=list(MARKERS)))
    matplotlib.rcParams.update(rc)


def fig(height: float = 2.4, width: float = 4.1) -> tuple[Any, Any]:
    """A figure in house style (inches) and its axes."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    style()
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)  # Agg canvas, no pyplot involved
    return figure, figure.add_subplot()


def bars(ax: Any, labels: Sequence[str],
         values: Sequence[float] | Mapping[str, Sequence[float]],
         intervals: Any = None, hatch: bool = True,
         value_fmt: str | None = None) -> list[Any]:
    """Gray bars, hatched in turn so each prints distinctly.

    values:    one number per label, or {series: numbers} for grouped
               bars (then a legend names the series)
    intervals: (low, high) per bar, drawn as error bars (or a dict of
               such lists for grouped bars)
    value_fmt: e.g. "{:.0%}" to print each value above its bar
    """
    series = dict(values) if isinstance(values, Mapping) else {
        "": list(values)}
    spans = (dict(intervals) if isinstance(intervals, Mapping)
             else {"": intervals})
    n = len(series)
    width = 0.8 / n
    drawn = []
    for i, (name, ys) in enumerate(series.items()):
        xs = [j + (i - (n - 1) / 2) * width for j in range(len(labels))]
        kinds = range(len(xs)) if n == 1 else [i] * len(xs)
        fills = [FILLS[s % len(FILLS)] for s in kinds]
        marks = [HATCHES[s % len(HATCHES)] if hatch else "" for s in kinds]
        group = ax.bar(xs, ys, width * 0.9, color=fills,
                       edgecolor="#000000", linewidth=0.6, hatch=None,
                       label=name or None, zorder=2)
        for patch, mark in zip(group, marks):
            patch.set_hatch(mark or None)
        drawn.append(group)
        pairs = spans.get(name)
        if pairs is not None:
            low = [y - lo for y, (lo, _) in zip(ys, pairs)]
            high = [hi - y for y, (_, hi) in zip(ys, pairs)]
            ax.errorbar(xs, ys, yerr=[low, high], fmt="none",
                        ecolor="#000000", elinewidth=0.8, capsize=2.5,
                        capthick=0.8, zorder=3)
        if value_fmt:
            tops = [hi for _, hi in pairs] if pairs else ys
            for x, y, top in zip(xs, ys, tops):
                ax.annotate(value_fmt.format(y), (x, top), xytext=(0, 2),
                            textcoords="offset points", ha="center",
                            va="bottom", fontsize=MIN_PT)
    chars = max(6, 48 // max(1, len(labels)))  # wrap long names
    names = [textwrap.fill(str(x), chars, break_long_words=False)
             for x in labels]
    ax.set_xticks(range(len(labels)), names)
    ax.tick_params(axis="x", length=0)
    if n > 1:
        ax.legend(ncols=min(n, 4), loc="best")
    return drawn


def lines(ax: Any, x: Sequence[float],
          series: Mapping[str, Sequence[float]],
          labels: str = "auto") -> list[Any]:
    """Black and gray lines, each with its own style and marker.

    labels: "direct" (names at the line ends), "legend", or "auto"
            (direct for up to 4 series, else a legend)
    """
    drawn = []
    for i, (name, ys) in enumerate(series.items()):
        (line,) = ax.plot(
            list(x), list(ys), color=INKS[i % len(INKS)],
            linestyle=STYLES[i % len(STYLES)],
            marker=MARKERS[i % len(MARKERS)], markersize=4,
            markerfacecolor="white" if i % 2 else INKS[i % 5],
            label=name, zorder=2, clip_on=False)
        drawn.append(line)
    if labels == "auto":
        labels = "direct" if len(series) <= 4 else "legend"
    if labels == "legend":
        ax.legend(loc="best")
    elif labels == "direct":
        _end_labels(ax, drawn)
    return drawn


def scatter(ax: Any, series: Mapping[str, tuple[Sequence[float],
                                                 Sequence[float]]],
            labels: str = "auto",
            annotate: Mapping[str, Sequence[str]] | None = None) -> list[Any]:
    """Points per series, told apart by marker and fill.

    series:   {name: (xs, ys)}
    labels:   "legend", "none" or "auto" (a legend for 2+ series)
    annotate: {name: one text per point} written next to the points
    """
    drawn = []
    for i, (name, (xs, ys)) in enumerate(series.items()):
        pts = ax.scatter(list(xs), list(ys), s=16,
                         marker=MARKERS[i % len(MARKERS)],
                         facecolors="white" if i % 2 else INKS[i % 5],
                         edgecolors=INKS[i % len(INKS)], linewidths=0.8,
                         label=name, zorder=2)
        drawn.append(pts)
        for text, x, y in zip((annotate or {}).get(name, []), xs, ys):
            ax.annotate(str(text), (x, y), xytext=(3, 2),
                        textcoords="offset points", fontsize=MIN_PT)
    if labels == "legend" or (labels == "auto" and len(series) > 1):
        ax.legend(loc="best")
    return drawn


def _end_labels(ax: Any, drawn: list[Any]) -> None:
    """Names at the right end of each line, spread apart."""
    ends = []
    for line in drawn:
        xs, ys = line.get_xdata(), line.get_ydata()
        ends.append([float(xs[-1]), float(ys[-1]), line.get_label()])
    low, high = ax.get_ylim()
    gap = (high - low) * 0.07  # about one line of text
    ends.sort(key=lambda e: e[1])
    for a, b in zip(ends, ends[1:]):
        if b[1] - a[1] < gap:
            b[1] = a[1] + gap
    for x_end, y, name in ends:
        ax.annotate(name, (x_end, y), xytext=(5, 0),
                    textcoords="offset points", va="center",
                    fontsize=MIN_PT, annotation_clip=False)


def _out_dir() -> Path:
    """The book's own chart folder when present, else the cwd."""
    here = Path(__file__).resolve()
    book = here.parents[3]  # the book's own build tree, if any
    if (book / "context").is_dir() and (book / "images").is_dir():
        return book / "images" / "charts"
    return Path.cwd()


def _name(chapter: int | str, slug: str) -> str:
    slug = slug[:-4] if slug.endswith(".png") else slug
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        raise ValueError(f"slug {slug!r}: use lowercase letters, digits "
                         "and hyphens, like 'ticket-accuracy'")
    return f"ch{int(chapter):02d}-{slug}.png"


def save(fig: Any, chapter: int | str, slug: str) -> Path:
    """Write chNN-slug.png at 300 dpi, print its name, close the
    figure and return the path.

    The file goes to the current folder (in the book's own build
    tree, to its chart folder).
    """
    path = _out_dir() / _name(chapter, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor="white",
                metadata={"Software": None})
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close(fig)
    print(path.name)
    return path


def save_image(img: Any, chapter: int | str, slug: str,
               max_width: int = 1024) -> Path:
    """Save a picture as chNN-slug.png (same place as save()).

    img: a PIL image, a NumPy array (HWC uint8, or float 0..1) or a
    torch tensor (CHW float 0..1, or HWC uint8). Pictures wider than
    max_width are scaled down. Prints the file name and pixel size;
    returns the path.
    """
    from PIL import Image
    if not hasattr(img, "save"):
        arr = img
        if hasattr(arr, "detach"):  # torch tensor
            arr = arr.detach().float().cpu() if arr.is_floating_point() \
                else arr.detach().cpu()
            arr = arr.numpy()
        import numpy as np
        arr = np.asarray(arr)
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and \
                arr.shape[-1] not in (1, 3, 4):
            arr = arr.transpose(1, 2, 0)  # CHW -> HWC
        if arr.dtype.kind == "f":
            arr = (np.clip(arr, 0.0, 1.0) * 255 + 0.5).astype("uint8")
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        img = Image.fromarray(arr.astype("uint8"))
    if img.width > max_width:
        h = max(1, round(img.height * max_width / img.width))
        img = img.resize((max_width, h), Image.Resampling.LANCZOS)
    path = _out_dir() / _name(chapter, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    print(f"{path.name}  {img.width}x{img.height} px")
    return path
