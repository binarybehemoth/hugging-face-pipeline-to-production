"""lantern.work() and the chart helpers (charts go to a temporary folder)."""

from __future__ import annotations

from pathlib import Path

import pytest

import lantern


def test_work_uses_lantern_work(monkeypatch, tmp_path):
    monkeypatch.setenv("LANTERN_WORK", str(tmp_path / "w"))
    folder = lantern.work("ch38/ticket-router")
    assert folder == tmp_path / "w" / "ch38" / "ticket-router"
    assert folder.is_dir()
    f = lantern.work("ch12/scores.json")
    assert f.parent.is_dir() and not f.exists()
    (folder / "keep.txt").write_text("x")
    lantern.work("ch38/ticket-router")  # never deletes anything
    assert (folder / "keep.txt").exists()
    assert lantern.work() == tmp_path / "w"
    with pytest.raises(ValueError):
        lantern.work("../outside")


def test_work_default_root(monkeypatch):
    monkeypatch.delenv("LANTERN_WORK", raising=False)
    code_root = Path(lantern.__file__).resolve().parent.parent
    assert lantern._work_root() == code_root / "work"


def test_save_and_save_image(monkeypatch, tmp_path, capsys):
    pytest.importorskip("matplotlib")
    from lantern import plots
    monkeypatch.setattr(plots, "_out_dir", lambda: tmp_path)
    fig, ax = plots.fig()
    plots.bars(ax, ["a", "b"], [0.5, 0.8], value_fmt="{:.2f}")
    plots.lines(ax, [1, 2, 3], {"x": [1, 2, 3], "y": [3, 2, 1]})
    plots.scatter(ax, {"p": ([1, 2], [2, 1])}, annotate={"p": ["u", "v"]})
    path = plots.save(fig, 5, "demo-chart")
    assert path == tmp_path / "ch05-demo-chart.png" and path.exists()
    assert capsys.readouterr().out == "ch05-demo-chart.png\n"
    with pytest.raises(ValueError):
        plots.save(fig, 5, "Bad Name")
    np = pytest.importorskip("numpy")
    img = np.zeros((40, 2048, 3), dtype="uint8")
    p2 = plots.save_image(img, 24, "photo")
    assert p2.exists()
    assert capsys.readouterr().out == "ch24-photo.png  1024x20 px\n"
    chw = np.ones((3, 10, 20), dtype="float32") * 0.5
    plots.save_image(chw, 24, "chw")
    assert capsys.readouterr().out == "ch24-chw.png  20x10 px\n"
