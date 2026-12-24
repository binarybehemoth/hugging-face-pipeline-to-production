"""Measuring helpers (skipped without torch)."""

from __future__ import annotations

import getpass
import platform

import pytest

torch = pytest.importorskip("torch")

from lantern import hw  # noqa: E402


def test_device(monkeypatch):
    monkeypatch.delenv("LANTERN_DEVICE", raising=False)
    assert hw.device() in ("cuda", "mps", "cpu")
    monkeypatch.setenv("LANTERN_DEVICE", "cpu")
    assert hw.device() == "cpu"


def test_describe_names_no_user_or_machine():
    line = hw.describe()
    assert "torch" in line and "\n" not in line
    for secret in (getpass.getuser(), platform.node()):
        if secret:
            assert secret.lower() not in line.lower()


def test_peak_and_timer():
    with hw.peak() as p:
        x = torch.ones(2000, 2000)
    assert p.seconds >= 0 and p.ram_mb >= 0
    assert str(p).startswith("peak ")
    with hw.Timer() as t:
        sum(range(10000))
    assert t.seconds > 0
    assert hw.rate(100, 2.0) == 50.0
    del x


def test_count_free_seed():
    m = torch.nn.Linear(10, 5)
    m.bias.requires_grad_(False)
    c = hw.count(m)
    assert c == {"params": 55, "trainable": 50, "bytes": 220,
                 "dtype": "float32"}
    assert hw.seed(7) == 7
    a = torch.rand(3)
    hw.seed(7)
    assert torch.equal(a, torch.rand(3))
    if not torch.cuda.is_available():
        assert hw.free() is None and hw.gpu_free_mb() is None
