from __future__ import annotations

from pathlib import Path

from ara.runner import run


def test_runner_smoke_lite(tmp_path: Path) -> None:
    s = run(tmp_path / "out", n_tasks=20, max_steps=5)
    assert s["n_tasks"] == 20
    assert (tmp_path / "out" / "summary.json").exists()
