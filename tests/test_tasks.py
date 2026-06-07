from __future__ import annotations

from ara.tasks.bank import build_tasks


def test_task_bank_size() -> None:
    tasks = build_tasks()
    assert len(tasks) == 120


def test_each_task_has_expected_answer() -> None:
    for t in build_tasks():
        assert t.expected_answer
        assert t.expected_tools


def test_arithmetic_tasks_use_calc() -> None:
    from ara.types import TaskKind, ToolName

    for t in build_tasks():
        if t.kind == TaskKind.ARITHMETIC:
            assert ToolName.CALC in t.expected_tools
