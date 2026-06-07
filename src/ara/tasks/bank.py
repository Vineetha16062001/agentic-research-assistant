"""Task bank: 120 research-style tasks with ground-truth answers."""

from __future__ import annotations

from ara.types import Task, TaskKind, ToolName


def build_tasks() -> list[Task]:
    raw = [
        # Arithmetic — calc-only
        ("How much is 3 times 47?", "141", TaskKind.ARITHMETIC, [ToolName.CALC]),
        ("What is 1024 divided by 8?", "128", TaskKind.ARITHMETIC, [ToolName.CALC]),
        ("Sum of 12, 19, 8, 33", "72", TaskKind.ARITHMETIC, [ToolName.CALC]),
        ("Square root of 169", "13", TaskKind.ARITHMETIC, [ToolName.CALC]),
        ("(45 + 55) * 2", "200", TaskKind.ARITHMETIC, [ToolName.CALC]),
        # Lookup — single lookup
        ("What is the capital of France?", "Paris", TaskKind.LOOKUP, [ToolName.LOOKUP]),
        (
            "Who invented the telephone?",
            "Alexander Graham Bell",
            TaskKind.LOOKUP,
            [ToolName.LOOKUP],
        ),
        ("What is the speed of light?", "299792458", TaskKind.LOOKUP, [ToolName.LOOKUP]),
        ("What year did the Berlin Wall fall?", "1989", TaskKind.LOOKUP, [ToolName.LOOKUP]),
        ("Currency of Japan?", "yen", TaskKind.LOOKUP, [ToolName.LOOKUP]),
        # Multi-hop — search then calc
        (
            "If a marathon is 42.195 km, how many meters is that?",
            "42195",
            TaskKind.MULTI_HOP,
            [ToolName.LOOKUP, ToolName.CALC],
        ),
        (
            "Triple the year the Berlin Wall fell.",
            "5967",
            TaskKind.MULTI_HOP,
            [ToolName.LOOKUP, ToolName.CALC],
        ),
        (
            "Add 100 to the speed of light in m/s.",
            "299792558",
            TaskKind.MULTI_HOP,
            [ToolName.LOOKUP, ToolName.CALC],
        ),
        # Synthesis — search then summarize
        (
            "Give a one-line summary of Paris.",
            "Paris is the capital of France",
            TaskKind.SYNTHESIS,
            [ToolName.SEARCH],
        ),
        (
            "Describe the inventor of the telephone briefly.",
            "Alexander Graham Bell invented",
            TaskKind.SYNTHESIS,
            [ToolName.SEARCH],
        ),
    ]
    # Repeat 8x to get 120 tasks, with seed-varying question phrasings
    tasks: list[Task] = []
    paraphrases = [
        "{q}",
        "Please tell me: {q}",
        "Question: {q}",
        "Quick query: {q}",
        "Need to know: {q}",
        "{q} (please answer)",
        "Help: {q}",
        "Compute: {q}",
    ]
    for i, (q, a, k, tools) in enumerate(raw * 8):
        ph = paraphrases[i % len(paraphrases)]
        tasks.append(
            Task(
                task_id=i, kind=k, question=ph.format(q=q), expected_answer=a, expected_tools=tools
            )
        )
    return tasks
