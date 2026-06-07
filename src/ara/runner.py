"""End-to-end runner."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from ara.agents.base import run_plan_act, run_plan_act_critic, run_react, run_single_shot
from ara.agents.llm_client import LLMClient, MockLLMClient
from ara.bench.metrics import aggregate
from ara.tasks.bank import build_tasks
from ara.types import AgentName, Trajectory
from ara.viz.charts import (
    judge_bars,
    latency_bars,
    n_steps_bars,
    success_bars,
    success_by_kind_heatmap,
    tool_usage_stacked,
)


def run(
    out_dir: Path, n_tasks: int = 120, max_steps: int = 6, llm: LLMClient | None = None
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = Path("results/figures")
    llm = llm or MockLLMClient()
    tasks = build_tasks()[:n_tasks]
    trajectories_by_agent: dict[AgentName, list[Trajectory]] = defaultdict(list)
    for task in tasks:
        trajectories_by_agent[AgentName.SINGLE_SHOT].append(run_single_shot(llm, task))
        trajectories_by_agent[AgentName.REACT].append(run_react(llm, task, max_steps=max_steps))
        trajectories_by_agent[AgentName.PLAN_ACT].append(
            run_plan_act(llm, task, max_steps=max_steps)
        )
        trajectories_by_agent[AgentName.PLAN_ACT_CRITIC].append(
            run_plan_act_critic(llm, task, max_steps=max_steps)
        )
    results = [aggregate(a, trajectories_by_agent[a]) for a in AgentName]

    # Per-(agent, kind) success-rate matrix
    from ara.types import TaskKind

    by_agent_kind: dict[str, dict[TaskKind, float]] = {}
    task_lookup = {t.task_id: t for t in tasks}
    for agent, trs in trajectories_by_agent.items():
        by_kind: dict[TaskKind, list[int]] = defaultdict(list)
        for tr in trs:
            by_kind[task_lookup[tr.task_id].kind].append(1 if tr.success else 0)
        by_agent_kind[agent.value] = {
            k: (sum(v) / len(v) if v else 0.0) for k, v in by_kind.items()
        }

    success_bars(results, figs / "success.png")
    n_steps_bars(results, figs / "n_steps.png")
    judge_bars(results, figs / "judge.png")
    latency_bars(results, figs / "latency.png")
    success_by_kind_heatmap(by_agent_kind, figs / "success_by_kind.png")
    tool_usage_stacked(
        {a.value: trs for a, trs in trajectories_by_agent.items()}, figs / "tool_usage.png"
    )

    summary: dict[str, object] = {
        "n_tasks": len(tasks),
        "max_steps": max_steps,
        "results": [r.model_dump() for r in results],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
