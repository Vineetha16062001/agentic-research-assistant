"""Six chart families."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from ara.types import AgentResult, TaskKind, Trajectory


def _save(fig: Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out


def success_bars(rows: list[AgentResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(
        [r.agent.value for r in rows],
        [r.success_rate * 100 for r in rows],
        color=["#072B59", "#1B73B5", "#7DD3FC", "#FBBF24"],
    )
    ax.set_ylabel("success rate (%)")
    ax.set_title("Task success rate by agent")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def n_steps_bars(rows: list[AgentResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([r.agent.value for r in rows], [r.avg_n_steps for r in rows], color="#A78BFA")
    ax.set_ylabel("avg # tool calls per task")
    ax.set_title("Step efficiency by agent")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def judge_bars(rows: list[AgentResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([r.agent.value for r in rows], [r.avg_judge_quality for r in rows], color="#10B981")
    ax.set_ylabel("avg judge quality (0-1)")
    ax.set_title("Answer-quality judge score by agent")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def latency_bars(rows: list[AgentResult], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([r.agent.value for r in rows], [r.avg_latency_ms for r in rows], color="#F97316")
    ax.set_ylabel("avg latency (ms)")
    ax.set_title("Per-task latency by agent")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    return _save(fig, out)


def success_by_kind_heatmap(
    by_agent: dict[str, dict[TaskKind, float]],
    out: Path,
) -> Path:
    agents = list(by_agent)
    kinds = list(TaskKind)
    mat = np.zeros((len(agents), len(kinds)))
    for i, a in enumerate(agents):
        for j, k in enumerate(kinds):
            mat[i, j] = by_agent[a].get(k, 0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([k.value for k in kinds])
    ax.set_yticks(range(len(agents)))
    ax.set_yticklabels(agents)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Success rate by agent x task kind")
    fig.colorbar(im, ax=ax)
    return _save(fig, out)


def tool_usage_stacked(trajectories_by_agent: dict[str, list[Trajectory]], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    agents = list(trajectories_by_agent)
    all_tools = sorted(
        {s.tool.value for trs in trajectories_by_agent.values() for t in trs for s in t.steps}
    )
    palette = plt.get_cmap("Set3")
    bottom = np.zeros(len(agents))
    for i, tool in enumerate(all_tools):
        cnts = np.array(
            [
                sum(1 for t in trajectories_by_agent[a] for s in t.steps if s.tool.value == tool)
                for a in agents
            ]
        )
        ax.bar(agents, cnts, bottom=bottom, label=tool, color=palette(i))
        bottom += cnts
    ax.set_ylabel("# tool calls (total)")
    ax.set_title("Tool usage breakdown by agent")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    ax.legend()
    return _save(fig, out)
