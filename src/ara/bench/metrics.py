"""Trajectory metrics."""

from __future__ import annotations

from ara.types import AgentName, AgentResult, Trajectory


def aggregate(agent: AgentName, trajectories: list[Trajectory]) -> AgentResult:
    if not trajectories:
        return AgentResult(
            agent=agent,
            n_tasks=0,
            success_rate=0,
            avg_n_steps=0,
            tool_diversity=0,
            avg_judge_quality=0,
            avg_latency_ms=0,
        )
    n = len(trajectories)
    succ = sum(1 for t in trajectories if t.success) / n
    avg_steps = sum(len(t.steps) for t in trajectories) / n
    # Tool diversity: distinct tools used across all trajectories / 4
    all_tools = {s.tool for t in trajectories for s in t.steps}
    diversity = len(all_tools) / 4
    quality = sum(t.judge_quality for t in trajectories) / n
    lat = sum(t.latency_ms for t in trajectories) / n
    return AgentResult(
        agent=agent,
        n_tasks=n,
        success_rate=succ,
        avg_n_steps=avg_steps,
        tool_diversity=diversity,
        avg_judge_quality=quality,
        avg_latency_ms=lat,
    )
