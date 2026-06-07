"""Base agent: takes a task, returns a trajectory."""

from __future__ import annotations

import time
from typing import Any

from ara.agents.llm_client import LLMClient
from ara.tools.registry import run_tool
from ara.types import AgentName, Task, ToolCall, ToolName, Trajectory


def _judge_quality(llm: LLMClient, task: Task, answer: str) -> float:
    expected = task.expected_answer.lower().strip()
    got = answer.lower().strip()
    # Lexical anchor
    exact = 1.0 if expected in got or got in expected else 0.0
    # LLM signal
    prompt = f"Rate 0-1 if ANSWER matches EXPECTED.\nEXPECTED: {expected}\nANSWER: {answer}"
    llm_score = llm.judge(prompt)
    return max(0.0, min(1.0, 0.7 * exact + 0.3 * llm_score))


def run_single_shot(llm: LLMClient, task: Task) -> Trajectory:
    """No tools; just synthesize from the question."""
    t0 = time.perf_counter()
    answer = llm.synthesize_answer(task.question, [])
    if not answer:
        answer = "unable to answer"
    quality = _judge_quality(llm, task, answer)
    success = task.expected_answer.lower() in answer.lower()
    return Trajectory(
        task_id=task.task_id,
        agent=AgentName.SINGLE_SHOT,
        steps=[],
        final_answer=answer,
        success=success,
        judge_quality=quality,
        latency_ms=(time.perf_counter() - t0) * 1000,
    )


def run_react(llm: LLMClient, task: Task, max_steps: int = 6) -> Trajectory:
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    steps: list[ToolCall] = []
    allowed = list(ToolName)
    final = ""
    for _ in range(max_steps):
        choice = llm.decide_tool(task.question, history, allowed)
        tool_name = ToolName(choice["tool"])
        args = choice["arguments"]
        output = run_tool(tool_name, args)
        steps.append(ToolCall(tool=tool_name, arguments=args, output=output))
        history.append({"tool": tool_name.value, "arguments": args, "output": output})
        if tool_name == ToolName.FINAL_ANSWER:
            final = str(args.get("answer", ""))
            break
    if not final and history:
        final = history[-1].get("output", "")
    quality = _judge_quality(llm, task, final)
    success = task.expected_answer.lower() in final.lower()
    return Trajectory(
        task_id=task.task_id,
        agent=AgentName.REACT,
        steps=steps,
        final_answer=final,
        success=success,
        judge_quality=quality,
        latency_ms=(time.perf_counter() - t0) * 1000,
    )


def run_plan_act(llm: LLMClient, task: Task, max_steps: int = 6) -> Trajectory:
    t0 = time.perf_counter()
    plan = llm.plan(task.question)
    history: list[dict[str, Any]] = []
    steps: list[ToolCall] = []
    final = ""
    for planned in plan[:max_steps]:
        if planned == ToolName.FINAL_ANSWER:
            final = llm.synthesize_answer(task.question, history)
            steps.append(
                ToolCall(tool=ToolName.FINAL_ANSWER, arguments={"answer": final}, output=final)
            )
            break
        choice = llm.decide_tool(task.question, history, [planned])
        if choice["tool"] != planned.value:
            # Override with planned tool
            choice["tool"] = planned.value
        args = choice["arguments"]
        output = run_tool(planned, args)
        steps.append(ToolCall(tool=planned, arguments=args, output=output))
        history.append({"tool": planned.value, "arguments": args, "output": output})
    if not final and history:
        final = history[-1].get("output", "")
    quality = _judge_quality(llm, task, final)
    success = task.expected_answer.lower() in final.lower()
    return Trajectory(
        task_id=task.task_id,
        agent=AgentName.PLAN_ACT,
        steps=steps,
        final_answer=final,
        success=success,
        judge_quality=quality,
        latency_ms=(time.perf_counter() - t0) * 1000,
    )


def run_plan_act_critic(llm: LLMClient, task: Task, max_steps: int = 6) -> Trajectory:
    t = run_plan_act(llm, task, max_steps=max_steps)
    # Run the critic over the plan_act trajectory
    history = [
        {"tool": s.tool.value, "arguments": s.arguments, "output": s.output} for s in t.steps
    ]
    revised = llm.critic_revise(task.question, t.final_answer, history)
    if revised != t.final_answer:
        t.final_answer = revised
        t.success = task.expected_answer.lower() in revised.lower()
        t.judge_quality = _judge_quality(llm, task, revised)
    return Trajectory(
        task_id=task.task_id,
        agent=AgentName.PLAN_ACT_CRITIC,
        steps=t.steps,
        final_answer=t.final_answer,
        success=t.success,
        judge_quality=t.judge_quality,
        latency_ms=t.latency_ms,
    )
