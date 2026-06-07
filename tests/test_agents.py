from __future__ import annotations

from ara.agents.base import run_plan_act, run_plan_act_critic, run_react, run_single_shot
from ara.agents.llm_client import MockLLMClient
from ara.tasks.bank import build_tasks


def _task(idx: int):
    return build_tasks()[idx]


def test_single_shot_returns_trajectory() -> None:
    llm = MockLLMClient()
    tr = run_single_shot(llm, _task(0))
    assert tr.task_id == 0
    assert 0 <= tr.judge_quality <= 1


def test_react_uses_tools() -> None:
    llm = MockLLMClient()
    tr = run_react(llm, _task(0))
    assert len(tr.steps) >= 1


def test_plan_act_succeeds_on_arithmetic() -> None:
    llm = MockLLMClient()
    tr = run_plan_act(llm, _task(0))  # "How much is 3 times 47?"
    assert tr.success


def test_plan_act_critic_at_least_as_good_as_plan_act() -> None:
    llm = MockLLMClient()
    a = run_plan_act(llm, _task(5))
    b = run_plan_act_critic(llm, _task(5))
    assert b.judge_quality >= a.judge_quality - 0.01
