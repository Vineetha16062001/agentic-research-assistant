"""Types."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AgentName(StrEnum):
    SINGLE_SHOT = "single_shot"  # one-pass LLM, no tools
    REACT = "react"  # ReAct loop: reason -> act -> observe
    PLAN_ACT = "plan_act"  # plan first, then execute steps
    PLAN_ACT_CRITIC = "plan_act_critic"  # plan, execute, critic refines


class ToolName(StrEnum):
    SEARCH = "search"
    LOOKUP = "lookup"
    CALC = "calc"
    FINAL_ANSWER = "final_answer"


class TaskKind(StrEnum):
    ARITHMETIC = "arithmetic"
    LOOKUP = "lookup"
    MULTI_HOP = "multi_hop"
    SYNTHESIS = "synthesis"


class Task(BaseModel):
    task_id: int
    kind: TaskKind
    question: str
    expected_answer: str
    expected_tools: list[ToolName]


class ToolCall(BaseModel):
    tool: ToolName
    arguments: dict[str, Any]
    output: str = ""


class Trajectory(BaseModel):
    task_id: int
    agent: AgentName
    steps: list[ToolCall]
    final_answer: str
    success: bool
    judge_quality: float = Field(..., ge=0, le=1)
    latency_ms: float = Field(..., ge=0)


class AgentResult(BaseModel):
    agent: AgentName
    n_tasks: int
    success_rate: float = Field(..., ge=0, le=1)
    avg_n_steps: float = Field(..., ge=0)
    tool_diversity: float = Field(..., ge=0, le=1)
    avg_judge_quality: float = Field(..., ge=0, le=1)
    avg_latency_ms: float = Field(..., ge=0)
