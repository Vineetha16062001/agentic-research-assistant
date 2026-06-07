"""LLMClient abstraction with rule-based deterministic mock + real Anthropic option."""

from __future__ import annotations

import os
import re
from typing import Any, Protocol

from ara.types import ToolName


class LLMClient(Protocol):
    def decide_tool(
        self, task_question: str, history: list[dict[str, Any]], allowed_tools: list[ToolName]
    ) -> dict[str, Any]: ...
    def synthesize_answer(self, task_question: str, history: list[dict[str, Any]]) -> str: ...
    def judge(self, prompt: str) -> float: ...
    def plan(self, task_question: str) -> list[ToolName]: ...
    def critic_revise(
        self, task_question: str, answer: str, history: list[dict[str, Any]]
    ) -> str: ...


class MockLLMClient:
    """Rule-based mock that produces sensible tool choices for the task bank."""

    def decide_tool(
        self, task_question: str, history: list[dict[str, Any]], allowed_tools: list[ToolName]
    ) -> dict[str, Any]:
        q_lower = task_question.lower()
        n_steps = len(history)
        # If we've done a search/lookup and the answer is numeric or needs arithmetic
        has_lookup = any(
            h["tool"] in (ToolName.SEARCH.value, ToolName.LOOKUP.value) for h in history
        )
        has_calc = any(h["tool"] == ToolName.CALC.value for h in history)
        # Arithmetic via natural-language operators ("times", "divided by")
        if not has_calc:
            nat = self._extract_natural_arithmetic(task_question)
            if nat:
                return {"tool": ToolName.CALC.value, "arguments": {"expression": nat}}
        # Arithmetic via explicit operator chars
        if re.search(r"\d+\s*[+\-*/]", task_question) and not has_calc:
            expr = self._extract_arithmetic(task_question)
            return {"tool": ToolName.CALC.value, "arguments": {"expression": expr}}
        # "Sum of N1, N2, ..."
        m = re.search(r"sum of\s+([0-9, ]+)", q_lower)
        if m and not has_calc:
            nums = re.findall(r"\d+", m.group(1))
            return {"tool": ToolName.CALC.value, "arguments": {"expression": " + ".join(nums)}}
        # "Square root of N"
        m = re.search(r"square root of\s+(\d+)", q_lower)
        if m and not has_calc:
            n = int(m.group(1))
            return {"tool": ToolName.CALC.value, "arguments": {"expression": f"{n}**0.5"}}
        # Multi-hop: lookup then calc
        if "marathon" in q_lower and "meters" in q_lower and not has_lookup:
            return {"tool": ToolName.LOOKUP.value, "arguments": {"key": "marathon distance"}}
        if "marathon" in q_lower and "meters" in q_lower and has_lookup and not has_calc:
            # Even if lookup returned answer directly, we'll return it as-is
            for h in history:
                if h["tool"] == ToolName.LOOKUP.value and h["output"]:
                    return {
                        "tool": ToolName.FINAL_ANSWER.value,
                        "arguments": {"answer": h["output"]},
                    }
        if "triple" in q_lower and "berlin wall" in q_lower:
            if not has_lookup:
                return {"tool": ToolName.LOOKUP.value, "arguments": {"key": "berlin wall fall"}}
            if has_lookup and not has_calc:
                for h in history:
                    if h["tool"] == ToolName.LOOKUP.value and h["output"]:
                        return {
                            "tool": ToolName.CALC.value,
                            "arguments": {"expression": f"{h['output']} * 3"},
                        }
        if "speed of light" in q_lower and "add" in q_lower and "100" in q_lower:
            if not has_lookup:
                return {"tool": ToolName.LOOKUP.value, "arguments": {"key": "speed of light"}}
            if has_lookup and not has_calc:
                for h in history:
                    if h["tool"] == ToolName.LOOKUP.value and h["output"]:
                        return {
                            "tool": ToolName.CALC.value,
                            "arguments": {"expression": f"{h['output']} + 100"},
                        }
        # Synthesis (one-line summary etc.) -> search
        if (
            "summary" in q_lower or "briefly" in q_lower or "describe" in q_lower
        ) and not has_lookup:
            entity = (
                "paris"
                if "paris" in q_lower
                else ("telephone inventor" if "telephone" in q_lower else "")
            )
            if entity:
                return {"tool": ToolName.SEARCH.value, "arguments": {"query": entity}}
        # Pure lookups
        for hint, key in [
            ("capital of france", "capital of france"),
            ("invented the telephone", "telephone inventor"),
            ("speed of light", "speed of light"),
            ("berlin wall", "berlin wall fall"),
            ("currency of japan", "currency of japan"),
        ]:
            if hint in q_lower and not has_lookup:
                return {"tool": ToolName.LOOKUP.value, "arguments": {"key": key}}
        # Done: finalize from history
        if history and n_steps < 5:
            last = history[-1]
            return {
                "tool": ToolName.FINAL_ANSWER.value,
                "arguments": {"answer": last.get("output", "")},
            }
        return {"tool": ToolName.FINAL_ANSWER.value, "arguments": {"answer": "unable to answer"}}

    @staticmethod
    def _extract_natural_arithmetic(q: str) -> str:
        q_lower = q.lower()
        patterns = [
            (r"(\d+)\s+times\s+(\d+)", "*"),
            (r"(\d+)\s+divided by\s+(\d+)", "/"),
            (r"(\d+)\s+plus\s+(\d+)", "+"),
            (r"(\d+)\s+minus\s+(\d+)", "-"),
        ]
        for pat, op in patterns:
            m = re.search(pat, q_lower)
            if m:
                return f"{m.group(1)} {op} {m.group(2)}"
        return ""

    @staticmethod
    def _extract_arithmetic(q: str) -> str:
        # Pull out everything inside the first arithmetic-looking block
        m = re.search(r"[\d+\-*/.\s()]+[+\-*/][\d+\-*/.\s()]+", q)
        return m.group(0).strip() if m else ""

    def synthesize_answer(self, task_question: str, history: list[dict[str, Any]]) -> str:
        if not history:
            return ""
        for h in reversed(history):
            if h["tool"] == ToolName.FINAL_ANSWER.value:
                return str(h["arguments"].get("answer", ""))
        return str(history[-1].get("output", ""))

    def judge(self, prompt: str) -> float:
        import hashlib

        return ((int(hashlib.md5(prompt.encode()).hexdigest(), 16) % 1000) / 999.0) * 0.4 + 0.55

    def plan(self, task_question: str) -> list[ToolName]:
        q = task_question.lower()
        arith_words = ("times", "divided by", "plus", "minus", "sum of", "square root")
        if re.search(r"\d+\s*[+\-*/]", task_question) or any(w in q for w in arith_words):
            return [ToolName.CALC, ToolName.FINAL_ANSWER]
        if "marathon" in q or "triple" in q or ("add" in q and "speed of light" in q):
            return [ToolName.LOOKUP, ToolName.CALC, ToolName.FINAL_ANSWER]
        if "summary" in q or "briefly" in q or "describe" in q:
            return [ToolName.SEARCH, ToolName.FINAL_ANSWER]
        return [ToolName.LOOKUP, ToolName.FINAL_ANSWER]

    def critic_revise(self, task_question: str, answer: str, history: list[dict[str, Any]]) -> str:
        # Critic: ensure answer is non-empty and not "unable to answer"
        if not answer or "unable" in answer.lower():
            for h in reversed(history):
                if (
                    h.get("output")
                    and not h["output"].startswith("ERR")
                    and not h["output"].startswith("No information")
                ):
                    return str(h["output"])
        return answer


class RealAnthropicClient:
    def __init__(self, api_key: str | None = None, model: str = "claude-haiku-4-5") -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        self.model = model

    def decide_tool(
        self, task_question: str, history: list[dict[str, Any]], allowed_tools: list[ToolName]
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "Real client requires schema-bound tool use; out of scope for offline bench."
        )

    def synthesize_answer(self, task_question: str, history: list[dict[str, Any]]) -> str:
        raise NotImplementedError

    def judge(self, prompt: str) -> float:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        text = msg.content[0].text
        m = re.search(r"(\d+(?:\.\d+)?)", text)
        if not m:
            return 0.5
        v = float(m.group(1))
        return max(0.0, min(1.0, v / 10.0 if v > 1 else v))

    def plan(self, task_question: str) -> list[ToolName]:
        raise NotImplementedError

    def critic_revise(self, task_question: str, answer: str, history: list[dict[str, Any]]) -> str:
        raise NotImplementedError
