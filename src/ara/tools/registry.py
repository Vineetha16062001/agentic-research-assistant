"""Three tools: search (knowledge base), lookup (key-value), calc (arithmetic)."""

from __future__ import annotations

import re
from typing import Any

from ara.types import ToolName

_FACT_KB = {
    "capital of france": "Paris is the capital of France.",
    "telephone inventor": "Alexander Graham Bell invented the telephone in 1876.",
    "speed of light": "The speed of light is 299792458 m/s.",
    "berlin wall fall": "The Berlin Wall fell in 1989.",
    "currency of japan": "Japan uses the yen as its currency.",
    "marathon distance": "A marathon is 42.195 kilometers (42195 meters).",
    "paris": "Paris is the capital and largest city of France.",
    "alexander graham bell": "Alexander Graham Bell invented the telephone in 1876.",
}

_LOOKUP_KB = {
    "capital of france": "Paris",
    "telephone inventor": "Alexander Graham Bell",
    "speed of light": "299792458",
    "berlin wall fall": "1989",
    "currency of japan": "yen",
    "marathon distance": "42195",
}


def search(query: str) -> str:
    q = query.lower()
    for key, val in _FACT_KB.items():
        if all(tok in q for tok in key.split()):
            return val
    return f"No information found for: {query}"


def lookup(key: str) -> str:
    k = key.lower().strip()
    for kb_key, val in _LOOKUP_KB.items():
        if all(tok in k for tok in kb_key.split()):
            return val
    return ""


def calc(expression: str) -> str:
    # Strip everything but digits, operators, parens, spaces, dots
    expr = re.sub(r"[^\d+\-*/().\s]", "", expression)
    if not expr.strip():
        return "ERR: empty expression"
    try:
        # eval restricted to digits/operators (no names allowed)
        val = eval(expr, {"__builtins__": {}}, {})
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(val)
    except Exception as e:
        return f"ERR: {type(e).__name__}"


def run_tool(name: ToolName, args: dict[str, Any]) -> str:
    if name == ToolName.SEARCH:
        return search(str(args.get("query", "")))
    if name == ToolName.LOOKUP:
        return lookup(str(args.get("key", "")))
    if name == ToolName.CALC:
        return calc(str(args.get("expression", "")))
    if name == ToolName.FINAL_ANSWER:
        return str(args.get("answer", ""))
    return f"unknown tool: {name}"
