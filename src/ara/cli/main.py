"""Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import typer
from rich.console import Console

from ara.agents.llm_client import LLMClient, MockLLMClient, RealAnthropicClient
from ara.runner import run

app = typer.Typer(no_args_is_help=True, help="Agentic research-assistant bench.")
console = Console()


@app.command()
def info() -> None:
    console.print("agentic-research-assistant: see `ara bench --help`.")


@app.command()
def bench(
    out_dir: Path = typer.Option(Path("runs/latest")),
    n_tasks: int = typer.Option(120),
    max_steps: int = typer.Option(6),
    real_llm: bool = typer.Option(
        False, help="Use real Anthropic API (judge-only; tool-decision still mock)."
    ),
) -> None:
    llm: LLMClient = RealAnthropicClient() if real_llm else MockLLMClient()
    res = run(out_dir, n_tasks=n_tasks, max_steps=max_steps, llm=llm)
    rows = cast(list[dict[str, Any]], res["results"])
    console.print_json(
        json.dumps(
            {
                "n_tasks": res["n_tasks"],
                "max_steps": res["max_steps"],
                "n_agents": len(rows),
            },
            default=str,
        )
    )


if __name__ == "__main__":
    app()
