from __future__ import annotations

from ara.tools.registry import calc, lookup, search


def test_calc_basic() -> None:
    assert calc("3 + 4") == "7"
    assert calc("12 * 12") == "144"


def test_calc_invalid_returns_err() -> None:
    assert calc("import os").startswith("ERR")


def test_lookup_returns_value() -> None:
    assert lookup("capital of france") == "Paris"


def test_search_returns_fact() -> None:
    out = search("capital of france")
    assert "Paris" in out


def test_search_unknown_returns_no_info() -> None:
    assert search("xyzzy unknown thing").startswith("No information")
