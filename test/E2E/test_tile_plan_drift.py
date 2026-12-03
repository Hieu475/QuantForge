"""A planner that measured on a GPU whose timings drift (the shared RTX 3090 slows down for minutes) must not leave its decision in the cache file."""
import json

import pytest

torch = pytest.importorskip("torch")

from quantforge.planners import autotune as at  # noqa: E402
from quantforge.planners import tile_plan  # noqa: E402


def _timer(monkeypatch, readings):
    it = iter(readings)
    monkeypatch.setattr(tile_plan, "planner_time", lambda run, hot=(): next(it))


def test_steady_timings_do_not_drift(monkeypatch):
    _timer(monkeypatch, [1.0, 2.0, 3.0, 3.05, 2.02, 1.01])
    t = tile_plan._time_two_passes([0, 1, 2])
    assert not t.drifted and t == [1.0, 2.0, 3.0]


def test_two_passes_that_disagree_are_repeated(monkeypatch):
    # first attempt: the second pass reads 1.5x slower; the second attempt is steady
    _timer(monkeypatch, [1.0, 2.0, 3.0, 4.5, 3.0, 1.5] + [1.0, 2.0, 3.0, 3.0, 2.0, 1.0])
    t = tile_plan._time_two_passes([0, 1, 2])
    assert not t.drifted and t == [1.0, 2.0, 3.0]


def test_timings_that_keep_drifting_are_flagged(monkeypatch):
    _timer(monkeypatch, [1.0, 2.0, 3.0, 4.5, 3.0, 1.5] * 3)
    assert tile_plan._time_two_passes([0, 1, 2]).drifted


def test_a_drifted_decision_is_used_by_this_process_only(tmp_path, monkeypatch):
    path = tmp_path / "tune.json"
    monkeypatch.setenv("QUANTFORGE_TUNE_CACHE", str(path))
    monkeypatch.setattr(at, "_session", {})
    cache = at._load()
    at._remember(cache, "sure", "a", sure=True)
    at._remember(cache, "unsure", "b", sure=False)
    assert at._load()["unsure"] == "b" and at._load()["sure"] == "a"      # this process sees both
    assert json.loads(path.read_text()) == {"sure": "a"}                  # the file keeps the sure one
    at._remember(at._load(), "later", "c", sure=True)                     # a later store does not carry the unsure one along
    assert json.loads(path.read_text()) == {"sure": "a", "later": "c"}
