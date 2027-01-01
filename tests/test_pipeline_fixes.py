"""Regression tests for the dashboard pipeline (synthetic data, no network)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import build_dashboard_data as b  # noqa: E402


def passes(n, **over):
    row = dict(play_id=1, passer_player_id="A", season=2026, season_type="REG",
               posteam="X", home_team="X", result=3, down=1, is_completion=1,
               passing_yards=5, pass_touchdown=0, interception=0, first_down=0,
               qtr=4, half_seconds_remaining=60, score_differential=0,
               qb_epa=0.1)
    return pd.DataFrame([{**row, **over}] * n)


def test_clutch_excludes_first_half():
    d = pd.concat([passes(30, qtr=2), passes(7, qtr=4), passes(3, qtr=5)])
    row = b.season_situational(d, {}, {"A": "A"})[0]
    assert row["attempts"] == 40
    assert row["clutch_att"] == 10


def test_tiers_use_recent_regular_season_only():
    d = pd.concat([
        passes(600, passer_player_id="old", season=2020, qb_epa=1.0),
        passes(600, passer_player_id="good", qb_epa=0.5),
        passes(600, passer_player_id="bad", qb_epa=-0.3),
        passes(600, passer_player_id="bad", qb_epa=2.0, season_type="POST"),
    ])
    t = b.recent_form(d, d, 2026)["archetype"]
    assert "old" not in t.index
    assert t["good"] == b.TIERS[0] and t["bad"] == b.TIERS[2]


def test_epa_shift_detects_upstream_revision():
    spec = {"version": 2, "epa_reference": {"2024": 0.03}}
    same = pd.DataFrame({"season": [2024] * 4, "epa_f": [0.03] * 4})
    assert b.epa_shift(same, spec)["shifted"] is False
    assert b.epa_shift(same.assign(epa_f=0.01), spec)["shifted"] is True


def late_game(plays, result):
    base = dict(season=2026, game_id="g", home_team="H", away_team="V",
                result=result, td_team=None, field_goal_result=None,
                play_type="pass", rusher_player_id=None)
    return pd.DataFrame([{**base, "order_sequence": i, **p}
                         for i, p in enumerate(plays)])


def test_comeback_and_game_winning_drive():
    g = late_game([
        dict(qtr=3, fixed_drive=1, posteam="V", passer_player_id="v",
             total_home_score=10, total_away_score=14),
        dict(qtr=4, fixed_drive=2, posteam="H", passer_player_id="h",
             total_home_score=10, total_away_score=14),
        dict(qtr=4, fixed_drive=2, posteam="H", passer_player_id="h",
             td_team="H", total_home_score=17, total_away_score=14),
    ], result=3)
    assert b.late_game_records(g, {"h", "v"}) == {
        ("h", 2026): {"fourth_qc": 1, "gwd": 1}}


def test_released_qb_is_flagged(monkeypatch):
    import types
    import polars as pl
    t = pl.DataFrame({
        "player": ["Star", "Star", "Steady"], "position": ["QB"] * 3,
        "team": ["Old", "New", "Home"], "gsis_id": ["s", "s", "t"],
        "is_active": [False, True, True], "year_signed": [2022, 2026, 2024],
        "years": [5, 1, 4], "value": [230.0, 1.3, 240.0],
        "apy": [46.0, 1.3, 60.0], "guaranteed": [100.0, 0.0, 129.0]})
    monkeypatch.setitem(sys.modules, "nflreadpy",
                        types.SimpleNamespace(load_contracts=lambda: t))
    rows = {c["id"]: c for c in b.load_live_contracts(2026, set())[0]}
    assert rows["s"]["apy"] == 1.3e6
    assert rows["s"]["released_from_apy"] == 46e6
    assert rows["t"]["released_from_apy"] is None
