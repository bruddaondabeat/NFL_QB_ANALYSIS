"""Synthetic-data tests for pipeline/style_pressure.py (no network)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import style_pressure as sp  # noqa: E402

SEASONS = (2024, 2025)
QBS = [f"00-{i}" for i in range(8)]
ATT = 200


def qb_plays(qb, k, season):
    """200 attempts, 10 + k sacks, 5 + 2k scrambles, 1 + k designed runs."""
    base = {"season": season, "season_type": "REG", "week": 1, "qb_id": qb,
            "posteam": f"T{k}", "passer_player_name": f"P.{k}", "sack": 0.0,
            "passer_player_id": qb, "qb_scramble": 0.0, "complete_pass": 0.0,
            "air_yards": None, "passing_yards": None}
    rows = []
    for i in range(ATT):
        done = i % 2 == 0
        rows.append({**base, "air_yards": 5.0 + k + season % 2,
                     "complete_pass": float(done),
                     "passing_yards": 15.0 if done else None})
    rows += [{**base, "sack": 1.0}] * (10 + k)
    run = {**base, "passer_player_id": None, "passer_player_name": None}
    rows += [{**run, "qb_scramble": 1.0}] * (5 + 2 * k)
    rows += [run] * (1 + k)
    return rows


def pfr_row(k, season, team, share=1.0, **over):
    """20 hurries, 10 + k hits and 10 + k sacks: 40 + 2k pressures."""
    hit = sack = (10 + k) * share
    att, hurried = ATT * share, 20 * share
    dropbacks = att + sack + (5 + 2 * k) * share
    pressured = hurried + hit + sack
    return {"pfr_id": f"Pf{k}", "season": season, "team": team,
            "pass_attempts": att, "throwaways": 0.0, "spikes": 0.0,
            "bad_throws": (20 + k) * share, "times_hurried": hurried,
            "times_hit": hit, "times_pressured": pressured,
            "pressure_pct": pressured / dropbacks * 100, **over}


@pytest.fixture
def data():
    plays = pd.DataFrame([r for s in SEASONS for k, q in enumerate(QBS)
                          for r in qb_plays(q, k, s)])
    plays["play_id"] = range(len(plays))
    passes = plays[plays["passer_player_id"].notna()]
    return {
        "official": passes[passes["sack"] != 1],
        "dropbacks": passes,
        "action": plays,
        "ngs": pd.DataFrame([
            {"player_gsis_id": q, "season": s, "season_type": "REG",
             "week": 0, "attempts": ATT, "avg_time_to_throw": 2.5 + k / 10,
             "aggressiveness": 20.0 - k}
            for s in SEASONS for k, q in enumerate(QBS)]),
        "pfr": pd.DataFrame([pfr_row(k, s, f"T{k}")
                             for s in SEASONS for k in range(len(QBS))]),
        "players": pd.DataFrame([
            {"gsis_id": q, "pfr_id": f"Pf{k}", "display_name": "Same Name"}
            for k, q in enumerate(QBS)]),
    }


def profile(out, k, season=2025):
    return next(q for q in out[str(season)]["qbs"] if q["id"] == QBS[k])


def test_values_and_definitions(data):
    """Every player shares one display name, so this also proves id joins."""
    q = profile(sp.build_style_pressure(**data), 3)
    assert q["sacks"] == 13 and q["pressures"] == 46
    assert q["pressure"]["pressure_to_sack"]["value"] == round(13 / 46 * 100, 2)
    assert q["pressure"]["sack_rate"]["value"] == round(13 / 213 * 100, 2)
    assert q["pressure"]["pressure_rate"]["value"] == round(46 / 224 * 100, 2)
    assert q["style"]["scramble_rate"]["value"] == round(11 / 224 * 100, 2)
    assert q["style"]["designed_run_share"]["value"] == round(4 / 228 * 100, 2)
    assert q["style"]["adot"]["value"] == 9.0
    assert q["style"]["yac_share"]["value"] == 40.0


def test_percentile_direction(data):
    out = sp.build_style_pressure(**data)
    low, high = profile(out, 0), profile(out, 7)
    # QB 0 is sacked least: lowest percentile, best good_pct
    assert low["pressure"]["sack_rate"]["pct"] == 0
    assert low["pressure"]["sack_rate"]["good_pct"] == 100
    assert high["pressure"]["sack_rate"]["good_pct"] == 0
    assert high["style"]["scramble_rate"]["pct"] == 100
    assert "good_pct" not in high["style"]["scramble_rate"]
    assert {m["better"] for m in sp.PRESSURE_METRICS.values()} == {"low"}


@pytest.mark.parametrize("missing", [
    {"ngs": None}, {"pfr": None}, {"players": None},
    {"ngs": None, "pfr": None, "players": None},
    {"ngs": pd.DataFrame()}, {"pfr": pd.DataFrame({"season": [2025]})},
])
def test_missing_feed_gives_nulls(data, missing):
    out = sp.build_style_pressure(**{**data, **missing})
    json.dumps(out, allow_nan=False)
    q = profile(out, 2)
    no_ngs = "ngs" in missing
    no_pfr = "pfr" in missing or "players" in missing
    assert (q["style"]["time_to_throw"] == {"value": None, "pct": None}) == no_ngs
    assert (q["pressure"]["pressure_rate"]["good_pct"] is None) == no_pfr
    assert q["pressure"]["sack_rate"]["value"] is not None
    assert len(q["comps"]) == 5      # four play-by-play metrics still suffice
    cov = out["2025"]["coverage"]
    assert cov["ngs"]["qbs"] == (0 if no_ngs else 8)
    assert cov["pfr"]["qbs"] == (0 if no_pfr else 8)


def test_missing_pbp_columns(data):
    for f in ("official", "dropbacks", "action"):
        data[f] = data[f].drop(columns=["air_yards", "qb_scramble"])
    q = profile(sp.build_style_pressure(**data), 2)
    assert q["style"]["adot"]["value"] is None
    assert q["style"]["designed_run_share"]["value"] is None
    assert q["style"]["time_to_throw"]["value"] is not None
    assert q["comps"] == []          # two metrics are not enough


@pytest.mark.parametrize("with_combined_row", [True, False])
def test_traded_player_is_one_season_line(data, with_combined_row):
    before = profile(sp.build_style_pressure(**data), 2)
    p = data["pfr"]
    mine = (p["pfr_id"] == "Pf2") & (p["season"] == 2025)
    rows = [pfr_row(2, 2025, "T2", 0.25), pfr_row(2, 2025, "NEW", 0.75)]
    if with_combined_row:
        rows.append(pfr_row(2, 2025, "2TM"))
    data["pfr"] = pd.concat([p[~mine], pd.DataFrame(rows)], ignore_index=True)
    o = data["official"].copy()
    late = o[(o["passer_player_id"] == QBS[2]) & (o["season"] == 2025)].index[50:]
    o.loc[late, ["posteam", "week"]] = ["NEW", 9]
    data["official"] = o

    out = sp.build_style_pressure(**data)
    after = profile(out, 2)
    assert sum(q["id"] == QBS[2] for q in out["2025"]["qbs"]) == 1
    assert after["teams"] == ["T2", "NEW"]
    assert after["pressure"] == before["pressure"]
    assert after["pressures"] == before["pressures"]


def test_comps_exclude_own_seasons(data):
    """Each QB's own other season is by construction his nearest neighbour."""
    out = sp.build_style_pressure(**data)
    for block in out.values():
        for q in block["qbs"]:
            ids = [c["id"] for c in q["comps"]]
            assert len(ids) == 5
            assert q["id"] not in ids
            assert len(set(ids)) == len(ids)
            d = [c["distance"] for c in q["comps"]]
            assert d == sorted(d)
    near = {c["id"] for c in profile(out, 0)["comps"][:2]}
    assert near == {QBS[1], QBS[2]}


def test_postseason_and_small_samples_excluded(data):
    o = data["official"]
    post = o[o["passer_player_id"] == QBS[0]].assign(season_type="POST",
                                                     air_yards=60.0)
    few = o[(o["passer_player_id"] == QBS[1]) & (o["season"] == 2025)].head(149)
    few = few.assign(passer_player_id="backup")
    data["official"] = pd.concat([o, post, few], ignore_index=True)
    out = sp.build_style_pressure(**data)
    assert profile(out, 0)["style"]["adot"]["value"] == 6.0
    assert profile(out, 0)["attempts"] == ATT
    assert "backup" not in {q["id"] for q in out["2025"]["qbs"]}


def test_season_with_nobody_qualified(data):
    early = data["official"].head(30).assign(season=2026)
    data["official"] = pd.concat([data["official"], early], ignore_index=True)
    out = sp.build_style_pressure(**data)
    assert out["2026"]["qbs"] == [] and out["2026"]["qualified"] == 0
    assert len(out["2025"]["qbs"]) == 8
    empty = sp.build_style_pressure(**data, min_attempts=10_000)
    assert all(b["qbs"] == [] for b in empty.values())
