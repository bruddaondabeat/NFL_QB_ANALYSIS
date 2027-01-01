"""Tests for the QB projection and is-it-real meter, on synthetic data."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "research")]
import fit_projections as fit  # noqa: E402
import projections as pr  # noqa: E402

SPEC = {
    "version": 0, "min_target_dropbacks": 150,
    "projection": {"lookback": 3, "decay": 0.5, "shrink_k": 400,
                   "coef": {"intercept": 0.05, "history": 1.0,
                            "thin_history": -0.15}},
    "interval": {"coverage": 0.8, "q": 1.5, "base": 0.05, "thin": 0.05},
    "meter": {"prior_k": 400, "last_validated_week": 14,
              "half_width_by_week": {str(k): 0.12 for k in range(1, 15)},
              "usual_gap_by_week": {str(k): 0.15 for k in range(1, 19)}},
    "display": {"min_history_dropbacks": 50, "min_meter_dropbacks_per_week": 10,
                "established_dropbacks": 300},
}


def plays(pid, season, epa, per_week=30, weeks=range(1, 19), kind="REG"):
    return pd.DataFrame([
        {"passer_player_id": pid, "season": season, "week": w,
         "season_type": kind, "qb_epa": float(epa)}
        for w in weeks for _ in range(per_week)])


@pytest.fixture
def league():
    """Two-season league: one good QB, one bad, one average."""
    return pd.concat([plays(p, s, e) for s in (2024, 2025)
                      for p, e in (("good", .3), ("avg", 0.), ("bad", -.3))])


def by_id(rows):
    return {r["id"]: r for r in rows}


def test_output_is_json_and_ordered(league):
    out = pr.build_projections(league, {"good": "Good QB"}, SPEC)
    json.dumps(out, allow_nan=False)
    assert [r["id"] for r in out["projections"]] == ["good", "avg", "bad"]
    assert out["projections"][0]["name"] == "Good QB"
    assert out["projections"][1]["name"] == "avg"      # falls back to the id
    assert out["meta"]["projection_season"] == 2026
    assert all(r["lo"] < r["proj"] < r["hi"] for r in out["projections"])


def test_prior_ignores_the_season_it_is_judged_against(league):
    """Rewriting the current season must move to_date but never the prior."""
    now = pd.concat([plays("good", 2026, .3, weeks=range(1, 6)),
                     plays("avg", 2026, 0., weeks=range(1, 6))])
    wild = now.assign(qb_epa=np.where(now["passer_player_id"] == "good", -2., 1.))
    a = by_id(pr.build_projections(pd.concat([league, now]), {}, SPEC)["meter"])
    b = by_id(pr.build_projections(pd.concat([league, wild]), {}, SPEC)["meter"])
    assert a["good"]["to_date"] != b["good"]["to_date"]
    assert a["good"]["prior"] == b["good"]["prior"]


def test_meter_inputs_use_only_weeks_so_far():
    """Research rows for week k, league mean included, ignore later weeks."""
    rng = np.random.default_rng(0)
    d = pd.concat([plays(p, s, 0) for s in (2019, 2020) for p in "abcd"])
    d["qb_epa"] = rng.normal(0, 1, len(d))
    later = d.assign(qb_epa=np.where(d["week"] > 6, 50 * rng.normal(size=len(d)),
                                     d["qb_epa"]))
    r1, r2 = (fit.meter_rows(pr.weekly_table(x)) for x in (d, later))
    k = r1["k"] == 6
    np.testing.assert_allclose(r1.loc[k, "rel_a"], r2.loc[k, "rel_a"])
    assert not np.allclose(r1.loc[k, "rel_b"], r2.loc[k, "rel_b"])


def test_fold_fit_ignores_later_seasons():
    """Scrambling held-out targets must not change any fitted constant."""
    rng = np.random.default_rng(1)
    s = np.repeat(np.arange(2018, 2024), 25)
    N = rng.integers(0, 600, (3, len(s))).astype(float)
    Z = rng.normal(0, .1, (3, len(s)))
    T = {"pid": np.arange(len(s)).astype(str), "s": s, "N": N, "Z": Z,
         "y": .5 * Z[0] + rng.normal(0, .08, len(s))}
    tr = s < 2022
    bad = {**T, "y": np.where(tr, T["y"], 99.0)}
    a, b = fit.fit_projection(T, tr), fit.fit_projection(bad, tr)
    assert (a["form"], a["decay"], a["k"]) == (b["form"], b["decay"], b["k"])
    np.testing.assert_allclose(a["pred"], b["pred"])
    assert a["interval"] == b["interval"]


def test_less_history_means_more_shrinkage_and_wider_interval():
    def one(n):
        N = np.array([[n], [0], [0]], float)
        Z = np.array([[.3], [0], [0]])
        p, _, thin = pr.project(N, Z, SPEC["projection"])
        return p[0], pr.half_width(thin, SPEC["interval"])[0]
    p = [one(n) for n in (0, 100, 600, 1e9)]
    assert [x[0] for x in p] == sorted(x[0] for x in p)
    assert [x[1] for x in p] == sorted((x[1] for x in p), reverse=True)
    assert p[-1][0] == pytest.approx(.35)               # unlimited history
    assert p[0][0] == pytest.approx(-.10)               # none


def test_blend_limits():
    est, keep = pr.blend(400, .2, 0., 400)
    assert (est, keep) == (pytest.approx(.1), .5)
    assert pr.blend(0, .2, .05, 400)[0] == .05


def test_rookie_gets_no_history_default_as_prior(league):
    d = pd.concat([league, plays("rook", 2026, .2, weeks=range(1, 4)),
                   plays("avg", 2026, 0., weeks=range(1, 4))])
    out = pr.build_projections(d, {}, SPEC)
    m = by_id(out["meter"])["rook"]
    assert m["history_level"] == "none"
    assert m["prior"] == out["no_history_default"]["proj"] == pytest.approx(-.10)
    assert m["prior"] < m["estimate"] < m["to_date"]
    assert by_id(out["projections"])["rook"]["history_level"] == "thin"


def test_missed_latest_season_is_listed_separately(league):
    d = pd.concat([league, plays("avg", 2026, 0.)])
    out = pr.build_projections(d, {}, SPEC)
    assert [r["id"] for r in out["projections"]] == ["avg"]
    gone = by_id(out["did_not_play_latest"])
    assert set(gone) == {"good", "bad"} and gone["good"]["last_season"] is None


def test_playoffs_trick_passes_and_missing_epa_are_ignored(league):
    extra = pd.concat([plays("good", 2025, -5., weeks=[20], kind="POST"),
                       plays("bad", 2025, np.nan, weeks=[3]),
                       plays("receiver", 2025, 0., per_week=1, weeks=[1, 2])])
    ids = {}
    a = pr.build_projections(league, ids, SPEC)
    b = pr.build_projections(pd.concat([league, extra]), ids, SPEC)
    assert "receiver" not in by_id(b["projections"])
    assert b["meta"]["through_week"] == 18
    for k, r in by_id(a["projections"]).items():
        assert by_id(b["projections"])[k]["proj"] == pytest.approx(r["proj"],
                                                                   abs=2e-3)


def test_empty_frame(league):
    out = pr.build_projections(league.iloc[0:0], {}, SPEC)
    assert out["projections"] == out["meter"] == []
    assert out["meta"]["latest_season"] is None
    json.dumps(out, allow_nan=False)


def test_no_interval_past_the_last_validated_week(league):
    row = pr.build_projections(league, {}, SPEC)["meter"][0]
    assert row["lo"] is None and row["hi"] is None


def test_shipped_spec_scores(league):
    out = pr.build_projections(league, {}, pr.load_spec())
    assert len(out["projections"]) == 3
