#!/usr/bin/env python3
"""Score next-season QB projections and the in-season "is it real?" meter.

Pure scoring: no fitting, no network. Every constant comes from the
versioned spec written by research/fit_projections.py (see
research/projections_findings.md for how well each part actually works).

Everything is in EPA per dropback RELATIVE to the league, where the league
is the mean over every regular-season dropback in the same season (and, for
in-season numbers, the same weeks). 0 is average; +0.10 is very good.

Projection, for the season after the latest one:
  w_lag   = decay^(lag-1) * dropbacks          lag = 1..3 seasons back
  W       = sum(w_lag)                         effective history
  rel     = sum(w_lag * rel_epa_lag) / (W + K) shrunk to league average
  thin    = K / (W + K)                        1 = no history, -> 0 = lots
  proj    = intercept + history * rel + thin_history * thin
The last term exists because passers with little history have been BELOW
average, not average. With no history at all it is the whole projection.

Meter, mid-season:
  estimate = (n * to_date + P * prior) / (n + P)
where `prior` is the projection made from earlier seasons only, n is
dropbacks so far, and n / (n + P) is the share of the gap between the two
that has historically carried into the rest of the season.

Usage:
  from projections import build_projections, load_spec
  payload = build_projections(dropbacks, id_to_name, load_spec())
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "research" / "metrics" / "projections_v1.json"


def load_spec(path=SPEC_PATH):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# Shared building blocks (research/fit_projections.py imports these, so the
# thing that is validated is the thing that is shipped)
# ---------------------------------------------------------------------------

def weekly_table(dropbacks):
    """Regular-season dropbacks -> one row per (pid, season, week) with the
    EPA sum and count."""
    d = dropbacks
    if "season_type" in d.columns:
        d = d[d["season_type"] == "REG"]
    d = d.dropna(subset=["passer_player_id", "qb_epa"])
    g = (d.groupby(["passer_player_id", "season", "week"])["qb_epa"]
         .agg(["sum", "size"]).reset_index())
    g.columns = ["pid", "season", "week", "epa", "n"]
    return g.astype({"season": int, "week": int, "epa": float, "n": int})


def relative_epa(weekly):
    """(pid, season) -> n, rel: EPA per dropback minus the league mean of
    that season, over whatever weeks are in `weekly`."""
    g = weekly.groupby(["pid", "season"])[["epa", "n"]].sum()
    lg = weekly.groupby("season")[["epa", "n"]].sum()
    lg = lg["epa"] / lg["n"]
    g["rel"] = g["epa"] / g["n"] - lg.reindex(
        g.index.get_level_values("season")).to_numpy()
    return g[["n", "rel"]]


def lag_arrays(rel, pids, seasons, lookback):
    """Dropbacks and relative EPA 1..lookback seasons before each target
    season. Only strictly earlier seasons are ever looked up."""
    N, Z = [], []
    for lag in range(1, lookback + 1):
        ix = pd.MultiIndex.from_arrays(
            [list(pids), [int(s) - lag for s in seasons]])
        h = rel.reindex(ix)
        N.append(h["n"].fillna(0).to_numpy(float))
        Z.append(h["rel"].fillna(0).to_numpy(float))
    return np.array(N), np.array(Z)


def history_features(N, Z, decay, k):
    """-> (effective dropbacks W, shrunk relative EPA, thinness)."""
    w = N * (decay ** np.arange(len(N)))[:, None]
    W = w.sum(axis=0)
    return W, (w * Z).sum(axis=0) / (W + k), k / (W + k)


def project(N, Z, proj_spec):
    """-> (projection, effective dropbacks, thinness)."""
    c = proj_spec["coef"]
    W, rel, thin = history_features(N, Z, proj_spec["decay"],
                                    proj_spec["shrink_k"])
    return (c["intercept"] + c["history"] * rel
            + c["thin_history"] * thin), W, thin


def half_width(thin, interval_spec):
    """Interval half width; wider for passers with less history."""
    return interval_spec["q"] * (interval_spec["base"]
                                 + interval_spec["thin"] * np.asarray(thin))


def blend(n, to_date, prior, prior_k):
    """-> (rest-of-season estimate, share of the season-to-date gap kept)."""
    keep = n / (n + prior_k)
    return prior + keep * (to_date - prior), keep


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------

def _num(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _by_week(table, week):
    v = table.get(str(int(week)))
    return None if v is None else float(v)


def _history_rows(N, Z, i, season):
    return [{"season": int(season - lag - 1), "dropbacks": int(N[lag, i]),
             "rel_epa": _num(Z[lag, i])}
            for lag in range(len(N)) if N[lag, i] > 0]


def _level(W, spec):
    if W <= 0:
        return "none"
    return ("established" if W >= spec["display"]["established_dropbacks"]
            else "thin")


def build_projections(dropbacks_df, id_to_name, spec):
    """Score the payload. `dropbacks_df` is the `dropbacks` frame returned by
    build_dashboard_data.load_passes. Returns a JSON-serialisable dict."""
    p, disp = spec["projection"], spec["display"]
    meta = {
        "spec_version": spec["version"],
        "unit": "EPA per dropback relative to league average",
        "interval_coverage": spec["interval"]["coverage"],
        "min_target_dropbacks": spec["min_target_dropbacks"],
        "latest_season": None, "through_week": None,
        "latest_season_complete": None, "projection_season": None,
        "league_epa_db": None, "last_validated_week": None,
    }
    out = {"meta": meta, "no_history_default": None,
           "projections": [], "did_not_play_latest": [], "meter": []}

    weekly = weekly_table(dropbacks_df)
    look = p["lookback"]
    p0, _, t0 = project(np.zeros((look, 1)), np.zeros((look, 1)), p)
    hw0 = half_width(t0, spec["interval"])
    out["no_history_default"] = {"proj": _num(p0[0]),
                                 "lo": _num(p0[0] - hw0[0]),
                                 "hi": _num(p0[0] + hw0[0])}
    if weekly.empty:
        return out

    latest = int(weekly["season"].max())
    cur = weekly[weekly["season"] == latest]
    week = int(cur["week"].max())
    m = spec["meter"]
    meta.update({
        "latest_season": latest, "through_week": week,
        "latest_season_complete": week >= (18 if latest >= 2021 else 17),
        "projection_season": latest + 1,
        "league_epa_db": _num(cur["epa"].sum() / cur["n"].sum()),
        "last_validated_week": m["last_validated_week"],
    })
    rel = relative_epa(weekly)

    # --- next season -------------------------------------------------------
    recent = rel[rel.index.get_level_values("season") > latest - look]
    tot = recent.groupby("pid")["n"].sum()
    pids = sorted(tot[tot >= disp["min_history_dropbacks"]].index)
    N, Z = lag_arrays(rel, pids, [latest + 1] * len(pids), look)
    proj, W, thin = project(N, Z, p)
    hw = half_width(thin, spec["interval"])
    for i, pid in enumerate(pids):
        row = {
            "id": pid, "name": id_to_name.get(pid, pid),
            "proj": _num(proj[i]),
            "lo": _num(proj[i] - hw[i]), "hi": _num(proj[i] + hw[i]),
            "last_season": _num(Z[0, i]) if N[0, i] > 0 else None,
            "history_level": _level(W[i], spec),
            "effective_dropbacks": _num(W[i], 1),
            "history": _history_rows(N, Z, i, latest + 1),
        }
        out["projections" if N[0, i] > 0
            else "did_not_play_latest"].append(row)
    for key in ("projections", "did_not_play_latest"):
        out[key].sort(key=lambda r: -r["proj"])

    # --- is it real? -------------------------------------------------------
    now = rel.xs(latest, level="season")
    now = now[now["n"] >= disp["min_meter_dropbacks_per_week"] * week]
    if now.empty:
        return out
    N, Z = lag_arrays(rel, now.index, [latest] * len(now), look)
    prior, W, _ = project(N, Z, p)
    n, z = now["n"].to_numpy(float), now["rel"].to_numpy(float)
    est, keep = blend(n, z, prior, m["prior_k"])
    usual = _by_week(m["usual_gap_by_week"], week)
    hwk = _by_week(m["half_width_by_week"], week)
    for i, pid in enumerate(now.index):
        gap = z[i] - prior[i]
        verdict = ("in_line" if usual is None or abs(gap) <= usual
                   else "above_track_record" if gap > 0
                   else "below_track_record")
        out["meter"].append({
            "id": pid, "name": id_to_name.get(pid, pid),
            "dropbacks": int(n[i]), "to_date": _num(z[i]),
            "prior": _num(prior[i]), "estimate": _num(est[i]),
            "lo": None if hwk is None else _num(est[i] - hwk),
            "hi": None if hwk is None else _num(est[i] + hwk),
            "gap": _num(gap), "share_kept": _num(keep[i]),
            "verdict": verdict, "history_level": _level(W[i], spec),
        })
    out["meter"].sort(key=lambda r: -r["estimate"])
    return out
