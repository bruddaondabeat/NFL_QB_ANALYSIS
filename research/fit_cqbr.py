#!/usr/bin/env python3
"""Fit and validate cQBR, our approximation of ESPN Total QBR.

The weekly pipeline only loads the promoted spec and scores; it never refits.
Feature definitions live in pipeline/cqbr.py.

Two steps:
  1. From single games, learn how ESPN's EPA credit per play depends on what
     happened (ridge regression on ESPN's published game EPA).
  2. From seasons, map that credit plus opponent strength to QBR (logistic).
Both use past ESPN numbers only as training targets.

Validation: every season is predicted from the others (leave-one-season-out),
and again from earlier seasons only. Season anchors are set for each QB from
the OTHER QBs that season. Uncertainty is a bootstrap over QBs. The benchmark
is the old one-input model (v2), refit in the same folds.

Promotion gate: the 95% interval for the change in error against the
benchmark must exclude zero, and error must not exceed the current version's
on today's data by more than 0.05.

Usage:
  python research/fit_cqbr.py             # fit, validate, write a new version
  python research/fit_cqbr.py --promote   # also make it current if it passes
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import cqbr  # noqa: E402

METRICS = ROOT / "research" / "metrics"
TRAIN = range(2016, 2026)
VALIDATE = range(2019, 2026)
HOLDOUT = 2026                 # never trained on; used to choose nothing but
                               # whether the season anchor was needed
RIDGE = 300
MIN_GAME_PLAYS = 15
ESPN = ("https://github.com/nflverse/nflverse-data/releases/download/"
        "espn_data/qbr_{}_level.csv")
FEATS = list(cqbr.FEATURES)


def load():
    import nflreadpy as nfl
    import polars as pl
    players = nfl.load_players().to_pandas()
    qbs = set(players.loc[players["position"] == "QB", "gsis_id"].dropna())
    espn = (players.dropna(subset=["espn_id", "gsis_id"])
            .astype({"espn_id": "int64"}).set_index("espn_id")["gsis_id"])

    def official(level):
        q = pl.read_csv(ESPN.format(level), infer_schema_length=None).to_pandas()
        q = q[(q["season_type"] == "Regular") & (q["season"] >= TRAIN[0])]
        return q.assign(qb_id=pd.to_numeric(q["player_id"], errors="coerce")
                        .map(espn)).dropna(subset=["qb_id"])

    frames = []
    for y in [*TRAIN, HOLDOUT]:
        print(f"loading pbp {y} ...", file=sys.stderr, flush=True)
        frames.append(cqbr.prepare(
            nfl.load_pbp([y]).select(cqbr.PLAY_COLS).to_pandas(), qbs))
    z = pd.concat(frames, ignore_index=True)

    s = official("season")
    s = s[s["qualified"] == True]  # noqa: E712
    seasons = cqbr.aggregate(z, ["qb_id", "season"])
    seasons = seasons[seasons["n"] >= cqbr.MIN_ACTION_PLAYS].merge(
        s[["qb_id", "season", "qbr_total"]], on=["qb_id", "season"])
    plain = z[z["n"] == 1].groupby(["qb_id", "season"])[["wepa", "w"]].sum()
    seasons = seasons.join((plain["wepa"] / plain["w"]).rename("x0"),
                           on=["qb_id", "season"])

    g = official("week").rename(columns={"nflverse_game_id": "gid"})
    g = g[g["qb_plays"] >= MIN_GAME_PLAYS]
    games = cqbr.aggregate(z, ["qb_id", "season", "game_id"]).merge(
        g[["qb_id", "gid", "qb_plays", "epa_total"]],
        left_on=["qb_id", "game_id"], right_on=["qb_id", "gid"])
    return z, seasons, games


def fit(seasons, games):
    y = games["epa_total"] / games["qb_plays"]
    sd = games[FEATS].std()
    credit = Ridge(alpha=RIDGE).fit(games[FEATS] / sd, y,
                                    sample_weight=games["qb_plays"]).coef_ / sd
    x = np.c_[np.ones(len(seasons)), seasons[FEATS] @ credit,
              seasons["opponent"]]
    p = least_squares(lambda b: cqbr.to_score(x @ b) - seasons["qbr_total"],
                      [0.0, 4.0, 0.0]).x
    return {"intercept": float(p[0]), "opponent": float(p[2]),
            "features": {k: float(p[1] * v) for k, v in credit.items()}}


def fit_benchmark(tr):
    return least_squares(lambda b: cqbr.to_score(b[0] + b[1] * tr["x0"])
                         - tr["qbr_total"], [0.0, 3.5]).x


def others_anchor(logit, y):
    """Anchor each QB using everyone else, so no one sees their own QBR."""
    return np.array([cqbr.to_score(logit[i] + cqbr.anchor_offset(
        np.delete(logit, i), np.delete(y, i))) for i in range(len(y))])


def predict(seasons, games, train_for):
    """Out-of-fold scores; train_for(season) -> seasons to train on."""
    out = []
    for s in sorted(seasons["season"].unique()):
        yrs = train_for(s)
        if not yrs:
            continue
        tr, te = seasons[seasons["season"].isin(yrs)], seasons[seasons["season"] == s]
        lg = cqbr.raw_logit(te, fit(tr, games[games["season"].isin(yrs)])).to_numpy()
        b = fit_benchmark(tr)
        out.append(te[["qb_id", "season", "qbr_total"]].assign(
            unanchored=cqbr.to_score(lg),
            cqbr=others_anchor(lg, te["qbr_total"].to_numpy()),
            benchmark=cqbr.to_score(b[0] + b[1] * te["x0"])))
    return pd.concat(out, ignore_index=True)


def summary(p, col="cqbr", reps=4000):
    e = (p[col] - p["qbr_total"]).to_numpy()
    d = np.abs(e) - (p["benchmark"] - p["qbr_total"]).abs().to_numpy()
    idx = list(p.groupby("qb_id").indices.values())
    rng = np.random.default_rng(0)
    draws = [np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
             for _ in range(reps)]
    ci = lambda v: [round(float(q), 2) for q in np.percentile(  # noqa: E731
        [v[i].mean() for i in draws], [2.5, 97.5])]
    return {"n": len(e), "mae": round(float(np.abs(e).mean()), 2),
            "r": round(float(np.corrcoef(p[col], p["qbr_total"])[0, 1]), 3),
            "bias": round(float(e.mean()), 2), "bias_ci95": ci(e),
            "mae_vs_benchmark": round(float(d.mean()), 2),
            "mae_vs_benchmark_ci95": ci(d),
            **{f"within_{t:g}_pct": round(float((np.abs(e) <= t).mean() * 100))
               for t in (.5, 2, 5)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()
    z, seasons, games = load()
    past = seasons[seasons["season"] < HOLDOUT]

    loso = predict(past, games, lambda s: [y for y in TRAIN if y != s]
                   if s in VALIDATE else [])
    forward = predict(past, games, lambda s: [y for y in TRAIN if y < s]
                      if s in VALIDATE else [])
    hold = predict(seasons, games, lambda s: list(TRAIN) if s == HOLDOUT else [])
    val = {"leave_one_season_out": summary(loso),
           "without_anchor": summary(loso, "unanchored"),
           "earlier_seasons_only": summary(forward),
           f"holdout_{HOLDOUT}": summary(hold),
           f"holdout_{HOLDOUT}_without_anchor": summary(hold, "unanchored"),
           "benchmark_mae": summary(loso, "benchmark")["mae"]}
    for k, v in val.items():
        print(k, v)

    coef = fit(past, games[games["season"] < HOLDOUT])
    epa = z[z["season"] < HOLDOUT].groupby("season")["epa"].mean()
    version = max(int(p.stem.split("_v")[1])
                  for p in METRICS.glob("cqbr_v*.json")) + 1
    spec = {
        "metric": "cQBR", "version": version, "fitted": date.today().isoformat(),
        "train_seasons": [TRAIN[0], TRAIN[-1]],
        "n_qb_seasons": len(past), "n_games": int((games["season"] < HOLDOUT).sum()),
        "coef": coef,
        "epa_reference": {int(k): round(float(v), 5) for k, v in epa.items()
                          if k in VALIDATE},
        "validation": {"target": "ESPN Total QBR, qualified QB-seasons", **val},
    }

    def write(path):
        path.write_text(json.dumps(spec, indent=1) + "\n")
        print(f"wrote {path}", file=sys.stderr)

    write(METRICS / f"cqbr_v{version}.json")
    if args.promote:
        main_ = val["leave_one_season_out"]
        cur = json.loads((METRICS / "cqbr_current.json").read_text())
        if "features" in cur["coef"]:
            v = past[past["season"].isin(VALIDATE)]
            inc = pd.concat([pd.Series(others_anchor(
                cqbr.raw_logit(g, cur["coef"]).to_numpy(),
                g["qbr_total"].to_numpy()), g.index)
                for _, g in v.groupby("season")])
            if main_["mae"] > (inc - v["qbr_total"]).abs().mean() + .05:
                sys.exit("PROMOTION BLOCKED: worse than the current version")
        if main_["mae_vs_benchmark_ci95"][1] >= 0:
            sys.exit("PROMOTION BLOCKED: gain over the benchmark is not significant")
        write(METRICS / "cqbr_current.json")


if __name__ == "__main__":
    main()
