#!/usr/bin/env python3
"""Fit and validate the QB projection and the "is it real?" meter.

The RESEARCH half: picks every constant, measures walk-forward error, and
writes research/metrics/projections_v<N>.json + projections_findings.md.
pipeline/projections.py only loads that spec and scores.

Validation is walk-forward. To predict season T, everything (decay,
shrinkage, model form, coefficients, interval width, meter prior weight) is
chosen using target seasons before T, by leave-one-season-out error inside
that training set. Season T is touched once, to score.

Usage:
  python research/fit_projections.py --pbp pbp.parquet [--players players.parquet]
  python research/fit_projections.py            # downloads 2016-latest
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from projections import (blend, half_width, history_features,  # noqa: E402
                         lag_arrays, relative_epa, weekly_table)

METRICS = ROOT / "research" / "metrics"
FIRST_PBP = 2016
FIRST_TARGET = 2018        # first season used as a training target
FIRST_TEST = 2021
LOOKBACK = 3
MIN_TARGET = 150           # dropbacks for a season to count as a target
COVERAGE = 0.80
DECAYS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
KS = (25, 50, 100, 200, 300, 450, 600, 900, 1300, 2000)
FORMS = ("plain", "thin")  # without / with the thin-history term
PRIOR_KS = (50, 100, 150, 200, 300, 400, 500, 650, 800, 1000, 1300, 1700,
            2200, 3000, 5000)
WEEKS = range(1, 15)
MIN_PER_WEEK = 10          # dropbacks per week so far to be on the meter
MIN_REST = 100             # dropbacks after week k to count as a target
ESTABLISHED = 300          # effective (recency-weighted) dropbacks
BOOT = 2000


def load_dropbacks(path):
    cols = ["season", "week", "season_type", "play_type", "passer_player_id",
            "two_point_attempt", "qb_epa", "sack", "cpoe"]
    if path:
        d = pd.read_parquet(path, columns=cols)
    else:
        import nflreadpy as nfl
        frames = []
        for y in range(FIRST_PBP, nfl.get_current_season() + 1):
            print(f"loading pbp {y} ...", file=sys.stderr, flush=True)
            frames.append(nfl.load_pbp([y]).select(cols).to_pandas())
        d = pd.concat(frames, ignore_index=True)
    # same rule as `dropbacks` in build_dashboard_data.load_passes
    return d[(d["play_type"] == "pass") & d["passer_player_id"].notna()
             & (d["two_point_attempt"] != 1)]


# ---------------------------------------------------------------------------
# Feature A
# ---------------------------------------------------------------------------

def design(T, decay, k, form):
    W, rel, thin = history_features(T["N"], T["Z"], decay, k)
    cols = [np.ones_like(rel), rel] + ([thin] if form == "thin" else [])
    return np.column_stack(cols)


def ols(A, y):
    return np.linalg.lstsq(A, y, rcond=None)[0]


def loso(A, T, tr):
    """Out-of-fold predictions for training rows (NaN elsewhere)."""
    p = np.full(len(T["y"]), np.nan)
    for s in np.unique(T["s"][tr]):
        a, b = tr & (T["s"] != s), tr & (T["s"] == s)
        p[b] = A[b] @ ols(A[a], T["y"][a])
    return p


def select(T, tr, forms=FORMS, decays=DECAYS, ks=KS):
    """(rmse, form, decay, k) with the lowest leave-one-season-out RMSE."""
    best = None
    for form in forms:
        for d in decays:
            for k in ks:
                e = loso(design(T, d, k, form), T, tr)[tr] - T["y"][tr]
                m = float(np.sqrt((e ** 2).mean()))
                if best is None or m < best[0] - 1e-9:
                    best = (m, form, d, k)
    return best


def fit_interval(err, thin, flat=False):
    """80% half width = q * (base + thin*thinness), from out-of-fold errors;
    q carries the usual finite-sample (split-conformal) correction."""
    a = np.abs(err)
    base, slope = (ols(np.column_stack([np.ones_like(thin), thin]), a)
                   if not flat else (a.mean(), 0.0))
    slope = max(slope, 0.0)
    if slope == 0.0:
        base = a.mean()
    r = a / (base + slope * thin)
    lvl = min(1.0, np.ceil((len(r) + 1) * COVERAGE) / len(r))
    return {"q": float(np.quantile(r, lvl, method="higher")),
            "base": float(base), "thin": float(slope)}


def fit_projection(T, tr, forms=FORMS, decays=DECAYS, ks=KS):
    _, form, d, k = select(T, tr, forms, decays, ks)
    A = design(T, d, k, form)
    b = ols(A[tr], T["y"][tr])
    oof = loso(A, T, tr)
    thin = history_features(T["N"], T["Z"], d, k)[2]
    return {"form": form, "decay": d, "k": k, "b": b, "pred": A @ b,
            "oof": oof, "thin": thin,
            "interval": fit_interval(oof[tr] - T["y"][tr], thin[tr]),
            "flat": fit_interval(oof[tr] - T["y"][tr], thin[tr], flat=True)}


def ridge_fit_predict(X, y, tr, groups):
    """Standardised ridge; penalty picked leave-one-season-out in training."""
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
    Q = (X - mu) / sd

    def solve(ix, lam):
        m = y[ix].mean()
        return m, np.linalg.solve(Q[ix].T @ Q[ix] + lam * np.eye(Q.shape[1]),
                                  Q[ix].T @ (y[ix] - m))
    best = None
    for lam in np.logspace(-1, 3, 20):
        e = []
        for s in np.unique(groups[tr]):
            a, b = tr & (groups != s), tr & (groups == s)
            m, w = solve(a, lam)
            e.append(m + Q[b] @ w - y[b])
        sc = (np.concatenate(e) ** 2).mean()
        if best is None or sc < best[0]:
            best = (sc, lam)
    m, w = solve(tr, best[1])
    return m + Q @ w


def rich_features(dropbacks, T, players_path):
    """Extra columns for the 'does more complexity help?' check."""
    d = dropbacks[dropbacks["season_type"] == "REG"]
    cols = []
    for stat in ("qb_epa", "cpoe", "sack"):
        g = weekly_table(d.assign(qb_epa=d[stat].astype(float)))
        N, Z = lag_arrays(relative_epa(g), T["pid"], T["s"], LOOKBACK)
        _, r, thin = history_features(N, Z, 0.6, 300)
        cols.append(r)
    cols.append(thin)
    if players_path:
        pl = pd.read_parquet(players_path, columns=["gsis_id", "birth_date"])
        by = pd.to_datetime(pl.dropna(subset=["gsis_id"])
                            .drop_duplicates("gsis_id")
                            .set_index("gsis_id")["birth_date"]).dt.year
        age = T["s"] - by.reindex(T["pid"]).to_numpy(float)
        age = np.where(np.isfinite(age), age, np.nanmean(age))
        cols += [age, np.maximum(age - 34, 0)]
    return np.column_stack(cols)


def score(pred, y):
    e = pred - y
    return {"mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "r": float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 else None,
            "bias": float(e.mean())}


def boot_mae_diff(a, b, y, pid, seed=0):
    """95% CI for MAE(a) - MAE(b), resampling quarterbacks, not rows."""
    d = np.abs(a - y) - np.abs(b - y)
    codes = pd.factorize(pid)[0]
    num, cnt = np.bincount(codes, d), np.bincount(codes)
    ix = np.random.default_rng(seed).integers(0, len(cnt), (BOOT, len(cnt)))
    v = num[ix].sum(1) / cnt[ix].sum(1)
    return [float(d.mean())] + [float(x) for x in np.quantile(v, [.025, .975])]


# ---------------------------------------------------------------------------
# Feature B
# ---------------------------------------------------------------------------

def meter_rows(weekly):
    """One row per (QB, season, week k). To-date numbers use weeks <= k only,
    including the league mean; the target uses weeks > k only."""
    out = []
    w = weekly[weekly["season"] >= FIRST_TARGET]
    for k in WEEKS:
        a = relative_epa(w[w["week"] <= k])
        b = relative_epa(w[w["week"] > k])
        j = a.join(b, lsuffix="_a", rsuffix="_b").reset_index()
        out.append(j[j["n_a"] >= MIN_PER_WEEK * k].assign(k=k))
    return pd.concat(out, ignore_index=True)


def best_prior_k(d, prior, ks=PRIOR_KS):
    e = [((blend(d["n_a"], d["rel_a"], prior, K)[0] - d["rel_b"]) ** 2).mean()
         for K in ks]
    return ks[int(np.argmin(e))]


def near(d, k):
    return (d["k"] - k).abs() <= 1


def week_quantiles(d, err):
    """80% absolute-error quantile by week, pooled with neighbouring weeks."""
    return {k: float(np.quantile(np.abs(err)[near(d, k)], COVERAGE))
            for k in WEEKS}


def add_prior(rows, rel, fit, T, tr):
    """Preseason projection for each meter row. Rows that are also training
    targets for feature A get their out-of-fold value, so the prior weight is
    not tuned on priors that have already seen the answer."""
    N, Z = lag_arrays(rel, rows["pid"], rows["season"], LOOKBACK)
    _, r, thin = history_features(N, Z, fit["decay"], fit["k"])
    b = fit["b"]
    p = b[0] + b[1] * r + (b[2] * thin if len(b) > 2 else 0)
    oof = pd.Series(fit["oof"][tr], index=pd.MultiIndex.from_arrays(
        [T["pid"][tr], T["s"][tr]]))
    o = oof.reindex(pd.MultiIndex.from_frame(rows[["pid", "season"]]))
    return np.where(o.notna(), o, p)


# ---------------------------------------------------------------------------

def rnd(o, nd=4):
    if isinstance(o, dict):
        return {str(k): rnd(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(v, nd) for v in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), nd)
    return int(o) if isinstance(o, np.integer) else o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbp", help="cached play-by-play parquet")
    ap.add_argument("--players", help="cached players parquet (ages)")
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()

    dropbacks = load_dropbacks(args.pbp)
    weekly = weekly_table(dropbacks)
    rel = relative_epa(weekly)
    last = int(weekly["season"].max())
    last_week = int(weekly.loc[weekly["season"] == last, "week"].max())
    tests = range(FIRST_TEST, last + 1)

    t = rel[(rel["n"] >= MIN_TARGET)
            & (rel.index.get_level_values("season") >= FIRST_TARGET)
            ].reset_index()
    N, Z = lag_arrays(rel, t["pid"], t["season"], LOOKBACK)
    T = {"pid": t["pid"].to_numpy(), "s": t["season"].to_numpy(),
         "y": t["rel"].to_numpy(), "N": N, "Z": Z}
    y, s = T["y"], T["s"]
    hist, starter = N.sum(0) > 0, N[0] >= MIN_TARGET
    X = rich_features(dropbacks, T, args.players)

    # --- feature A walk-forward -------------------------------------------
    names = ("model", "plain", "fixed", "last", "last_regressed", "mean",
             "ridge")
    P = {k: np.full(len(y), np.nan) for k in names}
    P["last"] = np.where(N[0] > 0, Z[0], np.nan)
    hw, hw_flat, thin = (np.full(len(y), np.nan) for _ in range(3))
    folds, fits = {}, {}
    for yr in tests:
        tr, te = s < yr, s == yr
        f = fits[yr] = fit_projection(T, tr)
        P["model"][te] = f["pred"][te]
        thin[te] = f["thin"][te]
        hw[te] = half_width(f["thin"], f["interval"])[te]
        hw_flat[te] = half_width(f["thin"], f["flat"])[te]
        folds[yr] = {"form": f["form"], "decay": f["decay"], "shrink_k": f["k"]}
        th = tr & hist            # plain form is fitted on QBs with history
        P["plain"][te] = fit_projection(T, th, ("plain",))["pred"][te]
        P["fixed"][te] = fit_projection(T, th, ("plain",), (0.6,),
                                        (300,))["pred"][te]
        b = np.polyfit(Z[0][tr & starter], y[tr & starter], 1)
        P["last_regressed"][te] = np.polyval(b, Z[0][te])
        P["mean"][te] = y[tr].mean()
        P["ridge"][te] = ridge_fit_predict(X, y, tr, s)[te]

    test = s >= FIRST_TEST
    groups = {"starters_last_year": test & starter,
              "some_history": test & hist & ~starter,
              "no_history": test & ~hist, "all": test}
    A = {}
    for g, m in groups.items():
        use = [k for k in names if g == "starters_last_year" or (
            k in ("model", "mean", "ridge")
            or (k in ("plain", "fixed") and g == "some_history"))]
        A[g] = {"n": int(m.sum()),
                **{k: score(P[k][m], y[m]) for k in use},
                "coverage": float((np.abs(P["model"] - y) <= hw)[m].mean()),
                "coverage_flat": float((np.abs(P["model"] - y) <= hw_flat)[m].mean()),
                "mean_half_width": float(hw[m].mean())}
    st = groups["starters_last_year"]
    ci = {f"vs_{k}": boot_mae_diff(P["model"][st], P[k][st], y[st], T["pid"][st])
          for k in ("last", "mean", "last_regressed", "plain", "fixed", "ridge")}
    al = groups["all"]
    ci["all_vs_mean"] = boot_mae_diff(P["model"][al], P["mean"][al], y[al],
                                      T["pid"][al])
    by_season = {yr: {"n": int((st & (s == yr)).sum()),
                      **{k: score(P[k][st & (s == yr)], y[st & (s == yr)])["mae"]
                         for k in ("model", "last", "last_regressed", "mean")},
                      "coverage_all": float((np.abs(P["model"] - y) <= hw)
                                            [s == yr].mean())}
                 for yr in tests}
    play_sd = float(dropbacks["qb_epa"].std())
    noise_mae = float((play_sd / np.sqrt(t["n"].to_numpy()[st])).mean()
                      * np.sqrt(2 / np.pi))

    # how well does it RANK quarterbacks, by how much history they have?
    W = history_features(N, Z, 0.4, 1)[0]
    by_history = {}
    for g, m in {"established": test & (W >= ESTABLISHED),
                 "thin": test & (W < ESTABLISHED) & hist}.items():
        by_history[g] = {"n": int(m.sum()), **score(P["model"][m], y[m]),
                         "coverage": float((np.abs(P["model"] - y) <= hw)[m].mean())}

    # --- feature B walk-forward -------------------------------------------
    rows = meter_rows(weekly)
    ok = rows["n_b"] >= MIN_REST
    parts, chosen = [], {}
    for yr in tests:
        f = fits[yr]
        d = rows[ok & (rows["season"] <= yr)].copy()
        d["prior"] = add_prior(d, rel, f, T, s < yr)
        tr, te = d[d["season"] < yr], d[d["season"] == yr].copy()
        pk = best_prior_k(tr, tr["prior"])
        zero = tr["rel_b"].mean()     # shrink-only baseline: no QB history
        zk = best_prior_k(tr, zero)
        wk = {k: best_prior_k(tr[near(tr, k)], tr["prior"][near(tr, k)])
              for k in WEEKS}
        chosen[yr] = {"prior_k": pk, "no_history_k": zk, "by_week": wk}
        te["blend"] = blend(te["n_a"], te["rel_a"], te["prior"], pk)[0]
        te["blend_wk"] = blend(te["n_a"], te["rel_a"], te["prior"],
                               te["k"].map(wk))[0]
        te["shrunk"] = blend(te["n_a"], te["rel_a"], zero, zk)[0]
        q = week_quantiles(tr, blend(tr["n_a"], tr["rel_a"], tr["prior"], pk)[0]
                           - tr["rel_b"])
        te["hw"] = te["k"].map(q)
        te["keep"] = blend(te["n_a"], te["rel_a"], te["prior"], pk)[1]
        parts.append(te)
    M = pd.concat(parts)
    M["hit"] = (M["blend"] - M["rel_b"]).abs() <= M["hw"]
    B = {}
    for k, d in M.groupby("k"):
        v = d["rel_b"].to_numpy()
        B[int(k)] = {"n": len(d), "coverage": float(d["hit"].mean()),
                     **{c: score(d[c].to_numpy(), v) for c in
                        ("rel_a", "prior", "shrunk", "blend", "blend_wk")},
                     "blend_vs_to_date": boot_mae_diff(
                         d["blend"].to_numpy(), d["rel_a"].to_numpy(), v, d["pid"]),
                     "blend_vs_shrunk": boot_mae_diff(
                         d["blend"].to_numpy(), d["shrunk"].to_numpy(), v, d["pid"])}
    gx = M["keep"] * (M["rel_a"] - M["prior"])
    gy = M["rel_b"] - M["prior"]
    slope = {nm: float(np.polyfit(gx[m], gy[m], 1)[0]) for nm, m in
             {"weeks_1_4": M["k"] <= 4, "weeks_5_9": M["k"].between(5, 9),
              "weeks_10_14": M["k"] >= 10}.items()}

    # --- final fit on every season ----------------------------------------
    every = np.ones(len(y), bool)
    f = fit_projection(T, every)
    d = rows.copy()
    d["prior"] = add_prior(d, rel, f, T, every)
    r_ok = d[ok]
    pk = best_prior_k(r_ok, r_ok["prior"])
    hwk = week_quantiles(r_ok, blend(r_ok["n_a"], r_ok["rel_a"], r_ok["prior"],
                                     pk)[0] - r_ok["rel_b"])
    # usual size of the to-date vs prior gap, whether or not he kept playing
    usual = {}
    for k in range(1, 19):
        a = relative_epa(weekly[(weekly["week"] <= k)
                                & (weekly["season"] >= FIRST_TARGET)]).reset_index()
        a = a[a["n"] >= MIN_PER_WEEK * k]
        gap = a["rel"] - add_prior(a, rel, f, T, every)
        usual[k] = float(np.quantile(gap.abs(), COVERAGE))

    b = f["b"]
    spec = rnd({
        "metric": "QB projection + is-it-real meter",
        "version": args.version,
        "fitted": date.today().isoformat(),
        "data_through": {"season": last, "week": last_week},
        "train_target_seasons": sorted(set(int(x) for x in s)),
        "n_qb_seasons": len(y),
        "min_target_dropbacks": MIN_TARGET,
        "projection": {
            "lookback": LOOKBACK, "decay": f["decay"], "shrink_k": f["k"],
            "coef": {"intercept": b[0], "history": b[1],
                     "thin_history": b[2] if len(b) > 2 else 0.0}},
        "interval": {"coverage": COVERAGE, **f["interval"]},
        "meter": {"prior_k": pk, "last_validated_week": max(WEEKS),
                  "half_width_by_week": hwk, "usual_gap_by_week": usual},
        "display": {"min_history_dropbacks": 50,
                    "min_meter_dropbacks_per_week": MIN_PER_WEEK,
                    "established_dropbacks": ESTABLISHED},
        "validation": {
            "method": "walk-forward; all constants chosen leave-one-season-out "
                      "inside the training seasons",
            "test_seasons": list(tests), "target_noise_mae": noise_mae,
            "projection": A, "projection_mae_diff_ci95": ci,
            "projection_by_season": by_season,
            "projection_by_history": by_history, "fold_choices": folds,
            "meter_by_week": B, "meter_fold_choices": chosen,
            "meter_coverage": float(M["hit"].mean()),
            "meter_gap_slope": slope},
    })
    METRICS.mkdir(parents=True, exist_ok=True)
    path = METRICS / f"projections_v{args.version}.json"
    path.write_text(json.dumps(spec, indent=1))
    print(f"wrote {path}", file=sys.stderr)
    report(spec)


def report(spec):
    """Print every measured table as markdown (source for the findings file)."""
    v = spec["validation"]
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
    print(json.dumps({k: spec[k] for k in
                      ("projection", "interval", "meter")}, indent=1))
    print("noise floor MAE", v["target_noise_mae"])
    for g, d in v["projection"].items():
        print(f"\n### {g} n={d['n']} coverage={d['coverage']} "
              f"flat={d['coverage_flat']} hw={d['mean_half_width']}")
        for k, x in d.items():
            if isinstance(x, dict):
                print(f"| {k} | {x['mae']:.4f} | {x['rmse']:.4f} | "
                      f"{f3(x['r'])} | {x['bias']:+.3f} |")
    for k, x in v["projection_mae_diff_ci95"].items():
        print(k, x)
    for k in ("projection_by_season", "projection_by_history", "fold_choices"):
        for yr, x in v[k].items():
            print(yr, x)
    print("\n| wk | n | to-date r/MAE | prior | shrunk | blend | by-week | "
          "cov | vs to-date | vs shrunk |")
    for k, x in v["meter_by_week"].items():
        c = " | ".join(f"{f3(x[m]['r'])} / {x[m]['mae']:.3f}" for m in
                       ("rel_a", "prior", "shrunk", "blend", "blend_wk"))
        print(f"| {k} | {x['n']} | {c} | {x['coverage']:.2f} | "
              f"{x['blend_vs_to_date']} | {x['blend_vs_shrunk']} |")
    for yr, x in v["meter_fold_choices"].items():
        print(yr, x)
    print("meter coverage", v["meter_coverage"], "slopes", v["meter_gap_slope"])


if __name__ == "__main__":
    main()
