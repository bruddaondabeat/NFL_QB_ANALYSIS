#!/usr/bin/env python3
"""Audit of the style and pressure profiles in pipeline/style_pressure.py.

Questions:
  1. Definitions. What exactly do the PFR rates divide by, and are sacks
     inside the pressure count?
  2. Coverage. Which qualified QB-seasons does each feed reach?
  3. Stability. Year-over-year r for every metric, with a 95% interval from
     resampling quarterbacks, split by whether the QB changed teams.
  4. Comps. Do they find the same quarterback's adjacent season more often
     than chance, than the passing-results features behind the archetypes,
     and does the resemblance to a *different* quarterback last a year?

Measures the same table the pipeline ships (style_pressure.season_table).

Usage:
  python research/style_pressure_audit.py                  # downloads
  python research/style_pressure_audit.py --cache DIR      # pbp, ngs, pfradv
                                                           # and players parquet
Writes research/style_pressure_findings.md.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "pipeline"))
import style_pressure as sp  # noqa: E402

OUT = ROOT / "style_pressure_findings.md"
FIRST_SEASON = 2019          # production window
PROTOTYPE_R = {"designed_run_share": .89, "scramble_rate": .78,
               "time_to_throw": .66, "adot": .45, "aggressiveness": .45,
               "yac_share": .44, "pressure_rate": .48,
               "pressure_to_sack": .36, "bad_throw_rate": .47,
               "drop_rate": .03}
RESULTS = ["cmp_pct", "ypa", "td_rate", "int_rate"]   # archetype inputs
PBP_COLS = ["play_id", "season", "season_type", "week", "play_type",
            "passer_player_id", "passer_player_name", "rusher_player_id",
            "complete_pass", "passing_yards", "pass_touchdown", "interception",
            "down", "qb_epa", "two_point_attempt", "sack", "pass", "rush", "wp",
            "qb_spike", "qb_kneel", "air_yards", "posteam", "qb_scramble"]


def load(cache, years):
    if cache:
        d = Path(cache)
        pbp = pd.read_parquet(d / "pbp.parquet", columns=PBP_COLS)
        return pbp[pbp["season"].isin(years)], {
            "ngs": pd.read_parquet(d / "ngs.parquet"),
            "pfr": pd.read_parquet(d / "pfradv.parquet"),
            "players": pd.read_parquet(d / "players.parquet")}
    import nflreadpy as nfl
    pbp = pd.concat([nfl.load_pbp([y]).select(PBP_COLS).to_pandas()
                     for y in years], ignore_index=True)
    return pbp, sp.fetch_style_sources(years)


def frames(plays):
    """The same three frames as build_dashboard_data.load_passes."""
    passing = plays[plays["play_type"].isin(["pass", "qb_spike"])
                    & plays["passer_player_id"].notna()
                    & (plays["two_point_attempt"] != 1)]
    action = plays[((plays["pass"] == 1) | (plays["rush"] == 1))
                   & (plays["qb_spike"] != 1) & (plays["qb_kneel"] != 1)].copy()
    action["qb_id"] = action["passer_player_id"].fillna(action["rusher_player_id"])
    return (passing[passing["sack"] != 1],
            passing[passing["play_type"] == "pass"],
            action.dropna(subset=["qb_id", "qb_epa", "wp", "down"]))


def add_audit_columns(t, official, dropbacks, feeds):
    """Results stats, EPA, main team, drop rate and raw PFR columns."""
    o = official[official["season_type"] == "REG"].rename(
        columns={"passer_player_id": "id"})
    g = o.groupby(sp.KEY)
    x = pd.DataFrame({
        "cmp_pct": g["complete_pass"].mean() * 100,
        "ypa": g["passing_yards"].sum() / g.size(),
        "td_rate": g["pass_touchdown"].mean() * 100,
        "int_rate": g["interception"].mean() * 100,
        "team": g["posteam"].agg(lambda s: s.mode().iloc[0])})
    d = dropbacks[dropbacks["season_type"] == "REG"].rename(
        columns={"passer_player_id": "id"})
    x["epa"] = d.groupby(sp.KEY)["qb_epa"].mean()

    ids = feeds["players"].dropna(subset=["pfr_id", "gsis_id"]).set_index(
        "pfr_id")["gsis_id"]
    p = feeds["pfr"].assign(id=feeds["pfr"]["pfr_id"].map(ids))
    p = (p.sort_values("pass_attempts", ascending=False)
         .drop_duplicates(sp.KEY).set_index(sp.KEY))     # combined row is largest
    x["drop_rate"] = p["drops"] / (p["pass_attempts"] - p["throwaways"]
                                   - p["spikes"]) * 100
    x["published_pressure_pct"] = p["pressure_pct"]
    x["published_bad_throw_pct"] = p["bad_throw_pct"]
    return t.merge(x.reset_index(), on=sp.KEY, how="left")


# ---------------------------------------------------------------------------

def definitions(t):
    m = t[t["pressures"].notna()]
    gap = lambda den: (m["pressures"] / den * 100
                       - m["published_pressure_pct"]).abs()
    att, sk, sc = m["attempts"], m["sacks"], m["scrambles"]
    return {
        "n": len(m),
        "attempts within 1": int(((m["pfr_attempts"] - att).abs() <= 1).sum()),
        "sack identity exact": int((m["pfr_sacks"] == sk).sum()),
        "gap att": gap(att).mean(), "gap att+sk": gap(att + sk).mean(),
        "gap att+sk+scr": gap(att + sk + sc).mean(),
        "gap att+sk+scr max": gap(att + sk + sc).max(),
        "bad throw gap max": (m["bad_throw_rate"]
                              - m["published_bad_throw_pct"]).abs().max(),
    }


def next_season(t):
    b = t.assign(season=t["season"] - 1)
    return t.merge(b, on=sp.KEY, suffixes=("", "_next"))


def stability(t, metrics, reps=1000, seed=0):
    j = next_season(t)
    rng = np.random.default_rng(seed)
    rows = []
    for m in metrics:
        d = j[["id", m, m + "_next", "team", "team_next"]].dropna()
        x, y = d[m].to_numpy(), d[m + "_next"].to_numpy()
        # resample quarterbacks, not pairs: one QB supplies several pairs
        groups = [np.flatnonzero(d["id"].to_numpy() == q) for q in d["id"].unique()]
        boot = []
        for _ in range(reps):
            ix = np.concatenate([groups[k] for k in
                                 rng.integers(len(groups), size=len(groups))])
            boot.append(np.corrcoef(x[ix], y[ix])[0, 1])
        moved = (d["team"] != d["team_next"]).to_numpy()
        rows.append({
            "metric": m, "n": len(d), "r": np.corrcoef(x, y)[0, 1],
            "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
            "rho": d[m].corr(d[m + "_next"], method="spearman"),
            "r_same": np.corrcoef(x[~moved], y[~moved])[0, 1],
            "r_moved": np.corrcoef(x[moved], y[moved])[0, 1],
            "n_moved": int(moved.sum()),
            "epa": t[m].corr(t["epa"])})
    return pd.DataFrame(rows)


def split_half(official, dropbacks, action, t):
    """Odd vs even weeks inside one season, play-by-play metrics only."""
    halves = [sp.season_table(*[f[f["week"] % 2 == k]
                                for f in (official, dropbacks, action)],
                              min_attempts=1).set_index(sp.KEY) for k in (0, 1)]
    keys = pd.MultiIndex.from_frame(t[sp.KEY])
    a, b = (h.reindex(keys) for h in halves)
    return {m: a[m].corr(b[m]) for m in
            ["designed_run_share", "scramble_rate", "adot", "yac_share",
             "sack_rate"]}


def retrieval(t, d):
    """For each (QB-season, his adjacent season): how many OTHER quarterbacks'
    seasons are closer. His remaining seasons are left out of the race."""
    ids, sea, team = (t[c].to_numpy() for c in ("id", "season", "team"))
    rows = []
    for i in range(len(t)):
        others = d[i][(ids != ids[i]) & ~np.isnan(d[i])]
        for k in np.flatnonzero((ids == ids[i]) & (np.abs(sea - sea[i]) == 1)):
            if np.isnan(d[i, k]):
                continue
            rows.append({"id": ids[i], "closer": int((others < d[i, k]).sum()),
                         "n": len(others), "moved": team[i] != team[k]})
    return pd.DataFrame(rows)


def retrieval_summary(r):
    return {"n": len(r), "hit1": (r["closer"] < 1).mean(),
            "hit5": (r["closer"] < 5).mean(),
            "chance5": (5 / (r["n"] + 1)).mean(),
            "median": (r["closer"] / r["n"]).median()}


def plain_z(t, cols):
    g = t[cols].groupby(t["season"])
    return (t[cols] - g.transform("mean")) / g.transform("std")


def plain_distance(z):
    x = z.to_numpy(float)
    return np.sqrt(((x[:, None] - x[None]) ** 2).mean(axis=2))


def crossfit_retrieval(t, z, folds=5, seed=0):
    """Re-estimate the weights without the quarterbacks being scored, to check
    the shipped weights are not just fitted to this validation."""
    qbs = np.random.default_rng(seed).permutation(t["id"].unique())
    parts = []
    for f in range(folds):
        held = set(qbs[f::folds])
        zt = pd.concat([t[sp.KEY], z], axis=1)
        j = next_season(zt[~zt["id"].isin(held)])
        w = [max(j[c].corr(j[c + "_next"]), 0) for c in z.columns]
        r = retrieval(t, sp.style_distances(z, w))
        parts.append(r[r["id"].isin(held)])
    return pd.concat(parts)


def comps_last(t, z):
    """Displayed comps are other quarterbacks. Is a comp pair still alike one
    season later? Distance of both QBs' next seasons over the same-season-pair
    average for everyone, and the same ratio for EPA."""
    d = sp.style_distances(z)
    pos = {k: i for i, k in enumerate(zip(t["id"], t["season"]))}
    nxt = [pos.get((q, s + 1)) for q, s in zip(t["id"], t["season"])]
    ids, epa = t["id"].to_numpy(), t["epa"].to_numpy()
    now, later, gap = [], [], []
    for i, comps in enumerate(sp.find_comps(t)):
        for j, dist, _ in comps:
            now.append(dist)
            gap.append(abs(epa[i] - epa[j]))
            if nxt[i] is not None and nxt[j] is not None:
                later.append(d[nxt[i], nxt[j]])
    other = ids[:, None] != ids[None, :]
    has = np.array([n for n in nxt if n is not None])
    sub = np.ix_(has, has)
    return {"now": np.mean(now) / np.nanmean(d[other]),
            "later": np.mean(later) / np.nanmean(d[sub][other[sub]]),
            "n_later": len(later),
            "epa": np.mean(gap) / np.abs(epa[:, None] - epa[None, :])[other].mean()}


def style_explains_epa(t, z, folds=5, seed=0):
    """Out-of-sample R2 of EPA/dropback on all six style metrics together,
    holding out whole quarterbacks."""
    qbs = np.random.default_rng(seed).permutation(t["id"].unique())
    x = np.column_stack([np.ones(len(z)), z.to_numpy(float)])
    y = t["epa"].to_numpy()
    pred, base = np.zeros(len(y)), np.zeros(len(y))
    for f in range(folds):
        held = t["id"].isin(set(qbs[f::folds])).to_numpy()
        pred[held] = x[held] @ np.linalg.lstsq(x[~held], y[~held], rcond=None)[0]
        base[held] = y[~held].mean()
    return 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum()


# ---------------------------------------------------------------------------

def summary(st, shipped, archetype, last, r2):
    """Headline findings, filled from this run's numbers."""
    m = st.set_index("metric")
    r = lambda k, c="r": f"{m.loc[k, c]:.2f}"
    s, a = retrieval_summary(shipped), retrieval_summary(archetype)
    moved = retrieval_summary(shipped[shipped["moved"]])
    inside = all(m.loc[k, "lo"] <= PROTOTYPE_R[k] <= m.loc[k, "hi"]
                 for k in ("adot", "aggressiveness", "bad_throw_rate"))
    return [
        "## What to take from this", "",
        f"- **Style is real and separate from quality.** Running style is very "
        f"stable (designed runs {r('designed_run_share')}, scrambling "
        f"{r('scramble_rate')}), time to throw is solid "
        f"({r('time_to_throw')}). All six style metrics together explain "
        f"{max(r2, 0):.0%} of EPA per dropback out of sample.",
        f"- **Three passing-style sliders are only moderately stable:** depth "
        f"of target {r('adot')}, tight-window throws {r('aggressiveness')}, "
        f"YAC share {r('yac_share')}. Treat them as what he did that season.",
        f"- **Weaker than the prototype claimed in the "
        f"{FIRST_SEASON}-on window:** depth of target (.45 → "
        f"{r('adot')}), tight-window throws (.45 → {r('aggressiveness')}), bad "
        f"throws (.47 → {r('bad_throw_rate')}). "
        + ("The earlier figures all sit inside the 95% intervals below, so "
           "the differences are within sampling error. " if inside else
           "At least one earlier figure is outside its 95% interval. ")
        + f"Designed runs ({r('designed_run_share')}) lean on a few "
        f"extreme runners; by rank it is {r('designed_run_share', 'rho')}.",
        f"- **Some style belongs to the offense.** For QBs who changed teams, "
        f"time to throw falls to {r('time_to_throw', 'r_moved')}, tight-window "
        f"throws to {r('aggressiveness', 'r_moved')} and YAC share to "
        f"{r('yac_share', 'r_moved')}. Only {m['n_moved'].iloc[0]} such pairs, "
        f"so read those loosely.",
        f"- **Pressure metrics are moderate traits** (pressure rate "
        f"{r('pressure_rate')}, sack rate {r('sack_rate')}, bad throws "
        f"{r('bad_throw_rate')}, pressure-to-sack {r('pressure_to_sack')}) and "
        f"all go with lower EPA, so lower is better throughout. Drop rate "
        f"({r('drop_rate')}) is noise and is left out.",
        f"- **Comps beat chance clearly but are not a fingerprint.** A QB's "
        f"own adjacent season lands in his top five {s['hit5']:.0%} of the time "
        f"against {s['chance5']:.1%} by chance and {a['hit5']:.0%} using the "
        f"archetype inputs. After a team change it is {moved['hit5']:.0%}. "
        f"Most of the signal is in how he runs. Comp pairs drift back towards "
        f"average within a year ({last['now']:.0%} → {last['later']:.0%} of a "
        f"typical gap), so a comp describes one season, not a career path.",
        ""]


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", help="directory of cached parquet files")
    ap.add_argument("--seasons", nargs=2, type=int, default=[2016, 2026])
    args = ap.parse_args()
    years = list(range(args.seasons[0], args.seasons[1] + 1))

    plays, feeds = load(args.cache, years)
    off, db, act = frames(plays)
    full = add_audit_columns(
        sp.season_table(off, db, act, **feeds), off, db, feeds)
    t = full[full["season"] >= FIRST_SEASON].reset_index(drop=True)
    metrics = list(sp.STYLE_METRICS) + list(sp.PRESSURE_METRICS) + ["drop_rate"]

    df = definitions(full)
    st = stability(t, metrics)
    proto = stability(full[full["season"] <= 2025], metrics, reps=1)\
        .set_index("metric")["r"]
    half = split_half(off, db, act, t)
    z = sp.style_space(t)
    zt = pd.concat([t[sp.KEY], z], axis=1)
    jz = next_season(zt)
    fitted = {c: jz[c].corr(jz[c + "_next"]) for c in z}

    shipped = retrieval(t, sp.style_distances(z))
    variants = [
        ("Shipped (stability-weighted)", shipped),
        ("Weights re-estimated without the scored QBs", crossfit_retrieval(t, z)),
        ("All six metrics weighted equally",
         retrieval(t, sp.style_distances(z, [1] * 6))),
        ("Two running metrics only",
         retrieval(t, plain_distance(z[["designed_run_share", "scramble_rate"]]))),
        ("Four passing-style metrics only", retrieval(t, plain_distance(
            z[["time_to_throw", "adot", "aggressiveness", "yac_share"]]))),
        ("Without Next Gen Stats (four metrics)", retrieval(t, plain_distance(
            z[["designed_run_share", "scramble_rate", "adot", "yac_share"]]
            * np.sqrt([.85, .8, .4, .45])))),
        ("Archetype inputs (cmp%, Y/A, TD%, INT%)",
         retrieval(t, plain_distance(plain_z(t, RESULTS)))),
    ]
    last = comps_last(t, z)
    corr = t[list(sp.STYLE_METRICS) + list(sp.PRESSURE_METRICS)].corr()

    L = ["# Style and pressure profiles: stability and comp audit", "",
         f"Generated by `research/style_pressure_audit.py`. Regular season, "
         f"{FIRST_SEASON}–{t['season'].max()} unless stated, passers with at "
         f"least {sp.MIN_PROFILE_ATTEMPTS} attempts in the season "
         f"({len(t)} QB-seasons, {t['id'].nunique()} quarterbacks). "
         f"The latest season is included through week "
         f"{int(plays.loc[(plays['season'] == years[-1]) & (plays['season_type'] == 'REG'), 'week'].max())}.",
         "", *summary(st, shipped, variants[-1][1], last,
                      style_explains_epa(t, z)),
         "## Definitions, checked against the data", "",
         f"Checked on all {df['n']} qualified QB-seasons PFR covers (2018 on).", "",
         f"- **Sacks are inside the pressure count.** Pressures minus hurries "
         f"minus hits equals play-by-play sacks exactly in "
         f"{df['sack identity exact']} of {df['n']}. Pressure-to-sack is "
         f"therefore a true share and cannot exceed 100%.",
         f"- **Pressure rate divides by attempts + sacks + scrambles.** That "
         f"denominator reproduces PFR's published figure to "
         f"{df['gap att+sk+scr']:.2f} points on average (worst "
         f"{df['gap att+sk+scr max']:.2f}); leaving out scrambles misses by "
         f"{df['gap att+sk']:.2f}, attempts alone by {df['gap att']:.2f}.",
         f"- **Bad-throw rate divides by attempts minus throwaways and "
         f"spikes** (worst gap {df['bad throw gap max']:.2f}, i.e. rounding).",
         f"- **Regular season only.** PFR attempts match play-by-play "
         f"regular-season attempts within one in {df['attempts within 1']} of "
         f"{df['n']}.",
         "- **Sack rate** is the official sacks / (attempts + sacks), so it is "
         "not quite pressure rate × pressure-to-sack, whose base adds scrambles.",
         "- **Traded players** have one row per team plus a combined `2TM` row "
         "in PFR. The combined row is used. Next Gen Stats already gives one "
         "row per player.", "", "## Coverage", ""]
    cov = []
    for y, g in full.groupby("season"):
        c = sp._coverage(g)
        fmt = lambda f: (f"{c[f]['qbs']} ({c[f]['attempts_ratio']:.3f})"
                         if c[f]["qbs"] else "none")
        cov.append([y, len(g), fmt("ngs"), fmt("pfr")])
    L += ["QB-seasons covered, with the feed's attempts over play-by-play "
          "attempts in brackets (1.000 means fully up to date).", ""]
    L += table(["Season", "Qualified", "Next Gen Stats", "PFR advanced"], cov)

    L += ["## Year-over-year stability", "",
          "Pearson r for the same QB in consecutive seasons, with a 95% "
          "interval from resampling quarterbacks. ‘Prototype’ is the figure "
          "claimed earlier; ‘repeat’ is this code on the prototype's seasons "
          "(2016–2025). ‘Moved’ is QBs whose main team changed.", ""]
    L += table(
        ["Metric", "Prototype", "Repeat", "r", "95% interval", "Rank r",
         "Same team", "Moved", "Pairs (moved)", "r with EPA/dropback"],
        [[r.metric, PROTOTYPE_R.get(r.metric, "–"), f"{proto[r.metric]:.2f}",
          f"**{r.r:.2f}**", f"{r.lo:.2f} to {r.hi:.2f}", f"{r.rho:.2f}",
          f"{r.r_same:.2f}", f"{r.r_moved:.2f}", f"{r.n} ({r.n_moved})",
          f"{r.epa:+.2f}"] for r in st.itertuples()])
    L += ["Odd weeks against even weeks within one season: "
          + ", ".join(f"{k} {v:.2f}" for k, v in half.items()) + ".", "",
          "Correlations between metrics worth knowing: "
          f"adot and yac_share {corr.loc['adot', 'yac_share']:+.2f}; "
          f"designed_run_share and scramble_rate "
          f"{corr.loc['designed_run_share', 'scramble_rate']:+.2f}; "
          f"time_to_throw and pressure_rate "
          f"{corr.loc['time_to_throw', 'pressure_rate']:+.2f}; "
          f"adot and bad_throw_rate {corr.loc['adot', 'bad_throw_rate']:+.2f}; "
          f"scramble_rate and pressure_to_sack "
          f"{corr.loc['scramble_rate', 'pressure_to_sack']:+.2f}.", "",
          "## Style comps", "",
          "Distance: within-season z-scores (running shares square-rooted "
          "first because they are heavily skewed), weighted by each metric's "
          "stability. Measured stability in that space against the weights "
          "shipped: " + ", ".join(
              f"{c} {fitted[c]:.2f} → {sp.STYLE_METRICS[c]['weight']}"
              for c in z) + ".", "",
          "Test: take a QB-season, and ask where the same quarterback's "
          "adjacent season ranks among all other quarterbacks' seasons in the "
          "window. ‘Top 5’ means at most four are closer. Median rank is the "
          "share of other seasons that are closer (chance is 50%).", ""]
    rows = []
    for name, r in variants:
        s, m = retrieval_summary(r), retrieval_summary(r[r["moved"]])
        rows.append([name, f"{s['hit1']:.0%}", f"{s['hit5']:.0%}",
                     f"{s['median']:.0%}", f"{m['hit5']:.0%}", f"{m['median']:.0%}"])
    s = retrieval_summary(shipped)
    L += table(["Distance", "Top 1", "Top 5", "Median rank",
                "Top 5, moved", "Median rank, moved"],
               rows + [["Chance", f"{s['chance5'] / 5:.1%}",
                        f"{s['chance5']:.1%}", "50%", f"{s['chance5']:.1%}", "50%"]])
    L += [f"{s['n']} directed pairs, {int(shipped['moved'].sum())} of them "
          "across a team change.", "",
          "The comps on display are other quarterbacks, so two more checks:", "",
          f"- Comp pairs sit {last['now']:.0%} as far apart as an average "
          f"pair. One season later the same two quarterbacks are "
          f"{last['later']:.0%} as far apart as an average pair "
          f"({last['n_later']} pairs where both played on).",
          f"- Comp pairs differ in EPA per dropback {last['epa']:.0%} as much "
          "as an average pair. A style comp says next to nothing about "
          "quality.", ""]
    text = "\n".join(L)
    print(text)
    OUT.write_text(text + "\n")
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
