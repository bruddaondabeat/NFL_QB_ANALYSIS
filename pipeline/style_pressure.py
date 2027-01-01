#!/usr/bin/env python3
"""Style and pressure profiles per QB-season, plus cross-season style comps.

The window archetypes describe how WELL a quarterback passes. This module
describes HOW he plays (style) and how he copes with pressure, per season:

  style      six percentile sliders. Neither end is good or bad.
  pressure   four rates, all "lower is better" for the quarterback.
  comps      the closest other-QB seasons by style (never his own).

Everything is regular season only, like the trajectory panel.

  fetch_style_sources(seasons)   the only function that uses the network
  build_style_pressure(...)      pure; takes frames, returns plain dicts

Every external feed is optional. A missing feed (None, empty, or lacking the
expected columns) leaves its fields null; nothing raises. Players are joined
on gsis_id, never on name.

Play-by-play columns needed beyond the current PBP_COLS:
  air_yards     average depth of target, YAC share
  qb_scramble   scramble rate, designed-run share

Definitions, metric choice and comp distance are audited in
research/style_pressure_findings.md.
"""

import sys

import numpy as np
import pandas as pd

MIN_PROFILE_ATTEMPTS = 150   # regular-season attempts to get a profile; about
                             # 20 passers reach it by week 5, 29 by week 8
N_COMPS = 5                  # comps listed per QB-season
MIN_COMP_FEATURES = 4        # shared style metrics needed to call two seasons similar

# Style metrics. `weight` is the metric's weight in the comp distance: its
# rounded year-over-year correlation (after the sqrt transform where `sqrt`
# is set), so noisy metrics say less about who resembles whom.
STYLE_METRICS = {
    "designed_run_share": {
        "label": "Designed runs", "unit": "%", "source": "pbp",
        "low": "Rarely a called runner", "high": "Often a called runner",
        "definition": "Non-scramble runs (sneaks included, kneels excluded) "
                      "as a share of his pass, sack and run plays",
        "weight": 0.85, "sqrt": True},
    "scramble_rate": {
        "label": "Scrambling", "unit": "%", "source": "pbp",
        "low": "Stays in the pocket", "high": "Takes off",
        "definition": "Scrambles / (attempts + sacks + scrambles)",
        "weight": 0.80, "sqrt": True},
    "time_to_throw": {
        "label": "Time to throw", "unit": "s", "source": "ngs",
        "low": "Quick release", "high": "Holds the ball",
        "definition": "Average seconds from snap to throw",
        "weight": 0.65, "sqrt": False},
    "adot": {
        "label": "Depth of target", "unit": "yd", "source": "pbp",
        "low": "Short", "high": "Deep",
        "definition": "Average air yards per attempt",
        "weight": 0.40, "sqrt": False},
    "aggressiveness": {
        "label": "Tight-window throws", "unit": "%", "source": "ngs",
        "low": "Throws to open receivers", "high": "Throws into coverage",
        "definition": "Share of attempts with a defender within a yard of "
                      "the receiver at arrival",
        "weight": 0.40, "sqrt": False},
    "yac_share": {
        "label": "YAC share", "unit": "%", "source": "pbp",
        "low": "Yards through the air", "high": "Yards after the catch",
        "definition": "Share of passing yards gained after the catch",
        "weight": 0.45, "sqrt": False},
}

# Pressure metrics. PFR counts a sack as a pressure, so pressure-to-sack is a
# true share. Lower is better for all four.
PRESSURE_METRICS = {
    "pressure_rate": {
        "label": "Pressure rate", "unit": "%", "source": "pfr", "better": "low",
        "definition": "Pressures (hurries + hits + sacks) / "
                      "(attempts + sacks + scrambles)"},
    "pressure_to_sack": {
        "label": "Pressures turned into sacks", "unit": "%", "source": "pfr",
        "better": "low", "definition": "Sacks / pressures"},
    "bad_throw_rate": {
        "label": "Bad throws", "unit": "%", "source": "pfr", "better": "low",
        "definition": "Charted off-target throws / "
                      "(attempts - throwaways - spikes)"},
    "sack_rate": {
        "label": "Sack rate", "unit": "%", "source": "pbp", "better": "low",
        "definition": "Sacks / (attempts + sacks)"},
}

KEY = ["id", "season"]
NGS_COLS = ["player_gsis_id", "season", "season_type", "week", "attempts",
            "avg_time_to_throw", "aggressiveness"]
PFR_COLS = ["pfr_id", "season", "team", "pass_attempts", "throwaways",
            "spikes", "bad_throws", "times_hurried", "times_hit",
            "times_pressured", "pressure_pct"]
PLAYER_COLS = ["gsis_id", "pfr_id", "display_name"]


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def fetch_style_sources(seasons):
    """Download the three external feeds. Returns {"ngs", "pfr", "players"},
    each a pandas frame or None on failure: the weekly cron must not die
    because one optional feed is down."""
    import nflreadpy as nfl

    years = {int(y) for y in seasons}

    def grab(name, load):
        try:
            df = load().to_pandas()
            if "season" in df.columns:
                df = df[df["season"].isin(years)].reset_index(drop=True)
            return df
        except Exception as e:
            print(f"warning: {name} feed unavailable ({e})", file=sys.stderr)
            return None

    # seasons=True loads each all-season file whole. Naming a season that has
    # not kicked off yet raises, which would cost us every earlier season too.
    return {
        "ngs": grab("Next Gen Stats", lambda: nfl.load_nextgen_stats(
            True, stat_type="passing")),
        "pfr": grab("PFR advanced passing", lambda: nfl.load_pfr_advstats(
            True, stat_type="pass", summary_level="season")),
        "players": grab("players", nfl.load_players),
    }


# ---------------------------------------------------------------------------
# Per-feed tables, each indexed by (gsis id, season)
# ---------------------------------------------------------------------------

def _usable(df, cols, name):
    """True when the optional feed can be used; warns when it cannot."""
    if df is None or len(df) == 0:
        print(f"style/pressure: no {name} data, fields left null", file=sys.stderr)
        return False
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"style/pressure: {name} lacks {missing}, fields left null",
              file=sys.stderr)
        return False
    return True


def _no_feed(cols):
    return pd.DataFrame(columns=cols, dtype=float,
                        index=pd.MultiIndex.from_arrays([[], []], names=KEY))


def _ratio(num, den, scale=100.0):
    """num / den * scale, null where the denominator is zero or missing."""
    return num / den.where(den > 0) * scale


def _pbp_table(official, dropbacks, action):
    """Everything play-by-play supplies. Metrics whose column is absent from
    the frames come back null."""
    o = official[official["season_type"] == "REG"].rename(
        columns={"passer_player_id": "id"})
    d = dropbacks[dropbacks["season_type"] == "REG"].rename(
        columns={"passer_player_id": "id"})
    a = action[action["season_type"] == "REG"].rename(columns={"qb_id": "id"})

    t = o.groupby(KEY).agg(attempts=("play_id", "size"))
    t["sacks"] = d.groupby(KEY)["sack"].sum()
    t["sacks"] = t["sacks"].fillna(0)
    t["sack_rate"] = _ratio(t["sacks"], t["attempts"] + t["sacks"])

    if "air_yards" in o.columns:
        t["adot"] = o.groupby(KEY)["air_yards"].mean()
        c = o[o["complete_pass"] == 1].groupby(KEY)[
            ["air_yards", "passing_yards"]].sum()
        t["yac_share"] = _ratio(c["passing_yards"] - c["air_yards"],
                                c["passing_yards"])
    else:
        t["adot"] = t["yac_share"] = np.nan

    if "qb_scramble" in a.columns:
        scr = a["qb_scramble"].fillna(0) == 1
        runs = a["passer_player_id"].isna()      # action credits the rusher
        n = a.assign(scr=scr, designed=runs & ~scr).groupby(KEY).agg(
            plays=("play_id", "size"), scrambles=("scr", "sum"),
            designed=("designed", "sum"))
        t = t.join(n)
        t["scrambles"] = t["scrambles"].fillna(0)
        t["scramble_rate"] = _ratio(
            t["scrambles"], t["attempts"] + t["sacks"] + t["scrambles"])
        t["designed_run_share"] = _ratio(t["designed"], t["plays"])
    else:
        t["scramble_rate"] = t["designed_run_share"] = np.nan
    return t


def _teams(official):
    """{(id, season): [teams in the order he threw for them]}"""
    o = official[official["season_type"] == "REG"]
    if "posteam" not in o.columns:
        return {}
    first = (o.dropna(subset=["posteam"])
             .groupby(["passer_player_id", "season", "posteam"])["week"].min()
             .reset_index().sort_values("week", kind="stable"))
    return {k: list(g["posteam"])
            for k, g in first.groupby(["passer_player_id", "season"])}


def _ngs_table(ngs):
    """Week 0 is the season-to-date row. NGS gives a traded player a single
    row; attempts-weighting keeps this right if it ever splits him by team."""
    cols = ["ngs_attempts", "time_to_throw", "aggressiveness"]
    if not _usable(ngs, NGS_COLS, "Next Gen Stats"):
        return _no_feed(cols)
    n = ngs[(ngs["week"] == 0) & (ngs["season_type"] == "REG")
            & ngs["player_gsis_id"].notna()].rename(
                columns={"player_gsis_id": "id", "attempts": "ngs_attempts",
                         "avg_time_to_throw": "time_to_throw"})
    out = n.groupby(KEY)[["ngs_attempts"]].sum()
    for c in cols[1:]:
        m = n[n[c].notna()]
        w = (m[c] * m["ngs_attempts"]).groupby([m["id"], m["season"]]).sum()
        out[c] = _ratio(w, m.groupby(KEY)["ngs_attempts"].sum(), scale=1.0)
    return out


def _pfr_table(pfr, players):
    """PFR lists a traded player once per team plus a combined "2TM" row.
    Use the combined row, or add the team rows up if it is absent."""
    cols = ["pfr_attempts", "pressures", "pfr_sacks", "pressure_rate",
            "pressure_to_sack", "bad_throw_rate"]
    if not (_usable(pfr, PFR_COLS, "PFR advanced passing")
            and _usable(players, PLAYER_COLS, "player id crosswalk")):
        return _no_feed(cols)
    ids = (players.dropna(subset=["pfr_id", "gsis_id"])
           .drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"])
    p = pfr.assign(id=pfr["pfr_id"].map(ids)).dropna(subset=["id"])
    combined = p["team"].astype(str).str.fullmatch(r"\dTM|TOT")
    has_combined = combined.groupby([p["id"], p["season"]]).transform("any")
    p = p[combined | ~has_combined].copy()

    # pressures = hurries + hits + sacks, so sacks fall out of PFR's own
    # counts. Taking both sides of pressure-to-sack from one feed keeps the
    # rate right when PFR runs a week behind play-by-play.
    p["pfr_sacks"] = p["times_pressured"] - p["times_hurried"] - p["times_hit"]
    p["catchable"] = p["pass_attempts"] - p["throwaways"] - p["spikes"]
    # PFR publishes the percentage but not its denominator; recover it
    p["pfr_dropbacks"] = (p["times_pressured"] / (p["pressure_pct"] / 100)).where(
        p["pressure_pct"] > 0, p["pass_attempts"] + p["pfr_sacks"])
    g = p.groupby(KEY)
    s = g[["pass_attempts", "times_pressured", "pfr_sacks", "bad_throws",
           "catchable", "pfr_dropbacks"]].sum()
    out = pd.DataFrame({
        "pfr_attempts": s["pass_attempts"],
        "pressures": s["times_pressured"],
        "pfr_sacks": s["pfr_sacks"],
        "pressure_rate": _ratio(s["times_pressured"], s["pfr_dropbacks"]),
        "pressure_to_sack": _ratio(s["pfr_sacks"], s["times_pressured"]),
        "bad_throw_rate": _ratio(s["bad_throws"], s["catchable"]),
    })
    return out[cols]


def season_table(official, dropbacks, action, ngs=None, pfr=None,
                 players=None, min_attempts=MIN_PROFILE_ATTEMPTS):
    """One row per qualified QB-season with every raw metric (the research
    audit measures this same table)."""
    t = _pbp_table(official, dropbacks, action)
    t = t[t["attempts"] >= min_attempts]
    t = t.join(_ngs_table(ngs)).join(_pfr_table(pfr, players))
    for c in list(STYLE_METRICS) + list(PRESSURE_METRICS):
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
    return t.reset_index()


# ---------------------------------------------------------------------------
# Percentiles and comps
# ---------------------------------------------------------------------------

def season_percentile(values, season):
    """0-100 rank among that season's qualified passers: 0 is the lowest
    value, 100 the highest, ties share the average."""
    g = values.groupby(season)
    n = g.transform("count")
    return (g.rank() - 1) / (n - 1).where(n > 1) * 100


def style_space(table):
    """Style metrics as within-season z-scores (so league drift does not read
    as style), with the two right-skewed running shares square-rooted first."""
    z = pd.DataFrame(index=table.index)
    for name, m in STYLE_METRICS.items():
        x = np.sqrt(table[name].clip(lower=0)) if m["sqrt"] else table[name]
        g = x.groupby(table["season"])
        sd = g.transform("std")
        z[name] = (x - g.transform("mean")) / sd.where(sd > 0)
    return z


def style_distances(z, weights=None):
    """Pairwise weighted RMS gap in standard deviations. Uses the metrics both
    seasons have; NaN when they share fewer than MIN_COMP_FEATURES."""
    if weights is None:
        weights = [STYLE_METRICS[c]["weight"] for c in z.columns]
    x = z.to_numpy(float)
    have = ~np.isnan(x)
    x = np.where(have, x, 0.0)
    total = np.zeros((len(x), len(x)))
    used = np.zeros_like(total)
    shared = np.zeros_like(total)
    for j, w in enumerate(weights):
        both = have[:, j][:, None] & have[:, j][None, :]
        total += w * both * (x[:, j][:, None] - x[:, j][None, :]) ** 2
        used += w * both
        shared += both
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.sqrt(total / used)
    return np.where(shared >= MIN_COMP_FEATURES, d, np.nan)


def find_comps(table, n_comps=N_COMPS):
    """For each row, [(row position, distance, similarity)] of the nearest
    other-QB seasons, at most one season per comp QB. `similarity` is the
    percentage of all cross-QB pairs in the window that are further apart."""
    d = style_distances(style_space(table))
    ids = table["id"].to_numpy()
    d[ids[:, None] == ids[None, :]] = np.nan     # his own seasons never count
    pairs = np.sort(d[np.triu_indices(len(d), 1)])
    pairs = pairs[~np.isnan(pairs)]
    out = []
    for row in d:
        picked, seen = [], set()
        for j in np.argsort(row, kind="stable"):    # NaN sorts last
            if np.isnan(row[j]) or len(picked) == n_comps:
                break
            if ids[j] in seen:
                continue
            seen.add(ids[j])
            further = len(pairs) - np.searchsorted(pairs, row[j], side="right")
            picked.append((int(j), float(row[j]), further / len(pairs) * 100))
        out.append(picked)
    return out


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------

def _num(v, nd):
    """Rounded float, None for null. nd=None gives an int."""
    return None if pd.isna(v) else round(float(v), nd)


def _coverage(t):
    """Share of the season's qualified passers each feed covers, and how up to
    date it is (its attempts over play-by-play attempts for the same QBs)."""
    def feed(col, metrics):
        has = t[metrics].notna().all(axis=1)
        m = t[t[col].notna()]
        return {"qbs": int(has.sum()),
                "attempts_ratio": _num(m[col].sum() / m["attempts"].sum(), 3)
                if len(m) else None}
    return {"ngs": feed("ngs_attempts", ["time_to_throw", "aggressiveness"]),
            "pfr": feed("pfr_attempts", ["pressure_rate", "pressure_to_sack",
                                         "bad_throw_rate"])}


def build_style_pressure(official, dropbacks, action, ngs=None, pfr=None,
                         players=None, min_attempts=MIN_PROFILE_ATTEMPTS,
                         n_comps=N_COMPS):
    """Pure. Frames are those returned by load_passes plus the optional feeds
    from fetch_style_sources. Returns a JSON-serialisable
    {season(str): {"qualified", "coverage", "qbs": [...]}}; a season in the
    frames with nobody over `min_attempts` gets an empty "qbs" list."""
    t = season_table(official, dropbacks, action, ngs, pfr, players,
                     min_attempts)
    t = t.sort_values(["season", "attempts"], ascending=[True, False],
                      kind="stable").reset_index(drop=True)
    names = {}
    if "passer_player_name" in official.columns:
        names.update(official.dropna(subset=["passer_player_name"])
                     .groupby("passer_player_id")["passer_player_name"].last())
    if players is not None and {"gsis_id", "display_name"} <= set(players.columns):
        p = players.dropna(subset=["gsis_id", "display_name"])
        names.update(zip(p["gsis_id"], p["display_name"]))
    teams = _teams(official)
    pct = {c: season_percentile(t[c], t["season"])
           for c in list(STYLE_METRICS) + list(PRESSURE_METRICS)}
    comps = find_comps(t, n_comps)

    def who(r):
        return {"id": r.id, "name": str(names.get(r.id, r.id)),
                "season": int(r.season), "teams": teams.get((r.id, r.season), [])}

    rows = list(t.itertuples())
    out = {str(int(y)): {"qualified": 0, "coverage": _coverage(t[t["season"] == y]),
                         "qbs": []}
           for y in sorted(official["season"].dropna().unique())}
    for i, r in enumerate(rows):
        style = {c: {"value": _num(getattr(r, c), 2), "pct": _num(pct[c][i], None)}
                 for c in STYLE_METRICS}
        pressure = {}
        for c, m in PRESSURE_METRICS.items():
            v = pct[c][i]
            good = 100 - v if m["better"] == "low" else v
            pressure[c] = {"value": _num(getattr(r, c), 2), "pct": _num(v, None),
                           "good_pct": _num(good, None)}
        block = out[str(int(r.season))]
        block["qualified"] += 1
        block["qbs"].append({
            **who(r), "attempts": int(r.attempts), "sacks": int(r.sacks),
            "pressures": None if pd.isna(r.pressures) else int(r.pressures),
            "style": style, "pressure": pressure,
            "comps": [{**who(rows[j]), "distance": _num(d, 3),
                       "similarity": _num(s, 1)} for j, d, s in comps[i]],
        })
    for y, b in out.items():
        c = b["coverage"]
        print(f"style/pressure {y}: {b['qualified']} QBs, "
              f"NGS {c['ngs']['qbs']}, PFR {c['pfr']['qbs']}", file=sys.stderr)
    return out
