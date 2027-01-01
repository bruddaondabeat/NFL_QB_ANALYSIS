#!/usr/bin/env python3
"""Build the data payload for the QB dashboard (dashboard/index.html).

Two modes:

  --from-exports   Offline. Reshapes the committed tableau_exports/*.csv
                   (2019-2023 baseline; situational splits for 2023 only)
                   into the dashboard payload.

  --live           Pulls play-by-play from nflverse via nflreadpy and
                   recomputes every benchmark for EVERY season in range:
                   per-season situational splits + KPIs, window-pooled
                   KMeans archetypes, and seasonal trajectories. This is
                   what the weekly GitHub Actions cron runs.

Payload schema (v2, season-aware):
  meta                    window, seasons, situational_seasons, latest,
                          latest_week, thresholds
  kpis_window             league rating / elite count over the full window
  kpis_by_season          {season: situational KPIs}
  situational_by_season   {season: [per-QB splits + shrunk rates]}
  archetypes              window-pooled KMeans clusters
  league_avg_by_season    qualified-passer league average rating
  players                 top-N trajectories (rating, EPA by season)

Both modes end by injecting the JSON into dashboard/index.html between the
<script id="qb-data" type="application/json"> ... </script> tags.

Usage:
  python pipeline/build_dashboard_data.py --from-exports
  python pipeline/build_dashboard_data.py --live --seasons 2019 2026
"""

import argparse
import base64
import csv
import io
import json
import re
import sys
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from projections import build_projections, load_spec
from style_pressure import (PRESSURE_METRICS, STYLE_METRICS,
                            build_style_pressure, fetch_style_sources)

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "tableau_exports"
OUT_JSON = ROOT / "dashboard" / "data" / "qb_data.json"
DASHBOARD_HTML = ROOT / "dashboard" / "index.html"

# Benchmark thresholds — hardened after the 2026-08 stability audit
# (see research/stability_findings.md): small samples were allowed to
# headline leaderboards, so floors went up and rate leaderboards carry
# empirical-Bayes shrunk estimates.
MIN_ARCHETYPE_ATTEMPTS = 200   # attempts in the recent-form window to get a tier
MIN_DOWN_ATTEMPTS = 20         # attempts on a given down for the 1st-vs-3rd split
MIN_CLUTCH_ATTEMPTS = 15       # attempts inside the clutch window to be ranked
MIN_FOURTH_ATTEMPTS = 5        # 4th-down attempts to be ranked
SHRINK_K_CLUTCH = 20           # prior strength (pseudo-attempts) for clutch cmp%
SHRINK_K_FOURTH = 15           # prior strength for 4th-down conversion rate
CLUTCH_SECONDS = 120           # last two minutes of the 4th quarter or overtime
CLUTCH_SCORE_BAND = (-8, 7)    # one-score game
TS_TOP_N = 20                  # trajectory panel: top N by window passing yards
MIN_SEASON_ATTEMPTS = 100      # per-season attempts to count toward league avg

# Tiers: recent-form EPA/dropback vs league average, over the season and the
# two before it. Older seasons count less, and small samples are pulled
# toward average by TIER_PRIOR_DB pseudo-dropbacks.
TIER_LOOKBACK = 2              # prior seasons included
TIER_DECAY = 0.6               # weight multiplier per season back
TIER_PRIOR_DB = 300
TIER_CUT = 0.05                # Elite at +CUT, Struggling at -CUT
TIERS = ["Elite Quarterbacks", "The League Core", "Struggling & Backups"]

CQBR_SHIFT_LIMIT = 0.005       # EPA/play move in past seasons that means the
                               # upstream EPA model changed under our spec

PBP_COLS = [
    "play_id", "game_id", "week", "season", "season_type", "play_type",
    "passer_player_id", "passer_player_name", "complete_pass",
    "passing_yards", "pass_touchdown", "interception", "down", "qb_epa",
    "cpoe", "half_seconds_remaining", "score_differential", "first_down",
    "two_point_attempt", "sack",
    "posteam", "home_team", "result",        # game outcome (win impact)
    "ydstogo", "yardline_100", "qtr",        # play-success model features
    "pass", "rush", "rusher_player_id",      # cQBR action plays
    "wp", "qb_spike", "qb_kneel",            # cQBR leverage weighting
    "air_yards", "qb_scramble",              # style profile
]

# every play from Q3 on, to rebuild comebacks and game-winning drives
DRIVE_COLS = ["season", "game_id", "order_sequence", "qtr", "fixed_drive",
              "posteam", "home_team", "away_team", "total_home_score",
              "total_away_score", "result", "td_team", "field_goal_result",
              "play_type", "passer_player_id", "rusher_player_id"]

TEAMS_JSON = ROOT / "dashboard" / "assets" / "teams.json"
RETIRED_LOGOS = {"TEN", "NYJ"}   # rebranded since our logo tiles were drawn

CQBR_SPEC_PATH = ROOT / "research" / "metrics" / "cqbr_current.json"
QBR_OFFICIAL_URL = ("https://github.com/nflverse/nflverse-data/releases/"
                    "download/espn_data/qbr_season_level.csv")


def norm_name(s):
    """Normalize player names for matching across sources."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace(".", "").replace("'", "")
    s = re.sub(r"\s+(jr|sr|ii|iii|iv|v)$", "", s.strip())
    return re.sub(r"\s+", " ", s)


def load_pfr_extras():
    """Official records the pbp can't cleanly reproduce, from the committed
    Pro Football Reference season tables (Raw Data/): ESPN Total QBR,
    4th-quarter comebacks, game-winning drives. Returns
    {season(str): {normalized name: {qbr, fourth_qc, gwd}}}."""
    fields = ["Rk", "Player", "Age", "Team", "Pos", "G", "GS", "QBrec",
              "Cmp", "Att", "Cmp%", "Yds", "TD", "TD%", "Int", "Int%",
              "1D", "Succ%", "Lng", "Y/A", "AY/A", "Y/C", "Y/G", "Rate",
              "QBR", "Sk", "SkYds", "Sk%", "NY/A", "ANY/A", "4QC", "GWD"]
    out = {}
    for path in sorted(ROOT.glob("Raw Data/nfl_passing_*_standard.csv")):
        year = re.search(r"(\d{4})", path.name).group(1)
        lines = path.read_text().splitlines()
        records, cur = [], None
        for ln in lines[1:]:
            if re.match(r"^\d+,", ln):
                if cur is not None:
                    records.append(cur)
                cur = ln
            elif cur is not None:
                cur = cur.rstrip() + " " + ln.lstrip()
        if cur is not None:
            records.append(cur)
        season = {}
        rows = []
        for rec in records:
            f = next(csv.reader(io.StringIO(rec)))
            if len(f) < len(fields):
                continue
            row = dict(zip(fields, f[:len(fields)]))
            for c in ["Att", "QBR", "4QC", "GWD"]:
                row[c] = pd.to_numeric(row[c], errors="coerce")
            if pd.isna(row["Att"]):
                continue
            rows.append(row)
        # multi-team players: keep the combined (max-Att) season line
        for row in sorted(rows, key=lambda r: -r["Att"]):
            k = norm_name(row["Player"])
            if k not in season:
                season[k] = {
                    "qbr": None if pd.isna(row["QBR"]) else float(row["QBR"]),
                    "fourth_qc": 0 if pd.isna(row["4QC"]) else int(row["4QC"]),
                    "gwd": 0 if pd.isna(row["GWD"]) else int(row["GWD"]),
                }
        out[year] = season
        print(f"pfr extras {year}: {len(season)} players", file=sys.stderr)
    return out


def load_contracts():
    """QB contracts from 'NFL Player Salary.txt' (3-line records:
    'Name\\t' / 'Team' / 'Age\\t$Total\\t$Avg\\t$TotalGuar\\t$FullyGuar\\tFA')."""
    path = ROOT / "NFL Player Salary.txt"
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    money = lambda s: float(re.sub(r"[^\d.]", "", s) or 0)
    out, i = [], 0
    while i < len(lines) - 2:
        name, team, data = lines[i], lines[i + 1], lines[i + 2]
        if name.endswith("\t") and "\t" not in team and data.count("\t") >= 4:
            parts = data.split("\t")
            out.append({
                "name": name.strip(),
                "key": norm_name(name),
                "team": team.strip(),
                "age": pd.to_numeric(parts[0], errors="coerce"),
                "total": money(parts[1]),
                "apy": money(parts[2]),
                "guaranteed": money(parts[3]),
                "free_agency": parts[5].strip() if len(parts) > 5 else None,
            })
            i += 3
        else:
            i += 1
    print(f"contracts parsed: {len(out)}", file=sys.stderr)
    return out


def load_live_contracts(season, active_ids):
    """Current QB contracts from nflverse (Over The Cap), $ and joined by
    gsis_id. Falls back to the committed text file if the feed is down.

    A QB released from a big deal usually signs elsewhere for the minimum
    while the old team still pays him, so his new APY understates his cost:
    those rows carry `released_from_apy`.
    """
    import nflreadpy as nfl
    try:
        t = nfl.load_contracts()
        t = t.filter(t["position"] == "QB").select(
            ["player", "team", "gsis_id", "is_active", "year_signed", "years",
             "value", "apy", "guaranteed"]).to_pandas()
        if not t["is_active"].any():
            raise ValueError("no active QB contracts in feed")
    except Exception as e:
        print(f"::warning::live contracts unavailable ({e}); using the "
              "committed 2025 snapshot", file=sys.stderr)
        return load_contracts(), "2025-offseason snapshot"

    t = t[t["gsis_id"].notna() & (t["year_signed"] <= season)]
    out = []
    for pid, g in t.groupby("gsis_id"):
        g = g.sort_values(["is_active", "year_signed", "guaranteed"],
                          ascending=False)
        cur = g.iloc[0]
        # no active deal: keep only QBs who played this season
        if not cur["is_active"] and not (
                pid in active_ids and cur["year_signed"] >= season - 1):
            continue
        prior = g[(g["year_signed"] < cur["year_signed"])
                  & (g["year_signed"] + g["years"] > cur["year_signed"])]
        same_year = g[(g["year_signed"] == cur["year_signed"])
                      & (g["years"] > 1) & (g.index != cur.name)]
        big = max([0.0, *prior["apy"], *same_year["apy"]])
        released = big if big >= 15 and cur["apy"] < big / 2 else None
        out.append({
            "name": cur["player"], "key": norm_name(cur["player"]),
            "id": pid, "team": cur["team"],
            "total": float(cur["value"]) * 1e6,
            "apy": float(cur["apy"]) * 1e6,
            "guaranteed": float(cur["guaranteed"]) * 1e6,
            "signed": int(cur["year_signed"]),
            "released_from_apy": released * 1e6 if released else None,
        })
    print(f"live contracts: {len(out)}", file=sys.stderr)
    return out, f"Over The Cap via nflverse, {date.today().isoformat()}"


def passer_rating(cmp_, att, yds, td, ints):
    """Official NFL passer rating."""
    att = np.asarray(att, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.clip((cmp_ / att - 0.3) * 5, 0, 2.375)
        b = np.clip((yds / att - 3) * 0.25, 0, 2.375)
        c = np.clip(td / att * 20, 0, 2.375)
        d = np.clip(2.375 - ints / att * 25, 0, 2.375)
    return (a + b + c + d) / 6 * 100


def shrink(rate_pct, n, prior_pct, k):
    """Empirical-Bayes: pull a small-sample rate toward the league rate.
    A 12-attempt 80% should not outrank a 40-attempt 65%."""
    bad = lambda v: v is None or (isinstance(v, float) and np.isnan(v))
    if bad(rate_pct) or bad(n) or n <= 0:
        return np.nan
    return (rate_pct / 100 * n + prior_pct / 100 * k) / (n + k) * 100


def round_rec(obj, nd=4):
    if isinstance(obj, dict):
        return {k: round_rec(v, nd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_rec(v, nd) for v in obj]
    if isinstance(obj, float):
        if np.isnan(obj):
            return None
        return round(obj, nd)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return round_rec(float(obj), nd)
    return obj


# ---------------------------------------------------------------------------
# Mode 1: reshape the committed exports (offline baseline)
# ---------------------------------------------------------------------------

def build_from_exports():
    master = pd.read_csv(EXPORTS / "qb_master_analytics_2019_2023.csv")
    arch = pd.read_csv(EXPORTS / "qb_archetypes_2019_2023.csv")
    ts = pd.read_csv(EXPORTS / "qb_time_series_2019_2023.csv")

    names = arch.set_index("player_id")["display_name"].to_dict()
    master["name"] = master["gsis_id"].map(names).fillna(
        master["passer_name"].str.replace(".", ". ", n=1, regex=False)
    )

    archetypes = [
        {
            "name": r.display_name,
            "id": r.player_id,
            "archetype": r.archetype,
            "cmp_pct": r.completion_pct * 100,
            "ypa": r.yards_per_attempt,
            "td_rate": r.td_rate * 100,
            "int_rate": r.int_rate * 100,
            "rating": r.passer_rating,
            "attempts": int(r.attempts),
        }
        for r in arch.itertuples()
    ]

    situational = []
    for r in master.itertuples():
        situational.append({
            "name": r.name,
            "id": r.gsis_id,
            "archetype": r.archetype if isinstance(r.archetype, str) else None,
            "attempts": int(r.attempts),
            "yards": r.passing_yards,
            "tds": int(r.touchdowns),
            "ints": int(r.interceptions),
            "cmp1": r.completion_pct_1,
            "cmp3": r.completion_pct_3,
            "delta": r.cmp_pct_delta,
            "clutch_att": r.clutch_attempts,
            "clutch_cmp_pct": r.clutch_cmp_pct,
            "clutch_ypa": r.clutch_ypa,
            "clutch_tds": r.clutch_tds,
            "clutch_ints": r.clutch_ints,
            "fourth_att": r.fourth_down_attempts,
            "fourth_conv": r.fourth_down_conversions,
            "fourth_rate": r.fourth_down_conversion_rate,
        })

    league_by_season = (
        ts[ts["attempts"] >= MIN_SEASON_ATTEMPTS]
        .groupby("season")["passer_rating"].mean()
    )
    players = []
    for name, g in ts.sort_values("season").groupby("display_name"):
        players.append({
            "name": name,
            "id": g["player_id"].iloc[0],
            "seasons": [
                {
                    "season": int(r.season),
                    "rating": r.passer_rating,
                    "epa": r.passing_epa,
                    "yards": r.passing_yards,
                    "tds": int(r.passing_tds),
                    "ints": int(r.interceptions),
                    "games": int(r.games),
                }
                for r in g.itertuples()
            ],
        })

    # exports carry situational splits for the 2023 season only
    extras23 = load_pfr_extras().get("2023", {})
    for row in situational:
        ex = extras23.get(norm_name(row["name"]), {})
        row["qbr"] = ex.get("qbr")
        row["fourth_qc"] = ex.get("fourth_qc")
        row["gwd"] = ex.get("gwd")
        row["fourth_conv_wins"] = np.nan
    return assemble(archetypes, {"2023": situational}, players,
                    league_by_season, window="2019–2023", live=False,
                    latest=2023, latest_week=None,
                    contracts=load_contracts(), play_model=None, cqbr=None)


# ---------------------------------------------------------------------------
# Mode 2: live nflverse pull via nflreadpy (weekly cron)
# ---------------------------------------------------------------------------

def load_passes(years):
    """Passing plays for all seasons, one season at a time, slimmed to the
    columns we use — keeps memory flat regardless of window size.

    Returns (official, dropbacks, action, late):
      official   the reverse-engineered official-attempt rule, validated
                 100% against PFR season tables 2021-2024 (see
                 research/reconciliation_report.md): play_type in
                 {pass, qb_spike} with a credited passer, EXCLUDING
                 two-point conversion plays and sacks. All counting
                 stats (cmp%, yards, TD, INT, rating) use this frame.
      dropbacks  pass plays incl. sacks, excl. two-point plays — the
                 conventional base for EPA/dropback and CPOE.
      action     QB action plays for cQBR: pass or rush credited to the
                 passer (else rusher), excluding spikes and kneels, with
                 EPA and win probability present.
      late       every regular-season play from the 3rd quarter on, for
                 comebacks and game-winning drives.
    """
    import nflreadpy as nfl
    import polars as pl

    frames, late = [], []
    for y in years:
        print(f"loading pbp {y} ...", file=sys.stderr, flush=True)
        raw = nfl.load_pbp([y])
        late.append(raw.filter((pl.col("season_type") == "REG")
                               & (pl.col("qtr") >= 3))
                    .select(DRIVE_COLS).to_pandas())
        df = (
            raw.filter((pl.col("play_type").is_in(["pass", "qb_spike"])
                     & pl.col("passer_player_id").is_not_null())
                    | (pl.col("pass") == 1) | (pl.col("rush") == 1))
            .select(PBP_COLS)
            .to_pandas()
        )
        frames.append(df)
    plays = pd.concat(frames, ignore_index=True)
    plays["is_completion"] = plays["complete_pass"].fillna(0)
    passing = plays[plays["play_type"].isin(["pass", "qb_spike"])
                    & plays["passer_player_id"].notna()]
    no2pt = passing[passing["two_point_attempt"] != 1]
    official = no2pt[no2pt["sack"] != 1].copy()
    dropbacks = no2pt[no2pt["play_type"] == "pass"].copy()
    action = plays[((plays["pass"] == 1) | (plays["rush"] == 1))
                   & (plays["qb_spike"] != 1) & (plays["qb_kneel"] != 1)].copy()
    action["qb_id"] = action["passer_player_id"].fillna(action["rusher_player_id"])
    action = action.dropna(subset=["qb_id", "qb_epa", "wp", "down"])
    return official, dropbacks, action, pd.concat(late, ignore_index=True)


def late_game_records(late, qb_ids):
    """4th-quarter comebacks and game-winning drives per QB-season.

    Pro Football Reference's definitions: a comeback is an offensive scoring
    drive in the 4th quarter or overtime, starting down one score, in a game
    won or tied; a game-winning drive puts the winner ahead for good. Agrees
    with PFR on 97% / 99% of 2021-24 QB-seasons with at least one, so it only
    fills seasons the committed PFR tables don't cover.
    Returns {(qb_id, season): {"fourth_qc": n, "gwd": n}}.
    """
    out = {}

    def credit(qb, season, key):
        if qb is not None:
            out.setdefault((qb, season), {"fourth_qc": 0, "gwd": 0})[key] += 1

    late = late[late["result"].notna()].sort_values(
        ["game_id", "order_sequence"])
    for _, g in late.groupby("game_id", sort=False):
        g = g.reset_index(drop=True)
        season = int(g["season"].iloc[0])
        margin_home = (g["total_home_score"] - g["total_away_score"]).to_numpy()
        for team, sgn in ((g["home_team"].iloc[0], 1),
                          (g["away_team"].iloc[0], -1)):
            final = sgn * g["result"].iloc[0]
            if final < 0:
                continue
            margin = sgn * margin_home
            own = g["posteam"] == team
            scored = own & (g["qtr"] >= 4) & (
                ((g["td_team"] == team) & g["play_type"].isin(["pass", "run"]))
                | (g["field_goal_result"] == "made"))
            comeback = winner = None
            for dr in g.loc[scored, "fixed_drive"].unique():
                x = g[own & (g["fixed_drive"] == dr)]
                i0, i1 = x.index[0], x.index[-1]
                before = margin[i0 - 1] if i0 > 0 else margin[i0]
                ids = (x["passer_player_id"].dropna().tolist()
                       + x["rusher_player_id"].dropna().tolist())
                ids = [q for q in ids if q in qb_ids]
                if not ids:
                    passers = g.loc[own, "passer_player_id"].dropna()
                    ids = passers.tolist()
                qb = pd.Series(ids).value_counts().index[0] if ids else None
                if -8 <= before < 0:
                    comeback = qb
                if before <= 0 < margin[i1] and (margin[i1:] > 0).all():
                    winner = qb
            credit(comeback, season, "fourth_qc")
            if final > 0:
                credit(winner, season, "gwd")
    return out


def recent_form(dropbacks, official, season):
    """Tier table for one season: recency-weighted EPA/dropback vs league."""
    first = season - TIER_LOOKBACK
    d = dropbacks[(dropbacks["season_type"] == "REG")
                  & dropbacks["season"].between(first, season)
                  & dropbacks["qb_epa"].notna()]
    rel = d["qb_epa"] - d.groupby("season")["qb_epa"].transform("mean")
    w = TIER_DECAY ** (season - d["season"])
    g = pd.DataFrame({"qb": d["passer_player_id"], "wr": rel * w, "w": w}) \
        .groupby("qb").sum()
    o = official[(official["season_type"] == "REG")
                 & official["season"].between(first, season)]
    g["attempts"] = o.groupby("passer_player_id").size()
    g = g[g["attempts"] >= MIN_ARCHETYPE_ATTEMPTS].copy()
    g["form"] = g["wr"] / (g["w"] + TIER_PRIOR_DB)
    g["archetype"] = np.select([g["form"] >= TIER_CUT, g["form"] <= -TIER_CUT],
                               [TIERS[0], TIERS[2]], TIERS[1])
    return g[["form", "archetype"]]


def epa_shift(d, spec):
    """Has the upstream EPA model changed since this spec was fitted?

    Finished seasons never change on the field, so any movement in their
    league-wide EPA is nflverse revising its model, and the fitted
    coefficients no longer fit. `d` is the scored frame."""
    ref = spec.get("epa_reference")
    if not ref:
        return None
    now = d.groupby("season")["epa_f"].mean()
    moves = {int(s): float(now[int(s)] - v) for s, v in ref.items()
             if int(s) in now.index}
    if not moves:
        return None
    worst = max(moves.values(), key=abs)
    hit = abs(worst) > CQBR_SHIFT_LIMIT
    if hit:
        print(f"::warning::upstream EPA changed for finished seasons (largest "
              f"move {worst:+.4f} per play). cQBR v{spec['version']} needs a "
              "refit: python research/fit_cqbr.py --promote", file=sys.stderr)
    return {"max_move": worst, "limit": CQBR_SHIFT_LIMIT, "shifted": hit}


def score_cqbr(action, form_first):
    """Score cQBR from the promoted metric spec (never refits here —
    refitting is a deliberate research action via research/fit_cqbr.py).
    Returns (per_season_df[qb_id, season, cqbr, n], window_map, spec, shift);
    the window map pools seasons from form_first on."""
    if not CQBR_SPEC_PATH.exists():
        return None, {}, None, None
    spec = json.loads(CQBR_SPEC_PATH.read_text())
    a, b = spec["coef"]["a"], spec["coef"]["b"]
    d = action[action["season_type"] == "REG"].copy()
    d["epa_f"] = d["qb_epa"].clip(lower=spec["epa_floor"])
    wp = d["wp"].to_numpy()
    w = np.ones(len(d))
    w[(wp < 0.10) | (wp > 0.90)] = spec["wp_weights"]["extreme"]
    w[((wp >= 0.10) & (wp < 0.20)) | ((wp > 0.80) & (wp <= 0.90))] = spec["wp_weights"]["band"]
    d["w"] = w
    d["wepa"] = d["epa_f"] * d["w"]

    def to_cqbr(g):
        x = g["wepa"] / g["wsum"]
        return 100.0 / (1.0 + np.exp(-(a + b * x)))

    seas = d.groupby(["qb_id", "season"]).agg(
        wepa=("wepa", "sum"), wsum=("w", "sum"), n=("play_id", "size")).reset_index()
    seas = seas[seas["n"] >= spec["min_action_plays"]]
    seas["cqbr"] = to_cqbr(seas)

    win = d[d["season"] >= form_first].groupby("qb_id").agg(
        wepa=("wepa", "sum"), wsum=("w", "sum"), n=("play_id", "size")).reset_index()
    win = win[win["n"] >= spec["min_action_plays"]]
    win["cqbr"] = to_cqbr(win)
    window_map = win.set_index("qb_id")["cqbr"].to_dict()
    return seas, window_map, spec, epa_shift(d, spec)


def load_official_qbr(seasons, espn_to_gsis):
    """Official ESPN QBR season values from nflverse (2006-2025). Returns
    {(gsis_id, season): qbr_total} for qualified QBs, or {} on failure —
    the weekly cron must not die because one optional feed is down."""
    import polars as pl
    try:
        q = pl.read_csv(QBR_OFFICIAL_URL).to_pandas()
    except Exception as e:
        print(f"warning: official QBR feed unavailable ({e})", file=sys.stderr)
        return {}
    q = q[(q["season"].isin(seasons)) & (q["season_type"] == "Regular")
          & (q["qualified"] == True)]
    q["gsis_id"] = pd.to_numeric(q["player_id"], errors="coerce").map(espn_to_gsis)
    q = q.dropna(subset=["gsis_id"])
    return {(r.gsis_id, int(r.season)): float(r.qbr_total)
            for r in q.itertuples()}


def season_situational(latest, arch_map, id_to_name, extras=None):
    """Per-QB situational splits for one season's pass plays."""
    latest = latest.copy()
    # did the passer's team win this game? (for 4th-down win impact)
    latest["team_won"] = (
        ((latest["posteam"] == latest["home_team"]) & (latest["result"] > 0))
        | ((latest["posteam"] != latest["home_team"]) & (latest["result"] < 0))
    )
    latest["conv_win"] = latest["first_down"].fillna(0) * latest["team_won"]

    def down_cmp(down):
        d = latest[latest["down"] == down].groupby("passer_player_id").agg(
            att=("play_id", "size"), cmp=("is_completion", "sum"))
        d = d[d["att"] >= MIN_DOWN_ATTEMPTS]
        return d["cmp"] / d["att"] * 100

    cmp1, cmp3 = down_cmp(1), down_cmp(3)

    lo, hi = CLUTCH_SCORE_BAND
    clutch = latest[
        (latest["qtr"] >= 4)
        & (latest["half_seconds_remaining"] <= CLUTCH_SECONDS)
        & latest["score_differential"].between(lo, hi)
    ].groupby("passer_player_id").agg(
        att=("play_id", "size"), cmp=("is_completion", "sum"),
        yds=("passing_yards", "sum"), tds=("pass_touchdown", "sum"),
        ints=("interception", "sum"))

    fourth = latest[latest["down"] == 4].groupby("passer_player_id").agg(
        att=("play_id", "size"), conv=("first_down", "sum"),
        conv_wins=("conv_win", "sum"))

    season_tot = latest.groupby("passer_player_id").agg(
        attempts=("play_id", "size"), yards=("passing_yards", "sum"),
        tds=("pass_touchdown", "sum"), ints=("interception", "sum"),
        team=("posteam", "last"))
    season_tot = season_tot[season_tot["attempts"] >= MIN_DOWN_ATTEMPTS]

    rows = []
    for pid, r in season_tot.iterrows():
        c = clutch.loc[pid] if pid in clutch.index else None
        f = fourth.loc[pid] if pid in fourth.index else None
        name = id_to_name.get(pid, pid)
        ex = (extras or {}).get(norm_name(name), {})
        rows.append({
            "name": name,
            "id": pid,
            "team": r["team"],
            "qbr": ex.get("qbr"),
            "fourth_qc": ex.get("fourth_qc"),
            "gwd": ex.get("gwd"),
            "archetype": arch_map.get(pid),
            "attempts": int(r["attempts"]),
            "yards": float(r["yards"] or 0),
            "tds": int(r["tds"]),
            "ints": int(r["ints"]),
            "cmp1": cmp1.get(pid, np.nan),
            "cmp3": cmp3.get(pid, np.nan),
            "delta": cmp3.get(pid, np.nan) - cmp1.get(pid, np.nan),
            "clutch_att": float(c["att"]) if c is not None else np.nan,
            "clutch_cmp_pct": float(c["cmp"] / c["att"] * 100) if c is not None else np.nan,
            "clutch_ypa": float((c["yds"] or 0) / c["att"]) if c is not None else np.nan,
            "clutch_tds": float(c["tds"]) if c is not None else np.nan,
            "clutch_ints": float(c["ints"]) if c is not None else np.nan,
            "fourth_att": float(f["att"]) if f is not None else np.nan,
            "fourth_conv": float(f["conv"]) if f is not None else np.nan,
            "fourth_rate": float(f["conv"] / f["att"] * 100) if f is not None else np.nan,
            "fourth_conv_wins": float(f["conv_wins"]) if f is not None else np.nan,
        })
    return rows


MODEL_FEATURES = ["down", "ydstogo", "yardline_100", "score_differential",
                  "qtr", "is_redzone", "is_two_minute", "down_x_distance"]


def train_play_model(passes):
    """Logistic play-success model (the notebook's Iteration-2 feature set),
    trained on the window's regular-season pass plays. Success = EPA > 0.
    Exports raw coefficients so the dashboard can score plays client-side."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    d = passes[(passes["season_type"] == "REG")
               & (passes["play_type"] == "pass")].copy()
    d = d.dropna(subset=["down", "ydstogo", "yardline_100",
                         "score_differential", "qtr", "qb_epa"])
    d = d[d["qtr"] <= 4]
    d["is_redzone"] = (d["yardline_100"] <= 20).astype(int)
    d["is_two_minute"] = (d["half_seconds_remaining"] <= 120).astype(int)
    d["down_x_distance"] = d["down"] * d["ydstogo"]
    y = (d["qb_epa"] > 0).astype(int)
    X = d[MODEL_FEATURES].astype(float)

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=42, stratify=y)
    m = LogisticRegression(max_iter=2000)
    m.fit(Xtr, ytr)
    acc = float(m.score(Xte, yte))
    base = float(y.mean())
    print(f"play model: acc {acc:.3f} vs base {max(base, 1-base):.3f} "
          f"({len(d)} plays)", file=sys.stderr)
    return {
        "type": "logistic",
        "target": "pass play success (EPA > 0)",
        "features": MODEL_FEATURES,
        "intercept": float(m.intercept_[0]),
        "coef": {f: float(c) for f, c in zip(MODEL_FEATURES, m.coef_[0])},
        "holdout_accuracy": acc,
        "success_base_rate": base,
        "n_plays": int(len(d)),
    }


def build_live(seasons):
    import nflreadpy as nfl

    years = list(range(seasons[0], seasons[1] + 1))
    window = f"{years[0]}–{years[-1]}"
    # earlier seasons are loaded only so the first tiers have a lookback
    first, last = years[0], years[-1]
    all_passes, all_dropbacks, action, late = load_passes(
        range(first - TIER_LOOKBACK, last + 1))
    latest = int(all_passes["season"].max())
    form_first = latest - TIER_LOOKBACK
    form_window = f"{form_first}–{latest}"
    forms = {y: recent_form(all_dropbacks, all_passes, y) for y in years}
    passes = all_passes[all_passes["season"] >= first]
    dropbacks = all_dropbacks[all_dropbacks["season"] >= first]
    action = action[action["season"] >= first]
    late = late[late["season"] >= first]

    players_tbl = nfl.load_players().to_pandas()
    id_to_name = (players_tbl.dropna(subset=["gsis_id"])
                  .set_index("gsis_id")["display_name"].to_dict())
    espn_to_gsis = (players_tbl.dropna(subset=["espn_id", "gsis_id"])
                    .astype({"espn_id": "int64"})
                    .set_index("espn_id")["gsis_id"].to_dict())

    # cQBR: score from the promoted metric spec; join official ESPN QBR
    cqbr_seas, cqbr_window, cqbr_spec, cqbr_shift = score_cqbr(action, form_first)
    qbr_map = load_official_qbr(years, espn_to_gsis)
    cqbr_lookup = ({(r.qb_id, int(r.season)): float(r.cqbr)
                    for r in cqbr_seas.itertuples()}
                   if cqbr_seas is not None else {})

    # --- Tier map: recent-form window, QBs who played the latest season -----
    # counting stats from the official-rule frame; EPA/CPOE from dropbacks
    recent = passes[(passes["season_type"] == "REG")
                    & (passes["season"] >= form_first)]
    recent_db = dropbacks[(dropbacks["season_type"] == "REG")
                          & (dropbacks["season"] >= form_first)]
    g = recent.groupby("passer_player_id").agg(
        attempts=("play_id", "size"),
        completions=("is_completion", "sum"),
        yards=("passing_yards", "sum"),
        tds=("pass_touchdown", "sum"),
        ints=("interception", "sum"),
        last=("season", "max"),
    )
    db = recent_db.groupby("passer_player_id").agg(
        epa_per_db=("qb_epa", "mean"),
        cpoe=("cpoe", "mean"),
    )
    g = g.join(db).join(forms[latest], how="inner")
    g = g[g["last"] == latest]
    g["cmp_pct"] = g["completions"] / g["attempts"] * 100
    g["ypa"] = g["yards"].fillna(0) / g["attempts"]
    g["td_rate"] = g["tds"] / g["attempts"] * 100
    g["int_rate"] = g["ints"] / g["attempts"] * 100
    g["rating"] = passer_rating(g["completions"], g["attempts"],
                                g["yards"].fillna(0), g["tds"], g["ints"])
    g["name"] = g.index.to_series().map(id_to_name).fillna(g.index.to_series())

    archetypes = [
        {"name": r.name, "id": r.Index, "archetype": r.archetype,
         "cmp_pct": r.cmp_pct, "ypa": r.ypa, "td_rate": r.td_rate,
         "int_rate": r.int_rate, "rating": r.rating, "attempts": int(r.attempts),
         "epa_per_db": r.epa_per_db, "cpoe": r.cpoe, "form": r.form,
         "cqbr": cqbr_window.get(r.Index)}
        for r in g.itertuples()
    ]

    # --- Situational benchmarks: every season in the window -----------------
    # regular season only, like the official stat lines and QBR beside them
    pfr_extras = load_pfr_extras()
    qb_ids = set(players_tbl.loc[players_tbl["position"] == "QB", "gsis_id"]
                 .dropna())
    records = late_game_records(late, qb_ids)
    situational_by_season = {}
    for y in years:
        rows = season_situational(passes[(passes["season"] == y)
                                         & (passes["season_type"] == "REG")],
                                  forms[y]["archetype"].to_dict(), id_to_name,
                                  extras=pfr_extras.get(str(y)))
        for row in rows:
            # prefer the live nflverse ESPN feed over the PFR extras
            v = qbr_map.get((row["id"], y))
            if v is not None:
                row["qbr"] = v
            if str(y) not in pfr_extras:
                row.update(records.get((row["id"], y),
                                       {"fourth_qc": 0, "gwd": 0}))
        if rows:
            situational_by_season[str(y)] = rows
        print(f"situational {y}: {len(rows)} QBs", file=sys.stderr)

    # --- Trajectories: seasonal passer rating vs league average -------------
    reg = passes[passes["season_type"] == "REG"]
    seas = reg.groupby(["passer_player_id", "season"]).agg(
        completions=("is_completion", "sum"),
        attempts=("play_id", "size"),
        passing_yards=("passing_yards", "sum"),
        passing_tds=("pass_touchdown", "sum"),
        interceptions=("interception", "sum"),
        passing_epa=("qb_epa", "sum"),
        games=("game_id", "nunique"),
    ).reset_index().rename(columns={"passer_player_id": "player_id"})
    seas = seas[seas["attempts"] >= MIN_SEASON_ATTEMPTS].copy()
    seas["passing_yards"] = seas["passing_yards"].fillna(0)
    seas["rating"] = passer_rating(seas["completions"], seas["attempts"],
                                   seas["passing_yards"], seas["passing_tds"],
                                   seas["interceptions"])
    league_by_season = seas.groupby("season")["rating"].mean()

    top_ids = (seas.groupby("player_id")["passing_yards"].sum()
               .nlargest(TS_TOP_N).index)
    players = []
    for pid in top_ids:
        gp = seas[seas["player_id"] == pid].sort_values("season")
        players.append({
            "name": id_to_name.get(pid, pid),
            "id": pid,
            "seasons": [
                {"season": int(r.season), "rating": r.rating,
                 "epa": r.passing_epa, "yards": r.passing_yards,
                 "tds": int(r.passing_tds), "ints": int(r.interceptions),
                 "games": int(r.games),
                 "cqbr": cqbr_lookup.get((pid, int(r.season))),
                 "qbr_official": qbr_map.get((pid, int(r.season)))}
                for r in gp.itertuples()
            ],
        })

    # cQBR league averages + live drift validation vs official QBR
    cqbr_block = None
    if cqbr_seas is not None:
        league_cqbr = cqbr_seas.groupby("season")["cqbr"].mean()
        qbr_df = pd.DataFrame([{"qb_id": k[0], "season": k[1], "qbr": v}
                               for k, v in qbr_map.items()])
        league_qbr = (qbr_df.groupby("season")["qbr"].mean()
                      if len(qbr_df) else pd.Series(dtype=float))
        drift = None
        if len(qbr_df):
            mm = cqbr_seas.merge(qbr_df, on=["qb_id", "season"])
            if len(mm) >= 20:
                err = mm["cqbr"] - mm["qbr"]
                drift = {"r": float(np.corrcoef(mm["cqbr"], mm["qbr"])[0, 1]),
                         "mae": float(err.abs().mean()), "n": int(len(mm))}
                print(f"cQBR live drift: r={drift['r']:.3f} "
                      f"MAE={drift['mae']:.2f} (n={drift['n']}, "
                      f"spec MAE {cqbr_spec['validation']['mae']})",
                      file=sys.stderr)
        cqbr_block = {
            "version": cqbr_spec["version"],
            "fitted": cqbr_spec["fitted"],
            "coef": cqbr_spec["coef"],
            "spec_validation": {"r": cqbr_spec["validation"]["r"],
                                "mae": cqbr_spec["validation"]["mae"]},
            "live_drift": drift,
            "input_shift": cqbr_shift,
            "league_cqbr_by_season": {int(k): float(v)
                                      for k, v in league_cqbr.items()},
            "league_qbr_by_season": {int(k): float(v)
                                     for k, v in league_qbr.items()},
        }

    style = optional_block("style and pressure", lambda: build_style_block(
        passes, dropbacks, action, years))
    outlook = optional_block("projections", lambda: build_projections(
        all_dropbacks, id_to_name, load_spec()))

    latest_week = int(passes.loc[passes["season"] == latest, "week"].max())
    contracts, contract_source = load_live_contracts(
        latest, set(passes.loc[passes["season"] == latest, "passer_player_id"]))
    return assemble(archetypes, situational_by_season, players,
                    league_by_season, window=window, live=True,
                    latest=latest, latest_week=latest_week,
                    contracts=contracts, contract_source=contract_source,
                    form_window=form_window,
                    play_model=train_play_model(passes),
                    cqbr=cqbr_block, style=style, outlook=outlook)


def optional_block(label, build):
    """Newer sections read extra feeds. If one breaks, hide that section and
    warn rather than lose the whole weekly refresh."""
    try:
        return build()
    except Exception as e:
        print(f"::warning::{label} section skipped: {type(e).__name__}: {e}",
              file=sys.stderr)
        return None


def build_style_block(passes, dropbacks, action, years):
    """Style/pressure profiles by season plus the labels the page shows."""
    def labels(metrics):
        return [{"key": k, **{f: m[f] for f in
                              ("label", "unit", "low", "high", "definition")
                              if f in m}} for k, m in metrics.items()]
    seasons = build_style_pressure(passes, dropbacks, action, n_comps=3,
                                   **fetch_style_sources(years))
    return {"style_metrics": labels(STYLE_METRICS),
            "pressure_metrics": labels(PRESSURE_METRICS),
            "seasons": seasons}


# ---------------------------------------------------------------------------
# Shared: per-season KPIs + shrinkage, assembly, injection
# ---------------------------------------------------------------------------

def season_kpis(situational):
    """Situational KPIs + shrunk rates for one season (mutates rows)."""
    sit = pd.DataFrame(situational)

    cl = sit[(sit["clutch_att"].notna()) & (sit["clutch_att"] > 0)]
    prior_clutch = float((cl["clutch_cmp_pct"] / 100 * cl["clutch_att"]).sum()
                         / cl["clutch_att"].sum() * 100) if len(cl) else 60.0
    fo = sit[(sit["fourth_att"].notna()) & (sit["fourth_att"] > 0)]
    prior_fourth = float((fo["fourth_rate"] / 100 * fo["fourth_att"]).sum()
                         / fo["fourth_att"].sum() * 100) if len(fo) else 45.0
    for row in situational:
        row["clutch_cmp_adj"] = shrink(row.get("clutch_cmp_pct"),
                                       row.get("clutch_att"),
                                       prior_clutch, SHRINK_K_CLUTCH)
        row["fourth_rate_adj"] = shrink(row.get("fourth_rate"),
                                        row.get("fourth_att"),
                                        prior_fourth, SHRINK_K_FOURTH)
    sit = pd.DataFrame(situational)

    deltas = sit["delta"].dropna()
    clutch_ranked = sit[sit["clutch_att"] >= MIN_CLUTCH_ATTEMPTS] \
        .sort_values("clutch_cmp_adj", ascending=False)
    fourth_ranked = sit[sit["fourth_att"] >= MIN_FOURTH_ATTEMPTS]

    return {
        "avg_third_down_delta": float(deltas.mean()) if len(deltas) else None,
        "pct_declining_on_third": float((deltas < 0).mean() * 100) if len(deltas) else None,
        "clutch_leader": clutch_ranked.iloc[0]["name"] if len(clutch_ranked) else None,
        "clutch_leader_pct": float(clutch_ranked.iloc[0]["clutch_cmp_pct"]) if len(clutch_ranked) else None,
        "clutch_leader_adj": float(clutch_ranked.iloc[0]["clutch_cmp_adj"]) if len(clutch_ranked) else None,
        "clutch_league_rate": prior_clutch,
        "fourth_down_league_rate": float(
            fourth_ranked["fourth_conv"].sum() / fourth_ranked["fourth_att"].sum() * 100
        ) if len(fourth_ranked) else None,
    }


def assemble(archetypes, situational_by_season, players, league_by_season,
             window, live, latest, latest_week, contracts=None,
             play_model=None, cqbr=None, form_window=None,
             style=None, outlook=None,
             contract_source="2025-offseason snapshot"):
    # qualification floor applies in both modes (exports CSVs predate it)
    archetypes = [a for a in archetypes if a["attempts"] >= MIN_ARCHETYPE_ATTEMPTS]
    arch = pd.DataFrame(archetypes)

    # join contracts to recent performance, by player id where there is one
    arch_by_id = {a["id"]: a for a in archetypes}
    arch_by_key = {norm_name(a["name"]): a for a in archetypes}
    for c in (contracts or []):
        a = (arch_by_id.get(c["id"]) if c.get("id")
             else arch_by_key.get(c["key"]))
        if a:
            c.update({"id": a["id"], "name": a["name"],
                      "archetype": a["archetype"],
                      "rating": a["rating"], "attempts": a["attempts"],
                      "epa_per_db": a.get("epa_per_db"),
                      "cpoe": a.get("cpoe")})

    kpis_by_season = {s: season_kpis(rows)
                      for s, rows in situational_by_season.items()}

    payload = {
        "meta": {
            "updated": date.today().isoformat(),
            "window": window,
            "form_window": form_window or window,
            "contract_source": contract_source,
            "source": "nflverse via nflreadpy",
            "mode": "live" if live else "baseline-exports",
            "latest": int(latest),
            "latest_week": latest_week,
            "situational_seasons": sorted(situational_by_season.keys()),
            "thresholds": {
                "archetype_attempts": MIN_ARCHETYPE_ATTEMPTS,
                "down_attempts": MIN_DOWN_ATTEMPTS,
                "tier_cut": TIER_CUT,
                "clutch_attempts": MIN_CLUTCH_ATTEMPTS,
                "fourth_attempts": MIN_FOURTH_ATTEMPTS,
                "shrink_k_clutch": SHRINK_K_CLUTCH,
                "shrink_k_fourth": SHRINK_K_FOURTH,
            },
        },
        "kpis_window": {
            "league_avg_rating": float(np.average(arch["rating"],
                                                  weights=arch["attempts"])),
            "elite_count": int((arch["archetype"] == "Elite Quarterbacks").sum()),
            "qualified_qbs": int(len(arch)),
        },
        "kpis_by_season": kpis_by_season,
        "archetypes": archetypes,
        "situational_by_season": situational_by_season,
        "league_avg_by_season": {int(k): float(v)
                                 for k, v in league_by_season.items()},
        "players": players,
        "contracts": contracts or [],
        "play_model": play_model,
        "cqbr": cqbr,
        "style": style,
        "outlook": outlook,
    }
    return round_rec(payload)


def team_data():
    """Team names, colours and logos as data URIs, so the page stays one file.

    Logos of teams in RETIRED_LOGOS are left out: the tiles we have predate a
    rebrand, and the page draws a team-colour chip instead."""
    t = json.loads(TEAMS_JSON.read_text())
    teams = {}
    for key, v in t["teams"].items():
        if key != v["abbr"]:
            continue
        teams[key] = {"name": v["name"], "bg": v["primary"],
                      "fg": v["on_primary"]}
        png = TEAMS_JSON.parent.parent / v["logo"]
        if key not in RETIRED_LOGOS and png.exists():
            teams[key]["logo"] = ("data:image/png;base64,"
                                  + base64.b64encode(png.read_bytes()).decode())
    alias = {k: v["abbr"] for k, v in t["teams"].items() if k != v["abbr"]}
    return {"teams": teams, "alias": {**alias, **t["by_nick"]}}


def inject(payload):
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    OUT_JSON.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(f"wrote {OUT_JSON}")

    if DASHBOARD_HTML.exists():
        html = DASHBOARD_HTML.read_text()
        safe = blob.replace("</", "<\\/")
        new = re.sub(
            r'(<script id="qb-data" type="application/json">).*?(</script>)',
            lambda m: m.group(1) + safe + m.group(2),
            html, flags=re.S)
        teams = json.dumps(team_data(), separators=(",", ":"))
        new = re.sub(
            r'(<script id="team-data" type="application/json">).*?(</script>)',
            lambda m: m.group(1) + teams.replace("</", "<\\/") + m.group(2),
            new, flags=re.S)
        DASHBOARD_HTML.write_text(new)
        print(f"injected payload into {DASHBOARD_HTML}")
    else:
        print(f"note: {DASHBOARD_HTML} not found; JSON written only")


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--from-exports", action="store_true")
    mode.add_argument("--live", action="store_true")
    today = date.today()
    latest_season = today.year if today.month >= 9 else today.year - 1
    ap.add_argument("--seasons", nargs=2, type=int, default=[2019, latest_season],
                    metavar=("FIRST", "LAST"))
    args = ap.parse_args()

    payload = build_live(args.seasons) if args.live else build_from_exports()
    inject(payload)


if __name__ == "__main__":
    main()
