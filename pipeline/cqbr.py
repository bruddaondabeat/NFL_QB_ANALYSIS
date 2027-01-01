"""cQBR: a transparent approximation of ESPN Total QBR from public play data.

Shared by research/fit_cqbr.py (which fits the weights) and the weekly
pipeline (which only scores), so what is validated is what ships.

  plays     QB passes, sacks, scrambles, runs and penalties; no spikes/kneels
  weight    1.0, or 0.9 / 0.6 once the game is getting decided
  features  weighted per-play averages: EPA split by what happened, plus
            event rates, so credit can differ by event as ESPN's does
  centring  each feature minus the league's average that season
  opponent  EPA per play each defence allowed in its other games
  logit     intercept + sum(weight * centred feature) + opp_weight * opponent
  anchor    one offset per season so our average matches ESPN's: ESPN grades
            some whole seasons higher, which play data cannot show
"""

import numpy as np
import pandas as pd

EPA_FLOOR = -4.5
OPP_PRIOR_PLAYS = 300          # league-average plays mixed into each defence
MIN_ACTION_PLAYS = 200
MIN_ANCHOR_QBS = 10            # official QBRs needed before anchoring

PLAY_COLS = [
    "play_id", "game_id", "season", "season_type", "pass", "rush",
    "passer_player_id", "rusher_player_id", "id", "qb_epa", "air_epa",
    "xyac_epa", "wp", "down", "qb_spike", "qb_kneel", "complete_pass",
    "interception", "sack", "fumble", "fumbled_1_player_id", "qb_scramble",
    "qb_hit", "air_yards", "first_down", "score_differential",
    "pass_touchdown", "rush_touchdown", "defteam"]

FEATURES = {
    "epa_air": "EPA from air yards on completions",
    "epa_yac": "EPA after the catch",
    "epa_penalty": "EPA on penalty plays",
    "epa_fumble": "EPA on QB fumbles",
    "epa_int": "EPA on interceptions",
    "epa_sack": "EPA on sacks",
    "epa_scramble": "EPA on scrambles",
    "epa_run": "EPA on designed runs",
    "epa_incomplete": "EPA on incompletions",
    "completion": "Completions per play",
    "interception": "Interceptions per play",
    "sack": "Sacks per play",
    "scramble": "Scrambles per play",
    "run": "Designed runs per play",
    "fumble": "QB fumbles per play",
    "penalty": "Penalty plays per play",
    "touchdown": "Touchdowns per play",
    "hit": "QB hits per play",
    "air_yards": "Air yards per play (tens)",
    "first_down": "First downs per play",
    "success": "Plays with positive EPA",
    "expected_yac": "Expected EPA after the catch",
    "negative_yac": "EPA lost after the catch",
    "late_down_epa": "EPA on 3rd and 4th down",
    "big_play_epa": "EPA beyond +2",
    "disaster_epa": "EPA beyond -2",
    "trailing_epa": "EPA when down 9 or more",
}


def prepare(plays, qb_ids):
    """Weighted per-play features for regular-season QB plays."""
    d = plays[(plays["season_type"] == "REG")
              & ((plays["pass"] == 1) | (plays["rush"] == 1))
              & (plays["qb_spike"] != 1) & (plays["qb_kneel"] != 1)]
    d = d.dropna(subset=["qb_epa", "wp", "down"])
    credited = d["passer_player_id"].fillna(d["rusher_player_id"])
    d = d.assign(qb_id=credited.fillna(d["id"]), pen=credited.isna())
    d = d[d["qb_id"].isin(qb_ids)].reset_index(drop=True)

    epa, wp = d["qb_epa"].clip(lower=EPA_FLOOR), d["wp"]
    w = np.where((wp < .1) | (wp > .9), .6,
                 np.where((wp < .2) | (wp > .8), .9, 1.0))
    no_passer, pen = d["passer_player_id"].isna(), d["pen"]
    comp = d["complete_pass"] == 1
    fumble = (d["fumble"] == 1) & (d["fumbled_1_player_id"] == d["qb_id"])
    scramble = d["qb_scramble"] == 1
    air = d["air_epa"].fillna(0)

    f = {"epa_air": air.where(comp, 0), "epa_yac": (epa - air).where(comp, 0)}
    rest = ~comp                    # every play's EPA lands in one bucket
    for name, mask in (
            ("epa_penalty", pen), ("epa_fumble", fumble),
            ("epa_int", d["interception"] == 1), ("epa_sack", d["sack"] == 1),
            ("epa_scramble", scramble),
            ("epa_run", (d["rush"] == 1) & no_passer),
            ("epa_incomplete", rest)):
        mask = mask & rest
        f[name] = epa.where(mask, 0)
        rest = rest & ~mask
    f.update({
        "completion": comp, "interception": d["interception"] == 1,
        "sack": d["sack"] == 1, "scramble": scramble,
        "run": (d["rush"] == 1) & no_passer, "fumble": fumble, "penalty": pen,
        "touchdown": (d["pass_touchdown"] == 1) | (d["rush_touchdown"] == 1),
        "hit": d["qb_hit"] == 1,
        "air_yards": d["air_yards"].fillna(0).clip(-5, 40) / 10,
        "first_down": d["first_down"] == 1, "success": d["qb_epa"] > 0,
        "expected_yac": d["xyac_epa"].fillna(0).where(comp, 0),
        "negative_yac": f["epa_yac"].clip(upper=0),
        "late_down_epa": epa.where(d["down"] >= 3, 0),
        "big_play_epa": epa.clip(lower=2) - 2,
        "disaster_epa": epa.clip(upper=-2) + 2,
        "trailing_epa": epa.where(d["score_differential"] < -8, 0),
    })
    z = pd.DataFrame({k: f[k].astype(float) * w for k in FEATURES})
    z["w"], z["epa"] = w, epa
    z["wepa"] = epa * w
    z["n"] = (~pen).astype(int)
    for c in ("qb_id", "season", "game_id", "defteam"):
        z[c] = d[c]
    z["opponent"] = _opponent(z) * w
    return z


def _opponent(z):
    """EPA/play each defence allowed in its OTHER games, vs the league."""
    g = z.groupby(["season", "defteam", "game_id"])[["wepa", "w"]].sum()
    total = g.groupby(level=["season", "defteam"]).transform("sum")
    lg = g.groupby(level="season").transform("sum")
    lg = lg["wepa"] / lg["w"]
    opp = ((total["wepa"] - g["wepa"] + OPP_PRIOR_PLAYS * lg)
           / (total["w"] - g["w"] + OPP_PRIOR_PLAYS) - lg).rename("o")
    return z[["season", "defteam", "game_id"]].join(
        opp, on=["season", "defteam", "game_id"])["o"].fillna(0).to_numpy()


def aggregate(z, keys):
    """Weighted averages by `keys` (which must include season), centred on
    that season's league average."""
    cols = list(FEATURES)
    g = z.groupby(keys)[cols + ["opponent", "wepa", "w", "n"]].sum()
    g[cols + ["opponent", "wepa"]] = g[cols + ["opponent", "wepa"]].div(
        g["w"], axis=0)
    lg = z.groupby("season")[cols + ["w"]].sum()
    lg = lg[cols].div(lg["w"], axis=0)
    g[cols] = g[cols] - lg.reindex(g.index.get_level_values("season")).to_numpy()
    return g.reset_index()


def to_score(logit):
    return 100.0 / (1.0 + np.exp(-np.asarray(logit, dtype=float)))


def raw_logit(table, coef):
    return (coef["intercept"] + coef["opponent"] * table["opponent"]
            + sum(v * table[k] for k, v in coef["features"].items()))


def anchor_offset(logit, official):
    """Logit shift that makes the average score equal the official average."""
    from scipy.optimize import brentq
    logit, official = np.asarray(logit, float), np.asarray(official, float)
    if len(logit) < MIN_ANCHOR_QBS:
        return 0.0
    return float(brentq(lambda o: (to_score(logit + o) - official).mean(),
                        -3, 3))


def score(z, coef, official, window_from):
    """Per-season and recent-window cQBR.

    official: {(qb_id, season): ESPN QBR}, used only for the season anchor.
    Returns (season table, {qb_id: window cQBR}, {season: offset})."""
    t = aggregate(z, ["qb_id", "season"])
    t["logit"] = raw_logit(t, coef)
    t["official"] = [official.get((q, int(s)), np.nan)
                     for q, s in zip(t["qb_id"], t["season"])]
    offsets = {}
    for s, g in t[t["n"] >= MIN_ACTION_PLAYS].dropna(
            subset=["official"]).groupby("season"):
        offsets[int(s)] = anchor_offset(g["logit"], g["official"])
    t["logit"] += t["season"].map(offsets).fillna(0.0)
    t["cqbr"] = to_score(t["logit"])

    r = t[t["season"] >= window_from].assign(lw=lambda x: x["logit"] * x["w"])
    r = r.groupby("qb_id")[["lw", "w", "n"]].sum()
    r = r[r["n"] >= MIN_ACTION_PLAYS]
    window = dict(zip(r.index, to_score(r["lw"] / r["w"])))
    return t[t["n"] >= MIN_ACTION_PLAYS].reset_index(drop=True), window, offsets
