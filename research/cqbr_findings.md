# cQBR v3: how close can public data get to ESPN's QBR?

Error is the average absolute miss against official Total QBR, qualified
QB-seasons. Regenerate with `python research/fit_cqbr.py`; the full numbers are
in `metrics/cqbr_v3.json`.

| | n | v2-style one-input model | **v3** | change, 95% interval |
|---|---|---|---|---|
| Each season predicted from the others, 2019–25 | 215 | 3.96 | **3.09** | −1.28 to −0.46 |
| Each season predicted from earlier ones only | 215 | – | **3.08** | −1.29 to −0.46 |
| 2026, never trained on | 29 | 5.17 | **2.84** | −3.61 to −0.95 |

Intervals come from resampling quarterbacks, so repeat seasons by one QB are
not counted as independent evidence.

## The ±0.5 question

- **On average: yes, by design.** The season anchor sets cQBR's average equal to
  ESPN's, so average bias is 0.0. Anchored on other QBs only, its 95% interval
  over 2019–25 is ±0.65.
- **For each quarterback: no, and public data can't get there.** About 8% of
  QB-seasons land within 0.5 points, 35% within 2 and 81% within 5.
- **Why there is a floor.** ESPN publishes its own EPA total for each QB. Mapping
  that directly to QBR still misses by about 2.3 points, and only 16% land within
  0.5. What is left is play-level charting and credit ESPN does not publish.

Matching tighter than that would mean copying ESPN's number, not modelling it.

## What made the difference

- **Comparing with the league each season.** EPA runs hotter some years; QBR
  mostly does not. This also softens the next nflverse EPA revision.
- **Credit by event.** ESPN gives passers less credit for yards after the catch
  than EPA does, and more for scrambles. Weights are learned from single games.
- **Opponent strength**, from what each defence allowed in its other games.
- **Season anchor.** ESPN graded 2026 about 3.5 points higher across the league
  than 2019–25. Play data cannot show that; one offset per season corrects it.
  It needs 10 official ratings, so early in a season cQBR runs unanchored.

Tried and dropped: drops, bad throws and pressures from Pro Football Reference
(no gain).

## Read with care

- The anchor was added after seeing the 2026 miss, so 2026 is not a clean test of
  it. Without it, v3 scores 4.16 on 2026 against 5.17, and 3.17 on 2019–25.
- Several designs were compared on 2019–25, which flatters that row slightly.
- Individual weights overlap (an interception is counted by event and by EPA),
  so don't read any single one as "what ESPN does".
