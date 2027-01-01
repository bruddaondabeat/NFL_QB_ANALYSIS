# QB projections and the "is it real?" meter: findings

Measured by `research/fit_projections.py` on nflverse play-by-play, 2016
through week 17 of 2026 (in progress; only one week-17 game included).
Spec: `research/metrics/projections_v1.json`. Scoring:
`pipeline/projections.py`.

**Short version**

- The projection clearly beats repeating last season and beats guessing the
  average. It does **not** clearly beat simply regressing last season toward
  the mean. Most of the gain is from shrinkage, not from older seasons.
- The 80% intervals held up: 79% of held-out seasons landed inside. They are
  wide, about ±0.11, so most neighbouring QBs cannot be told apart.
- For QBs with thin history it gets the group's level roughly right but barely
  ranks them (r .19). With no history, everyone gets the same number.
- The meter beats season-to-date alone in weeks 1-13. Most of that is again
  shrinkage; knowing the QB's past adds a measurable bit mainly in weeks 1-5.

## Setup

Metric: EPA per dropback (sacks in, two-point plays and scrambles out),
regular season, minus the league mean over all dropbacks of that season.

Walk-forward over 2021-2026. For season T every choice (decay, shrinkage,
model form, coefficients, interval width, meter prior weight) is made on
target seasons 2018..T-1 using leave-one-season-out error. Rewriting all
plays from T onward with noise changes no prediction for T (checked on the
real data for 2022, 2024 and 2026, and in the tests).

**All accuracy figures are conditional on playing.** A season counts only if
the QB reached 150 dropbacks. Nothing here predicts who will start, and QBs
who lost the job or were hurt early are not in the error figures.

## A. Next-season projection

Last season's starters (150+ dropbacks the year before), n = 174:

| method | MAE | RMSE | r |
|---|---|---|---|
| **shipped model** | **.0740** | .0930 | .48 |
| fixed 0.6 decay / 300 shrinkage (prototype) | .0742 | .0936 | .48 |
| last season, regressed to the mean | .0753 | .0940 | .46 |
| ridge: EPA, CPOE, sack rate, history, age | .0756 | .0945 | .45 |
| average of past qualifiers | .0871 | .1088 | - |
| repeat last season | .0893 | .1106 | .47 |

MAE difference, model minus baseline, 95% CI resampling quarterbacks:

| against | diff | 95% CI |
|---|---|---|
| repeat last season | -.0153 | -.0221 to -.0089 |
| average | -.0131 | -.0231 to -.0035 |
| last season regressed | -.0012 | -.0034 to +.0009 (not distinguishable) |
| prototype constants | -.0002 | -.0030 to +.0022 (not distinguishable) |
| ridge | -.0015 | -.0041 to +.0008 (not distinguishable) |

Season-sized samples of a 1.3-SD-per-play stat give about .051 MAE even to a
perfect forecast, so .074 is closer to the ceiling than it looks.

It beat "repeat last season" in all six test seasons. Against "last season
regressed" it won four and lost two (2021 and, narrowly, 2022).

### One addition that earned its place

The prototype shrank thin histories to the league mean, but QBs with little
history who go on to play are below average. One extra coefficient lets the
shrinkage target sit there. It was preferred inside the training data in all
six folds.

| group | n | model MAE | without the term | average |
|---|---|---|---|---|
| some history, not a starter last year | 42 | .0793 | .1027 | .0988 |
| no dropbacks in the prior 3 seasons | 27 | .1095 | - | .1289 |
| everyone | 243 | .0789 | - | .0938 |

Ranking ability by effective (recency-weighted) dropbacks: r .45 with 300+
(n 165), r .19 with fewer (n 51).

### Intervals

Width grows as history shrinks. Out-of-sample coverage, target 80%:

| group | n | coverage | half width |
|---|---|---|---|
| all | 243 | 79% | .119 |
| last year's starters | 174 | 79% | .111 |
| some history | 42 | 79% | .132 |
| no history | 27 | 78% | .149 |

A single constant width also covered 80% overall, but only 59% of no-history
QBs and 83% of starters. Coverage by season ran from 69% (2022) to 95% (2021):
80% is a long-run figure, not a promise for a given year.

### Who gets what

- **No history** (rookies, or nothing in 3 seasons): one shared value, -0.092
  (80%: -0.245 to +0.061). Draft position and college play are not used.
- **Partial or injury-shortened season:** counts in proportion to its
  dropbacks. A hot 100-dropback season moves the projection only a little.
- **Season still in progress:** the newest season counts as far as it has
  got, so the projection is provisional. Accuracy was measured on completed
  histories, not early in a season.
- **Did not play in the latest season:** scored but listed separately, since
  some are retired.

## B. Is it real?

After week k: blend season-to-date (n dropbacks) with the preseason projection
(worth P dropbacks) to predict EPA per dropback for the rest of the season.
League means use weeks <= k for the input and weeks > k for the target. P was
picked in training: 300 in the first fold, 400 in the other five; shipped 400.
Rows need 10+ dropbacks per week so far and 100+ afterwards.

"Shrunk" is season-to-date pulled to a common average, ignoring who the QB is.

| after week | n | to date r / MAE | projection only | shrunk | blend | blend coverage |
|---|---|---|---|---|---|---|
| 1 | 184 | .27 / .195 | .48 / .077 | .29 / .085 | **.51 / .074** | 81% |
| 2 | 188 | .35 / .147 | .46 / .082 | .35 / .084 | **.49 / .077** | 81% |
| 3 | 185 | .34 / .143 | .47 / .079 | .37 / .080 | **.51 / .076** | 82% |
| 4 | 182 | .40 / .119 | .51 / .079 | .44 / .077 | **.57 / .071** | 83% |
| 5 | 178 | .47 / .106 | .45 / .082 | .48 / .079 | **.55 / .074** | 81% |
| 6 | 172 | .52 / .098 | .46 / .081 | .53 / .077 | **.57 / .074** | 81% |
| 8 | 166 | .51 / .098 | .45 / .081 | .52 / .079 | **.56 / .075** | 78% |
| 10 | 152 | .43 / .102 | .38 / .088 | .42 / .084 | .46 / .084 | 84% |
| 12 | 138 | .42 / .105 | .41 / .098 | .43 / .094 | .48 / .093 | 84% |
| 14 | 93 | .43 / .110 | .34 / .111 | .45 / .102 | .46 / .104 | 81% |

(Weeks 7, 9, 11 and 13 are in the spec and follow the same pattern.)

- Blend vs season-to-date, MAE: better in every week, CI excludes zero through
  week 13.
- Blend vs shrunk: CI excludes zero in weeks 1, 2, 4 and (barely) 5. After
  that the edge is small and not distinguishable; by weeks 13-14 it is gone.
- A separate P per week was no better, so one constant is used.
- "Share kept" is slightly generous: gaps persisted at about 0.78x the stated
  share in weeks 1-4, 0.98x in weeks 5-9 and 0.75x in weeks 10-14.
- Later weeks look harder because the remaining sample is smaller.

## Where this differs from the prototype

- **Holds up:** the error figures (this definition gives .074 vs the
  prototype's .076), and that the extra features do not help.
- **Weaker than it sounded:** the improvement over "repeat last season" is
  real, but that is a soft baseline. Regressed last season is within .0012.
- **Constants were not picked in training.** They turned out harmless. Decay
  ranged 0.2-0.5 and shrinkage 100-600 across folds with little change in
  error, so do not read meaning into the exact values.
- **The league-mean leak was real but small.** Fixing only that moves the
  prototype's correlations by about .01-.02 in either direction.
- **"By week 8 season-to-date is as good" does not hold.** That came from
  fixing the prior at 900 dropbacks. At 400, with the leak fixed, the
  prototype's own blend is .50 vs .49 at week 8; the shipped version is .56 vs
  .51.

## Limits

- 2026 is both the last test season and unfinished.
- The shipped constants were refitted on all seasons including 2026, so the
  2026 meter's priors are very slightly in-sample. The tables above are not.
- No team, scheme, receiver, injury, contract or rushing information.
- Scrambles and designed runs are not in this metric, so running QBs are
  undersold.
