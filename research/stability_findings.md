# Metric stability audit

Generated 2027-01-01 from nflverse play-by-play, seasons 2021–2025, qualified passers (≥150 attempts/season).

Year-over-year Pearson r for the same QB in consecutive seasons.
High r → the metric reflects a persistent trait; low r → mostly
situation and noise, so the dashboard presents it as a record,
not a prediction.

| Metric | YoY r | pairs |
|---|---|---|
| EPA per dropback | 0.450 | 117 |
| CPOE | 0.323 | 117 |
| Passer rating | 0.353 | 117 |
| Completion % | 0.378 | 117 |
| Yards / attempt | 0.350 | 117 |
| 3rd-down delta (cmp% 3rd - 1st) | -0.039 | 117 |
| Clutch cmp% (last 2:00, one-score) | 0.055 | 63 |
| 4th-down conversion rate | -0.014 | 89 |

## League-level 3rd-down decline by season

| Season | % of QBs declining | mean delta (pts) |
|---|---|---|
| 2021 | 92.1% | -7.51 |
| 2022 | 82.1% | -6.23 |
| 2023 | 85.7% | -6.79 |
| 2024 | 95.3% | -8.27 |
| 2025 | 92.9% | -7.34 |
