# NFL Quarterback Analysis: A Multi-Faceted Approach to Defining Elite Play

## Executive Summary

This project analyzes NFL play-by-play data from 2019-2023 to move beyond traditional metrics and build a multi-faceted definition of "elite" quarterback performance. The analysis integrates three distinct methodologies: situational performance (1st vs. 3rd Down), longitudinal trend analysis, and unsupervised machine learning. The capstone of the project is the deployment of a KMeans clustering model, which successfully segments players into three distinct archetypes and reveals that "elite" status is defined by a rare combination of both high accuracy and high downfield aggressiveness.

This performance analysis is then fused with salary data to create an "Archetype-Adjusted Contract Efficiency" score. This final step quantifies QB value relative to the $1.2 billion invested in the position, identifying the market's most undervalued players and riskiest contracts.

## 📊 View Interactive Analysis

### [**🏈 Fourth & Data — Live QB Dashboard**](https://bruddaondabeat.github.io/NFL_QB_ANALYSIS/dashboard/)
### [**📈 View the Executive Dashboard on Tableau**](https://public.tableau.com/app/profile/tyler.mclaurin/viz/QBSalaryAnalyticsW/ExecutiveSummary)
### [**➡️ View Interactive Dashboard**](https://bruddaondabeat.github.io/NFL_QB_ANALYSIS/)
### [**📊 View Analysis on nbviewer**](https://nbviewer.org/github/bruddaondabeat/NFL_QB_ANALYSIS/blob/main/nfl-qb-analysis.ipynb)
### [**📱 View HTML Version**](https://bruddaondabeat.github.io/NFL_QB_ANALYSIS/nfl-qb-analysis.html)

---

## Key Features
* **Deep Situational Analysis:** Goes beyond the box score to analyze performance on crucial downs.
* **Time-Series Visualization:** Tracks QB performance over a 5-year period against the league average.
* **Unsupervised Machine Learning:** Implements KMeans clustering to identify data-driven QB archetypes.
* **Interactive Data Visualization:** Uses Plotly to create an interactive bubble chart for exploring the QB archetypes.

## 🏈 Live Dashboard: Fourth & Data

`dashboard/index.html` is a self-contained, dependency-free interactive dashboard built from this analysis — QB tier map (three-season EPA per dropback vs league average), 1st-vs-3rd down pressure deltas, the clutch board (final 2:00 of the 4th quarter or overtime in one-score games + 4th-down conversion), current contracts vs production, style profiles with historical comps, and next-season projections with ranges (an "Is it real?" meter in weeks 1–14), and 5-season passer-rating trajectories.

**Prototype skins:** the masthead has a live skin switcher (also via `?skin=` URL param) with four complete visual treatments — **Film Room** (chalkboard editorial), **Aurora** (glassmorphism over an animated WebGL nebula — default), **Terminal** (trading-floor phosphor green with volumetric light shafts, Fragment Mono numerals), and **Press Box** (light print editorial, Instrument Serif/Newsreader). The Aurora and Terminal backdrops and embedded OFL fonts are adapted from [ThreeUI Community](https://github.com/MengTo/threeui) (MIT © Meng To) — see `dashboard/NOTICES.md`.

**Weekly ingestion:** `.github/workflows/update-dashboard-data.yml` runs every Tuesday morning during the season (Sep–Feb), pulls fresh play-by-play from nflverse via `nflreadpy`, recomputes every benchmark for every season (2019 → current, scoped by the dashboard's season selector), and commits the refreshed data. Rebuild locally with:

```bash
pip install -r pipeline/requirements.txt
python pipeline/build_dashboard_data.py --from-exports   # offline, from committed CSVs
python pipeline/build_dashboard_data.py --live           # fresh pull from nflverse
```

## Tech Stack
* **Data Manipulation & Analysis:** Python, pandas, NumPy
* **Data Visualization:** Matplotlib, Seaborn, Plotly
* **Machine Learning:** Scikit-learn
* **Data Sourcing:** `nfl_data_py` Python library

## Data Source
All data for this project was sourced programmatically using the excellent [nfl_data_py](https://github.com/nflverse/nfl_data_py) library, which pulls data from the nflverse project. No local CSV files are needed to run this notebook.

## Installation & Usage
To run this project yourself, follow these steps:

1.  Clone the repository:
    ```bash
    git clone [https://github.com/bruddaondabeat/NFL_QB_ANALYSIS.git](https://github.com/bruddaondabeat/NFL_QB_ANALYSIS.git)
    ```
2.  Navigate to the project directory:
    ```bash
    cd NFL_QB_ANALYSIS
    ```
3.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4.  Launch Jupyter Notebook and open the notebook file.
    ```bash
    jupyter notebook
    ```
