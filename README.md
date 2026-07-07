# UK Road Crash Profiling — K-Modes Clustering + Geospatial Hotspotting

Transportation Engineering Lab (Analytical)

**Group members:** Sagarika Narayan (24CE10013), Saptarshi Mandal (24CE10015), Avantika Kakde (24CE10016)

## Overview

This project bridges transportation engineering and unsupervised machine learning to
analyze urban road safety patterns using the official **STATS19 Road Safety Dataset
(2024)**, published by the UK Department for Transport (DfT).

The pipeline performs two tasks:

1. **Categorical Profiling (K-Modes)** — identifies hidden, multi-variable crash
   profiles based on collision severity, lighting, weather, road surface, and
   junction conditions (all categorical variables, hence K-Modes rather than K-Means).
2. **Geospatial Hotspotting (K-Means)** — clusters crashes into geographic risk zones
   and layers the K-Modes profiles on top via an interactive Folium map, to connect
   "what kind of crash" with "where it happens."

## Data source

- **Dataset:** DfT Road Casualty Statistics — Collision data, 2024
- **Platform:** https://findtransportdata.dft.gov.uk
- The raw CSV (`dft-road-casualty-statistics-collision-2024.csv`) is **not included**
  in this repo due to size/licensing — download it from the link above and place it
  in a `data/` folder before running `analysis.py`.

## Method

1. Load and clean the dataset, dropping rows with missing (`-1`) categorical values.
2. Decode DfT integer codes into readable labels (severity, lighting, weather, road
   surface, junction detail).
3. Run the K-Modes elbow method (on a 10,000-row sample) to select k.
4. Fit the final K-Modes model (k=4) on the full ~90k-row cleaned dataset.
5. Visualize cluster sizes and junction-type risk per cluster (bar chart + heatmap).
6. Run K-Means on lat/long to find 5 geographic risk zones.
7. Render an interactive map: geographic zones as translucent polygons (convex hulls),
   individual crashes as colored dots (color = K-Modes profile, shade = severity).

## Results (from the exported run)

- 90,836 crash records remained after cleaning.
- 4 crash profiles identified, ranging from 19,537 to 28,288 records each (21.5%-31.1%).
- Junction risk varies sharply by profile — e.g. one profile is 100% "not at junction"
  crashes, while another is dominated (62%) by T/staggered junctions, pointing to
  different infrastructure interventions per profile.

## Limitations

- The junction and weather code dictionaries in `analysis.py` should be cross-checked
  against the full official DfT data guide before drawing operational conclusions —
  a few entries were reconstructed from a notebook export where the page width had
  clipped part of the original dictionary (flagged with `TODO` in the code).
- k=4 was chosen from an elbow curve on a 10,000-row sample; validating against the
  full dataset would be a natural next step.
- Fatal crashes are rare relative to Slight/Serious, so cluster centroids skew toward
  the more common severity classes.

## Setup

```bash
pip install -r requirements.txt
# place dft-road-casualty-statistics-collision-2024.csv in data/
python analysis.py
```

Running as a Jupyter notebook instead: this script uses the `# %%` cell-marker
format, which VS Code and Jupyter (via `jupytext`) both recognize as notebook cells —
open it directly in either, or run `jupytext --to notebook analysis.py` to generate
a `.ipynb` file.

## Project structure

```
.
├── analysis.py       # full pipeline: cleaning -> K-Modes -> K-Means -> map
├── requirements.txt
├── data/              # place the DfT CSV here (not tracked in git)
└── outputs/           # generated map + figures land here (not tracked in git)
```
