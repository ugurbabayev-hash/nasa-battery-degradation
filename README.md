# Lithium-Ion Battery Capacity Degradation Analysis

**Modeling Capacity Fade and State of Health (SOH) Across Charge–Discharge Cycles: A Computational Investigation**

**Authors:** Ugur Babayev, Ibrahim Ibrahimli, Isa, Ruslan Hasanov, Aliasgar

Computer Science for Physics and Chemistry (CSPC) · French-Azerbaijani University (UFAZ), Baku, Azerbaijan

This project investigates how empirical parametric degradation models capture capacity fade and State of Health (SOH) evolution in lithium-ion batteries using cycle-level measurements from the NASA Ames Prognostics dataset. It combines automated dataset acquisition, exploratory statistical and thermal diagnostics, chronological train/test partitioning, nonlinear curve fitting, and out-of-sample extrapolation benchmarking in an end-to-end Python workflow.

The objective is to evaluate and compare classical parametric aging laws (linear, exponential, and quadratic) on established cycling records, not to build a full electrochemical continuum simulation or propose a new cell chemistry. The analysis is automated using Snakemake and verified with pytest.

## Contents

* [Research question](#research-question)
* [Dataset](#dataset)
* [Installation](#installation)
* [Reproducing the analysis](#reproducing-the-analysis)
* [Scientific methods](#scientific-methods)
* [Results](#results)
* [Limitations](#limitations)
* [Running tests](#running-tests)
* [Building the paper](#building-the-paper)
* [Repository structure](#repository-structure)
* [Team contributions](#team-contributions)
* [AI use disclosure](#ai-use-disclosure)
* [References](#references)
* [License](#license)

---

## Research question

Can standard cycle-level parametric degradation laws—linear, exponential, and quadratic—accurately extrapolate lithium-ion battery discharge capacity and State of Health (SOH) from early cycling history to late-life regimes, and how do operating temperature and capacity regeneration dynamics limit out-of-sample predictive accuracy?

The investigation connects three complementary components: exploratory diagnostics quantifying capacity loss and thermal correlations across 34 cells, chronological per-cell train/test splitting (70% / 30%) without future data leakage, and quantitative comparison of fitted degradation trajectories against held-out late-cycle measurements.

---

## Dataset

The primary dataset is the public [NASA Battery Cycle-Level Dataset](https://www.kaggle.com/datasets/yashxss/nasa-battery-cycle-level-dataset), compiled from the NASA Ames Prognostics Center of Excellence (PCoE) lithium-ion battery aging experiments [1]. The cleaned cycle-level table is stored locally as `data/battery_cycle_level_dataset_CLEAN_FINAL.csv` and can also be fetched via `download_data.py`.

| Property | Value |
| :--- | :--- |
| Source | NASA Ames PCoE / Kaggle Cycle-Level Release |
| Local file | `data/battery_cycle_level_dataset_CLEAN_FINAL.csv` |
| Total cells in raw table | 34 battery cells (`B0005` through `B0056`) |
| Cells retained for modeling (`≥ 50` cycles) | 11 cells (`B0005`–`B0007`, `B0018`, `B0042`–`B0048`) |
| Cycle depth range (modeled cells) | 66 to 168 discharge cycles per cell |
| Key variables | `battery_id`, `cycle`, `capacity` (Ah), State of Health (SOH), temperature |
| Format | CSV (comma-separated values) |
| Dataset license | Apache License 2.0 (`data/LICENSE`) |

The data ingestion module (`src/load_data.py`) verifies file existence, required schema columns, and finite numerical entries prior to exploratory analysis and model fitting.

### Modeled battery cells summary

Cells with fewer than 50 recorded cycles (such as single-cycle entries `B0034`–`B0038`, `B0051`–`B0056`, or short tests `B0025`–`B0033`) are retained in exploratory summaries (`results/tables/battery_summary.csv`) but excluded from train/test splitting (`src/preprocess.py`) to ensure meaningful longitudinal trajectories:

| Battery ID | Cycles | Initial Capacity (Ah) | Final Capacity (Ah) | Capacity Loss (%) |
| :--- | :---: | :---: | :---: | :---: |
| `B0005` | 168 | 1.862 | 1.328 | 28.67% |
| `B0006` | 155 | 2.061 | 1.246 | 39.56% |
| `B0007` | 168 | 1.919 | 1.457 | 24.08% |
| `B0018` | 132 | 1.863 | 1.353 | 27.39% |
| `B0042` | 99 | 1.769 | 1.411 | 20.24% |
| `B0043` | 66 | 1.732 | 1.308 | 24.47% |
| `B0044` | 66 | 1.689 | 1.251 | 25.96% |
| `B0045` | 70 | 1.213 | 0.749 | 38.23% |
| `B0046` | 69 | 1.798 | 1.242 | 30.95% |
| `B0047` | 69 | 1.706 | 1.189 | 30.33% |
| `B0048` | 69 | 1.660 | 1.225 | 26.19% |

---

## Installation

The scientific workflow uses Python 3.11.16, NumPy, SciPy, pandas, Matplotlib, scikit-learn, pytest, and Snakemake. All primary dependency versions are pinned in `environment.yml`.

Prerequisites:

* Git and Conda (or a compatible environment manager).
* Internet access for initial Conda environment creation (and optional dataset download via `kagglehub`).
* A LaTeX installation with `latexmk` and the `acmart` document class to compile the manuscript locally.

Clone the repository and create the Conda environment:

```bash
git clone [https://github.com/ugurbabayev-hash/nasa-battery-degradation.git](https://github.com/ugurbabayev-hash/nasa-battery-degradation.git)
cd nasa-battery-degradation
conda env create -f environment.yml
conda activate battery