# Lithium-Ion Battery Capacity Degradation Analysis

**Modeling Capacity Fade and State of Health (SOH) Across Charge–Discharge Cycles: A Computational Investigation**

**Authors:** Ugur Babayev, Ibrahim Ibrahimli, Isa Mahammadov, Ruslan Hasanov, Aliasgar Gasimov

Computer Science for Physics and Chemistry (CSPC) · French-Azerbaijani University (UFAZ), Baku, Azerbaijan

This project investigates how classical empirical degradation models capture discharge capacity fade and State of Health (SOH) evolution in lithium-ion batteries across repeated charge–discharge cycles. Using cycle-level experimental measurements derived from the NASA Ames Prognostics Center of Excellence (PCoE) battery aging dataset, the workflow integrates automated dataset acquisition and schema validation, exploratory statistical and thermal diagnostics, chronological per-cell train/test partitioning, linear and nonlinear curve fitting, and out-of-sample extrapolation benchmarking.

The objective is to evaluate and compare three parametric degradation laws—linear, exponential, and quadratic—on established cycling records, not to construct a full electrochemical continuum simulation or propose a new cell chemistry. The entire computational workflow is configured via `Snakefile`, pinned in `environment.yml`, and verified with `pytest`.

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

Can standard cycle-level parametric degradation laws—linear, exponential, and quadratic—accurately extrapolate lithium-ion battery discharge capacity and State of Health (SOH) from early cycling history to late-life regimes, and how do operating temperature, rest-induced capacity regeneration, and accelerated late-life aging limit out-of-sample predictive accuracy?

The investigation connects three complementary components:
1. **Exploratory diagnostics (`src/explore.py`):** Quantifying capacity fade percentages, feature distributions, and pairwise Pearson correlations across all 34 cells (1,415 total cycle records).
2. **Leakage-free chronological splitting (`src/preprocess.py`):** Filtering for cells with sufficient cycling depth ($\ge 50$ cycles) and partitioning each cell independently along its own timeline (70% training / 30% testing) without shuffling.
3. **Parametric curve fitting and extrapolation benchmarking (`src/models.py`, `src/evaluate.py`):** Fitting linear, exponential, and quadratic laws on early cycles and evaluating out-of-sample error metrics ($\mathrm{RMSE}$, $\mathrm{MAE}$, $R^2$) on held-out late cycles.

---

## Dataset

The primary dataset is the public [NASA Battery Cycle-Level Dataset](https://www.kaggle.com/datasets/yashxss/nasa-battery-cycle-level-dataset), compiled from the NASA Ames Prognostics Center of Excellence (PCoE) lithium-ion battery aging experiments [1]. The cleaned cycle-level table is stored locally at `data/battery_cycle_level_dataset_CLEAN_FINAL.csv` and can also be automatically downloaded and verified using `download_data.py`.

| Property | Value |
| :--- | :--- |
| Source | NASA Ames PCoE / Kaggle Cycle-Level Release (`yashxss/nasa-battery-cycle-level-dataset`) |
| Local file | `data/battery_cycle_level_dataset_CLEAN_FINAL.csv` |
| Total observations | 1,415 discharge cycle records |
| Total cells in raw table | 34 battery cells (`B0005` through `B0056`) |
| Cells retained for modeling ($\ge 50$ cycles) | 11 cells (`B0005`–`B0007`, `B0018`, `B0042`–`B0048`) |
| Cycle depth range (modeled cells) | 66 to 168 discharge cycles per cell |
| Schema columns (7) | `battery_id`, `cycle`, `voltage` (V), `temperature` (°C), `capacity` (Ah), `soh`, `rul` |
| Format | CSV (comma-separated values) |
| Dataset license | Apache License 2.0 (`data/LICENSE`) |

### Automated data validation (`src/load_data.py`)

Before any analysis runs, `load_data()` enforces strict domain and schema invariants via `check_data()`:
* **Completeness & uniqueness:** Verifies exact presence of all 7 columns, rejects empty tables, NaN/null entries, infinite numeric values, and duplicate `(battery_id, cycle)` pairs.
* **Identifier formatting:** Enforces strict string matching against the regex pattern `^B[0-9]{4}$` with no leading or trailing whitespace.
* **Physical & domain bounds:** Requires `cycle` to be positive integers ($\ge 1$), `capacity` and `voltage` to be strictly positive ($> 0$), `rul` (Remaining Useful Life) to be non-negative integers ($\ge 0$), and `soh` to be non-negative ($\ge 0$).

### Descriptive statistics across all 1,415 cycle observations

Recorded in `results/tables/descriptive_statistics.csv`:

| Variable | Mean | Std. Dev. | Min | Median (50%) | Max |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cycle` | 55.39 | 42.73 | 1.00 | 43.00 | 168.00 |
| `voltage` (V) | 3.421 | 0.166 | 2.530 | 3.453 | 3.753 |
| `temperature` (°C) | 26.59 | 13.20 | 7.68 | 31.14 | 55.00 |
| `capacity` (Ah) | 1.501 | 0.317 | 0.520 | 1.504 | 2.499 |
| `soh` | 0.849 | 0.119 | 0.604 | 0.850 | 1.049 |
| `rul` (cycles) | 54.18 | 43.71 | 0.00 | 43.00 | 167.00 |

### Modeled battery cells summary ($\ge 50$ cycles)

Cells with fewer than 50 recorded cycles (such as single-cycle entries `B0034`–`B0038`, `B0051`–`B0056`, or short tests `B0025`–`B0033`, `B0039`–`B0041`, `B0049`–`B0050`, `B0053`) are included in global exploratory tables (`results/tables/battery_summary.csv`) but excluded by `src/preprocess.py` (`MIN_ROWS = 50`) so each modeled trajectory has sufficient longitudinal depth:

| Battery ID | Cycles | Train / Test Split | Initial Capacity (Ah) | Final Capacity (Ah) | Capacity Loss (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0005` | 168 | 117 / 51 | 1.862 | 1.328 | 28.67% |
| `B0006` | 155 | 108 / 47 | 2.061 | 1.246 | 39.56% |
| `B0007` | 168 | 117 / 51 | 1.919 | 1.457 | 24.08% |
| `B0018` | 132 | 92 / 40 | 1.863 | 1.353 | 27.39% |
| `B0042` | 99 | 69 / 30 | 1.769 | 1.411 | 20.24% |
| `B0043` | 66 | 46 / 20 | 1.732 | 1.308 | 24.47% |
| `B0044` | 66 | 46 / 20 | 1.689 | 1.251 | 25.96% |
| `B0045` | 70 | 49 / 21 | 1.213 | 0.749 | 38.23% |
| `B0046` | 69 | 48 / 21 | 1.798 | 1.242 | 30.95% |
| `B0047` | 69 | 48 / 21 | 1.706 | 1.189 | 30.33% |
| `B0048` | 69 | 48 / 21 | 1.660 | 1.225 | 26.19% |

---

## Installation

The scientific workflow uses Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3, Matplotlib 3.11.2, scikit-learn 1.9.1, pytest 9.2.0, and Snakemake 9.22.0. All primary dependency versions are pinned in `environment.yml`.

Prerequisites:

* Git and Conda (or Mamba / compatible environment manager).
* Internet access for initial Conda environment creation (and optional dataset retrieval via `kagglehub==0.3.12`).
* A LaTeX installation with `latexmk` and the `acmart` document class to compile the manuscript locally.

Clone the repository and create the Conda environment:

    git clone https://github.com/ugurbabayev-hash/nasa-battery-degradation.git
    cd nasa-battery-degradation
    conda env create -f environment.yml
    conda activate battery

If the environment already exists, activate it instead of creating it again. Confirm the active Python and Snakemake installations:

    python --version
    snakemake --version

The environment specifies Python 3.11.16 and Snakemake 9.22.0. If your shell still resolves `python` to the system interpreter after activation, check `command -v python` and your `PATH` ordering.

---

## Reproducing the analysis

From the repository root, with the `battery` environment active:

    snakemake --cores 1

Snakemake manages all file dependencies and executes four sequential rules (`explore` → `preprocess` → `fit_models` → `evaluate`) to generate every intermediate split, summary table, and figure.

To inspect the execution DAG and planned jobs without running the analysis:

    snakemake --cores 1 -n

Generated artifacts are stored under `data/processed/` and `results/`. The primary outputs produced by the workflow are:

| Output | Rule | Description |
| :--- | :---: | :--- |
| `results/tables/descriptive_statistics.csv` | `explore` | Summary statistics (count, mean, std, quartiles) across numeric columns |
| `results/tables/battery_summary.csv` | `explore` | Per-battery observation count, initial/final capacity, and percentage loss |
| `results/tables/pearson_correlations.csv` | `explore` | $6 \times 6$ pairwise Pearson correlation matrix |
| `results/figures/capacity_by_cycle.png` | `explore` | 34-panel grid of discharge capacity vs. cycle number (300 DPI) |
| `results/figures/temperature_and_soh.png` | `explore` | Histograms (25 bins) of operating temperature and SOH (300 DPI) |
| `results/figures/correlation_heatmap.png` | `explore` | Annotated diverging correlation heatmap (`RdBu_r`, 300 DPI) |
| `data/processed/train.csv` | `preprocess` | Chronological first 70% of cycles across the 11 retained cells (786 rows) |
| `data/processed/test.csv` | `preprocess` | Chronological final 30% of cycles across the 11 retained cells (345 rows) |
| `results/tables/model_parameters.csv` | `fit_models` | Fitted parameters $(a, b, c)$ for all 33 `(battery_id, model)` combinations |
| `results/tables/model_metrics.csv` | `evaluate` | Per-battery test-set $\mathrm{RMSE}$, $\mathrm{MAE}$, and $R^2$ |
| `results/tables/model_comparison.csv` | `evaluate` | Mean $\mathrm{RMSE}$, $\mathrm{MAE}$, and $R^2$ ranked across models |
| `results/tables/predictions.csv` | `evaluate` | Cycle-by-cycle actual capacity, predicted capacity, and residuals |

Generated files may not be present immediately after cloning the repository on a clean checkout. Run `snakemake --cores 1` before attempting to open them.

---

## Scientific methods

### Electrochemical degradation & State of Health (SOH)

Lithium-ion cells undergo irreversible capacity fade during repeated charge–discharge cycling driven by solid-electrolyte interphase (SEI) layer growth on the anode, loss of cyclable lithium inventory, and structural degradation of active electrode materials [2]. Cell health at cycle $n$ is quantified via State of Health ($\mathrm{SOH}$) and Remaining Useful Life ($\mathrm{RUL}$):

$$\mathrm{SOH}(n) = \frac{C(n)}{C_0}$$

where $C(n)$ is the measured discharge capacity (in Ah) at cycle $n$ and $C_0$ is the nominal initial capacity. Percentage capacity loss over a cell's recorded lifespan (`src/explore.py`) is computed as:

$$\Delta C_{\%} = 100 \times \frac{C_{\mathrm{initial}} - C_{\mathrm{final}}}{C_{\mathrm{initial}}}$$

### Exploratory correlation analysis (`src/explore.py`)

Pairwise linear relationships among the six numeric variables (`cycle`, `voltage`, `temperature`, `capacity`, `soh`, `rul`) are quantified using the sample Pearson correlation coefficient $r$:

$$r_{xy} = \frac{\sum_{i=1}^{N} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{N} (x_i - \bar{x})^2 \sum_{i=1}^{N} (y_i - \bar{y})^2}}$$

### Chronological train/test partitioning (`src/preprocess.py`)

To prevent temporal data leakage from future cycles into parameter estimation, `split_data()` filters for batteries with at least `MIN_ROWS = 50` cycles, sorts each cell strictly by ascending `cycle`, and splits each cell's timeline at index $\lfloor 0.70 \times N_{\mathrm{cell}} \rfloor$ (`TRAIN_PERCENT = 70`) without shuffling. An explicit relational join check asserts that `train` and `test` share zero `(battery_id, cycle)` pairs.

### Parametric degradation models (`src/models.py`)

For each of the 11 retained cells, three empirical capacity-fade laws are fitted independently as functions of cycle index $n$:

1. **Linear degradation model** (ordinary least squares via `numpy.polynomial.polynomial.polyfit` with degree 1):
   $$\hat{C}_{\mathrm{lin}}(n) = a + b n$$

2. **Exponential degradation model** (nonlinear least squares via `scipy.optimize.curve_fit`, initialized at $p_0 = (\bar{C}_{\mathrm{train}}, 0.0)$, with `OptimizeWarning` promoted to a strict exception to reject non-identifiable covariance fits):
   $$\hat{C}_{\mathrm{exp}}(n) = a \, e^{-b n}$$

3. **Quadratic degradation model** (second-order polynomial least squares via `polyfit` with degree 2 and explicit design-matrix rank verification):
   $$\hat{C}_{\mathrm{quad}}(n) = a + b n + c n^2$$

### Out-of-sample evaluation metrics (`src/evaluate.py`)

Fitted parameters are extrapolated onto the held-out final 30% of cycles ($n \in \text{test}$) and evaluated per battery and model using Root Mean Squared Error ($\mathrm{RMSE}$), Mean Absolute Error ($\mathrm{MAE}$), and the coefficient of determination ($R^2$):

$$\mathrm{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (C_i - \hat{C}_i)^2}, \qquad \mathrm{MAE} = \frac{1}{N} \sum_{i=1}^{N} |C_i - \hat{C}_i|, \qquad R^2 = 1 - \frac{\sum_{i=1}^{N} (C_i - \hat{C}_i)^2}{\sum_{i=1}^{N} (C_i - \bar{C}_{\mathrm{test}})^2}$$

---

## Results

The values below correspond to the recorded Snakemake outputs in `results/tables/pearson_correlations.csv`, `results/tables/model_comparison.csv`, and `results/tables/model_metrics.csv`.

### Pairwise Pearson correlations (`results/tables/pearson_correlations.csv`)

Linear correlations across all 1,415 cycle observations:

| Variable | `cycle` | `voltage` | `temperature` | `capacity` | `soh` | `rul` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cycle` | 1.00 | 0.04 | 0.03 | −0.26 | **−0.62** | −0.36 |
| `voltage` | 0.04 | 1.00 | 0.25 | 0.47 | 0.26 | 0.37 |
| `temperature` | 0.03 | 0.25 | 1.00 | **0.54** | 0.42 | 0.17 |
| `capacity` | −0.26 | 0.47 | **0.54** | 1.00 | **0.64** | 0.45 |
| `soh` | **−0.62** | 0.26 | 0.42 | **0.64** | 1.00 | 0.33 |
| `rul` | −0.36 | 0.37 | 0.17 | 0.45 | 0.33 | 1.00 |

### Aggregate model comparison across test splits (`results/tables/model_comparison.csv`)

Mean out-of-sample error metrics evaluated over the final 30% of cycles across all 11 modeled cells (ranked by `mean_rmse`):

| Model | Formula | Mean RMSE (Ah) | Mean MAE (Ah) | Mean $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **Exponential** | $\hat{C}(n) = a e^{-bn}$ | **0.1244** | **0.1119** | **−8.28** |
| **Linear** | $\hat{C}(n) = a + bn$ | 0.1548 | 0.1402 | −12.27 |
| **Quadratic** | $\hat{C}(n) = a + bn + cn^2$ | 0.1747 | 0.1587 | −10.66 |

### Per-battery test-set error metrics (`results/tables/model_metrics.csv`)

| Battery ID | Exponential RMSE (Ah) | Linear RMSE (Ah) | Quadratic RMSE (Ah) | Exponential $R^2$ | Quadratic $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0005` | **0.0211** | 0.0326 | 0.1614 | **+0.712** | −15.810 |
| `B0006` | 0.0634 | 0.1194 | **0.0268** | −0.625 | **+0.711** |
| `B0007` | **0.0198** | 0.0430 | 0.1024 | **+0.698** | −7.034 |
| `B0018` | **0.0570** | 0.0800 | 0.0906 | −3.300 | −9.872 |
| `B0042` | **0.5686** | 0.7122 | 0.8862 | −12.018 | −30.625 |
| `B0043` | **0.0853** | 0.0866 | 0.2201 | −0.637 | −9.898 |
| `B0044` | **0.0689** | 0.0705 | 0.2207 | −0.270 | −12.004 |
| `B0045` | **0.0821** | 0.0954 | 0.0892 | −25.908 | −30.710 |
| `B0046` | 0.1133 | 0.1331 | **0.0612** | −9.280 | −2.000 |
| `B0047` | 0.1483 | 0.1722 | **0.0295** | −23.968 | **+0.013** |
| `B0048` | 0.1406 | 0.1578 | **0.0332** | −16.497 | **+0.022** |

### Key physical and statistical findings

* **Superior aggregate stability of exponential decay:** The two-parameter exponential law achieves the lowest mean prediction error across the 11 cells ($\mathrm{RMSE} = 0.1244\text{ Ah}$, $\mathrm{MAE} = 0.1119\text{ Ah}$), reducing mean RMSE by **19.6%** compared to the linear model ($0.1548\text{ Ah}$) and **28.8%** compared to the quadratic model ($0.1747\text{ Ah}$), and ranks first on 7 of the 11 individual cells (`B0005`, `B0007`, `B0018`, `B0042`–`B0045`).
* **Strong positive explanatory fit on well-behaved long trajectories:** On long-duration cells `B0005` and `B0007` (168 cycles each), the exponential model explains approximately **71.2%** and **69.8%** of test-set capacity variance ($R^2 = 0.712$ and $0.698$) with RMSE near $0.020\text{ Ah}$.
* **Quadratic extrapolation divergence vs. accelerated late-life decay:** On cells with steady exponential fade (`B0005`, `B0007`, `B0043`, `B0044`), quadratic curvature ($cn^2$) overfits early transients and diverges sharply during extrapolation ($R^2 < -7$). Conversely, on cells exhibiting late-life downward acceleration (`B0006`, `B0046`, `B0047`, `B0048`), the quadratic curve captures the steeper tail better than linear or exponential fits.
* **Anomalous regime shift in `B0042` and negative aggregate $R^2$:** Cell `B0042` exhibits an abrupt capacity drop in its final 30% cycles, producing high extrapolation errors across all three smooth parametric laws ($\mathrm{RMSE} = 0.569$–$0.886\text{ Ah}$). Combined with narrow test-window variance and rest-induced capacity regeneration spikes, this drives the mean out-of-sample $R^2$ below zero when evaluated strictly against the local test-window mean $\bar{C}_{\mathrm{test}}$.
* **Thermal and cycle correlations:** Across the full dataset, `soh` correlates strongly and negatively with `cycle` ($r = -0.62$), while `capacity` exhibits positive cross-cell correlation with operating `temperature` ($r = 0.54$) due to enhanced lithium-ion transport kinetics at elevated test temperatures.

After reproducing the workflow locally, inspect `results/figures/capacity_by_cycle.png`, `results/figures/temperature_and_soh.png`, and `results/figures/correlation_heatmap.png` for visual diagnostics.

---

## Limitations

* **Univariate cycle-index parameterization:** The models in `src/models.py` predict capacity solely as a function of cycle index $n$, without incorporating operating `temperature` or `voltage` as dynamic covariates.
* **Capacity regeneration transients:** Temporary capacity recovery following rest intervals between charge–discharge runs produces sharp upward spikes in measured capacity that smooth monotonic functions cannot track.
* **Regime-shift ("knee point") behavior:** Abrupt transitions from gradual SEI-dominated fade to rapid late-life capacity collapse (notably in `B0042`) violate constant-parameter extrapolation from the first 70% of cycles.
* **Controlled laboratory cycling protocols:** NASA PCoE cells were tested under fixed laboratory load profiles; generalizing fitted decay constants to variable real-world electric vehicle duty cycles requires adaptive state estimation.

Future extensions could incorporate Arrhenius temperature terms, rolling-window parameter re-estimation, or Gaussian Process / Kalman state-space models to track capacity regeneration and knee-point transitions.

---

## Running tests

With the `battery` Conda environment active, run from the repository root using `python -m pytest` (so the repository root is included on `sys.path` for importing `src`):

    python -m pytest -q

The test suite (`tests/test_load_data.py` and `tests/test_models.py`) verifies:
* Schema completeness, missing-value rejection, regex validation of `BXXXX` battery IDs, duplicate `(battery_id, cycle)` detection, and physical domain bounds (`cycle > 0`, `capacity > 0`, `voltage > 0`, `soh >= 0`, `rul >= 0`).
* Exact parameter recovery for linear, exponential, and quadratic models on synthetic noiseless curves, rank-deficiency detection, and rejection of non-convergent `curve_fit` solutions.

A successful Snakemake dry run (`snakemake --cores 1 -n`) indicates that declared outputs exist and are up to date; a full end-to-end reproduction should be verified on a clean checkout.

---

## Building the paper

The manuscript uses the course's ACM two-column LaTeX template (`acmart`). Run the Snakemake workflow first so all figures and summary tables are generated, then copy the figures into the manuscript directory and compile:

    mkdir -p paper/figures
    cp results/figures/capacity_by_cycle.png paper/figures/
    cp results/figures/temperature_and_soh.png paper/figures/
    cp results/figures/correlation_heatmap.png paper/figures/
    cd paper
    latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The compiled manuscript is `paper/main.pdf` (relative to the repository root). Verify that all figures render cleanly and that the compiled document satisfies the course page limit.

---

## Repository structure

    nasa-battery-degradation/
    ├── README.md                 # Project documentation and reproduction guide
    ├── environment.yml           # Pinned Conda environment specification
    ├── Snakefile                 # Automated Snakemake scientific workflow
    ├── download_data.py          # Dataset acquisition and validation helper (KaggleHub)
    ├── LICENSE                   # MIT License for repository source code
    ├── data/
    │   ├── LICENSE               # Apache License 2.0 for NASA dataset
    │   ├── battery_cycle_level_dataset_CLEAN_FINAL.csv
    │   └── processed/            # Generated train.csv and test.csv splits
    ├── src/
    │   ├── load_data.py          # CSV ingestion and strict domain/schema validation
    │   ├── explore.py            # Descriptive statistics, Pearson correlations, and EDA plots
    │   ├── preprocess.py         # Chronological 70/30 per-battery train/test splitting
    │   ├── models.py             # Linear, exponential, and quadratic model fitting
    │   └── evaluate.py           # Out-of-sample RMSE, MAE, R² metrics and predictions
    ├── tests/
    │   ├── test_load_data.py     # Unit tests for data ingestion and validation rules
    │   └── test_models.py        # Unit tests for curve fitting and edge-case handling
    └── results/
        ├── figures/              # Generated 300 DPI PNG figures for manuscript
        └── tables/               # Generated CSV summary, correlation, parameter, and metric tables

---

## Team contributions

| Member | Role & Contributions |
|---|---|
| Ugur Babayev | Repository setup, data loading and validation, exploratory data analysis, preprocessing, mathematical model implementation, parameter estimation, model evaluation, Snakemake workflow, environment configuration, and code integration. |
| Ibrahim Ibrahimli | Mathematical model unit tests and pipeline testing. |
| Isa Mahammadov | Data validation unit tests. |
| Ruslan Hasanov | Dataset acquisition and download script. |
| Aliasgar Gasimov | Repository documentation and manuscript preparation. |
| Ramal Farzaliyev | Model visualization, prediction plots, and residual analysis. |
---

## AI use disclosure

Gemini was used for brainstorming and generating project ideas. ChatGPT and Codex were used to assist with code generation, model implementation, debugging, and documentation.

---

## References

1. Saha, B., & Goebel, K. (2007). *Battery Data Set*. NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.
2. Vetter, J., et al. (2005). Ageing mechanisms in lithium-ion batteries. *Journal of Power Sources*, 147(1–2), 184–195.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Virtanen, P., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261–272.
5. Köster, J., & Rahmann, S. (2012). Snakemake—a scalable bioinformatics workflow engine. *Bioinformatics*, 28(19), 2520–2522.

---

## License

See [LICENSE](LICENSE) for the repository's software license (MIT License). The [NASA Battery Cycle-Level Dataset](https://www.kaggle.com/datasets/yashxss/nasa-battery-cycle-level-dataset) (`data/battery_cycle_level_dataset_CLEAN_FINAL.csv`) is distributed separately under the [Apache License 2.0](data/LICENSE).