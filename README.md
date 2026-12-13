# Modeling Lithium-Ion Battery Capacity Degradation Using Statistical and Numerical Methods

Computer Science for Physics and Chemistry (CSPC) · French-Azerbaijani University (UFAZ), Baku, Azerbaijan

## Authors

Ugur Babayev, Ibrahim Ibrahimli, Isa Mahammadov, Ruslan Hasanov, Aliasgar Gasimov, and Ramal Farzaliyev

## Research Question

Which mathematical model best describes and predicts lithium-ion battery capacity degradation across charge–discharge cycles?

We compare linear, exponential, and quadratic models by how accurately they predict capacity on later cycles of the same battery.

## Dataset Description

The [NASA Battery Cycle-Level Dataset](https://www.kaggle.com/datasets/yashxss/nasa-battery-cycle-level-dataset) contains 1,415 observations from 34 batteries. The [input CSV](data/battery_cycle_level_dataset_CLEAN_FINAL.csv) is included in the repository.

Each row represents one recorded cycle for one battery. The table below describes the seven columns in the cycle-level CSV.

| Column | Description |
| --- | --- |
| `battery_id` | Identifier used to group observations from the same battery, such as `B0005`. |
| `cycle` | Cycle number within the battery's record. It determines the order of observations. |
| `voltage` | Voltage reported for the cycle, in volts (V). |
| `temperature` | Temperature reported for the cycle, in degrees Celsius (°C). |
| `capacity` | Discharge capacity in ampere-hours (Ah), the quantity the models predict. |
| `soh` | State of health, expressed as the ratio of current capacity to the battery's first recorded capacity. |
| `rul` | Remaining useful life label, equal to the last recorded cycle number minus the current cycle number. |

The definitions of `soh` and `rul` match the values in the supplied CSV. A `rul` of zero marks the end of a record and does not establish that the battery failed at that point.

## Methods

The workflow checks the schema, missing and invalid values, and duplicate battery–cycle pairs. Exploratory analysis covers capacity by cycle, temperature, state of health (SoH), and Pearson correlations across the dataset.

For modeling, we retain the 11 batteries with at least 50 observations each. We sort each battery's records by cycle and use the earliest 70% (rounded down) for training and the remainder for testing. This gives 788 training and 343 test observations.

We fit each model separately for each battery using only its training observations. Cycle number is the sole predictor. We use polynomial least squares for the linear and quadratic models and nonlinear least squares for the exponential model.

## Results

The [model comparison](results/tables/model_comparison.csv) gives each battery equal weight. We calculate root mean squared error (RMSE), mean absolute error (MAE), and the coefficient of determination (R²) on each battery's test observations, then average each metric across batteries.

| Model | Capacity at cycle $n$ | Mean RMSE (Ah) | Mean MAE (Ah) | Mean R² |
| --- | --- | ---: | ---: | ---: |
| Exponential | $a e^{-bn}$ | 0.1244 | 0.1119 | −8.28 |
| Linear | $a + bn$ | 0.1548 | 0.1402 | −12.27 |
| Quadratic | $a + bn + cn^2$ | 0.1747 | 0.1587 | −10.66 |

**Among the three fitted models, the exponential model had the lowest mean RMSE and MAE.** It also had the lowest [test RMSE](results/tables/model_metrics.csv) for 7 of the 11 batteries. The quadratic model had the lowest RMSE for the other 4.

### Naive baseline

For each battery, the baseline predicts its last training capacity for every test cycle. We calculate [per-battery metrics](results/tables/baseline_metrics.csv) and give each battery the same weight in the [baseline summary](results/tables/baseline_summary.csv).

The baseline achieved a mean RMSE of **0.0982 Ah**, a mean MAE of **0.0862 Ah**, and a mean R² of **−2.27**. Both mean errors were lower than those of all three fitted models on this split.

## Visualizations

The [exploratory analysis script](src/explore.py) generates the first three figures from the full dataset.

### Capacity by cycle

Each panel shows one battery. The panels allow comparison of capacity changes across batteries with different record lengths.

![Discharge capacity plotted against cycle number for each battery](results/figures/capacity_by_cycle.png)

### Temperature and state of health

The histograms show the distribution of temperature and SoH across recorded cycles. Batteries with longer records contribute more observations to these plots.

![Side-by-side histograms of temperature and state of health](results/figures/temperature_and_soh.png)

### Correlations between variables

The heatmap shows Pearson correlations between the numeric columns. The values summarize associations across all batteries and cannot establish causal effects.

![Pearson correlation matrix for cycle, voltage, temperature, capacity, SoH, and RUL](results/figures/correlation_heatmap.png)

### Actual and predicted capacity

Each panel shows one battery's test cycles. The solid line shows measured capacity and the dashed lines show predictions from the three fitted models. The panels use separate axis scales.

![Measured and predicted test capacity for each battery](results/figures/actual_vs_predicted.png)

### Residuals

Residuals equal measured capacity minus predicted capacity. Points above zero indicate underprediction. The plot combines test cycles from all selected batteries.

![Residuals by cycle for the three fitted models](results/figures/residual_plots.png)

### Error comparison

The bars compare mean RMSE and MAE for the three fitted models and the naive baseline. Each battery has equal weight.

![Mean test errors in ampere-hours for the fitted models and naive baseline](results/figures/error_comparison.png)

## Limitations

- **Negative R².** All three models had negative mean R². For an individual battery, a negative R² means the model produced a larger sum of squared errors than a constant prediction equal to the test mean. This mean is a reference for scoring and is unknown at prediction time.
- **Single predictor.** The models use cycle number alone. They cannot account directly for differences in temperature or voltage between cycles.
- **Battery selection.** The minimum record length limits the comparison to 11 of the 34 batteries. The results may differ for batteries with shorter records.
- **Extrapolation.** The models extend trends from earlier cycles into a later period. A change in the rate of capacity loss can reduce accuracy. The evaluation covers one chronological split per battery and does not measure performance on unseen batteries.

## Repository Structure

The tree includes the training and test files generated locally by Snakemake.

```text
nasa-battery-degradation/
├── .gitignore
├── LICENSE
├── README.md
├── Snakefile
├── config.yaml
├── download_data.py
├── environment.yml
├── data/
│   ├── LICENSE
│   ├── battery_cycle_level_dataset_CLEAN_FINAL.csv
│   └── processed/
│       ├── dataset.ok
│       ├── train.csv
│       └── test.csv
├── src/
│   ├── load_data.py
│   ├── explore.py
│   ├── preprocess.py
│   ├── models.py
│   ├── evaluate.py
│   └── visualize.py
├── tests/
│   ├── test_load_data.py
│   ├── test_models.py
│   ├── test_preprocess.py
│   └── test_evaluate.py
└── results/
    ├── figures/
    │   ├── capacity_by_cycle.png
    │   ├── temperature_and_soh.png
    │   ├── correlation_heatmap.png
    │   ├── actual_vs_predicted.png
    │   ├── residual_plots.png
    │   └── error_comparison.png
    └── tables/
        ├── baseline_metrics.csv
        ├── baseline_summary.csv
        ├── battery_summary.csv
        ├── descriptive_statistics.csv
        ├── pearson_correlations.csv
        ├── model_parameters.csv
        ├── model_metrics.csv
        ├── model_comparison.csv
        └── predictions.csv
```

## Installation and Usage

### Set up the environment

Install Git and Conda. If you already have a local copy, start with the Conda commands in the repository root.

```bash
git clone https://github.com/ugurbabayev-hash/nasa-battery-degradation.git
cd nasa-battery-degradation
conda env create -f environment.yml
conda activate battery
```

### Download or validate the dataset

Snakemake handles this step automatically. To run it separately, use the following command.

```bash
python download_data.py
```

The script validates the included CSV without replacing it. If the file is missing, the script uses KaggleHub to download it and then validates it.

If the automatic download fails, download the [Kaggle dataset](https://www.kaggle.com/datasets/yashxss/nasa-battery-cycle-level-dataset) manually. Extract `battery_cycle_level_dataset_CLEAN_FINAL.csv` into `data/` and rerun the script.

### Run the tests and workflow

```bash
python -m pytest -q
snakemake --cores 1
```

All 51 tests passed and the full Snakemake workflow completed successfully in a Conda environment on Linux.

[config.yaml](config.yaml) sets the minimum observations per battery (`min_rows: 50`) and the training percentage (`train_percent: 70`). Changing either setting makes Snakemake rerun preprocessing and the downstream modeling steps. The results above use the default settings.

The default target, `all`, lists the required outputs. Snakemake runs the rules needed to produce missing or outdated files. Use `snakemake --cores 1 --forceall` to regenerate all outputs, including those already in the repository.

The `explore` and `preprocess` rules read the input CSV independently. Model fitting depends on the training split. Evaluation uses the fitted parameters and test split, plus the training split for the baseline. The `visualize` rule then runs [visualize.py](src/visualize.py) using the predictions, model comparison, and baseline summary.

| Rule | Outputs |
| --- | --- |
| `download_data` | Validates or downloads the CSV and creates `data/processed/dataset.ok`. Only this marker is a rule output, so forced runs preserve the original CSV. |
| `explore` | Descriptive statistics, battery summaries, and Pearson correlations in [results/tables](results/tables/), plus exploratory plots in [results/figures](results/figures/) |
| `preprocess` | Chronological splits in `data/processed/train.csv` and `data/processed/test.csv` |
| `fit_models` | [Fitted parameters](results/tables/model_parameters.csv) for each battery and model |
| `evaluate` | [Per-battery metrics](results/tables/model_metrics.csv), [model comparison](results/tables/model_comparison.csv), [predictions and residuals](results/tables/predictions.csv), and separate baseline metrics and summary |
| `visualize` | Actual vs predicted capacity, residual plots, and error comparison in [results/figures](results/figures/) |

Run pytest separately from Snakemake.

## Team contributions

| Team member | Contributions |
| --- | --- |
| Ugur Babayev | Repository setup, data loading, validation, exploratory analysis, preprocessing, model implementation, evaluation, Snakemake and environment configuration |
| Ibrahim Ibrahimli | Model unit tests and pipeline testing |
| Isa Mahammadov | Data validation unit tests |
| Ruslan Hasanov | Dataset acquisition and download script |
| Aliasgar Gasimov | Repository documentation |
| Ramal Farzaliyev | Model evaluation figures for actual and predicted capacity, residuals, and error comparison |

## AI use disclosure

The team used Gemini for brainstorming and ChatGPT and Codex for assistance with code generation, implementation, debugging, and documentation.

## References

1. NASA Ames Prognostics Center of Excellence. [Li-ion Battery Aging Datasets](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets). NASA Open Data Portal. Experimental procedures and measurement units.
2. Saha, B., & Goebel, K. (2009). [Modeling Li-ion Battery Capacity Depletion in a Particle Filtering Framework](https://www.papers.phmsociety.org/index.php/phmconf/article/download/1614/578). *Annual Conference of the Prognostics and Health Management Society*. Background on empirical capacity modeling.

## Licenses

The software is licensed under the [MIT License](LICENSE). The dataset is distributed under the [Apache License 2.0](data/LICENSE).
