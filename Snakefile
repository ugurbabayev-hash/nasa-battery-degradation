from pathlib import Path

DATA = "data/battery_cycle_level_dataset_CLEAN_FINAL.csv"


rule all:
    input:
        "results/tables/descriptive_statistics.csv",
        "results/tables/battery_summary.csv",
        "results/tables/pearson_correlations.csv",
        "results/figures/capacity_by_cycle.png",
        "results/figures/temperature_and_soh.png",
        "results/figures/correlation_heatmap.png",
        "data/processed/train.csv",
        "data/processed/test.csv",
        "results/tables/model_parameters.csv",
        "results/tables/model_metrics.csv",
        "results/tables/model_comparison.csv",
        "results/tables/baseline_metrics.csv",
        "results/tables/baseline_summary.csv",
        "results/tables/predictions.csv",
        "results/figures/actual_vs_predicted.png",
        "results/figures/residual_plots.png",
        "results/figures/error_comparison.png"


rule download_data:
    input:
        [DATA] if Path(DATA).exists() else [],
        "download_data.py",
        "src/load_data.py"
    # Only the marker may be removed during forced runs.
    output:
        touch("data/processed/dataset.ok")
    shell:
        "python download_data.py"


rule explore:
    input:
        "data/processed/dataset.ok",
        "src/load_data.py",
        "src/explore.py"
    output:
        "results/tables/descriptive_statistics.csv",
        "results/tables/battery_summary.csv",
        "results/tables/pearson_correlations.csv",
        "results/figures/capacity_by_cycle.png",
        "results/figures/temperature_and_soh.png",
        "results/figures/correlation_heatmap.png"
    shell:
        "python src/explore.py"


rule preprocess:
    input:
        "data/processed/dataset.ok",
        "src/load_data.py",
        "config.yaml",
        "src/preprocess.py"
    output:
        "data/processed/train.csv",
        "data/processed/test.csv"
    shell:
        "python src/preprocess.py"


rule fit_models:
    input:
        "data/processed/train.csv",
        "src/models.py"
    output:
        "results/tables/model_parameters.csv"
    shell:
        "python src/models.py"


rule evaluate:
    input:
        "data/processed/train.csv",
        "data/processed/test.csv",
        "results/tables/model_parameters.csv",
        "src/models.py",
        "src/evaluate.py"
    output:
        "results/tables/model_metrics.csv",
        "results/tables/model_comparison.csv",
        "results/tables/baseline_metrics.csv",
        "results/tables/baseline_summary.csv",
        "results/tables/predictions.csv"
    shell:
        "python src/evaluate.py"


rule visualize:
    input:
        "results/tables/predictions.csv",
        "results/tables/model_comparison.csv",
        "results/tables/baseline_summary.csv",
        "src/visualize.py"
    output:
        "results/figures/actual_vs_predicted.png",
        "results/figures/residual_plots.png",
        "results/figures/error_comparison.png"
    shell:
        "python src/visualize.py"
