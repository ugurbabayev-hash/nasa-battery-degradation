import os
import pandas as pd
import matplotlib.pyplot as plt

# 1. Read input CSV files
pred_file = "results/tables/predictions.csv"
comp_file = "results/tables/model_comparison.csv"
output_folder = "results/figures"

os.makedirs(output_folder, exist_ok=True)

pred_df = pd.read_csv(pred_file)
comp_df = pd.read_csv(comp_file)

# 2. Actual vs predicted capacity by cycle for each battery across all models
batteries = pred_df["battery_id"].unique()
models = pred_df["model"].unique()

plt.figure(figsize=(8, 5))
for bat in batteries:
    sub_bat = pred_df[pred_df["battery_id"] == bat].sort_values("cycle")
    first_model = models[0]
    actual_sub = sub_bat[sub_bat["model"] == first_model]
    plt.plot(
        actual_sub["cycle"],
        actual_sub["actual_capacity"],
        label=f"{bat} - Actual",
        linewidth=2,
    )
    for m in models:
        m_sub = sub_bat[sub_bat["model"] == m]
        plt.plot(
            m_sub["cycle"],
            m_sub["predicted_capacity"],
            linestyle="--",
            label=f"{bat} - {m} predicted",
        )

plt.title("Actual vs Predicted Capacity by Cycle")
plt.xlabel("Cycle")
plt.ylabel("Capacity")
plt.grid(True, alpha=0.3)
plt.legend(fontsize=8, ncol=2)
plt.savefig(f"{output_folder}/actual_vs_predicted.png", dpi=300, bbox_inches="tight")
plt.close()

# 3. Residual plots across models
plt.figure(figsize=(8, 5))
for m in models:
    m_df = pred_df[pred_df["model"] == m]
    plt.scatter(m_df["cycle"], m_df["residual"], label=m, alpha=0.6, s=15)

plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Residual Plots Across Models")
plt.xlabel("Cycle")
plt.ylabel("Residual")
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig(f"{output_folder}/residual_plots.png", dpi=300, bbox_inches="tight")
plt.close()

# 4. Bar chart comparing mean RMSE and mean MAE across models
x_pos = range(len(comp_df))
width = 0.35

plt.figure(figsize=(7, 4.5))
plt.bar(
    [i - width / 2 for i in x_pos],
    comp_df["mean_rmse"],
    width=width,
    label="Mean RMSE",
)
plt.bar(
    [i + width / 2 for i in x_pos],
    comp_df["mean_mae"],
    width=width,
    label="Mean MAE",
)

plt.xticks(list(x_pos), comp_df["model"])
plt.title("Mean RMSE and Mean MAE by Model")
plt.xlabel("Model")
plt.ylabel("Error")
plt.grid(True, axis="y", alpha=0.3)
plt.legend()
plt.savefig(f"{output_folder}/error_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved all 3 plots to results/figures/")