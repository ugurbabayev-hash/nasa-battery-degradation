import os
import pandas as pd
import matplotlib.pyplot as plt


# Read existing table from results/tables and save plot to results/figures
input_file = "results/tables/predictions.csv"
output_folder = "results/figures"

# Make sure the output folder exists
os.makedirs(output_folder, exist_ok=True)

# Load CSV table
df = pd.read_csv(input_file)

# Use first two columns for a simple line plot
x_col = df.columns[0]
y_col = df.columns[1]

plt.figure(figsize=(7, 4.5))
plt.plot(df[x_col], df[y_col], marker="o", markersize=3)
plt.title("Battery Degradation Visualization")
plt.xlabel(x_col)
plt.ylabel(y_col)
plt.grid(True, alpha=0.3)

# Save figure directly to file
plt.savefig(f"{output_folder}/student_visualize.png", dpi=300, bbox_inches="tight")
plt.close()

print("Saved plot to results/figures/student_visualize.png")