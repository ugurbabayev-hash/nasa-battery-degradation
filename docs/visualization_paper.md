# My Part: Making Graphs for Battery Capacity Predictions

## 1. Why I Made These Graphs
In our group project, we look at how battery capacity goes down over cycles. Just looking at numbers in tables was a bit hard for me to understand at first, so I worked on `src/visualize.py` to draw simple graphs from the results. Seeing lines and bars makes it much easier to see how the models behave and where they make mistakes.

## 2. How My Code Works
I am still learning Python, so I kept my code simple and direct using `pandas` and `matplotlib`. My script reads two CSV files that come from the model part:
- `results/tables/predictions.csv` (using columns like `battery_id`, `cycle`, `model`, `actual_capacity`, `predicted_capacity`, and `residual`)
- `results/tables/model_comparison.csv` (using columns like `model`, `mean_rmse`, and `mean_mae`)

Instead of using column numbers, I wrote the column names directly so it is easier for me to read and less confusing. Then the script loops through the batteries and models and saves three PNG pictures in `results/figures/`:
- `actual_vs_predicted.png`: shows the real capacity line and the predicted lines across cycles so we can compare them by eye.
- `residual_plots.png`: shows the residuals across cycles with a line at `0` so we can see if predictions are above or below the real values.
- `error_comparison.png`: a bar chart comparing `mean_rmse` and `mean_mae` for each model.

## 3. What I Saw in the Graphs
Looking at the three graphs, the differences between the models are pretty easy to spot:
- In `actual_vs_predicted.png`, the `exponential` model line follows the real capacity drop closer than the `linear` line, which stays a bit too high later on.
- In `residual_plots.png`, the points for `exponential` stay closer to `0`, while `linear` has bigger gaps as cycles go on.
- In `error_comparison.png`, the bars also show smaller errors for `exponential` (around `0.124` RMSE and `0.112` MAE) than for `linear` (around `0.155` RMSE and `0.140` MAE).

## 4. Conclusion
Even though my script is simple, it helped me understand the model results much better and gave our team clear images to put in the report. If we add more batteries or another model later, I can probably reuse mostly the same code with small edits.
