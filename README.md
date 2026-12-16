# Diabetes classification with Random Forest and XGBoost

Does adding 77 training records improve how well the models rank positive cases? Both implementations use the same workbook and seed (2026). The comparison uses only test rows shared by both implementations at each split.

## Run the analysis

Keep all seven files together. Open a terminal in this folder with a fresh Python 3.12 virtual environment active. The tested platform is Linux x86-64.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

On platforms without a compatible xgboost-cpu wheel, use xgboost of the same version. The original Claude run used a substitute estimator. The results reported here require XGBoost. The runner checks the import before training and the comparison checks the fitted classifier.

## Implementation and outputs

| File | Role |
|---|---|
| training_size.py | ChatGPT implementation. Compares training sizes on 154 fixed test rows, calculates a paired bootstrap interval and checks the effect of hiding two measurements. |
| model_validation.py | Claude implementation. Tunes both models, selects thresholds from training predictions and checks sensitivity to cleaning rules and age groups. |
| compare.py | Checks the cleaned rows and labels before calculating average precision on shared test cases. |
| run_all.py | Runs both implementations and the comparison in sequence. |
| requirements.txt | Lists the Python dependencies and versions. |
| MLNN_assignment_data_2026A.xlsx | Original workbook. Keep this filename unchanged. |

## Check the report

Figures 1–5 are in `results/` as `audit.png`, `distributions.png`, `correlation.png`, `errors.png` and `curves.png`. The corresponding scores are in `results/metrics.csv`.

The second implementation writes tables and plots to `outputs/`. Tables T10, T16 and T17 contain the test metrics, cleaning sensitivity and age analysis.

The final file, `matched.csv`, compares 167 shared cases at 70/30 and 154 at 80/20. Both scripts should agree on all 768 cleaned records. The two searches use different numbers of parameter settings, which limits conclusions about the tools themselves.

Keep the workbook and individual predictions restricted to authorised assessment access. Only open model caches generated locally.
