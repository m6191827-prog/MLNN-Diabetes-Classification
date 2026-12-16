# Diabetes classification with Random Forest and XGBoost

I compared two implementations on the same workbook and checked the results on shared test cases. Both scripts use seed 2026. The original Claude results used a substitute for XGBoost. The integrated run requires genuine XGBoost.

## Reproduce the report
I tested the scripts with Python 3.12 on Linux x86-64. In a fresh virtual environment, run both commands from this directory.

```bash
python -m pip install -r requirements.txt
python run_all.py
```

For systems without an xgboost-cpu wheel, replace xgboost-cpu with xgboost of the same version.

| File | Purpose |
|---|---|
| chatgpt.py | ChatGPT implementation. Generates the five report figures in results/ and prints the bootstrap interval and masking test. |
| mlnn_diabetes_pipeline.py | Claude implementation. Generates the full tuning results, additional figures and robustness checks in outputs/. |
| compare.py | Verifies agreement across 768 records and writes matched.csv from shared test rows. |
| run_all.py | Runs the three scripts in order and refreshes the fitted models. |
| MLNN_assignment_data_2026A.xlsx | Original input. Keep this file in the same folder as the scripts. |

Figures 1–5 correspond to audit.png, distributions.png, correlation.png, errors.png and curves.png. The Claude metrics and subgroup checks are in outputs/tables/T10, T16 and T17 (filename prefixes). The matched evaluation covers 167 shared test rows at 70/30 and 154 at 80/20.

I keep the workbook and individual predictions restricted to authorised assessment access. Only locally generated joblib caches should be opened.
