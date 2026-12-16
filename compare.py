"""Check row-level agreement, then compare scores on identical held-out cases.
Only open joblib files generated locally by the preceding run.
"""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score

root = Path(__file__).resolve().parent
a = pd.read_csv(root / "results/cleaned.csv", index_col="row")
b = pd.read_csv(root / "outputs/tables/cleaned_data.csv", index_col="row")
assert list(b.columns) == ["Pregnancies", "Glucose", "BloodPressure",
                           "SkinThickness", "Insulin", "BMI", "PedigreeFunction",
                           "Age", "Outcome"]
b.columns = a.columns
pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=True)
print("All cleaned rows agree:", len(a))
rows = []
for train in (70, 80):
    for model, key in [("RF", "rf"), ("XGB", "boost")]:
        first = pd.read_csv(root / f"results/pred{model}{train}.csv")
        first.index = first.row - 3  # convert Excel row to zero-based data row
        res = joblib.load(root / f"outputs/cache/tune_{key}_{train}_{100-train}.joblib")
        if key == "boost":
            assert type(res["best_estimator"].steps[-1][1]).__name__ == "XGBClassifier"
        second = pd.DataFrame({"label": res["y_test"], "score": res["proba"]},
                              index=res["test_index"])
        joint = first.join(second, how="inner", rsuffix="_other", validate="1:1")
        assert joint.label.equals(joint.label_other)
        if train == 80:
            assert len(joint) == 154
        rows.append([train, model, len(joint), joint.label.sum(),
                     average_precision_score(joint.label, joint.score),
                     average_precision_score(joint.label, joint.score_other)])
df = pd.DataFrame(rows, columns="train model shared positives ChatGPT_AP Claude_AP".split())
print(df.to_string(index=False))
df.to_csv(root / "matched.csv", index=False)
