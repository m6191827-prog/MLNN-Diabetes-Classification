"""Run from any directory. All results are regenerated from the original workbook."""

from pathlib import Path
import os

os.environ["OMP_NUM_THREADS"] = "1"
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score as ap,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
out = root / "results"
out.mkdir(exist_ok=True)
raw = pd.read_excel(root / "MLNN_assignment_data_2026A.xlsx", header=1)
raw.columns = "Preg Glucose BP Skin Insulin BMI Pedigree Age Outcome".split()


# Fail on unfamiliar tokens instead of silently converting them to missing.
def parse(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().strip('"').replace(",", ".")
    if s in ("?", "missing", "-999"):
        return np.nan
    return 0 if s == "zero" else float(s.split()[0])


labels = dict.fromkeys("positive pos yes true 1".split(), 1)
labels.update(dict.fromkeys("negative neg no false 0".split(), 0))
d = raw.iloc[:, :8].map(parse)
d["Outcome"] = raw.Outcome.astype(str).str.strip().str.lower().map(labels)
assert d.Outcome.notna().all()
print("Before zero rule", d.isna().sum().tolist(), (d == 0).sum().tolist())
cols = d.columns[1:6]
d[cols] = d[cols].replace(0, np.nan)
print(d.Age.value_counts().sort_index().to_dict())
d.loc[~d.Age.between(1, 120), "Age"] = np.nan
print("Duplicates", d.duplicated().sum())
d = d.drop_duplicates()
assert not d.iloc[:, :8].duplicated().any()
d.to_csv(out / "cleaned.csv", index_label="row")
X = d.iloc[:, :8]
y = d.Outcome
print(d.describe().round(3).T, y.value_counts(), X.dropna().shape)
print(d.groupby("Outcome").median(), d.corr().Outcome)
print(X.corr().round(2))
# Nested splits keep a common test subset for a paired comparison.
seed = 2026


def split(idx, n):
    return train_test_split(idx, test_size=n, stratify=y.loc[idx], random_state=seed)


large, common = split(X.index, 154)
small, extra = split(large, 77)
cv = StratifiedKFold(5, shuffle=True, random_state=seed)
models = {
    "RF": (
        RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1),
        {
            "randomforestclassifier__max_depth": [5, None],
            "randomforestclassifier__min_samples_leaf": [1, 6],
        },
    ),
    "XGB": (
        XGBClassifier(
            random_state=seed, n_jobs=1, learning_rate=0.05, tree_method="hist"
        ),
        {"xgbclassifier__max_depth": [2, 4], "xgbclassifier__n_estimators": [60, 150]},
    ),
}
rows = []
scores = {}
matrices = []
for pct, tr, te in [(70, small, common.append(extra)), (80, large, common)]:
    assert not len(tr.intersection(te)) and len(tr) + len(te) == len(X)
    for name, (model, grid) in models.items():
        pipe = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), model
        )
        search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv)
        search.fit(X.loc[tr], y.loc[tr])
        pd.DataFrame(search.cv_results_).to_csv(out / f"{name}{pct}.csv", index=False)
        best = search.best_estimator_
        prob = best.predict_proba(X.loc[te])[:, 1]
        scores[pct, name] = prob[: len(common)]
        truth = y.loc[te]
        pred = prob >= 0.5
        cm = confusion_matrix(truth, pred)
        matrices.append(cm)
        rows.append(
            [
                pct,
                name,
                search.best_score_,
                ap(truth, prob),
                ap(y.loc[common], scores[pct, name]),
                precision_score(truth, pred),
                recall_score(truth, pred),
                f1_score(truth, pred),
            ]
        )
        print(pct, name, search.best_params_, cm.ravel())
        # Same fitted pipeline, same cases. Suppress two frequently absent fields.
        masked = X.loc[te].copy()
        masked[["Skin", "Insulin"]] = np.nan
        stress = best.predict_proba(masked)[:, 1]
        print("masked AP, flips", ap(truth, stress), sum(pred != (stress >= 0.5)))
        pd.DataFrame(
            dict(row=te + 3, label=truth.values, score=prob, masked=stress)
        ).to_csv(out / f"pred{name}{pct}.csv", index=False)
summary = pd.DataFrame(
    rows, columns="train model CV AP common precision recall F1".split()
)
print(summary.round(4))
summary.to_csv(out / "metrics.csv", index=False)
# Paired case bootstrap conditional on the two fitted models.
rng = np.random.default_rng(seed)
t = y.loc[common].to_numpy()
diff = []
for i in range(1000):
    b = rng.integers(len(t), size=len(t))
    diff.append(ap(t[b], scores[80, "RF"][b]) - ap(t[b], scores[80, "XGB"][b]))
print("RF minus XGB", np.quantile(diff, [0.025, 0.975]))
# Figures use raw observed values for exploration and held-out scores for evaluation.
navy, teal, red = "#173654", "#007B76", "#B34422"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": navy,
        "axes.labelcolor": navy,
        "font.size": 11,
    }
)


def save(key):
    plt.tight_layout()
    plt.savefig(out / (key + ".png"), dpi=220, bbox_inches="tight")
    plt.close()


fig, (a, bx) = plt.subplots(1, 2, figsize=(8, 2.55))
a.bar_label(
    a.bar(["Negative", "Positive"], y.value_counts().sort_index(), color=[navy, red])
)
a.set(ylabel="Records", ylim=(0, 590), title="A   Outcome counts")
m = X.isna().mean().sort_values() * 100
bx.bar_label(bx.barh(m.index, m, color=teal), fmt="%.1f", fontsize=9, padding=3)
bx.set(xlim=(0, 68), xlabel="Missing (%)", title="B   Missing inputs")
save("audit")
fig, axes = plt.subplots(1, 2, figsize=(8, 2.7))
for ax, col, label in zip(axes, ["Glucose", "BMI"], ["Glucose (mg/dL)", "BMI (kg/m²)"]):
    bins = np.histogram_bin_edges(X[col].dropna(), bins=16)
    for k, c in enumerate([teal, red]):
        ax.hist(
            X.loc[y == k, col].dropna(),
            bins=bins,
            density=True,
            histtype="step",
            lw=2,
            color=c,
            label=["Negative", "Positive"][k],
        )
    ax.set(xlabel=label, ylabel="Density")
axes[1].legend(frameon=False)
save("distributions")
fig, ax = plt.subplots(figsize=(7, 3.8))
r = X.corr()
ax.imshow(r, cmap="Blues", vmin=-0.1, vmax=1, aspect="auto")
ax.set(xticks=range(8), xticklabels=X.columns, yticks=range(8), yticklabels=X.columns)
for i, j in np.ndindex(r.shape):
    v = r.iloc[i, j]
    ax.text(
        j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.56 else navy
    )
save("correlation")
fig, axes = plt.subplots(1, 4, figsize=(8.6, 2.35))
for ax, cm, row in zip(axes, matrices, rows):
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=126)
    ax.set(
        title=f"{row[1]} · {row[0]}% train",
        xticks=[0, 1],
        yticks=[0, 1],
        xlabel="Predicted",
    )
    for i, j in np.ndindex(cm.shape):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="white" if cm[i, j] > 65 else navy,
            fontsize=14,
        )
axes[0].set_ylabel("Actual")
save("errors")
fig, (a, bx) = plt.subplots(1, 2, figsize=(8, 3))
for name, c in [("RF", teal), ("XGB", red)]:
    p, r, _ = precision_recall_curve(t, scores[80, name])
    a.step(r, p, where="post", color=c, label=name)
a.axhline(t.mean(), ls=":", color=navy)
a.set(xlabel="Recall", ylabel="Precision", title="80% training · test scores")
a.legend(frameon=False)
for pct, c in [(70, teal), (80, red)]:
    df = pd.read_csv(out / f"XGB{pct}.csv")
    for depth, ls in [(2, "-"), (4, "--")]:
        z = df[df.param_xgbclassifier__max_depth == depth]
        bx.plot(
            z.param_xgbclassifier__n_estimators,
            z.mean_test_score,
            ls,
            marker="o",
            color=c,
            label=f"{pct}% · depth {depth}",
        )
bx.set(
    xlabel="Boosting rounds",
    ylabel="Mean validation AP",
    xticks=[60, 150],
    title="XGBoost tuning",
    ylim=(0.65, 0.81),
)
bx.legend(
    fontsize=9,
    frameon=False,
    ncol=2,
    loc="lower center",
    columnspacing=0.6,
    handlelength=1,
)
save("curves")
