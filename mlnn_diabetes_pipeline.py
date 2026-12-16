#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
==============================================================================
MLNN assignment: diabetes classification with Random Forest and XGBoost
==============================================================================

One self-contained script that reads MLNN_assignment_data_2026A.xlsx and writes
every cleaned dataset, results table and figure to ./outputs/.

QUICK START
-----------
    python -m venv .venv && source .venv/bin/activate      # optional
    pip install -r requirements.txt                          # see below
    python mlnn_diabetes_pipeline.py --data MLNN_assignment_data_2026A.xlsx

REQUIREMENTS (tested with Python 3.12; any Python >= 3.10 should work)
----------------------------------------------------------------------
    numpy>=1.26  pandas>=2.1  scikit-learn>=1.4  scipy>=1.11
    matplotlib>=3.8  openpyxl>=3.1  joblib>=1.3  xgboost>=2.1.4
(xgboost < 2.1.4 is incompatible with scikit-learn >= 1.6.)

If `xgboost` cannot be imported, the script falls back to scikit-learn's
GradientBoostingClassifier as a clearly labelled STAND-IN and says so in every
table, figure label and in RESULTS.md. Use --force-fallback to run the
stand-in deliberately. The stand-in is NOT XGBoost: results will differ.

REPRODUCIBILITY
---------------
* Global seed 2026 is used for every split, CV fold generator, model,
  bootstrap and perturbation (SEED below).
* Splits: train_test_split(..., stratify=y, random_state=2026), test_size
  0.30 and 0.20. Cross-validation: StratifiedKFold(5, shuffle=True, 2026).
* Results are deterministic for a given library version and platform;
  n_jobs changes speed only, not results.
* Runtime: measured about 8 minutes in total on ONE CPU core (full grids,
  scikit-learn stand-in for XGBoost; real XGBoost timing was not measured).
  Use --quick (~30 s) for a smoke test with reduced grids and repetitions.
* Each expensive stage caches its output in outputs/cache/. Use --refresh to
  recompute. Stages can be run one at a time:
      --stage {all,clean,eda,tune,evaluate,learning,robustness,report}
  and the tuning stage can be restricted with --model {rf,boost} and
  --split {70_30,80_20}. Running the stages separately gives identical
  results to --stage all.

DESIGN OVERVIEW (what the stages do and why)
--------------------------------------------
clean       Reads every cell as raw text (pandas' automatic NA conversion is
            switched OFF so that tokens such as "N/A" or "null" stay visible),
            then recovers formatting problems, flags genuine missing values,
            flags disguised missing values (physiologically impossible zeros),
            flags impossible values, standardises labels and removes exact
            duplicate records BEFORE any split. Every decision is logged.
eda         Class balance, cleaning audit, missingness, zeros before/after,
            feature distributions, correlations.
tune        Per model and per split: stratified train/test split, imputation
            inside a Pipeline (fitted on training folds only), 5-fold
            stratified grid search maximising average precision (AP).
evaluate    Held-out test metrics (AP with bootstrap CI, precision, recall,
            F1, confusion matrices), PR curves, tuning plots.
learning    Training-size experiment on ONE common held-out evaluation set.
robustness  Original "data-quality stress test" (see stage_robustness).
report      RESULTS.md assembled ONLY from numbers measured in this run.

LEAKAGE CONTROL
---------------
1. De-duplication happens before splitting, so a record cannot sit in both
   train and test.
2. Cleaning rules are deterministic, row-wise and learn nothing from the data
   (no data-driven imputation or scaling is done during cleaning).
3. Median imputation is a Pipeline step, so it is re-fitted on the training
   portion of each CV fold and on the full training set for the final model.
4. Tree ensembles need no scaling, so no scaler can leak.
5. The F1-optimal decision threshold is chosen from out-of-fold predictions on
   the TRAINING set only, never on the test set.
==============================================================================
"""

import argparse
import json
import platform
import re
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend: figures are written to files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score,
                             recall_score, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline

try:  # XGBoost is optional at import time so the script can degrade loudly
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:  # ImportError or incompatible build
    XGBClassifier = None
    HAVE_XGB = False

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------
# 0. GLOBAL CONFIGURATION
# ----------------------------------------------------------------------------
SEED = 2026
SPLITS = {"70_30": 0.30, "80_20": 0.20}          # name -> test fraction
SPLIT_LABEL = {"70_30": "70/30", "80_20": "80/20"}
MODELS = ["rf", "boost"]
N_FOLDS = 5

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "PedigreeFunction", "Age"]
TARGET = "Outcome"
# Substrings used to find each column in the (messy) header row.
HEADER_KEYS = {"Pregnancies": "pregnan", "Glucose": "glucose",
               "BloodPressure": "blood", "SkinThickness": "skin",
               "Insulin": "insulin", "BMI": "bmi",
               "PedigreeFunction": "pedigree", "Age": "age",
               TARGET: "outcome"}
PLOT_LABEL = {"Pregnancies": "Pregnancies (count)",
              "Glucose": "Glucose (mg/dL)",
              "BloodPressure": "Blood pressure (mmHg)",
              "SkinThickness": "Skin thickness (mm, assumed)",
              "Insulin": "Insulin (\u00b5U/mL)",
              "BMI": "BMI (kg/m\u00b2)",
              "PedigreeFunction": "Diabetes pedigree function",
              "Age": "Age (years)"}

# Cleaning rules ---------------------------------------------------------
# Tokens that mean "no value was recorded" (compared case-insensitively).
MISSING_TOKENS = {"?", "n/a", "na", "none", "null", "missing", "nan", "-", ""}
# A recorded 0 is physiologically impossible for these measurements in a living
# adult, so a 0 is a disguised missing value. 0 pregnancies IS valid.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# Hard plausibility limits (inclusive). Values outside are impossible and are
# set to missing; values inside are never altered, even if extreme.
VALID_RANGE = {"Pregnancies": (0, 25), "Glucose": (20, 600),
               "BloodPressure": (20, 200), "SkinThickness": (1, 100),
               "Insulin": (1, 2000), "BMI": (10, 100),
               "PedigreeFunction": (0, 10), "Age": (18, 100)}
LABEL_MAP = {"0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
             "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1}
UNIT_RE = re.compile(r"\s*(mg/dl|mmhg|kg/m2|kg/m\u00b2|mu\s*u/ml|\u00b5u/ml)\s*$",
                     re.I)
CLASS_NAME = {0: "Non-diabetic (0)", 1: "Diabetic (1)"}

# Colour-blind-safe palette (Okabe-Ito)
C_NEG, C_POS = "#0072B2", "#D55E00"
C_MODEL = {"rf": "#009E73", "boost": "#E69F00"}
C_GREY = "#7f7f7f"

# Engine labels depend on whether XGBoost is really available.
FORCE_FALLBACK = False
BOOST_LABEL = "XGBoost"
BOOST_SHORT = "XGBoost"


def set_engine(force_fallback):
    """Decide whether the boosting model is real XGBoost or the stand-in."""
    global FORCE_FALLBACK, BOOST_LABEL, BOOST_SHORT
    FORCE_FALLBACK = force_fallback or not HAVE_XGB
    if FORCE_FALLBACK:
        BOOST_LABEL = "Gradient Boosting (XGBoost STAND-IN)"
        BOOST_SHORT = "GBM stand-in"
    else:
        BOOST_LABEL, BOOST_SHORT = "XGBoost", "XGBoost"


def mlabel(m, short=False):
    return "Random Forest" if m == "rf" else (BOOST_SHORT if short else BOOST_LABEL)


# Output folders (set in main)
OUT = Path("outputs")
FIG = OUT / "figures"
TAB = OUT / "tables"
CACHE = OUT / "cache"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_fig(fig, name):
    path = FIG / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"figure  -> {path}")


def save_table(df, name, index=False):
    path = TAB / f"{name}.csv"
    df.to_csv(path, index=index)
    log(f"table   -> {path}")


plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "legend.frameon": False})


# ----------------------------------------------------------------------------
# 1. DATA IMPORT AND CLEANING
# ----------------------------------------------------------------------------
def parse_cell(v):
    """Convert one raw cell to float and report what had to be repaired.

    Returns (value, tags). Tags describe each repair so the cleaning can be
    audited: 'whitespace', 'quoted', 'unit_suffix', 'decimal_comma',
    'text_zero', 'missing_token:<token>', 'blank_cell', 'unparseable'.
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan, ["blank_cell"]
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v), []                      # already a proper number
    tags = []
    s = str(v)
    if s != s.strip():
        tags.append("whitespace")
        s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'\u201c\u201d":
        tags.append("quoted")                    # number stored as text "0.627"
        s = s[1:-1].strip()
    low = s.lower()
    if low in MISSING_TOKENS:
        return np.nan, tags + [f"missing_token:{low}"]
    if low == "zero":                            # the digit written as a word
        return 0.0, tags + ["text_zero"]
    if UNIT_RE.search(s):                        # '115 mg/dL', '28.1 kg/m2'
        tags.append("unit_suffix")
        s = UNIT_RE.sub("", s)
    if re.fullmatch(r"[-+]?\d+,\d+", s):         # European decimal comma
        tags.append("decimal_comma")
        s = s.replace(",", ".")
    try:
        return float(s), tags
    except ValueError:
        return np.nan, tags + ["unparseable"]


def load_and_clean(args):
    """Full cleaning pipeline. Returns a dict (the 'bundle') used by all stages."""
    log(f"Reading {args.data}")
    # na_filter=False / keep_default_na=False: otherwise pandas silently turns
    # the strings 'N/A', 'NA', 'null', 'None' into NaN before we can inspect them.
    raw = pd.read_excel(args.data, header=None, dtype=object,
                        na_filter=False, keep_default_na=False)

    # --- locate header row (row 1 of the sheet is blank in this file) -------
    def looks_like_header(row):
        txt = " ".join(str(x).lower() for x in row)
        return sum(k in txt for k in HEADER_KEYS.values()) >= 6
    h = next(i for i, row in raw.iterrows() if looks_like_header(row))
    headers = [str(c) for c in raw.iloc[h]]
    data = raw.iloc[h + 1:].reset_index(drop=True)
    blank = data.map(lambda v: str(v).strip() == "").all(axis=1)
    data = data.loc[~blank]
    # Excel row number of data row i = h + 2 + i (header sits at Excel row h+1)
    excel_row = lambda i: h + 2 + i

    # --- map messy header names to canonical names --------------------------
    colmap = {}
    for canon, key in HEADER_KEYS.items():
        for j, name in enumerate(headers):
            nm = name.strip().lower()
            ok = (nm == "age") if canon == "Age" else (key in nm)
            if ok and j not in colmap.values():
                colmap[canon] = j
                break
    missing_cols = [c for c in HEADER_KEYS if c not in colmap]
    if missing_cols:
        raise ValueError(f"Could not find columns: {missing_cols}")
    log(f"Header row = Excel row {h + 1}; {len(data)} data rows; columns mapped.")

    # --- cell-by-cell numeric recovery --------------------------------------
    parsed = pd.DataFrame(index=data.index, columns=FEATURES, dtype=float)
    tok = pd.DataFrame(False, index=data.index, columns=FEATURES)
    audit = []
    for f in FEATURES:
        for i, v in data[colmap[f]].items():
            val, tags = parse_cell(v)
            parsed.at[i, f] = val
            if tags:
                audit.append(dict(excel_row=excel_row(i), column=f, raw=str(v),
                                  parsed=val, tags=";".join(tags)))
            if any(t.startswith("missing_token") or t == "blank_cell" for t in tags):
                tok.at[i, f] = True
    audit = pd.DataFrame(audit)

    # --- target standardisation ---------------------------------------------
    raw_label = data[colmap[TARGET]].map(lambda v: str(v).strip())
    y_all = raw_label.str.lower().map(LABEL_MAP)
    if y_all.isna().any():
        raise ValueError("Unrecognised labels: "
                         f"{sorted(raw_label[y_all.isna()].unique())}")
    y_all = y_all.astype(int)

    # --- duplicates: investigate at three stages BEFORE masking -------------
    # (1) raw text, (2) after format recovery + label standardisation,
    # (3) after masking impossible values (informational only).
    raw_txt = pd.concat([data[[colmap[f] for f in FEATURES]].astype(str).apply(
        lambda s: s.str.strip()), raw_label], axis=1)
    n_dup_raw = int(raw_txt.duplicated().sum())
    key = parsed.copy()
    key["y"] = y_all
    dup_mask = key.duplicated(keep="first")          # NaN == NaN here
    n_dup_parsed = int(dup_mask.sum())
    grp = key.groupby(list(key.columns), dropna=False).ngroup()
    first_idx = pd.Series(grp.index, index=grp.index).groupby(grp).transform("first")
    dup_rows = pd.DataFrame({
        "excel_row": [excel_row(i) for i in key.index[dup_mask]],
        "duplicate_of_excel_row": [excel_row(first_idx[i]) for i in key.index[dup_mask]]})
    # Would the same feature vector ever carry two different labels?
    n_conflict = int((key.groupby(FEATURES, dropna=False)["y"].nunique() > 1).sum())

    # --- masking: disguised-missing zeros and impossible values -------------
    X = parsed.copy()
    miss = pd.DataFrame("", index=X.index, columns=FEATURES)
    miss[tok] = "token"                      # explicit missing token
    rule_log = []
    for f in FEATURES:
        v = X[f]
        zero = v.eq(0) if f in ZERO_AS_MISSING else pd.Series(False, index=X.index)
        lo, hi = VALID_RANGE[f]
        bad = v.notna() & ~zero & ~v.between(lo, hi)
        miss.loc[zero, f] = "zero"
        miss.loc[bad, f] = "invalid"
        X.loc[zero | bad, f] = np.nan
        rule_log.append(dict(column=f, zeros_set_to_missing=int(zero.sum()),
                             out_of_range_set_to_missing=int(bad.sum()),
                             valid_range=f"[{lo}, {hi}]",
                             invalid_values=", ".join(map(lambda z: f"{z:g}", sorted(v[bad].unique())))))
    # Variant used only in the robustness study: zeros are KEPT as numbers.
    X_zeros = parsed.mask(miss == "invalid")
    n_dup_masked = int(pd.concat([X, y_all.rename("y")], axis=1).duplicated().sum())

    # --- drop exact duplicates (keep first) ---------------------------------
    keep = ~dup_mask
    X, X_zeros, miss, y = X[keep], X_zeros[keep], miss[keep], y_all[keep]
    raw_label_kept = raw_label[keep]
    X.index.name = "row"

    # --- extreme-but-plausible values (flagged, retained) -------------------
    ext = []
    for f in FEATURES:
        s = X[f].dropna()
        q1, q3 = s.quantile([.25, .75])
        lo_f, hi_f = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
        ext.append(dict(column=f, n_beyond_3IQR=int(((s < lo_f) | (s > hi_f)).sum()),
                        max_value=float(s.max())))
    ext = pd.DataFrame(ext)

    # --- tables -------------------------------------------------------------
    tag_class = audit["tags"].str.split(";").explode()
    tag_class = tag_class.where(~tag_class.str.startswith("missing_token"), "missing_token")
    audit_pivot = (pd.crosstab(audit.loc[tag_class.index, "column"].values, tag_class.values)
                   if len(audit) else pd.DataFrame())
    audit_pivot = audit_pivot.reindex(FEATURES).fillna(0).astype(int)
    audit_pivot.index.name = "column"
    audit_pivot.columns.name = None
    audit_pivot["label_variants_standardised"] = 0
    n_label_variants = int((~raw_label.isin(["0", "1"])).sum())
    token_counts = (audit.loc[audit.tags.str.contains("missing_token"), ["column", "tags"]]
                    .assign(token=lambda d: d.tags.str.extract(r"missing_token:([^;]*)")[0])
                    .groupby(["column", "token"]).size().rename("count").reset_index()
                    if len(audit) else pd.DataFrame())

    miss_rows = []
    for f in FEATURES:
        m = miss[f] != ""
        tab = pd.crosstab(m, y)
        tab = tab.reindex(index=[False, True], columns=[0, 1], fill_value=0)
        p = fisher_exact(tab.values)[1] if m.any() else np.nan
        miss_rows.append(dict(
            feature=f, n=len(m), explicit_token=int((miss[f] == "token").sum()),
            zero_coded=int((miss[f] == "zero").sum()),
            impossible_value=int((miss[f] == "invalid").sum()),
            total_missing=int(m.sum()), pct_missing=100 * m.mean(),
            pct_missing_in_nondiabetic=100 * m[y == 0].mean(),
            pct_missing_in_diabetic=100 * m[y == 1].mean(),
            fisher_p_missing_vs_class=p))
    miss_tab = pd.DataFrame(miss_rows)
    any_missing = (miss != "").any(axis=1)

    cleaning_log = pd.DataFrame([
        dict(step="Structure", issue="Blank first sheet row; header on Excel row 2; stray spaces/odd names in headers",
             rows_or_cells=1, decision="Located header automatically; mapped to canonical names",
             rationale="Names are cosmetic; mapping by keyword is robust to spacing/case"),
        dict(step="Numbers stored as text", issue='Quoted numbers e.g. "0.627"',
             rows_or_cells=int(tag_class.eq("quoted").sum()), decision="Strip quotes, convert to float",
             rationale="Value is unambiguous; this is a formatting problem, not missing data"),
        dict(step="Numbers stored as text", issue="Unit suffixes (mg/dL, mmHg, kg/m2)",
             rows_or_cells=int(tag_class.eq("unit_suffix").sum()), decision="Strip unit, convert to float",
             rationale="Unit matches the column's unit, so no conversion factor is needed"),
        dict(step="Numbers stored as text", issue="Decimal comma e.g. 0,351",
             rows_or_cells=int(tag_class.eq("decimal_comma").sum()), decision="Replace comma by point",
             rationale="No thousands separators occur in the file, so a comma can only be a decimal mark"),
        dict(step="Numbers stored as text", issue='Number written as the word "zero"',
             rows_or_cells=int(tag_class.eq("text_zero").sum()), decision="Convert to 0, then treat as any other 0",
             rationale="Same meaning as the digit; subsequently masked by the zero rule where applicable"),
        dict(step="Whitespace", issue="Leading/trailing spaces in cells",
             rows_or_cells=int(tag_class.eq("whitespace").sum()), decision="Strip",
             rationale="Purely cosmetic"),
        dict(step="Genuine missing", issue="Explicit tokens: ?, N/A, n/a, null, None, missing",
             rows_or_cells=int(tag_class.eq("missing_token").sum()), decision="Set to NaN; impute inside CV",
             rationale="Cell states that no value exists; cannot be recovered"),
        dict(step="Disguised missing", issue="0 in Glucose/BloodPressure/SkinThickness/Insulin/BMI",
             rows_or_cells=int(sum(r["zeros_set_to_missing"] for r in rule_log)),
             decision="Set to NaN (the zero-as-value variant is kept for the robustness study)",
             rationale="0 mg/dL glucose, 0 mmHg pressure, 0 BMI or 0 mm skin fold are impossible; 0 pregnancies is valid so it is kept"),
        dict(step="Impossible values", issue="Impossible values outside the plausibility range (e.g. sentinel -999 in BloodPressure, Age -25 and 500; see T02)",
             rows_or_cells=int(sum(r["out_of_range_set_to_missing"] for r in rule_log)),
             decision="Set to NaN (no guessing of a 'corrected' value)",
             rationale="-999 is a missing-data sentinel; a sign flip or extra digit in an age cannot be verified, so imputing inside CV is safer than inventing a value"),
        dict(step="Labels", issue="Outcome spelled 0/1/Yes/No/Pos/Neg/Positive/Negative/true/false",
             rows_or_cells=n_label_variants, decision="Map to binary 0/1 (1 = diabetic)",
             rationale="All spellings have an unambiguous binary meaning; unmapped labels would raise an error"),
        dict(step="Duplicates", issue="Exact duplicate records (all features + label)",
             rows_or_cells=n_dup_parsed, decision="Drop later copies before splitting",
             rationale="Copies are not independent observations and would leak across train/test"),
        dict(step="Extremes", issue="Values beyond 3 x IQR (plausible, e.g. insulin, skin fold, pedigree)",
             rows_or_cells=int(ext.n_beyond_3IQR.sum()), decision="Retained",
             rationale="Plausible clinical extremes; tree ensembles are insensitive to outlier magnitude"),
    ])
    dup_summary = pd.DataFrame([
        dict(stage="raw text identical", n_duplicate_rows=n_dup_raw),
        dict(stage="after format recovery + label standardisation", n_duplicate_rows=n_dup_parsed),
        dict(stage="after masking zeros/impossible values (informational)", n_duplicate_rows=n_dup_masked),
        dict(stage="feature vectors with conflicting labels", n_duplicate_rows=n_conflict)])

    save_table(cleaning_log, "T01_cleaning_log")
    save_table(rule_log_df := pd.DataFrame(rule_log), "T02_cleaning_rules_applied")
    save_table(audit_pivot.reset_index(), "T03_format_repairs_by_column")
    save_table(token_counts, "T04_missing_token_breakdown")
    save_table(dup_summary, "T05_duplicate_investigation")
    save_table(dup_rows, "T06_duplicate_rows_removed")
    save_table(miss_tab, "T07_missingness_summary")
    save_table(ext, "T08_extreme_values_retained")
    save_table(audit, "cell_level_audit_log")
    cleaned = X.copy()
    cleaned[TARGET] = y
    save_table(cleaned.reset_index(), "cleaned_data")

    log(f"Clean data: {len(X)} rows ({n_dup_parsed} duplicates removed); "
        f"class counts {y.value_counts().sort_index().to_dict()}; "
        f"{int(any_missing.sum())} rows have >=1 missing feature.")
    return dict(X=X, y=y, X_zeros=X_zeros, miss=miss, raw_label=raw_label,
                raw_label_kept=raw_label_kept, y_all=y_all, audit=audit,
                audit_pivot=audit_pivot, rule_log=rule_log_df, n_dup=n_dup_parsed,
                n_raw=len(data), miss_tab=miss_tab, parsed=parsed, tok=tok,
                dup_rows=dup_rows, n_dup_raw=n_dup_raw, n_dup_masked=n_dup_masked,
                n_conflict=n_conflict, n_label_variants=n_label_variants,
                any_missing=any_missing, dup_summary=dup_summary,
                cleaning_log=cleaning_log, ext=ext)


# ----------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS (figures F01-F06)
# ----------------------------------------------------------------------------
def stage_eda(b):
    X, y, miss = b["X"], b["y"], b["miss"]
    n = len(X)

    # F01 Class balance ----------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    rc = b["raw_label"].value_counts()
    cmap = {k: (CLASS_NAME[LABEL_MAP[k.lower()]]) for k in rc.index}
    colors = [C_POS if LABEL_MAP[k.lower()] == 1 else C_NEG for k in rc.index]
    rc.sort_values().plot.barh(ax=ax[0], color=[colors[list(rc.index).index(k)] for k in rc.sort_values().index])
    ax[0].set_xlabel("Number of records (before de-duplication)")
    ax[0].set_ylabel("Raw spelling in file")
    ax[0].set_title("(a) 10 raw spellings of the target")
    for p_, v in zip(ax[0].patches, rc.sort_values().values):
        ax[0].text(v + 3, p_.get_y() + p_.get_height() / 2, str(v), va="center", fontsize=8)
    cnt_b = b["y_all"].value_counts().sort_index()
    cnt_a = y.value_counts().sort_index()
    xx = np.arange(2)
    ax[1].bar(xx - .2, cnt_b.values, .4, color=[C_NEG, C_POS], alpha=.45, label="Before de-duplication")
    ax[1].bar(xx + .2, cnt_a.values, .4, color=[C_NEG, C_POS], label="After de-duplication")
    for i, (vb, va) in enumerate(zip(cnt_b.values, cnt_a.values)):
        ax[1].text(i - .2, vb + 5, str(vb), ha="center", fontsize=8)
        ax[1].text(i + .2, va + 5, f"{va}\n({100 * va / n:.1f}%)", ha="center", fontsize=8)
    ax[1].set_xticks(xx, [CLASS_NAME[0], CLASS_NAME[1]])
    ax[1].set_ylabel("Records")
    ax[1].set_ylim(0, cnt_b.max() * 1.18)
    ax[1].set_title("(b) Standardised classes (imbalance ~ 1.9 : 1)")
    ax[1].legend(loc="upper right")
    w = .35
    for k, (s, tf) in enumerate(SPLITS.items()):
        tr, te = train_test_split(y, test_size=tf, stratify=y, random_state=SEED)
        ax[2].bar(k - w / 2, 100 * tr.mean(), w, color=C_MODEL["rf"], label="Train" if k == 0 else None)
        ax[2].bar(k + w / 2, 100 * te.mean(), w, color=C_GREY, label="Test" if k == 0 else None)
        ax[2].text(k - w / 2, 100 * tr.mean() + .6, f"{100 * tr.mean():.1f}%\n(n={len(tr)})", ha="center", fontsize=8)
        ax[2].text(k + w / 2, 100 * te.mean() + .6, f"{100 * te.mean():.1f}%\n(n={len(te)})", ha="center", fontsize=8)
    ax[2].axhline(100 * y.mean(), ls="--", color="k", lw=1, label=f"Overall prevalence {100 * y.mean():.1f}%")
    ax[2].set_xticks([0, 1], [f"{SPLIT_LABEL[s]} split" for s in SPLITS])
    ax[2].set_ylabel("Diabetic records (%)")
    ax[2].set_ylim(0, 52)
    ax[2].set_title("(c) Stratification preserves prevalence")
    ax[2].legend(loc="upper center", ncol=3, fontsize=8)
    fig.suptitle("Figure 1. Class balance of the diabetes dataset", y=1.02, fontsize=12)
    save_fig(fig, "F01_class_balance")

    # F02 Cleaning audit ---------------------------------------------------
    ap = b["audit_pivot"].drop(columns=["label_variants_standardised"], errors="ignore")
    pretty = {"quoted": "Quoted number", "unit_suffix": "Unit suffix", "decimal_comma": "Decimal comma",
              "text_zero": 'Word "zero"', "whitespace": "Stray whitespace",
              "missing_token": "Explicit missing token", "blank_cell": "Blank cell"}
    ap = ap.rename(columns=pretty)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ap.rename(index=PLOT_LABEL).plot.barh(stacked=True, ax=ax, colormap="tab10", width=.75)
    ax.invert_yaxis()
    ax.set_xlabel("Number of cells repaired or flagged")
    ax.set_ylabel("")
    ax.set_title("Figure 2. Cell-level cleaning audit (formatting repairs vs. genuine missing tokens)")
    ax.legend(title="Issue type", bbox_to_anchor=(1.01, 1), loc="upper left")
    save_fig(fig, "F02_cleaning_audit")

    # F03 Missingness ------------------------------------------------------
    fig = plt.figure(figsize=(16, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.2, 1.0], wspace=.35)
    ax = fig.add_subplot(gs[0])
    mt = b["miss_tab"].set_index("feature")
    pct = pd.DataFrame({"Explicit token": 100 * mt.explicit_token / n,
                        "Zero-coded (disguised)": 100 * mt.zero_coded / n,
                        "Impossible value": 100 * mt.impossible_value / n})
    pct.rename(index=PLOT_LABEL).plot.barh(stacked=True, ax=ax, color=["#56B4E9", "#D55E00", "#CC79A7"], width=.75)
    ax.invert_yaxis()
    for i, f in enumerate(FEATURES):
        ax.text(mt.loc[f, "pct_missing"] + .8, i, f"{mt.loc[f, 'pct_missing']:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Missing values (% of 768 records)")
    ax.set_ylabel("")
    ax.set_title("(a) How much is missing, and why")
    ax.legend(title="Type", loc="lower right")
    ax = fig.add_subplot(gs[1])
    code = miss.replace({"": 0, "token": 1, "zero": 2, "invalid": 3}).astype(int)
    order = code.ne(0).sum(axis=1).sort_values(ascending=False, kind="stable").index
    from matplotlib.colors import ListedColormap
    cm = ListedColormap(["#f2f2f2", "#56B4E9", "#D55E00", "#CC79A7"])
    ax.imshow(code.loc[order].values, aspect="auto", cmap=cm, interpolation="nearest", vmin=0, vmax=3)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_ylabel("Records (sorted by number of missing fields)")
    ax.set_yticks([])
    ax.set_title("(b) Missingness matrix")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(
        ["#f2f2f2", "#56B4E9", "#D55E00", "#CC79A7"], ["Observed", "Explicit token", "Zero-coded", "Impossible"])],
        loc="upper center", bbox_to_anchor=(.5, -.28), ncol=2, fontsize=8)
    ax = fig.add_subplot(gs[2])
    ind = (miss != "").astype(int)
    ind = ind.loc[:, ind.sum() > 0]
    cc = ind.corr()
    im = ax.imshow(cc.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cc)), cc.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cc)), cc.columns)
    for i in range(len(cc)):
        for j in range(len(cc)):
            ax.text(j, i, f"{cc.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=.046, label="Phi correlation")
    ax.set_title("(c) Do fields go missing together?")
    fig.suptitle("Figure 3. Missingness profile after cleaning (de-duplicated data, n = 768)", y=1.02, fontsize=12)
    save_fig(fig, "F03_missingness")

    # F04 Zeros before / after --------------------------------------------
    zc = ZERO_AS_MISSING
    fig, axes = plt.subplots(2, len(zc), figsize=(3.2 * len(zc), 6), sharex="col")
    parsed = b["parsed"].loc[X.index]
    for j, f in enumerate(zc):
        v = parsed[f].dropna()
        bins = np.linspace(0, max(v.max(), 1), 31)
        axes[0, j].hist(v[v > 0], bins=bins, color=C_NEG, alpha=.8)
        axes[0, j].hist(v[v == 0], bins=bins, color=C_POS)
        axes[0, j].set_title(f"{PLOT_LABEL[f]}\n{int((v == 0).sum())} recorded zeros ({100 * (v == 0).mean():.0f}%)", fontsize=9)
        axes[1, j].hist(X[f].dropna(), bins=bins, color=C_NEG, alpha=.8)
        axes[1, j].set_xlabel(PLOT_LABEL[f], fontsize=8)
        axes[1, j].set_title(f"n observed = {X[f].notna().sum()}", fontsize=9)
    axes[0, 0].set_ylabel("Raw (after format recovery)\nrecords")
    axes[1, 0].set_ylabel("After cleaning\nrecords")
    fig.suptitle("Figure 4. Disguised missing values: zeros in physiological measurements (red) removed by cleaning",
                 y=1.0, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "F04_zeros_before_after")

    # F05 Feature distributions by class ----------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, f in zip(axes.ravel(), FEATURES):
        for c, col in [(0, C_NEG), (1, C_POS)]:
            v = X.loc[y == c, f].dropna()
            bins = (np.arange(-.5, X[f].max() + 1.5, 1) if f == "Pregnancies"
                    else np.histogram_bin_edges(X[f].dropna(), bins=25))
            ax.hist(v, bins=bins, density=True, alpha=.5, color=col, label=f"{CLASS_NAME[c]} (n={len(v)})")
            ax.axvline(v.median(), color=col, ls="--", lw=1.3)
        ax.set_xlabel(PLOT_LABEL[f])
        ax.set_ylabel("Density")
        ax.set_title(f"{f}: {X[f].isna().sum()} missing", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("Figure 5. Feature distributions by class (observed values only; dashed = class median)",
                 y=1.0, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "F05_feature_distributions")

    # F06 Correlations ------------------------------------------------------
    D = X.copy()
    D["Outcome"] = y
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, meth in zip(axes, ["pearson", "spearman"]):
        cc = D.corr(method=meth)
        cc.to_csv(TAB / f"T09_correlation_{meth}.csv")
        im = ax.imshow(cc.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(cc)), cc.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(cc)), cc.columns)
        for i in range(len(cc)):
            for j in range(len(cc)):
                ax.text(j, i, f"{cc.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(cc.values[i, j]) > .6 else "black")
        ax.set_title(f"({'a' if meth == 'pearson' else 'b'}) {meth.capitalize()} correlation")
        fig.colorbar(im, ax=ax, fraction=.046)
    fig.suptitle("Figure 6. Correlation structure (pairwise-complete observations; Outcome = 1 diabetic)",
                 y=.98, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "F06_correlations")


# ----------------------------------------------------------------------------
# 3. MODELS, GRIDS, TUNING
# ----------------------------------------------------------------------------
def make_pipeline(model_key, add_indicator=False):
    """Median imputation + classifier. Imputation lives INSIDE the pipeline so
    that it is fitted on training data only (leakage-free)."""
    imp = SimpleImputer(strategy="median", add_indicator=add_indicator)
    if model_key == "rf":
        est = RandomForestClassifier(random_state=SEED, n_jobs=1)
    elif not FORCE_FALLBACK:
        est = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                            tree_method="hist", random_state=SEED, n_jobs=1, verbosity=0)
    else:
        est = GradientBoostingClassifier(random_state=SEED)
    return Pipeline([("impute", imp), ("model", est)])


def param_grid(model_key, quick=False):
    if model_key == "rf":
        if quick:
            return {"model__n_estimators": [100, 200], "model__max_depth": [3, None],
                    "model__min_samples_leaf": [1, 3], "model__max_features": ["sqrt"]}
        return {"model__n_estimators": [200, 400], "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": [1, 3, 5], "model__max_features": ["sqrt", 0.5]}
    colsample = "model__colsample_bytree" if not FORCE_FALLBACK else "model__max_features"
    if quick:
        return {"model__n_estimators": [50, 100], "model__learning_rate": [0.1],
                "model__max_depth": [2, 3], "model__subsample": [1.0], colsample: [1.0]}
    return {"model__n_estimators": [100, 200, 300], "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3, 4], "model__subsample": [0.7, 1.0], colsample: [0.6, 1.0]}


def cv_splitter():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def split_data(b, split_key):
    X, y = b["X"], b["y"]
    return train_test_split(X, y, test_size=SPLITS[split_key], stratify=y, random_state=SEED)


def threshold_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(thr))


def bootstrap_ap(y, p, n_boot=1000, seed=SEED, p2=None):
    """Percentile bootstrap 95% CI for AP (and for the AP difference p2 - p)."""
    rng = np.random.default_rng(seed)
    aps, dif = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a = average_precision_score(y[i], p[i])
        aps.append(a)
        if p2 is not None:
            dif.append(average_precision_score(y[i], p2[i]) - a)
    ci = np.percentile(aps, [2.5, 97.5])
    return (ci, np.percentile(dif, [2.5, 97.5])) if p2 is not None else ci


def cache_path(model_key, split_key, quick):
    return CACHE / f"tune_{model_key}_{split_key}{'_quick' if quick else ''}.joblib"


def run_tuning(b, model_key, split_key, args):
    path = cache_path(model_key, split_key, args.quick)
    if path.exists() and not args.refresh:
        log(f"cache hit: {path.name}")
        return joblib.load(path)
    Xtr, Xte, ytr, yte = split_data(b, split_key)
    log(f"TUNE {mlabel(model_key)} | split {SPLIT_LABEL[split_key]} | train {len(Xtr)} / test {len(Xte)}")
    grid = param_grid(model_key, args.quick)
    n_cfg = int(np.prod([len(v) for v in grid.values()]))
    log(f"  grid = {n_cfg} configurations x {N_FOLDS} folds = {n_cfg * N_FOLDS} fits")
    t0 = time.time()
    gs = GridSearchCV(make_pipeline(model_key), grid, cv=cv_splitter(),
                      scoring={"average_precision": "average_precision", "f1": "f1"},
                      refit="average_precision", n_jobs=args.n_jobs, return_train_score=True)
    gs.fit(Xtr, ytr)
    log(f"  done in {time.time() - t0:.0f}s; best CV AP = {gs.best_score_:.4f}; {gs.best_params_}")

    est = gs.best_estimator_                       # refit on the full training set
    proba = est.predict_proba(Xte)[:, 1]
    # Decision threshold maximising F1 on OUT-OF-FOLD TRAINING predictions only.
    oof = cross_val_predict(clone(est), Xtr, ytr, cv=cv_splitter(),
                            method="predict_proba", n_jobs=args.n_jobs)[:, 1]
    pr, rc, th = precision_recall_curve(ytr, oof)
    f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    thr = float(th[int(np.argmax(f1s))])
    yte_np = yte.to_numpy()
    ci = bootstrap_ap(yte_np, proba)
    res = dict(model=model_key, split=split_key, n_train=len(Xtr), n_test=len(Xte),
               train_prev=float(ytr.mean()), test_prev=float(yte.mean()),
               best_params=gs.best_params_, cv_ap=float(gs.best_score_),
               cv_ap_sd=float(gs.cv_results_["std_test_average_precision"][gs.best_index_]),
               cv_f1=float(gs.cv_results_["mean_test_f1"][gs.best_index_]),
               train_ap=float(gs.cv_results_["mean_train_average_precision"][gs.best_index_]),
               cv_table=pd.DataFrame(gs.cv_results_), best_estimator=est,
               y_test=yte_np, proba=proba, test_index=list(Xte.index),
               test_ap=float(average_precision_score(yte_np, proba)), ap_ci=ci,
               m05=threshold_metrics(yte_np, proba, 0.5),
               mt=threshold_metrics(yte_np, proba, thr), thr_tuned=thr,
               oof_f1_at_thr=float(f1s.max()), n_configs=n_cfg)
    joblib.dump(res, path)
    return res


def stage_tune(b, args):
    models = MODELS if args.model == "all" else [args.model]
    splits = list(SPLITS) if args.split == "all" else [args.split]
    for s in splits:
        for m in models:
            run_tuning(b, m, s, args)


def load_all_tuning(b, args):
    res = {}
    for s in SPLITS:
        for m in MODELS:
            p = cache_path(m, s, args.quick)
            if not p.exists():
                return None, f"missing tuning cache {p.name} (run --stage tune first)"
            res[(m, s)] = joblib.load(p)
    return res, None


# ----------------------------------------------------------------------------
# 4. EVALUATION TABLES AND FIGURES (F07-F11)
# ----------------------------------------------------------------------------
def _sort_key(s):
    if s == "None":
        return (2, 0.0, "")
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s)


def plot_tuning(res, split):
    ncol = 5
    fig, axes = plt.subplots(2, ncol, figsize=(3.4 * ncol, 7), squeeze=False)
    for i, m in enumerate(MODELS):
        r = res[(m, split)]
        cv = r["cv_table"].copy()
        pcs = [c for c in cv.columns if c.startswith("param_model__")]
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(pcs):
                ax.axis("off")
                continue
            pc = pcs[j]
            # pandas >= 3 turns None into NaN under astype(str): label it explicitly
            cv["_v"] = cv[pc].map(lambda v: "None" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v))
            order = sorted(cv["_v"].unique(), key=_sort_key)
            idx = cv.groupby("_v")["mean_test_average_precision"].idxmax()
            sub = cv.loc[idx].set_index("_v").loc[order]
            x = np.arange(len(order))
            ax.errorbar(x, sub["mean_test_average_precision"], yerr=sub["std_test_average_precision"],
                        color=C_MODEL[m], marker="o", capsize=3, label="CV mean \u00b1 SD (validation folds)")
            ax.plot(x, sub["mean_train_average_precision"], ls="--", color=C_GREY, marker="s", ms=4,
                    label="Mean training-fold AP")
            best_v = str(r["best_params"][pc.replace("param_", "")])
            if best_v in order:
                k = order.index(best_v)
                ax.scatter([k], [sub["mean_test_average_precision"].iloc[k]], marker="*", s=220,
                           color="k", zorder=5, label="Selected value")
            ax.set_xticks(x, order)
            ax.set_xlim(-.4, len(order) - .6)
            ax.set_xlabel(pc.replace("param_model__", ""))
            if j == 0:
                ax.set_ylabel(f"{mlabel(m, True)}\nAverage precision")
            ax.set_title(f"{pc.replace('param_model__', '')}", fontsize=9)
            ax.grid(alpha=.25)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.02))
    fig.suptitle(f"Figure {7 if split == '70_30' else 8}. Hyperparameter tuning, {SPLIT_LABEL[split]} split "
                 "(each point = best configuration at that value, other hyperparameters free)",
                 y=1.0, fontsize=11)
    fig.tight_layout(rect=(0, .03, 1, .98))
    save_fig(fig, f"F0{7 if split == '70_30' else 8}_tuning_{split}")


def stage_evaluate(b, args):
    res, err = load_all_tuning(b, args)
    if err:
        log("SKIP evaluate: " + err)
        return
    rows, hp = [], []
    for s in SPLITS:
        pr = {m: res[(m, s)] for m in MODELS}
        ci_d = bootstrap_ap(pr["rf"]["y_test"], pr["rf"]["proba"], p2=pr["boost"]["proba"])[1]
        for m in MODELS:
            r = pr[m]
            row = dict(split=SPLIT_LABEL[s], model=mlabel(m), n_train=r["n_train"], n_test=r["n_test"],
                       cv_AP_mean=r["cv_ap"], cv_AP_sd=r["cv_ap_sd"], test_AP=r["test_ap"],
                       test_AP_ci_low=r["ap_ci"][0], test_AP_ci_high=r["ap_ci"][1])
            for tag, mm in [("thr0.5", r["m05"]), ("tunedThr", r["mt"])]:
                for k in ["threshold", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]:
                    row[f"{k}_{tag}"] = mm[k]
            row["AP_diff_boost_minus_RF_ci95"] = (f"[{ci_d[0]:+.3f}, {ci_d[1]:+.3f}]" if m == "boost" else "")
            rows.append(row)
            hp.append(dict(split=SPLIT_LABEL[s], model=mlabel(m), n_configs=r["n_configs"],
                           best_cv_AP=r["cv_ap"], train_fold_AP=r["train_ap"],
                           best_params=json.dumps({k.replace("model__", ""): v for k, v in r["best_params"].items()},
                                                  default=str)))
            cv = r["cv_table"].drop(columns=["params"], errors="ignore")
            save_table(cv, f"cv_grid_{m}_{s}")
    save_table(pd.DataFrame(rows), "T10_test_metrics")
    save_table(pd.DataFrame(hp), "T11_best_hyperparameters")

    for s in SPLITS:
        plot_tuning(res, s)

    # F09 Precision-recall curves ------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, s in zip(axes, SPLITS):
        for m in MODELS:
            r = res[(m, s)]
            p, rc, _ = precision_recall_curve(r["y_test"], r["proba"])
            ax.step(rc, p, where="post", color=C_MODEL[m], lw=2,
                    label=f"{mlabel(m, True)}  AP = {r['test_ap']:.3f} "
                          f"[{r['ap_ci'][0]:.2f}, {r['ap_ci'][1]:.2f}]")
            ax.scatter(r["m05"]["recall"], r["m05"]["precision"], marker="o", s=70, color=C_MODEL[m],
                       edgecolor="k", zorder=5)
            ax.scatter(r["mt"]["recall"], r["mt"]["precision"], marker="D", s=70, color=C_MODEL[m],
                       edgecolor="k", zorder=5)
        prev = res[("rf", s)]["test_prev"]
        ax.axhline(prev, ls=":", color="k", label=f"No-skill baseline = prevalence {prev:.2f}")
        ax.scatter([], [], marker="o", color="w", edgecolor="k", label="Operating point, threshold 0.5")
        ax.scatter([], [], marker="D", color="w", edgecolor="k", label="Operating point, CV-tuned threshold")
        ax.set_xlabel("Recall")
        ax.set_title(f"{SPLIT_LABEL[s]} split (test n = {res[('rf', s)]['n_test']})")
        ax.set_xlim(0, 1.01)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=.25)
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_ylabel("Precision")
    fig.suptitle("Figure 9. Precision-recall curves on held-out test sets (AP with 95% bootstrap CI)",
                 y=1.0, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "F09_precision_recall_curves")

    # F10 Confusion matrices -------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.4))
    for i, s in enumerate(SPLITS):
        for j, (m, tag) in enumerate([("rf", "m05"), ("rf", "mt"), ("boost", "m05"), ("boost", "mt")]):
            r = res[(m, s)]
            mm = r[tag]
            cmx = np.array([[mm["tn"], mm["fp"]], [mm["fn"], mm["tp"]]])
            pct = 100 * cmx / cmx.sum(axis=1, keepdims=True)
            ax = axes[i, j]
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            for a in range(2):
                for c in range(2):
                    ax.text(c, a, f"{cmx[a, c]}\n({pct[a, c]:.0f}% of row)", ha="center", va="center",
                            color="white" if pct[a, c] > 55 else "black", fontsize=10)
            ax.set_xticks([0, 1], ["Pred. non-diabetic", "Pred. diabetic"], fontsize=8)
            ax.set_yticks([0, 1], ["Actual non-diabetic", "Actual diabetic"], fontsize=8)
            thr_txt = "threshold 0.50" if tag == "m05" else f"CV-tuned thr. {r['thr_tuned']:.2f}"
            ax.set_title(f"{SPLIT_LABEL[s]} | {mlabel(m, True)}\n{thr_txt}", fontsize=9)
    fig.suptitle("Figure 10. Test-set confusion matrices (counts; percentages are row-normalised = recall / specificity)",
                 y=1.0, fontsize=12)
    fig.tight_layout()
    save_fig(fig, "F10_confusion_matrices")


# ----------------------------------------------------------------------------
# 5. TRAINING-SIZE EXPERIMENT ON A COMMON EVALUATION SUBSET (F11)
# ----------------------------------------------------------------------------
def stage_learning(b, args):
    """Why a *common* evaluation set?
    The 70/30 and 80/20 splits have different test sets, so their scores are not
    directly comparable. Here ONE stratified 20% set E (identical to the 80/20
    test set, same seed) is held out and never used for training or tuning.
    The remaining 80% pool P supplies stratified training subsets of 10%..80%
    of ALL data (fractions 1/8..8/8 of P). 70% of all data = 7/8 of P, so the
    70/30 and 80/20 training sizes are compared on identical test records.
    Hyperparameters are the ones selected on the 80/20 training set (fixed).
    Each size is repeated with different random subsets and model seeds."""
    X, y = b["X"], b["y"]
    Xp, Xe, yp, ye = split_data(b, "80_20")
    ye_np = ye.to_numpy()
    reps = 3 if args.quick else 15
    fracs = np.arange(1, 9) / 8
    rows = []
    for m in MODELS:
        r = joblib.load(cache_path(m, "80_20", args.quick))
        params = r["best_params"]
        log(f"LEARNING CURVE {mlabel(m)}: {len(fracs)} sizes x {reps} repeats")
        for f in fracs:
            for rep in range(reps):
                if f < 1:
                    idx, _ = train_test_split(np.arange(len(Xp)), train_size=float(f), stratify=yp,
                                              random_state=SEED + rep)
                else:
                    idx = np.arange(len(Xp))
                pipe = make_pipeline(m).set_params(**params)
                pipe.set_params(model__random_state=SEED + rep)
                pipe.fit(Xp.iloc[idx], yp.iloc[idx])
                p = pipe.predict_proba(Xe)[:, 1]
                t = threshold_metrics(ye_np, p, 0.5)
                rows.append(dict(model=mlabel(m), frac_of_pool=f, pct_of_all_data=100 * f * len(Xp) / len(X),
                                 n_train=len(idx), rep=rep, AP=average_precision_score(ye_np, p),
                                 precision=t["precision"], recall=t["recall"], F1=t["f1"]))
    L = pd.DataFrame(rows)
    save_table(L, "T12_learning_curve_raw")
    S = (L.groupby(["model", "n_train", "pct_of_all_data"])[["AP", "precision", "recall", "F1"]]
         .agg(["mean", "std"]).round(4))
    S.columns = ["_".join(c) for c in S.columns]
    S = S.reset_index()
    S["n_test_common"] = len(Xe)
    save_table(S, "T13_learning_curve_summary")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, metric in zip(axes, ["AP", "F1"]):
        for m in MODELS:
            s = S[S.model == mlabel(m)]
            ax.plot(s.pct_of_all_data, s[f"{metric}_mean"], marker="o", color=C_MODEL[m], label=mlabel(m, True))
            ax.fill_between(s.pct_of_all_data, s[f"{metric}_mean"] - s[f"{metric}_std"],
                            s[f"{metric}_mean"] + s[f"{metric}_std"], color=C_MODEL[m], alpha=.2)
        for xv, lab in [(70, "70/30\ntraining size"), (80, "80/20\ntraining size")]:
            ax.axvline(xv, color=C_GREY, ls=":", lw=1)
            ax.text(xv, ax.get_ylim()[0], lab, fontsize=7, ha="center", va="bottom", color=C_GREY)
        ax.set_xlabel("Training set size (% of all 768 records)")
        ax.set_ylabel("Average precision" if metric == "AP" else "F1-score (threshold 0.5)")
        ax.grid(alpha=.25)
        ax.legend()
    axes[0].set_title("(a) Average precision")
    axes[1].set_title("(b) F1-score")
    fig.suptitle(f"Figure 11. Effect of training size on one common evaluation set (n = {len(Xe)}); "
                 f"mean \u00b1 SD over {reps} random subsets", y=1.0, fontsize=11)
    fig.tight_layout()
    save_fig(fig, "F11_training_size_effect")


# ----------------------------------------------------------------------------
# 6. ORIGINAL ROBUSTNESS EXPERIMENT (F12-F13)
# ----------------------------------------------------------------------------
def stage_robustness(b, args):
    """ORIGINAL EXPERIMENT: a 'clinical data-quality stress test'.

    The data in this assignment was damaged by formatting errors, missing
    tokens, disguised zeros and impossible values. Real deployments face the
    same problems, so we ask: how brittle are the tuned models, and do our
    cleaning decisions matter? Everything is evaluated on the common held-out
    set E (the 80/20 test set) with the models tuned on the 80/20 training set,
    so no stress-test result is contaminated by tuning on E.

    A. Test-time MCAR missingness   : each cell of E is blanked with prob p.
    B. Test-time measurement noise  : Gaussian noise (k x training SD) added to
                                      the five clinical measurements.
    C. Single-feature outage        : one feature entirely missing at test time.
    D. Cleaning-policy sensitivity  : retrain under four alternative policies.
         P1 primary (zeros -> missing, median imputation)
         P2 zeros kept as numbers (what happens if we did NOT clean them)
         P3 complete-case training (drop training rows with any missing)
         P4 primary + missing-indicator columns (informative missingness)
    E. Age-band audit               : out-of-fold performance and data-quality
                                      burden by age band (fairness check).
    """
    X, y, Xz = b["X"], b["y"], b["X_zeros"]
    Xp, Xe, yp, ye = split_data(b, "80_20")
    ye_np = ye.to_numpy()
    n_draw = 5 if args.quick else 30
    est = {m: joblib.load(cache_path(m, "80_20", args.quick)) for m in MODELS}
    pipes = {m: est[m]["best_estimator"] for m in MODELS}
    rng = np.random.default_rng(SEED)

    def score(p):
        t = threshold_metrics(ye_np, p, 0.5)
        return average_precision_score(ye_np, p), t["f1"], t["recall"]

    rows = []

    def add(exp, level, draw, Xpert, tag=""):
        for m in MODELS:
            ap, f1, rc = score(pipes[m].predict_proba(Xpert)[:, 1])
            rows.append(dict(experiment=exp, level=level, draw=draw, model=mlabel(m), AP=ap, F1=f1, recall=rc, tag=tag))

    # A. MCAR missingness
    for p_miss in [0, .1, .2, .3, .4, .5]:
        for d in range(1 if p_miss == 0 else n_draw):
            mask = rng.random(Xe.shape) < p_miss
            add("A_MCAR_missingness", p_miss, d, Xe.mask(mask))
    # B. Gaussian measurement noise on clinical measurements
    noise_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    sd, lo, hi = Xp[noise_cols].std(), Xp[noise_cols].min(), Xp[noise_cols].max()
    for k in [0, .25, .5, .75, 1.0]:
        for d in range(1 if k == 0 else n_draw):
            Xn = Xe.copy()
            for c in noise_cols:
                Xn[c] = (Xe[c] + rng.normal(0, k * sd[c], len(Xe))).clip(lo[c], hi[c])
            add("B_measurement_noise", k, d, Xn)
    # C. single-feature outage
    add("C_feature_outage", "none", 0, Xe, tag="none")
    for f in FEATURES:
        Xo = Xe.copy()
        Xo[f] = np.nan
        add("C_feature_outage", f, 0, Xo, tag=f)
    R = pd.DataFrame(rows)
    save_table(R, "T14_robustness_raw")
    agg = (R.groupby(["experiment", "level", "model"], sort=False)[["AP", "F1", "recall"]]
           .agg(["mean", "std"]).round(4))
    agg.columns = ["_".join(c) for c in agg.columns]
    agg = agg.reset_index()
    save_table(agg, "T15_robustness_summary")

    # D. cleaning-policy sensitivity (re-trains models; 5 model seeds each)
    policies = [("P1 primary", X, False, False), ("P2 zeros kept as values", Xz, False, False),
                ("P3 complete-case training", X, False, True), ("P4 primary + missing indicators", X, True, False)]
    prow, probas = [], {}
    for name, Xd, ind, cc in policies:
        tr_idx = Xp.index
        if cc:
            tr_idx = Xd.loc[Xp.index].dropna().index
        for m in MODELS:
            ps = []
            for sd_ in range(5):
                pipe = make_pipeline(m, add_indicator=ind).set_params(**est[m]["best_params"])
                pipe.set_params(model__random_state=SEED + sd_)
                pipe.fit(Xd.loc[tr_idx], y.loc[tr_idx])
                ps.append(pipe.predict_proba(Xd.loc[Xe.index])[:, 1])
            ap_s = [average_precision_score(ye_np, p) for p in ps]
            f1_s = [threshold_metrics(ye_np, p, .5)["f1"] for p in ps]
            rc_s = [threshold_metrics(ye_np, p, .5)["recall"] for p in ps]
            probas[(name, m)] = np.mean(ps, axis=0)
            prow.append(dict(policy=name, model=mlabel(m), n_train_rows=len(tr_idx),
                             AP_mean=np.mean(ap_s), AP_seed_sd=np.std(ap_s, ddof=1),
                             F1_mean=np.mean(f1_s), recall_mean=np.mean(rc_s)))
    P = pd.DataFrame(prow)
    # paired bootstrap of AP difference vs P1 (seed-averaged probabilities)
    dci = []
    for _, r in P.iterrows():
        m = "rf" if r.model == mlabel("rf") else "boost"
        if r.policy == "P1 primary":
            dci.append("")
            continue
        d = bootstrap_ap(ye_np, probas[("P1 primary", m)], p2=probas[(r.policy, m)])[1]
        dci.append(f"[{d[0]:+.3f}, {d[1]:+.3f}]")
    P["AP_diff_vs_P1_ci95"] = dci
    save_table(P.round(4), "T16_cleaning_policy_sensitivity")

    # E. age-band audit from 5-fold out-of-fold predictions on ALL records
    bands = pd.cut(X["Age"], [0, 29, 44, 200], labels=["21-29", "30-44", "45+"])
    srow = []
    for m in MODELS:
        oof = cross_val_predict(clone(pipes[m]), X, y, cv=cv_splitter(), method="predict_proba",
                                n_jobs=args.n_jobs)[:, 1]
        for band in ["21-29", "30-44", "45+", "All"]:
            sel = (bands == band).to_numpy() if band != "All" else np.ones(len(X), bool)
            yy, pp = y.to_numpy()[sel], oof[sel]
            rng_b = np.random.default_rng(SEED)
            rec, apv = [], []
            for _ in range(1000):
                i = rng_b.integers(0, len(yy), len(yy))
                if yy[i].min() == yy[i].max():
                    continue
                apv.append(average_precision_score(yy[i], pp[i]))
                pos = yy[i] == 1
                rec.append(((pp[i] >= .5) & pos).sum() / pos.sum())
            t = threshold_metrics(yy, pp, .5)
            srow.append(dict(model=mlabel(m), age_band=band, n=int(sel.sum()), prevalence=yy.mean(),
                             AP=average_precision_score(yy, pp),
                             AP_lo=np.percentile(apv, 2.5), AP_hi=np.percentile(apv, 97.5),
                             recall=t["recall"], recall_lo=np.percentile(rec, 2.5), recall_hi=np.percentile(rec, 97.5),
                             precision=t["precision"], false_negative_rate=1 - t["recall"],
                             pct_rows_with_any_missing=100 * b["any_missing"].loc[X.index][sel].mean(),
                             pct_insulin_missing=100 * X["Insulin"].isna()[sel].mean()))
    Sg = pd.DataFrame(srow)
    save_table(Sg.round(4), "T17_age_band_audit")

    # ---- figures ----------------------------------------------------------
    prev = float(ye.mean())
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, exp, xl, ttl in [(axes[0], "A_MCAR_missingness", "Extra cells blanked at test time (probability)",
                              "(a) Random missingness"),
                             (axes[1], "B_measurement_noise", "Noise SD as multiple of training SD",
                              "(b) Measurement noise")]:
        for m in MODELS:
            s = agg[(agg.experiment == exp) & (agg.model == mlabel(m))]
            xv = s.level.astype(float).values
            ax.errorbar(xv, s.AP_mean, yerr=s.AP_std.fillna(0), marker="o", capsize=3, color=C_MODEL[m],
                        label=mlabel(m, True))
        ax.axhline(prev, ls=":", color="k", label="No-skill (prevalence)")
        ax.set_xlabel(xl)
        ax.set_ylabel("Average precision on common test set E")
        ax.set_title(ttl)
        ax.grid(alpha=.25)
        ax.legend()
    ax = axes[2]
    s = agg[agg.experiment == "C_feature_outage"]
    wdt = .38
    base = {m: s[(s.level == "none") & (s.model == mlabel(m))].AP_mean.iloc[0] for m in MODELS}
    for k, m in enumerate(MODELS):
        ss = s[(s.level != "none") & (s.model == mlabel(m))].set_index("level").loc[FEATURES]
        ax.bar(np.arange(len(FEATURES)) + (k - .5) * wdt, base[m] - ss.AP_mean, wdt, color=C_MODEL[m],
               label=mlabel(m, True))
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_ylabel("Drop in AP when feature is entirely missing")
    ax.set_title("(c) Single-feature outage")
    ax.grid(alpha=.25, axis="y")
    ax.legend()
    fig.suptitle("Figure 12. Robustness of tuned models to degraded input data "
                 f"(errorbars = SD over {n_draw} random perturbations; test n = {len(Xe)})", y=1.02, fontsize=11)
    fig.tight_layout()
    save_fig(fig, "F12_robustness_stress_tests")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    pols = [p[0] for p in policies]
    for k, m in enumerate(MODELS):
        s_ = P[P.model == mlabel(m)].set_index("policy").loc[pols]
        ax.errorbar(np.arange(len(pols)) + (k - .5) * .2, s_.AP_mean, yerr=s_.AP_seed_sd, fmt="o", capsize=4,
                    color=C_MODEL[m], label=mlabel(m, True))
    ax.axhline(prev, ls=":", color="k", label="No-skill (prevalence)")
    ax.set_xticks(range(len(pols)), [p.replace(" ", "\n", 2) for p in pols], fontsize=7)
    ax.set_ylabel("Average precision on common test set E\n(\u00b1 SD over 5 model seeds)")
    ax.set_title("(a) Cleaning-policy sensitivity")
    ax.legend(fontsize=8)
    ax.grid(alpha=.25, axis="y")
    for ax, met, lo_, hi_, ttl in [(axes[1], "recall", "recall_lo", "recall_hi", "(b) Recall (sensitivity) by age band"),
                                   (axes[2], "AP", "AP_lo", "AP_hi", "(c) Average precision by age band")]:
        for k, m in enumerate(MODELS):
            s = Sg[(Sg.model == mlabel(m)) & (Sg.age_band != "All")]
            xv = np.arange(len(s)) + (k - .5) * .25
            ax.errorbar(xv, s[met], yerr=[s[met] - s[lo_], s[hi_] - s[met]], fmt="o", capsize=4,
                        color=C_MODEL[m], label=mlabel(m, True))
        ns = Sg[(Sg.model == mlabel("rf")) & (Sg.age_band != "All")]
        ax.set_xticks(range(3), [f"{a}\n(n={n})" for a, n in zip(ns.age_band, ns.n)])
        ax.set_xlabel("Age band (out-of-fold predictions, all records)")
        ax.set_ylabel(("Recall" if met == "recall" else "Average precision") + " (95% bootstrap CI)")
        ax.set_title(ttl)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("Figure 13. Does data cleaning matter, and who is served worse?", y=1.02, fontsize=11)
    fig.tight_layout()
    save_fig(fig, "F13_cleaning_policy_and_age_audit")


# ----------------------------------------------------------------------------
# 7. REPORT (RESULTS.md) - measured numbers only
# ----------------------------------------------------------------------------
def md_table(df, nd=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)
                                      for v in r) + " |")
    return "\n".join(out)


def env_info():
    import sklearn, scipy
    try:
        import xgboost
        xv = xgboost.__version__
    except Exception:
        xv = "NOT INSTALLED"
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "xgboost": xv, "seed": SEED,
            "boosting_engine_used": BOOST_LABEL}


def stage_report(b, args):
    lines = ["# RESULTS (auto-generated)", "",
             "Every number in this file was **measured by this run** of `mlnn_diabetes_pipeline.py`. "
             "Nothing here is an expectation; interpretation is kept separate in the written discussion.", ""]
    e = env_info()
    lines += ["## Run information", "", md_table(pd.DataFrame([e]).T.reset_index().rename(
        columns={"index": "item", 0: "value"})), ""]
    if FORCE_FALLBACK:
        lines += ["> **WARNING - boosting engine.** XGBoost was not used in this run; "
                  "`GradientBoostingClassifier` from scikit-learn is a stand-in. "
                  "All rows labelled 'XGBoost STAND-IN' are NOT XGBoost results.", ""]
    X, y = b["X"], b["y"]
    lines += ["## Data cleaning", "",
              f"* Raw data rows: {b['n_raw']}; exact duplicates removed: {b['n_dup']}; "
              f"cleaned rows: {len(X)} (non-diabetic {int((y == 0).sum())}, diabetic {int((y == 1).sum())}).",
              f"* Rows with at least one missing feature after cleaning: {int(b['any_missing'].loc[X.index].sum())} "
              f"({100 * b['any_missing'].loc[X.index].mean():.1f}%).", "",
              md_table(b["cleaning_log"][["step", "issue", "rows_or_cells", "decision"]]), "",
              "### Duplicate investigation", "", md_table(b["dup_summary"]), "",
              "### Missingness", "", md_table(b["miss_tab"].round(3)), ""]
    for name, title in [("T10_test_metrics", "Held-out test performance"),
                        ("T11_best_hyperparameters", "Selected hyperparameters"),
                        ("T13_learning_curve_summary", "Training-size experiment (common evaluation set)"),
                        ("T15_robustness_summary", "Robustness: stress tests (mean and SD over perturbations)"),
                        ("T16_cleaning_policy_sensitivity", "Robustness: cleaning-policy sensitivity"),
                        ("T17_age_band_audit", "Robustness: age-band audit")]:
        p = TAB / f"{name}.csv"
        if p.exists():
            d = pd.read_csv(p)
            lines += [f"## {title}", "", md_table(d), ""]
        else:
            lines += [f"## {title}", "", f"_not available: run the corresponding stage ({name})_", ""]
    (OUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "environment.json").write_text(json.dumps(e, indent=2), encoding="utf-8")
    log(f"report  -> {OUT / 'RESULTS.md'}")


# ----------------------------------------------------------------------------
# 8. MAIN
# ----------------------------------------------------------------------------
def main():
    global OUT, FIG, TAB, CACHE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="MLNN_assignment_data_2026A.xlsx")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--stage", default="all",
                    choices=["all", "clean", "eda", "tune", "evaluate", "learning", "robustness", "report"])
    ap.add_argument("--model", default="all", choices=["all", "rf", "boost"], help="restrict --stage tune")
    ap.add_argument("--split", default="all", choices=["all", "70_30", "80_20"], help="restrict --stage tune")
    ap.add_argument("--quick", action="store_true", help="reduced grids/repetitions for a smoke test")
    ap.add_argument("--refresh", action="store_true", help="ignore cached tuning results")
    ap.add_argument("--force-fallback", action="store_true", help="use scikit-learn boosting instead of XGBoost")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    OUT = Path(args.out)
    FIG, TAB, CACHE = OUT / "figures", OUT / "tables", OUT / "cache"
    for d in (FIG, TAB, CACHE):
        d.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    set_engine(args.force_fallback)
    if FORCE_FALLBACK:
        log("!!! XGBoost not in use: running scikit-learn GradientBoosting as a STAND-IN !!!")
    log(f"Environment: {env_info()}")

    b = load_and_clean(args)
    st = ["eda", "tune", "evaluate", "learning", "robustness", "report"] if args.stage == "all" else [args.stage]
    if "eda" in st:
        stage_eda(b)
    if "tune" in st:
        stage_tune(b, args)
    if "evaluate" in st:
        stage_evaluate(b, args)
    if "learning" in st:
        stage_learning(b, args)
    if "robustness" in st:
        stage_robustness(b, args)
    if "report" in st:
        stage_report(b, args)
    log("finished")


if __name__ == "__main__":
    main()
