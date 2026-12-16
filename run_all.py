"""Reproduce both implementations and the matched evaluation."""
import os
from pathlib import Path
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "1"
from xgboost import XGBClassifier  # fail early if the required engine is absent

root = Path(__file__).resolve().parent
for invocation in [
    ["chatgpt.py"],
    ["mlnn_diabetes_pipeline.py", "--refresh", "--n-jobs", "4"],
    ["compare.py"],
]:
    subprocess.run([sys.executable, *invocation], cwd=root, check=True)
