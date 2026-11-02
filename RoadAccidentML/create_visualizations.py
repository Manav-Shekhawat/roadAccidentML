import os
import sys

# Lock PySpark Python worker and driver to current active interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import glob
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"

VIZ_DIR.mkdir(parents=True, exist_ok=True)

# 1. Model comparison chart
comparison_dir = OUTPUT_DIR / "model_comparison"
csv_files = glob.glob(str(comparison_dir / "*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"Model comparison CSV not found in {comparison_dir}. Run train_model.py first."
    )

comparison = pd.concat(
    [pd.read_csv(f) for f in csv_files],
    ignore_index=True
)

comparison["Accuracy"] *= 100
comparison["Weighted_F1"] *= 100

ax = comparison.set_index("Model")[
    ["Accuracy", "Weighted_F1"]
].plot(kind="bar", figsize=(10, 6), ylim=(0, 100))

ax.set_title("Road Accident Severity Model Comparison")
ax.set_ylabel("Score (%)")
ax.set_xlabel("Machine Learning Model")
ax.legend(["Accuracy", "Weighted F1"])
plt.xticks(rotation=0)
plt.tight_layout()

chart_path = VIZ_DIR / "model_comparison.png"
plt.savefig(chart_path, dpi=200)
plt.close()

print("Saved:", str(chart_path))
print("\nActual model comparison:")
print(comparison.to_string(index=False))

print("\nVisualization step completed.")
print(
    "Note: Confusion matrix and severity distribution "
    "will be generated in the next step."
)
