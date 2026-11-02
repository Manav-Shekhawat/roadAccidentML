import os
import sys

# Lock PySpark Python worker and driver to current active interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import glob
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"

VIZ_DIR.mkdir(parents=True, exist_ok=True)

files = glob.glob(
    str(OUTPUT_DIR / "decision_tree_predictions" / "*.csv")
)

if not files:
    raise FileNotFoundError(
        f"Prediction CSV not found in {OUTPUT_DIR / 'decision_tree_predictions'}. Check train_model.py."
    )

data = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

data["label"] = data["label"].astype(int)
data["prediction"] = data["prediction"].astype(int)

labels = sorted(
    set(data["label"]) | set(data["prediction"])
)

cm = confusion_matrix(
    data["label"],
    data["prediction"],
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

fig, ax = plt.subplots(figsize=(8, 7))
display.plot(ax=ax, values_format="d", colorbar=False)
ax.set_title("Decision Tree Confusion Matrix")
plt.tight_layout()

chart_path = VIZ_DIR / "decision_tree_confusion_matrix.png"
plt.savefig(chart_path, dpi=200)
plt.close()

print("Prediction records:", len(data))
print("Confusion matrix counts:")
print(cm)
print("Saved chart:", str(chart_path))
