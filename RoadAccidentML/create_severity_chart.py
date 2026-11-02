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

CLEANED_DIR = OUTPUT_DIR / "cleaned_accidents"
files = glob.glob(str(CLEANED_DIR / "*.csv"))

if not files:
    raise FileNotFoundError(
        f"Cleaned dataset CSV files were not found in {CLEANED_DIR}."
    )

df = pd.concat(
    [pd.read_csv(file) for file in files],
    ignore_index=True
)

counts = (
    df["Injury Severity"]
    .value_counts()
    .sort_values(ascending=True)
)

plt.figure(figsize=(10, 6))
counts.plot(kind="barh")

plt.title("Distribution of Road Accident Injury Severity")
plt.xlabel("Number of Records")
plt.ylabel("Injury Severity")
plt.tight_layout()

output_file = VIZ_DIR / "injury_severity_distribution.png"
plt.savefig(output_file, dpi=200)
plt.close()

print("Injury severity distribution:")
print(counts.to_string())
print("\nChart saved to:", str(output_file))
