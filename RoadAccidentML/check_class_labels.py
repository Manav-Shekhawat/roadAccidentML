import os
import sys

# Lock PySpark Python worker and driver to current active interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import upper, trim, col

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"

DATA_PATH = OUTPUT_DIR / "cleaned_accidents"

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("CheckSeverityLabels")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.option("header", True).csv(str(DATA_PATH))

labels = (
    df.withColumn(
        "Injury Severity",
        upper(trim(col("Injury Severity")))
    )
    .select("Injury Severity")
    .distinct()
    .orderBy("Injury Severity")
)

print("Injury severity categories:")
labels.show(truncate=False)

spark.stop()
