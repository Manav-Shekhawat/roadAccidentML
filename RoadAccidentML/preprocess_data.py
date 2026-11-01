import os
import sys

# Lock PySpark Python worker and driver to current active interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, upper, trim, when

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"

RAW_CSV_NAME = "Crash_Reporting_-_Drivers_Data_20261023.csv"
DATA_PATH = DATA_DIR / RAW_CSV_NAME if (DATA_DIR / RAW_CSV_NAME).exists() else BASE_DIR / RAW_CSV_NAME
OUTPUT_PATH = OUTPUT_DIR / "cleaned_accidents"

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("RoadAccidentPreprocessing")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", False)
        .csv(str(DATA_PATH))
    )

    original_rows = df.count()

    print("\n========== PREPROCESSING STARTED ==========")
    print("Dataset source:", str(DATA_PATH))
    print("Original rows:", original_rows)

    # Normalize the target column to uppercase.
    df = df.withColumn(
        "Injury Severity",
        upper(trim(col("Injury Severity")))
    )

    # Retain only recognized injury-severity labels.
    valid_labels = [
        "NO APPARENT INJURY",
        "POSSIBLE INJURY",
        "SUSPECTED MINOR INJURY",
        "SUSPECTED SERIOUS INJURY",
        "FATAL INJURY"
    ]

    cleaned = df.filter(
        col("Injury Severity").isin(valid_labels)
    )

    # Remove exact duplicate rows.
    cleaned = cleaned.dropDuplicates()

    print("Rows after target validation and deduplication:", cleaned.count())
    print("\n========== CLEANED TARGET DISTRIBUTION ==========")

    cleaned.groupBy("Injury Severity").count().orderBy(
        col("count").desc()
    ).show(truncate=False)

    print("\n========== MISSING TARGET ROWS REMOVED ==========")
    print("Rows removed:", original_rows - cleaned.count())

    # Save the cleaned dataset as CSV.
    (
        cleaned.write
        .mode("overwrite")
        .option("header", True)
        .csv(str(OUTPUT_PATH))
    )

    print("\nCleaned dataset saved to:", str(OUTPUT_PATH))
    print("========== PREPROCESSING COMPLETE ==========")

except Exception as e:
    print("PREPROCESSING ERROR:", str(e))
    raise

finally:
    spark.stop()
