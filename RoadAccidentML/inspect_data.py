import os
import sys

# Lock PySpark Python worker and driver to current active interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"

RAW_CSV_NAME = "Crash_Reporting_-_Drivers_Data_20261023.csv"
DATA_PATH = DATA_DIR / RAW_CSV_NAME if (DATA_DIR / RAW_CSV_NAME).exists() else BASE_DIR / RAW_CSV_NAME

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("RoadAccidentDataInspection")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:
    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(str(DATA_PATH))
    )

    print("\n========== DATASET OVERVIEW ==========")
    print("Dataset source:", str(DATA_PATH))
    print("Rows:", df.count())
    print("Columns:", len(df.columns))

    print("\n========== COLUMN NAMES AND TYPES ==========")
    df.printSchema()

    print("\n========== FIRST 5 ROWS ==========")
    df.show(5, truncate=False)

    print("\n========== MISSING VALUES ==========")
    missing = df.select([
        count(
            when(col(c).isNull() | (col(c).cast("string") == ""), c)
        ).alias(c)
        for c in df.columns
    ])
    missing.show(truncate=False)

    print("\n========== INJURY SEVERITY DISTRIBUTION ==========")
    if "Injury Severity" in df.columns:
        df.groupBy("Injury Severity").count().orderBy(
            col("count").desc()
        ).show(truncate=False)
    else:
        print("Column 'Injury Severity' was not found.")

    print("\n========== REPORT NUMBER CHECK ==========")
    if "Report Number" in df.columns:
        print("Unique crash report numbers:",
              df.select("Report Number").distinct().count())

    print("\n========== INSPECTION COMPLETE ==========")

except Exception as e:
    print("ERROR:", str(e))

finally:
    spark.stop()
