import os
import sys

# Lock PySpark Python worker and driver to current active interpreter
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import argparse
import math
from pathlib import Path
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    trim,
    upper,
    when,
    first,
    hour,
    dayofweek,
    month,
    to_timestamp,
    coalesce,
    lit,
)
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    RandomForestClassifier,
    GBTClassifier,
    OneVsRest,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ==========================================
# Task 1: Cross-Platform Path Normalization
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
VIZ_DIR = BASE_DIR / "visualizations"

DATA_PATH = OUTPUT_DIR / "cleaned_accidents"
OUTPUT_PATH = OUTPUT_DIR
MODEL_PATH = MODEL_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

# Parse command-line arguments (support dry-run smoke testing)
parser = argparse.ArgumentParser(description="Train Road Accident Severity ML Models with Multi-Regime Ablation")
parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Execute quick smoke test on ~1% sample with maxIter=2"
)
args = parser.parse_args()

# ==========================================
# Optimized SparkSession Builder
# ==========================================
spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("RoadAccidentSeverityML")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

try:
    df = spark.read.option("header", True).option(
        "inferSchema", False
    ).csv(str(DATA_PATH))

    # Keep predictors available before or during a crash.
    categorical_cols = [
        "Route Type",
        "Collision Type",
        "Weather",
        "Surface Condition",
        "Light",
        "Traffic Control",
        "Speed Limit",
        "Vehicle Body Type",
        "Vehicle Movement",
        "Vehicle Going Dir",
        "Driver Distracted By"
    ]

    target = "Injury Severity"

    required = categorical_cols + [target, "Crash Date/Time", "Report Number"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing expected columns: " + str(missing))

    # Clean empty strings and normalize the target.
    df = df.withColumn(target, upper(trim(col(target))))

    valid_labels = [
        "NO APPARENT INJURY",
        "POSSIBLE INJURY",
        "SUSPECTED MINOR INJURY",
        "SUSPECTED SERIOUS INJURY",
        "FATAL INJURY"
    ]
    df = df.filter(col(target).isin(valid_labels))

    # =====================================================================
    # Task 1: Normalize Predictor Casing & Consolidate Synonymous Categories
    # =====================================================================
    print("\n========== TASK 1: NORMALIZING PREDICTOR CASING & SYNONYMS ==========")
    for c in categorical_cols:
        df = df.withColumn(c, upper(trim(col(c))))
        df = df.withColumn(
            c,
            when(
                col(c).isNull() | (col(c) == "") | col(c).isin("N/A", "NA", "NONE", "UNKNOWN", "NULL", "NOT APPLICABLE"),
                "UNKNOWN"
            ).otherwise(col(c))
        )

    # Harmonize motorcycle body type variants into a unified category
    df = df.withColumn(
        "Vehicle Body Type",
        when(
            col("Vehicle Body Type").isin("MOTORCYCLE - 2 WHEELED", "MOTORCYCLE - 3 WHEELED", "MOTORCYCLE"),
            "MOTORCYCLE"
        ).otherwise(col("Vehicle Body Type"))
    )

    # =======================================================
    # Temporal Feature Engineering from Crash Date/Time
    # =======================================================
    df = df.withColumn(
        "Crash_Timestamp",
        coalesce(
            to_timestamp(col("Crash Date/Time"), "MM/dd/yyyy hh:mm:ss a"),
            to_timestamp(col("Crash Date/Time"))
        )
    )
    df = (
        df.withColumn("Crash_Hour", hour(col("Crash_Timestamp")).cast("string"))
        .withColumn("Crash_DayOfWeek", dayofweek(col("Crash_Timestamp")).cast("string"))
        .withColumn("Crash_Month", month(col("Crash_Timestamp")).cast("string"))
    )

    temporal_cols = ["Crash_Hour", "Crash_DayOfWeek", "Crash_Month"]
    categorical_cols.extend(temporal_cols)

    # Fill any nulls in temporal features
    for c in temporal_cols:
        df = df.withColumn(
            c,
            when(
                col(c).isNull() | (trim(col(c)) == ""),
                "UNKNOWN"
            ).otherwise(trim(col(c)))
        )

    # ===============================================================
    # Determinism Fix: GroupBy -> OrderBy -> Cache -> Count
    # ===============================================================
    df = (
        df.groupBy("Report Number")
        .agg(
            first(target, ignorenulls=True).alias(target),
            *[
                first(c, ignorenulls=True).alias(c)
                for c in categorical_cols
            ]
        )
        .filter(col("Report Number").isNotNull())
        .orderBy("Report Number")
        .cache()
    )

    total_reports = df.count()
    print("\n========== MODEL DATA SUMMARY ==========")
    print("Total Unique Crash Reports:", total_reports)
    df.groupBy(target).count().orderBy(col("count").desc()).show(truncate=False)

    # Handle dry-run sampling
    if args.dry_run:
        print("\n[DRY RUN] Smoke test mode enabled: sampling ~1% stratified sample with maxIter=2")
        sample_parts = []
        for row in df.select(target).distinct().collect():
            lbl = row[target]
            sub = df.filter(col(target) == lbl)
            c_cnt = sub.count()
            frac = max(0.01, min(1.0, 30.0 / c_cnt))
            sample_parts.append(sub.sample(fraction=frac, seed=42))
        df = sample_parts[0]
        for p in sample_parts[1:]:
            df = df.unionByName(p)
        df = df.orderBy("Report Number").cache()
        print("Dry run sample size:", df.count())
        df.groupBy(target).count().show(truncate=False)

    total_rows = df.count()
    class_counts = df.groupBy(target).count().collect()
    class_count_map = {row[target]: float(row["count"]) for row in class_counts}

    # ===============================================================
    # Stratified Split + Coalesce to 8 Partitions + Cache
    # ===============================================================
    train_parts = []
    test_parts = []

    for row in df.select(target).distinct().collect():
        label = row[target]
        subset = df.filter(col(target) == label)
        parts = subset.randomSplit([0.8, 0.2], seed=42)
        train_parts.append(parts[0])
        test_parts.append(parts[1])

    train = train_parts[0]
    for part in train_parts[1:]:
        train = train.unionByName(part)

    test = test_parts[0]
    for part in test_parts[1:]:
        test = test.unionByName(part)

    train = train.coalesce(8).cache()
    test = test.coalesce(8).cache()

    print("\nTraining rows:", train.count())
    print("Testing rows:", test.count())

    # ===============================================================
    # Fit Preprocessing Pipeline ONCE Outside Classifier Loop
    # ===============================================================
    label_indexer = StringIndexer(
        inputCol=target,
        outputCol="label",
        handleInvalid="keep"
    )

    feature_indexers = [
        StringIndexer(
            inputCol=c,
            outputCol=c.replace(" ", "_") + "_idx",
            handleInvalid="keep"
        )
        for c in categorical_cols
    ]

    feature_encoders = [
        OneHotEncoder(
            inputCol=c.replace(" ", "_") + "_idx",
            outputCol=c.replace(" ", "_") + "_vec",
            handleInvalid="keep"
        )
        for c in categorical_cols
    ]

    feature_vector_cols = [
        c.replace(" ", "_") + "_vec"
        for c in categorical_cols
    ]

    assembler = VectorAssembler(
        inputCols=feature_vector_cols,
        outputCol="features",
        handleInvalid="keep"
    )

    prep_pipeline = Pipeline(
        stages=[
            label_indexer,
            *feature_indexers,
            *feature_encoders,
            assembler
        ]
    )

    print("\n========== FITTING PREPROCESSING PIPELINE ONCE ==========")
    prep_model = prep_pipeline.fit(train)

    # Extract and Save Exact Label Mapping
    label_indexer_model = prep_model.stages[0]
    label_labels = list(label_indexer_model.labels)

    print("\n========== STRINGINDEXER LABEL MAPPING ==========")
    mapping_data = []
    for idx, lbl in enumerate(label_labels):
        print(f"  {float(idx)} -> {lbl}")
        mapping_data.append({"label": float(idx), "injury_severity": lbl})

    label_mapping_df = pd.DataFrame(mapping_data)
    label_mapping_path = OUTPUT_DIR / "label_mapping.csv"
    label_mapping_df.to_csv(label_mapping_path, index=False)
    print(f"Label mapping saved to {label_mapping_path}")

    # Identify exact label indices for research paper metrics
    fatal_label_idx = float(label_labels.index("FATAL INJURY")) if "FATAL INJURY" in label_labels else None
    serious_label_idx = float(label_labels.index("SUSPECTED SERIOUS INJURY")) if "SUSPECTED SERIOUS INJURY" in label_labels else None

    # Transform and cache prepared features once (without weights yet)
    train_prepared = prep_model.transform(train).select("features", "label").coalesce(8).cache()
    test_prepared = prep_model.transform(test).select("features", "label").coalesce(8).cache()

    print("Prepared training rows:", train_prepared.count())
    print("Prepared testing rows:", test_prepared.count())

    # Hyperparameters
    dt_depth = 4 if args.dry_run else 8
    rf_depth = 4 if args.dry_run else 8
    rf_trees = 5 if args.dry_run else 30
    gbt_depth = 3 if args.dry_run else 5
    gbt_iters = 2 if args.dry_run else 20

    # Evaluators
    evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    evaluator_wf1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    evaluator_wprec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedPrecision")
    evaluator_wrec = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="weightedRecall")

    # =====================================================================
    # Task 2: Multi-Regime Cost-Sensitivity Ablation (alpha in [0.0, 0.5, 1.0])
    # =====================================================================
    alphas = [0.0, 0.5, 1.0]
    classifier_names = ["Decision Tree", "Random Forest", "Gradient-Boosted Trees"]

    ablation_results = []
    all_per_class_results = []
    primary_models = {}  # Store alpha=1.0 fitted models

    print("\n=======================================================================")
    print("TASK 2: MULTI-REGIME SENSITIVITY ABLATION (alpha in [0.0, 0.5, 1.0])")
    print("=======================================================================")

    for alpha in alphas:
        print(f"\n>>>>>>>>>>>>>>> EXECUTING REGIME: alpha = {alpha} <<<<<<<<<<<<<<<")

        # Dynamically compute parameterized inverse-frequency class weights
        weight_expr = None
        for lbl_name, cnt in class_count_map.items():
            lbl_idx = float(label_labels.index(lbl_name))
            w_val = float((total_rows / cnt) ** alpha)
            print(f"  [alpha={alpha}] Class: {lbl_name:<26} Weight: {w_val:.4f}")
            if weight_expr is None:
                weight_expr = when(col("label") == lbl_idx, lit(w_val))
            else:
                weight_expr = weight_expr.when(col("label") == lbl_idx, lit(w_val))

        train_weighted = train_prepared.withColumn("classWeight", weight_expr.otherwise(lit(1.0))).cache()
        test_weighted = test_prepared.withColumn("classWeight", weight_expr.otherwise(lit(1.0))).cache()

        for name in classifier_names:
            print(f"\n--- Training {name} (alpha = {alpha}) ---")

            if alpha == 0.0:
                # Unweighted baseline
                if name == "Decision Tree":
                    clf = DecisionTreeClassifier(labelCol="label", featuresCol="features", maxDepth=dt_depth, seed=42)
                elif name == "Random Forest":
                    clf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=rf_trees, maxDepth=rf_depth, seed=42)
                else:
                    gbt_base = GBTClassifier(labelCol="label", featuresCol="features", maxIter=gbt_iters, maxDepth=gbt_depth, seed=42)
                    clf = OneVsRest(classifier=gbt_base, labelCol="label", featuresCol="features")
            else:
                # Cost-sensitive weighting
                if name == "Decision Tree":
                    clf = DecisionTreeClassifier(labelCol="label", featuresCol="features", weightCol="classWeight", maxDepth=dt_depth, seed=42)
                elif name == "Random Forest":
                    clf = RandomForestClassifier(labelCol="label", featuresCol="features", weightCol="classWeight", numTrees=rf_trees, maxDepth=rf_depth, seed=42)
                else:
                    gbt_base = GBTClassifier(labelCol="label", featuresCol="features", weightCol="classWeight", maxIter=gbt_iters, maxDepth=gbt_depth, seed=42)
                    clf = OneVsRest(classifier=gbt_base, labelCol="label", featuresCol="features", weightCol="classWeight")

            fitted_clf = clf.fit(train_weighted)
            predictions = fitted_clf.transform(test_weighted).cache()

            # For alpha=1.0, store as primary model for serialization & feature importance
            if alpha == 1.0:
                primary_models[name] = fitted_clf
                pred_folder = (
                    "decision_tree_predictions" if name == "Decision Tree" else (
                        "random_forest_predictions" if name == "Random Forest" else "gbt_predictions"
                    )
                )
                (
                    predictions.select("label", "prediction")
                    .coalesce(1)
                    .write.mode("overwrite")
                    .option("header", True)
                    .csv(str(OUTPUT_DIR / pred_folder))
                )

                # Save composed end-to-end PipelineModel
                full_model = PipelineModel(stages=[*prep_model.stages, fitted_clf])
                model_dir = str(MODEL_DIR / name.replace(" ", "_").replace("-", "_"))
                full_model.write().overwrite().save(model_dir)

            # Compute overall metrics
            acc = float(evaluator_acc.evaluate(predictions))
            wf1 = float(evaluator_wf1.evaluate(predictions))
            wprec = float(evaluator_wprec.evaluate(predictions))
            wrec = float(evaluator_wrec.evaluate(predictions))

            # Compute per-class metrics
            class_f1s = []
            fatal_rec = 0.0
            serious_rec = 0.0

            for c_idx, c_name in enumerate(label_labels):
                c_val = float(c_idx)
                prec_c = float(
                    MulticlassClassificationEvaluator(
                        labelCol="label",
                        predictionCol="prediction",
                        metricName="precisionByLabel",
                        metricLabel=c_val
                    ).evaluate(predictions)
                )
                rec_c = float(
                    MulticlassClassificationEvaluator(
                        labelCol="label",
                        predictionCol="prediction",
                        metricName="recallByLabel",
                        metricLabel=c_val
                    ).evaluate(predictions)
                )
                f1_c = float(
                    MulticlassClassificationEvaluator(
                        labelCol="label",
                        predictionCol="prediction",
                        metricName="fMeasureByLabel",
                        metricLabel=c_val
                    ).evaluate(predictions)
                )
                class_f1s.append(f1_c)

                if c_val == fatal_label_idx:
                    fatal_rec = rec_c
                if c_val == serious_label_idx:
                    serious_rec = rec_c

                all_per_class_results.append({
                    "Model": name,
                    "Alpha": alpha,
                    "Class_Index": c_val,
                    "Injury_Severity": c_name,
                    "Precision": prec_c,
                    "Recall": rec_c,
                    "F1_Score": f1_c
                })

            macro_f1 = float(sum(class_f1s) / len(class_f1s)) if class_f1s else 0.0

            print(f"[{name} - alpha={alpha}] Acc: {acc:.4f} | Macro-F1: {macro_f1:.4f} | Fatal Recall: {fatal_rec:.4f} | Serious Recall: {serious_rec:.4f}")

            ablation_results.append({
                "Model": name,
                "Alpha": alpha,
                "Accuracy": acc,
                "Weighted_F1": wf1,
                "Macro_F1": macro_f1,
                "Weighted_Precision": wprec,
                "Weighted_Recall": wrec,
                "Fatal_Recall": fatal_rec,
                "Serious_Recall": serious_rec
            })

    # ===============================================================
    # Save Ablation Summary, Per-Class Metrics, and Model Comparison
    # ===============================================================
    ablation_df = pd.DataFrame(ablation_results)
    ablation_path = OUTPUT_DIR / "ablation_summary.csv"
    ablation_df.to_csv(ablation_path, index=False)
    print(f"\nAblation summary saved to {ablation_path}")
    print("\n========== ABLATION SUMMARY TABLE ==========")
    print(ablation_df.to_string(index=False))

    per_class_df = pd.DataFrame(all_per_class_results)
    per_class_path = OUTPUT_DIR / "per_class_metrics.csv"
    per_class_df.to_csv(per_class_path, index=False)
    print(f"Per-class metrics saved to {per_class_path}")

    # Keep primary model comparison (alpha=1.0) in outputs/model_comparison for backwards compatibility
    primary_comp_df = ablation_df[ablation_df["Alpha"] == 1.0].copy()
    comparison_spark_df = spark.createDataFrame(primary_comp_df.to_dict(orient="records")).select(
        "Model", "Accuracy", "Weighted_F1", "Macro_F1", "Weighted_Precision", "Weighted_Recall"
    )
    comparison_spark_df.coalesce(1).write.mode("overwrite").option(
        "header", True
    ).csv(str(OUTPUT_DIR / "model_comparison"))
    print(f"Primary model comparison saved to {OUTPUT_DIR / 'model_comparison'}")

    # ===============================================================
    # Cleaned Feature Importances (Verify Unknown Consolidation)
    # ===============================================================
    print("\n========== EXTRACTING CLEANED FEATURE IMPORTANCES ==========")
    meta = train_prepared.schema["features"].metadata
    attrs = meta.get("ml_attr", {}).get("attrs", {})
    num_features = train_prepared.first()["features"].size
    feature_names = [f"feature_{i}" for i in range(num_features)]

    for attr_type, attr_list in attrs.items():
        for a in attr_list:
            idx = a["idx"]
            name = a["name"]
            if idx < len(feature_names):
                feature_names[idx] = name

    dt_importances = primary_models["Decision Tree"].featureImportances
    rf_importances = primary_models["Random Forest"].featureImportances

    feat_data = []
    for i in range(num_features):
        dt_imp = float(dt_importances[i])
        rf_imp = float(rf_importances[i])
        avg_imp = (dt_imp + rf_imp) / 2.0
        feat_data.append({
            "Feature": feature_names[i],
            "Decision_Tree_Importance": dt_imp,
            "Random_Forest_Importance": rf_imp,
            "Average_Importance": avg_imp
        })

    feat_df = pd.DataFrame(feat_data).sort_values("Average_Importance", ascending=False)
    top20_feat_df = feat_df.head(20)

    print("\nTop 20 Features by Average Importance (Cleaned & Consolidated):")
    print(top20_feat_df.to_string(index=False))

    feat_imp_path = OUTPUT_DIR / "feature_importances.csv"
    top20_feat_df.to_csv(feat_imp_path, index=False)
    print(f"Cleaned feature importances saved to {feat_imp_path}")

    print("\n========== MODEL TRAINING & ABLATION COMPLETE ==========")

except Exception as e:
    print("\nMODEL TRAINING ERROR:", str(e))
    raise

finally:
    spark.stop()
