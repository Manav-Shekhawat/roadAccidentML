# Road Accident ML

A Cluster Computing project that uses PySpark MLlib to classify driver injury severity from Montgomery County crash reports. The training script compares unweighted, square-root-weighted, and fully inverse-frequency-weighted Decision Trees, Random Forests, and one-vs-rest Gradient-Boosted Trees.

## Run locally

Use an environment with Java, PySpark, and pandas. The saved weighted models were generated with Spark 4.2.0. The optional chart scripts use matplotlib, seaborn, and scikit-learn.

Get the [Crash Reporting – Drivers Data](https://data.montgomerycountymd.gov/Public-Safety/Crash-Reporting-Drivers-Data/mmzv-x632) CSV and place it at `RoadAccidentML/data/Crash_Reporting_-_Drivers_Data_20261023.csv`. The original run used the October 23, 2026 snapshot. A newer download can produce different results.

```bash
cd RoadAccidentML
python inspect_data.py
python preprocess_data.py
python train_model.py
```

Training regenerates the saved models and results under `models/` and `outputs/`. Compare accuracy, Macro F1, and per-class precision and recall in [the ablation summary](RoadAccidentML/outputs/ablation_summary.csv) and [per-class metrics](RoadAccidentML/outputs/per_class_metrics.csv).

The experiment ran in local Spark mode. The current pipeline chooses one recorded driver severity per crash report, so the scores describe that label definition.
