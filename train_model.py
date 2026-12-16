"""Train and compare models for insurance cross-sell response prediction.

Run from this folder with: python train_model.py
The script writes reproducible evaluation artifacts to ``outputs/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
TARGET = "Response"
ID_COLUMN = "id"


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Impute missing data, scale numeric features, and encode categories."""
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric, numeric_features), ("categorical", categorical, categorical_features)],
        remainder="drop",
    )


def make_models(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    """Return the requested algorithms with imbalance-aware settings."""
    return {
        "Logistic Regression": Pipeline(
            [("preprocess", preprocessor), ("model", LogisticRegression(class_weight="balanced", max_iter=1000, solver="saga", random_state=RANDOM_STATE))]
        ),
        "Decision Tree": Pipeline(
            [("preprocess", preprocessor), ("model", DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=30, random_state=RANDOM_STATE))]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=20,
                        min_samples_leaf=20,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> tuple[dict, np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "pr_auc": average_precision_score(y_test, probabilities),
    }
    return metrics, probabilities, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Data/data.csv"), help="Input CSV (default: Data/data.csv)")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Output directory (default: outputs/)")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", palette="deep")
    args.output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.data)
    required = {TARGET, "Age", "Driving_License", "Region_Code", "Previously_Insured", "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel", "Vintage"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if data[TARGET].isna().any():
        raise ValueError("Target column contains missing values; resolve these before training.")
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Response must contain binary labels 0 and 1.")

    # Drop the record identifier to prevent the model learning row-order artifacts.
    y = data[TARGET].astype(int)
    x = data.drop(columns=[TARGET, ID_COLUMN], errors="ignore").copy()
    # A small interpretable interaction: license status among previously insured customers.
    x["Licensed_and_previously_insured"] = x["Driving_License"].astype(str) + "_" + x["Previously_Insured"].astype(str)
    numeric = x.select_dtypes(include=np.number).columns.tolist()
    categorical = [column for column in x.columns if column not in numeric]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Rows: {len(data):,}; features: {x.shape[1]}; positive response rate: {y.mean():.2%}")
    print(f"Train rows: {len(x_train):,}; test rows: {len(x_test):,}; missing values: {int(data.isna().sum().sum())}")

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    probabilities: dict[str, np.ndarray] = {}
    predictions: dict[str, np.ndarray] = {}
    for name, model in make_models(build_preprocessor(numeric, categorical)).items():
        print(f"Training {name}...")
        model.fit(x_train, y_train)
        result, prob, pred = evaluate(model, x_test, y_test)
        results[name] = result
        fitted[name] = model
        probabilities[name] = prob
        predictions[name] = pred
        print(f"  ROC-AUC={result['roc_auc']:.4f}, PR-AUC={result['pr_auc']:.4f}, F1={result['f1']:.4f}")

    # Select on ROC-AUC, which measures ranking quality across thresholds.
    best_name = max(results, key=lambda name: results[name]["roc_auc"])
    best_model = fitted[best_name]
    pd.DataFrame(results).T.rename_axis("model").to_csv(args.output / "model_metrics.csv")
    with (args.output / "evaluation.json").open("w", encoding="utf-8") as f:
        json.dump({"best_model": best_name, "threshold": 0.5, "metrics": results, "classification_report": classification_report(y_test, predictions[best_name], output_dict=True, zero_division=0)}, f, indent=2)
    joblib.dump(best_model, args.output / "best_model.joblib")

    # EDA and evaluation charts.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    sns.countplot(data=data, x=TARGET, ax=axes[0, 0])
    axes[0, 0].set(title="Response class balance", xlabel="Response (1 = accepted)", ylabel="Customers")
    response_rate_age = data.assign(Age_Band=pd.cut(data.Age, bins=[0, 25, 35, 45, 55, 65, 100])).groupby("Age_Band", observed=False)[TARGET].mean()
    response_rate_age.plot(kind="bar", ax=axes[0, 1], color=sns.color_palette()[1])
    axes[0, 1].set(title="Response rate by age band", xlabel="Age band", ylabel="Response rate", ylim=(0, max(0.2, response_rate_age.max() * 1.15)))
    for col, ax, title in [("Vehicle_Age", axes[1, 0], "Response by vehicle age"), ("Vehicle_Damage", axes[1, 1], "Response by prior vehicle damage")]:
        rates = data.groupby(col, observed=False)[TARGET].mean().sort_values(ascending=False)
        sns.barplot(x=rates.index.astype(str), y=rates.values, ax=ax, color=sns.color_palette()[0])
        ax.set(title=title, xlabel=col, ylabel="Response rate")
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(args.output / "eda_response_patterns.png", dpi=160)
    plt.close(fig)

    # Channel response rate, display the 15 channels with the most customers.
    channel = data.groupby("Policy_Sales_Channel").agg(customers=(TARGET, "size"), response_rate=(TARGET, "mean"))
    channel.nlargest(15, "customers").sort_values("response_rate").plot.barh(y="response_rate", legend=False, figsize=(9, 6), color=sns.color_palette()[2])
    plt.xlabel("Response rate")
    plt.ylabel("Policy sales channel")
    plt.title("Response rate for 15 highest-volume sales channels")
    plt.tight_layout()
    plt.savefig(args.output / "channel_response_rate.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    metric_frame = pd.DataFrame(results).T
    metric_frame[["precision", "recall", "f1", "roc_auc", "pr_auc"]].plot.bar(ax=axes[0])
    axes[0].set(title="Held-out test metrics (threshold = 0.5)", ylabel="Score", ylim=(0, 1), xlabel="")
    axes[0].tick_params(axis="x", rotation=20)
    for name, prob in probabilities.items():
        RocCurveDisplay.from_predictions(y_test, prob, name=name, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axes[1].set_title("ROC curves on held-out test set")
    fig.tight_layout()
    fig.savefig(args.output / "model_comparison.png", dpi=160)
    plt.close(fig)

    cm = confusion_matrix(y_test, predictions[best_name])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    plt.title(f"{best_name}: test confusion matrix (threshold = 0.5)")
    plt.xlabel("Predicted response")
    plt.ylabel("Actual response")
    plt.tight_layout()
    plt.savefig(args.output / "confusion_matrix.png", dpi=160)
    plt.close()

    # Permutation importance on a reproducible subset limits runtime while measuring
    # the complete fitted pipeline, including the one-hot encoded fields.
    importance_x = x_test.sample(n=min(5000, len(x_test)), random_state=RANDOM_STATE)
    importance_y = y_test.loc[importance_x.index]
    perm = permutation_importance(best_model, importance_x, importance_y, scoring="roc_auc", n_repeats=3, random_state=RANDOM_STATE, n_jobs=-1)
    importance = pd.DataFrame({"feature": x.columns, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std}).sort_values("importance_mean", ascending=False)
    importance.to_csv(args.output / "feature_importance.csv", index=False)
    top = importance.head(12).sort_values("importance_mean")
    plt.figure(figsize=(9, 6))
    plt.barh(top.feature, top.importance_mean, xerr=top.importance_std, color=sns.color_palette()[0])
    plt.xlabel("Decrease in ROC-AUC after permutation")
    plt.title(f"Top feature importance: {best_name}")
    plt.tight_layout()
    plt.savefig(args.output / "feature_importance.png", dpi=160)
    plt.close()

    report = [
        "# Insurance Policy Offer Response Prediction",
        "",
        "## Objective and data",
        f"The model predicts `Response` (1 = customer accepted the offer). The input file contains {len(data):,} rows and {x.shape[1]} model features; the positive rate is {y.mean():.2%}. The record `id` is excluded. Missing feature values are imputed inside each training pipeline.",
        "",
        "## Method",
        "A stratified 80/20 train/test split (random seed 42) is used. Numeric features are median-imputed and standardized; categorical features are mode-imputed and one-hot encoded with support for unseen categories. A license/previous-insurance interaction is added. All three classifiers use class weights to account for the imbalanced target. Model selection uses held-out ROC-AUC; reported classification metrics use a 0.5 threshold. Thresholds should be adjusted to campaign capacity and the relative costs of missed buyers versus unnecessary contacts.",
        "",
        "## Test-set comparison",
        "Accuracy can look strong on this imbalanced dataset even when positive responses are missed, so review recall, precision, F1, ROC-AUC and PR-AUC together.",
        "",
        pd.DataFrame(results).T.rename_axis("Model").to_markdown(floatfmt=".4f"),
        "",
        f"Selected model: **{best_name}** (highest ROC-AUC). Model artifact: `best_model.joblib`.",
        "",
        "## Visualizations",
        "- `eda_response_patterns.png`: target balance, age bands, vehicle age, and vehicle damage.",
        "- `channel_response_rate.png`: response rate among the 15 highest-volume sales channels.",
        "- `model_comparison.png`: test metrics and ROC curves.",
        "- `confusion_matrix.png`: selected model errors at the 0.5 threshold.",
        "- `feature_importance.png`: permutation importance for the selected model on a 5,000-row test subset.",
        "",
        "## Interpretation and use",
        "Use predicted probabilities to rank prospects and compare channel performance within customer segments. Channel response rates are descriptive and do not establish that a channel caused a response. Validate campaign uplift with randomized tests before reallocating spend. Permutation importance measures predictive contribution on this held-out sample; it is not a causal effect. Monitor performance and calibration on future campaign cohorts, and select the operating threshold using campaign economics.",
        "",
        "## Reproduce",
        "Install `requirements.txt`, then run `python train_model.py`. Outputs are written to `outputs/`.",
    ]
    (args.output / "MODEL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Best model by ROC-AUC: {best_name}")
    print(f"Artifacts saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
