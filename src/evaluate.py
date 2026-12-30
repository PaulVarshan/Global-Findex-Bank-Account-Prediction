"""Comprehensive model evaluation, metrics export, and figure generation.

Usage:
    python -m src.evaluate
    python -m src.evaluate --no-plots
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    RAW_DATA_PATH,
    REPORTS_DIR,
    VERSION_SPECS,
)
from src.preprocessing import load_raw_data, prepare_dataset, split_data
from src.train import build_pipeline


def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    name: str,
    version: str,
    feature_set: str,
) -> Dict[str, Any]:
    """Compute complete classification metrics on a held-out test set."""
    cm = confusion_matrix(y_true, y_pred)
    return {
        "experiment": name,
        "version": version,
        "feature_set": feature_set,
        "n_test": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_class_0": float(precision_score(y_true, y_pred, pos_label=0)),
        "recall_class_0": float(recall_score(y_true, y_pred, pos_label=0)),
        "f1_class_0": float(f1_score(y_true, y_pred, pos_label=0)),
        "precision_class_1": float(precision_score(y_true, y_pred, pos_label=1)),
        "recall_class_1": float(recall_score(y_true, y_pred, pos_label=1)),
        "f1_class_1": float(f1_score(y_true, y_pred, pos_label=1)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
    }


def extract_lr_coefficients(pipeline) -> List[Dict[str, Any]]:
    """Extract sorted Logistic Regression feature coefficients from a Pipeline."""
    feature_names = pipeline.named_steps["preprocessing"].get_feature_names_out()
    coefs = pipeline.named_steps["model"].coef_[0]
    df_coef = (
        pd.DataFrame({"feature": feature_names, "coefficient": coefs})
        .sort_values("coefficient", ascending=False)
        .reset_index(drop=True)
    )
    return [
        {"feature": row["feature"], "coefficient": round(float(row["coefficient"]), 4)}
        for _, row in df_coef.iterrows()
    ]


def generate_figures(
    df_raw: pd.DataFrame,
    results: List[Dict[str, Any]],
    roc_data: Dict[str, tuple],
    v3_coefs: List[Dict[str, Any]],
    figures_dir: Path,
) -> None:
    """Save crisp, portfolio-ready evaluation & EDA charts to `reports/figures/`."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "figure.dpi": 160,
        }
    )

    navy = "#003049"
    blue = "#2563eb"
    teal = "#0d9488"
    amber = "#d97706"
    slate = "#64748b"
    crimson = "#dc2626"

    # 1. Target Class Balance
    counts = df_raw["account"].value_counts().sort_index()
    pcts = counts / counts.sum() * 100
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(
        ["No Account (0)", "Has Account (1)"],
        counts.values,
        color=[amber, navy],
        width=0.52,
    )
    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1800,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#1e293b",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of Respondents")
    ax.set_title("Global Findex 2024 Target Distribution (N = 144,090)", fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "class_balance.png")
    plt.close(fig)

    # 2. Bank Account Ownership Rates by Key Features
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    # Education
    edu_rates = df_raw.groupby("educ")["account"].mean() * 100
    axes[0, 0].bar(["Primary\nor less", "Secondary", "Tertiary\nor more"], edu_rates.values, color=navy, width=0.55)
    axes[0, 0].set_title("By Education Level", fontweight="bold")
    axes[0, 0].set_ylabel("Account Ownership (%)")
    axes[0, 0].set_ylim(0, 105)
    for idx, val in enumerate(edu_rates.values):
        axes[0, 0].text(idx, val + 2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # Income Quintile
    inc_rates = df_raw.groupby("inc_q")["account"].mean() * 100
    axes[0, 1].bar(["Q1\n(Poorest)", "Q2", "Q3", "Q4", "Q5\n(Richest)"], inc_rates.values, color=blue, width=0.58)
    axes[0, 1].set_title("By Household Income Quintile", fontweight="bold")
    axes[0, 1].set_ylim(0, 105)
    for idx, val in enumerate(inc_rates.values):
        axes[0, 1].text(idx, val + 2, f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # World Bank Region
    reg_rates = (df_raw.groupby("regionwb")["account"].mean() * 100).sort_values()
    short_labels = [
        lbl.replace(" (excluding high income)", "*") for lbl in reg_rates.index
    ]
    axes[1, 0].barh(short_labels, reg_rates.values, color=teal)
    axes[1, 0].set_title("By World Bank Region (*excl. high income)", fontweight="bold")
    axes[1, 0].set_xlabel("Account Ownership (%)")
    axes[1, 0].set_xlim(0, 110)
    for idx, val in enumerate(reg_rates.values):
        axes[1, 0].text(val + 1.5, idx, f"{val:.1f}%", va="center", fontsize=8.5, fontweight="bold")

    # Digital & Behavioral Indicators
    behav_labels = ["No Internet", "Internet User", "No Phone", "Owns Phone", "Did Not Save", "Saved"]
    behav_vals = [
        df_raw.loc[df_raw["internet_use"] == 0, "account"].mean() * 100,
        df_raw.loc[df_raw["internet_use"] == 1, "account"].mean() * 100,
        df_raw.loc[df_raw["con1"] == 2, "account"].mean() * 100,
        df_raw.loc[df_raw["con1"] == 1, "account"].mean() * 100,
        df_raw.loc[df_raw["saved"] == 0, "account"].mean() * 100,
        df_raw.loc[df_raw["saved"] == 1, "account"].mean() * 100,
    ]
    behav_colors = [slate, navy, slate, blue, slate, teal]
    axes[1, 1].bar(range(len(behav_labels)), behav_vals, color=behav_colors, width=0.6)
    axes[1, 1].set_xticks(range(len(behav_labels)))
    axes[1, 1].set_xticklabels(behav_labels, rotation=20, ha="right", fontsize=8.5)
    axes[1, 1].set_title("By Digital Access & Saving Behavior", fontweight="bold")
    axes[1, 1].set_ylim(0, 105)
    for idx, val in enumerate(behav_vals):
        axes[1, 1].text(idx, val + 2, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Bank Account Ownership Across Socioeconomic & Behavioral Factors", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(figures_dir / "feature_ownership_rates.png")
    plt.close(fig)

    # 3. Model Comparison Chart (Accuracy vs Class-0 Recall vs ROC-AUC)
    labels = [r["experiment"] for r in results]
    acc = [r["accuracy"] * 100 for r in results]
    rec0 = [r["recall_class_0"] * 100 for r in results]
    auc = [r["roc_auc"] * 100 for r in results]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.bar(x - width, acc, width, label="Accuracy (%)", color=navy)
    ax.bar(x, rec0, width, label="Class-0 Recall — Unbanked (%)", color=amber)
    ax.bar(x + width, auc, width, label="ROC-AUC (×100)", color=teal)

    for i in range(len(labels)):
        ax.text(x[i] - width, acc[i] + 1, f"{acc[i]:.1f}", ha="center", fontsize=7.5)
        ax.text(x[i], rec0[i] + 1, f"{rec0[i]:.1f}", ha="center", fontsize=7.5)
        ax.text(x[i] + width, auc[i] + 1, f"{auc[i]:.1f}", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model & Feature-Set Comparison on Held-Out Test Sets", fontweight="bold", pad=24)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png")
    plt.close(fig)

    # 4. Confusion Matrices Grid (4 key models)
    key_experiments = [
        "V1: Logistic Regression (Balanced)",
        "V1: Random Forest (Balanced)",
        "V2: Logistic Regression (No Region)",
        "V3: Behavioral Logistic Regression",
    ]
    selected = [r for r in results if r["experiment"] in key_experiments]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8))
    for ax, res in zip(axes.flat, selected):
        cm = np.array(res["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(
            f"{res['experiment']}\nAcc: {res['accuracy']*100:.2f}% | Class-0 Rec: {res['recall_class_0']*100:.1f}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No (0)", "Pred: Yes (1)"])
        ax.set_yticklabels(["Actual: No (0)", "Actual: Yes (1)"])
        thresh = cm.max() / 2
        for i in range(2):
            for j in range(2):
                pct = cm[i, j] / cm[i].sum() * 100
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n({pct:.1f}%)",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#0f172a",
                    fontsize=9.5,
                    fontweight="bold",
                )
    fig.suptitle("Confusion Matrices Across Key Experiments", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(figures_dir / "confusion_matrices.png")
    plt.close(fig)

    # 5. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    palette = [navy, blue, teal, amber, crimson, slate]
    for (exp_name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), palette):
        ax.plot(fpr, tpr, label=f"{exp_name} (AUC = {auc_val:.3f})", linewidth=2, color=color)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Held-Out Test Sets", fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_curves.png")
    plt.close(fig)

    # 6. V3 Behavioral Logistic Regression Coefficients
    coef_df = pd.DataFrame(v3_coefs)
    top_pos = coef_df.head(8)
    top_neg = coef_df.tail(8)
    plot_df = pd.concat([top_neg, top_pos]).drop_duplicates().sort_values("coefficient")

    readable_map = {
        "cat__educ_3.0": "Education: Tertiary+",
        "cat__educ_1.0": "Education: Primary or less",
        "cat__educ_2.0": "Education: Secondary",
        "cat__saved_1.0": "Saved Money: Yes",
        "cat__saved_0.0": "Saved Money: No",
        "num__age": "Age (Standardized)",
        "cat__con1_1": "Owns Mobile Phone: Yes",
        "cat__con1_2": "Owns Mobile Phone: No",
        "cat__internet_use_1": "Internet User: Yes",
        "cat__internet_use_0": "Internet User: No",
        "cat__inc_q_5.0": "Income: Richest 20% (Q5)",
        "cat__inc_q_1.0": "Income: Poorest 20% (Q1)",
        "cat__inc_q_2.0": "Income: Lower-Middle (Q2)",
        "cat__inc_q_4.0": "Income: Upper-Middle (Q4)",
        "cat__emp_in_1.0": "Employment: In Workforce",
        "cat__emp_in_2.0": "Employment: Out of Workforce",
        "cat__borrowed_1.0": "Borrowed Money: Yes",
        "cat__borrowed_0.0": "Borrowed Money: No",
        "cat__female_2": "Gender: Male",
        "cat__female_1": "Gender: Female",
    }
    plot_df["label"] = plot_df["feature"].map(lambda f: readable_map.get(f, f))

    fig, ax = plt.subplots(figsize=(8.5, 6))
    colors = [crimson if v < 0 else navy for v in plot_df["coefficient"]]
    ax.barh(plot_df["label"], plot_df["coefficient"], color=colors)
    ax.axvline(0, color="#334155", linewidth=0.9)
    ax.set_xlabel("Logistic Regression Coefficient (Log-Odds Impact)")
    ax.set_title("V3 Behavioral Model — Top Positive & Negative Predictors", fontweight="bold", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(figures_dir / "v3_feature_coefficients.png")
    plt.close(fig)


def evaluate_all(
    data_path: Path | str = RAW_DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    make_plots: bool = True,
) -> Dict[str, Any]:
    """Evaluate all saved models (plus unbalanced RF baseline) on held-out test splits."""
    df_raw = load_raw_data(data_path)
    models_path = Path(models_dir)
    out_reports = Path(reports_dir)
    out_reports.mkdir(parents=True, exist_ok=True)

    experiments_config = [
        ("v1", "model_v1_logistic.pkl", "V1: Logistic Regression (Balanced)", "8 features (incl. regionwb)"),
        ("v1", "model_v1_randomforest.pkl", "V1: Random Forest (Balanced)", "8 features (incl. regionwb)"),
        ("v2", "model_v2_logistic.pkl", "V2: Logistic Regression (No Region)", "7 features (no regionwb)"),
        ("v2", "model_v2_randomforest.pkl", "V2: Random Forest (No Region)", "7 features (no regionwb)"),
        ("v3", "model_v3_behavioral.pkl", "V3: Behavioral Logistic Regression", "9 behavioral features (no region)"),
    ]

    splits = {}
    for version in VERSION_SPECS:
        X, y = prepare_dataset(df_raw, version=version)
        splits[version] = split_data(X, y)

    results: List[Dict[str, Any]] = []
    roc_data: Dict[str, tuple] = {}
    v1_coefs: List[Dict[str, Any]] = []
    v3_coefs: List[Dict[str, Any]] = []

    for version, filename, exp_name, feature_desc in experiments_config:
        artifact = models_path / filename
        if not artifact.exists():
            raise FileNotFoundError(
                f"Model file '{artifact}' not found. Run `python -m src.train` first."
            )
        model = joblib.load(artifact)
        _, X_test, _, y_test = splits[version]

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = compute_metrics(y_test, y_pred, y_prob, exp_name, version, feature_desc)
        results.append(metrics)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[exp_name] = (fpr, tpr, metrics["roc_auc"])

        if filename == "model_v1_logistic.pkl":
            v1_coefs = extract_lr_coefficients(model)
        elif filename == "model_v3_behavioral.pkl":
            v3_coefs = extract_lr_coefficients(model)

        print(f"\n=== {exp_name} ===")
        print(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
            f"Macro F1: {metrics['f1_macro']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        print(classification_report(y_test, y_pred, digits=3))
        print("Confusion Matrix:\n", np.array(metrics["confusion_matrix"]))

    # Also evaluate the documented Unbalanced Random Forest baseline on V1 for comparison
    X_train_v1, X_test_v1, y_train_v1, y_test_v1 = splits["v1"]
    rf_unbalanced = build_pipeline(version="v1", algorithm="random_forest", balanced=False)
    rf_unbalanced.fit(X_train_v1, y_train_v1)
    y_pred_unbal = rf_unbalanced.predict(X_test_v1)
    y_prob_unbal = rf_unbalanced.predict_proba(X_test_v1)[:, 1]
    unbal_metrics = compute_metrics(
        y_test_v1,
        y_pred_unbal,
        y_prob_unbal,
        "V1: Random Forest (Default/Unbalanced)",
        "v1",
        "8 features (incl. regionwb)",
    )
    results.append(unbal_metrics)
    fpr, tpr, _ = roc_curve(y_test_v1, y_prob_unbal)
    roc_data["V1: Random Forest (Unbalanced)"] = (fpr, tpr, unbal_metrics["roc_auc"])

    print("\n=== V1: Random Forest (Default/Unbalanced Baseline) ===")
    print(
        f"Accuracy: {unbal_metrics['accuracy']:.4f} | "
        f"Class-0 Recall: {unbal_metrics['recall_class_0']:.4f} | "
        f"ROC-AUC: {unbal_metrics['roc_auc']:.4f}"
    )

    payload = {
        "dataset": {
            "total_rows": int(df_raw.shape[0]),
            "total_columns": int(df_raw.shape[1]),
            "class_1_count": int((df_raw["account"] == 1).sum()),
            "class_0_count": int((df_raw["account"] == 0).sum()),
        },
        "experiments": results,
        "v1_top_coefficients": v1_coefs[:10],
        "v1_bottom_coefficients": v1_coefs[-5:],
        "v3_coefficients": v3_coefs,
    }

    metrics_file = out_reports / "metrics.json"
    metrics_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics to {metrics_file}")

    if make_plots:
        generate_figures(df_raw, results, roc_data, v3_coefs, FIGURES_DIR)
        print(f"Saved evaluation plots to {FIGURES_DIR}")

    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate saved Global Findex bank account prediction models."
    )
    parser.add_argument("--data", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip generating PNG plots."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_all(
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        make_plots=not args.no_plots,
    )
