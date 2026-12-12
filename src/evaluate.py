"""Model evaluation, comparison, visualization, and reporting utilities.

Evaluates the trained Multinomial Naive Bayes and Multi-Layer Perceptron (MLP)
classifiers on the holdout 20% test split using actual model predictions:
    - Accuracy, Precision, Recall, F1-score
    - Separate Confusion Matrices (numeric + saved PNG heatmaps)
    - Full Scikit-learn Classification Reports
    - Side-by-side Performance Comparison Table (CSV + console)
    - Grouped Bar Chart comparing evaluation metrics (PNG)
    - Concrete False Positive / False Negative analysis and unbiased model comparison
"""

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable file saving
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

try:
    from src.preprocessing import load_dataset, preprocess_dataset
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import load_dataset, preprocess_dataset


logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_EVAL_DIR = DEFAULT_MODELS_DIR / "evaluation"
VECTORIZER_FILENAME = "tfidf_vectorizer.joblib"
MODEL_FILENAMES = {
    "Multinomial Naive Bayes": "naive_bayes_model.joblib",
    "Multi-Layer Perceptron (MLP)": "mlp_model.joblib",
}


def load_saved_artifacts(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Tuple[Any, Dict[str, Any]]:
    """Load the fitted TF-IDF vectorizer and trained models from disk."""
    models_dir = Path(models_dir)
    vectorizer_path = models_dir / VECTORIZER_FILENAME
    if not vectorizer_path.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found at '{vectorizer_path}'. Run src/train.py first."
        )

    vectorizer = joblib.load(vectorizer_path)
    models: Dict[str, Any] = {}
    for display_name, filename in MODEL_FILENAMES.items():
        model_path = models_dir / filename
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model '{display_name}' not found at '{model_path}'. Run src/train.py first."
            )
        models[display_name] = joblib.load(model_path)

    return vectorizer, models


def load_test_split_features(
    vectorizer: Any,
    data_path: Optional[Path] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Any, np.ndarray]:
    """Recreate the identical 80:20 holdout test split and transform it with the saved vectorizer."""
    raw_df = load_dataset(filepath=data_path, auto_download=False)
    cleaned_df = preprocess_dataset(raw_df, text_col="text", label_col="label")

    X = cleaned_df["clean_text"]
    y = cleaned_df["label"].to_numpy(dtype=int)

    class_counts = pd.Series(y).value_counts()
    stratify_target = y if (len(class_counts) >= 2 and int(class_counts.min()) >= 2) else None

    _, X_test_text, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    X_test_tfidf = vectorizer.transform(X_test_text)
    return X_test_tfidf, y_test


def evaluate_model(model: Any, X_test: Any, y_test: np.ndarray) -> Dict[str, Any]:
    """Evaluate a trained classifier on the test dataset using real predictions."""
    if model is None:
        raise ValueError("Model must not be None.")
    if X_test is None or len(y_test) == 0:
        raise ValueError("Test features and labels must be non-empty.")
    if X_test.shape[0] != len(y_test):
        raise ValueError(
            f"Sample count mismatch: X_test has {X_test.shape[0]} rows, y_test has {len(y_test)}."
        )

    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    report_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Ham (0)", "Spam (1)"],
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Ham (0)", "Spam (1)"],
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


def build_comparison_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a structured performance comparison table across evaluated models."""
    rows = []
    for model_name, metrics in results.items():
        rows.append(
            {
                "Model": model_name,
                "Accuracy": round(metrics["accuracy"], 4),
                "Precision": round(metrics["precision"], 4),
                "Recall": round(metrics["recall"], 4),
                "F1-Score": round(metrics["f1_score"], 4),
                "TN": metrics["tn"],
                "FP": metrics["fp"],
                "FN": metrics["fn"],
                "TP": metrics["tp"],
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> Path:
    """Plot and save a labeled confusion matrix heatmap for a single model."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Ham (0)", "Spam (1)"]
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title=f"Confusion Matrix: {model_name}",
    )

    threshold = cm.max() / 2.0 if cm.size else 0.0
    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            color = "white" if value > threshold else "black"
            ax.text(
                j,
                i,
                f"{cell_tags[i][j]}\n{value}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_metrics_bar_chart(
    results: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot and save a grouped bar chart comparing Accuracy, Precision, Recall, and F1-Score."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    model_names = list(results.keys())

    x = np.arange(len(metric_labels))
    bar_width = 0.35 if len(model_names) == 2 else 0.8 / max(len(model_names), 1)
    colors = ["#2563eb", "#10b981", "#f59e0b", "#ef4444"]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    offset_center = (len(model_names) - 1) / 2.0

    for idx, model_name in enumerate(model_names):
        scores = [results[model_name][k] for k in metric_keys]
        positions = x + (idx - offset_center) * bar_width
        bars = ax.bar(
            positions,
            scores,
            width=bar_width,
            label=model_name,
            color=colors[idx % len(colors)],
            edgecolor="black",
            linewidth=0.6,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2.0, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def explain_errors(results: Dict[str, Dict[str, Any]]) -> str:
    """Generate a clear explanation of False Positives and False Negatives using actual counts."""
    lines = [
        "False Positives (FP) vs. False Negatives (FN) in Email Spam Detection:",
        "- False Positive (FP): A legitimate Ham email (actual=0) misclassified as Spam (predicted=1).",
        "  Impact: Important personal or work emails may be routed away from the inbox into Spam.",
        "- False Negative (FN): A Spam email (actual=1) misclassified as Ham (predicted=0).",
        "  Impact: Unwanted promotional, phishing, or malicious spam slips into the user's inbox.",
        "",
        "Observed Error Counts on the Holdout Test Set:",
    ]

    for model_name, m in results.items():
        total_ham = m["tn"] + m["fp"]
        total_spam = m["tp"] + m["fn"]
        fp_rate = (m["fp"] / total_ham * 100.0) if total_ham else 0.0
        fn_rate = (m["fn"] / total_spam * 100.0) if total_spam else 0.0
        lines.append(
            f"- {model_name}: FP = {m['fp']} / {total_ham} ham emails ({fp_rate:.2f}% false alarm rate), "
            f"FN = {m['fn']} / {total_spam} spam emails ({fn_rate:.2f}% missed spam rate)."
        )

    return "\n".join(lines)


def explain_better_model(results: Dict[str, Dict[str, Any]]) -> str:
    """Compare models from actual observed metrics without assuming a predetermined winner."""
    if len(results) < 2:
        return "At least two models are required for comparative analysis."

    ranked = sorted(
        results.items(),
        key=lambda item: (item[1]["f1_score"], item[1]["accuracy"]),
        reverse=True,
    )
    best_name, best_m = ranked[0]
    other_name, other_m = ranked[1]

    f1_diff = best_m["f1_score"] - other_m["f1_score"]
    acc_diff = best_m["accuracy"] - other_m["accuracy"]

    lines = ["Model Performance Comparison & Analysis:"]

    if abs(f1_diff) < 1e-6 and abs(acc_diff) < 1e-6:
        lines.append(
            f"- On this test split, {best_name} and {other_name} achieved identical F1-score "
            f"({best_m['f1_score']:.4f}) and accuracy ({best_m['accuracy']:.4f})."
        )
    else:
        lines.append(
            f"- Better-performing model on this test set: {best_name} "
            f"(F1-score={best_m['f1_score']:.4f}, Accuracy={best_m['accuracy']:.4f}, "
            f"Precision={best_m['precision']:.4f}, Recall={best_m['recall']:.4f}) "
            f"compared to {other_name} "
            f"(F1-score={other_m['f1_score']:.4f}, Accuracy={other_m['accuracy']:.4f}, "
            f"Precision={other_m['precision']:.4f}, Recall={other_m['recall']:.4f})."
        )
        lines.append(
            f"- Observed margin: +{f1_diff:.4f} F1-score and +{acc_diff:.4f} Accuracy, "
            f"with FP={best_m['fp']} vs. {other_m['fp']} and FN={best_m['fn']} vs. {other_m['fn']}."
        )

    lines.extend(
        [
            "- Why performance can differ without assuming a universal winner:",
            "  * Multinomial Naive Bayes assumes conditional independence among TF-IDF n-grams. "
            "It has low variance, trains almost instantaneously, and can outperform neural networks "
            "on smaller datasets or when individual token frequencies strongly separate Spam and Ham.",
            "  * Multi-Layer Perceptron (MLP) learns non-linear combinations of TF-IDF features across "
            "its two ReLU hidden layers. When enough diverse training emails are available, it can "
            "capture multi-word interactions and subtle context that Naive Bayes' independence "
            "assumption misses—though on smaller or noisier corpora it can overfit or lose to Naive Bayes.",
        ]
    )

    if "MLP" in best_name and f1_diff > 0:
        lines.append(
            "  * Here, the SpamAssassin training set (~3.6k emails) provided enough signal for the "
            "MLP's hidden layers with early stopping to generalize better, reducing misclassifications "
            f"from {other_m['fp'] + other_m['fn']} total errors down to {best_m['fp'] + best_m['fn']}."
        )
    elif "Naive Bayes" in best_name and f1_diff > 0:
        lines.append(
            "  * Here, Naive Bayes achieved stronger generalization on the TF-IDF token distributions, "
            f"reducing total errors from {other_m['fp'] + other_m['fn']} down to {best_m['fp'] + best_m['fn']}."
        )

    return "\n".join(lines)


def save_evaluation_results(
    results: Dict[str, Dict[str, Any]],
    comparison_df: pd.DataFrame,
    error_explanation: str,
    winner_explanation: str,
    output_dir: Path = DEFAULT_EVAL_DIR,
) -> Dict[str, Path]:
    """Save metrics JSON, comparison table CSV, summary text, confusion matrices, and bar chart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files: Dict[str, Path] = {}

    # 1. Save comparison table CSV
    csv_path = output_dir / "model_comparison.csv"
    comparison_df.to_csv(csv_path, index=False)
    saved_files["comparison_csv"] = csv_path

    # 2. Save separate confusion matrix PNGs for each model
    for model_name, metrics in results.items():
        slug = "naive_bayes" if "Naive Bayes" in model_name else "mlp"
        cm_path = output_dir / f"confusion_matrix_{slug}.png"
        plot_confusion_matrix(
            np.array(metrics["confusion_matrix"], dtype=int),
            model_name=model_name,
            output_path=cm_path,
        )
        saved_files[f"cm_{slug}"] = cm_path

    # 3. Save grouped bar chart PNG
    bar_path = output_dir / "metrics_comparison.png"
    plot_metrics_bar_chart(results, output_path=bar_path)
    saved_files["metrics_bar_chart"] = bar_path

    # 4. Save structured JSON results
    json_path = output_dir / "evaluation_metrics.json"
    payload = {
        "models": results,
        "error_analysis": error_explanation,
        "model_comparison_analysis": winner_explanation,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    saved_files["metrics_json"] = json_path

    # 5. Save human-readable text report
    summary_lines = [
        "=" * 70,
        "EMAIL SPAM DETECTION SYSTEM - MODEL EVALUATION SUMMARY",
        "=" * 70,
        "",
        "Performance Comparison Table:",
        comparison_df.to_string(index=False),
        "",
    ]
    for model_name, metrics in results.items():
        cm = np.array(metrics["confusion_matrix"], dtype=int)
        summary_lines.extend(
            [
                "-" * 70,
                f"Model: {model_name}",
                "-" * 70,
                f"Confusion Matrix (rows=Actual [Ham=0, Spam=1], cols=Predicted [Ham=0, Spam=1]):",
                str(cm),
                "",
                "Classification Report:",
                metrics["classification_report_text"],
            ]
        )

    summary_lines.extend(
        [
            "-" * 70,
            error_explanation,
            "",
            "-" * 70,
            winner_explanation,
        ]
    )

    summary_path = output_dir / "evaluation_summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")
    saved_files["summary_txt"] = summary_path

    return saved_files


def compare_models(
    models: Dict[str, Any],
    X_test: Any,
    y_test: np.ndarray,
    output_dir: Path = DEFAULT_EVAL_DIR,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, Dict[str, Path]]:
    """Evaluate all models on X_test/y_test, print reports, and save results."""
    results: Dict[str, Dict[str, Any]] = {}
    for model_name, model in models.items():
        results[model_name] = evaluate_model(model, X_test, y_test)

    comparison_df = build_comparison_table(results)
    error_explanation = explain_errors(results)
    winner_explanation = explain_better_model(results)

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE COMPARISON TABLE")
    print("=" * 70)
    print(comparison_df.to_string(index=False))

    for model_name, metrics in results.items():
        cm = np.array(metrics["confusion_matrix"], dtype=int)
        print("\n" + "-" * 70)
        print(f"Separate Confusion Matrix & Report: {model_name}")
        print("-" * 70)
        print("Confusion Matrix [[TN, FP], [FN, TP]] (Ham=0, Spam=1):")
        print(cm)
        print("\nClassification Report:")
        print(metrics["classification_report_text"])

    print("-" * 70)
    print(error_explanation)
    print("\n" + "-" * 70)
    print(winner_explanation)

    saved_files = save_evaluation_results(
        results=results,
        comparison_df=comparison_df,
        error_explanation=error_explanation,
        winner_explanation=winner_explanation,
        output_dir=output_dir,
    )

    print("\n" + "=" * 70)
    print("SAVED EVALUATION ARTIFACTS")
    print("=" * 70)
    for key, path in saved_files.items():
        print(f"{key:<20} -> {path}")

    return results, comparison_df, saved_files


def main(
    data_path: Optional[Path] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    output_dir: Path = DEFAULT_EVAL_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, Any]], pd.DataFrame, Dict[str, Path]]:
    """Load saved artifacts and evaluate both models on the 20% holdout test split."""
    vectorizer, models = load_saved_artifacts(models_dir=models_dir)
    X_test, y_test = load_test_split_features(
        vectorizer=vectorizer,
        data_path=data_path,
        test_size=test_size,
        random_state=random_state,
    )
    return compare_models(models=models, X_test=X_test, y_test=y_test, output_dir=output_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Multinomial Naive Bayes and MLP email spam classifiers."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=None,
        help="Optional path to CSV dataset (defaults to SpamAssassin dataset in data/).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing saved Joblib models and vectorizer (defaults to models/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_EVAL_DIR,
        help="Directory where evaluation tables, JSON, and charts will be saved.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split fraction matching training (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed matching training split (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _parse_args()
    main(
        data_path=args.data_path,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )
