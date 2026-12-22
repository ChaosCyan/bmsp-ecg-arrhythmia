"""Metrics, confidence intervals, and result serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .data import TARGET_CLASSES


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute discrimination metrics using the fixed class order N,S,V,F."""

    labels = list(TARGET_CLASSES)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "per_class": {},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    for i, cls in enumerate(labels):
        result["per_class"][cls] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
    if y_prob is not None:
        prob = np.asarray(y_prob, dtype=np.float64)
        for i, cls in enumerate(labels):
            binary = (np.asarray(y_true) == cls).astype(int)
            result["per_class"][cls]["auroc_ovr"] = float(roc_auc_score(binary, prob[:, i]))
            result["per_class"][cls]["average_precision"] = float(average_precision_score(binary, prob[:, i]))
        # Averaging the four one-vs-rest binary AUROCs avoids depending on
        # sklearn's requirement that multilabel columns follow sorted labels;
        # our probability columns intentionally follow N,S,V,F.
        result["macro_ovr_auroc"] = float(
            np.mean([result["per_class"][cls]["auroc_ovr"] for cls in labels])
        )
    return result


def fold_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Compact metrics used to compare candidate models in grouped CV."""

    metrics = classification_metrics(y_true, y_pred, y_prob)
    output = {
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
    }
    for cls in TARGET_CLASSES:
        output[f"{cls}_f1"] = metrics["per_class"][cls]["f1"]
    if y_prob is not None and "macro_ovr_auroc" in metrics:
        output["macro_ovr_auroc"] = metrics["macro_ovr_auroc"]
    return output


def confusion_from_records(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    records: np.ndarray,
    selected: np.ndarray | list[str],
) -> np.ndarray:
    """Sum confusion counts for a multiset of records (bootstrap helper)."""

    mask = np.isin(records, selected)
    return confusion_matrix(y_true[mask], y_pred[mask], labels=list(TARGET_CLASSES))


def cluster_bootstrap_ci(
    predictions: pd.DataFrame,
    *,
    n_bootstrap: int = 2000,
    seed: int = 2026,
) -> dict[str, dict[str, float]]:
    """Record-cluster bootstrap 95% CI for test accuracy and macro F1.

    Whole holds are resampled with replacement, preserving correlation among
    beats from the same patient. Each replicate pools the selected confusion
    matrices before recomputing the metrics.
    """

    records = predictions["record_id"].astype(str).to_numpy()
    unique_records = np.array(sorted(np.unique(records)))
    y_true = predictions["true_class"].to_numpy()
    y_pred = predictions["predicted_class"].to_numpy()
    labels = list(TARGET_CLASSES)
    matrices = {
        record: confusion_matrix(
            y_true[records == record], y_pred[records == record], labels=labels
        )
        for record in unique_records
    }
    rng = np.random.default_rng(seed)
    accuracy_samples = np.empty(n_bootstrap)
    macro_f1_samples = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        draw = rng.choice(unique_records, size=len(unique_records), replace=True)
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        for record in draw:
            matrix += matrices[str(record)]
        accuracy_samples[b] = np.trace(matrix) / matrix.sum()
        f1_values = []
        for i in range(len(labels)):
            tp = matrix[i, i]
            fp = matrix[:, i].sum() - tp
            fn = matrix[i, :].sum() - tp
            f1_values.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        macro_f1_samples[b] = np.mean(f1_values)
    return {
        "accuracy": {
            "estimate": float(np.trace(sum(matrices.values())) / sum(m.sum() for m in matrices.values())),
            "ci_lower": float(np.quantile(accuracy_samples, 0.025)),
            "ci_upper": float(np.quantile(accuracy_samples, 0.975)),
            "bootstrap_mean": float(accuracy_samples.mean()),
            "bootstrap_std": float(accuracy_samples.std(ddof=1)),
        },
        "macro_f1": {
            "estimate": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
            "ci_lower": float(np.quantile(macro_f1_samples, 0.025)),
            "ci_upper": float(np.quantile(macro_f1_samples, 0.975)),
            "bootstrap_mean": float(macro_f1_samples.mean()),
            "bootstrap_std": float(macro_f1_samples.std(ddof=1)),
        },
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "resampled_unit": "patient record",
        "records": int(len(unique_records)),
    }


def per_record_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute held-out performance for every test record."""

    rows = []
    for record, frame in predictions.groupby("record_id", sort=True):
        m = classification_metrics(frame["true_class"].to_numpy(), frame["predicted_class"].to_numpy())
        supported = [cls for cls in TARGET_CLASSES if m["per_class"][cls]["support"] > 0]
        macro_f1_supported = float(np.mean([m["per_class"][cls]["f1"] for cls in supported]))
        row = {
            "record_id": record,
            "n_beats": len(frame),
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "macro_f1": macro_f1_supported,
            **{f"{cls}_support": m["per_class"][cls]["support"] for cls in TARGET_CLASSES},
        }
        rows.append(row)
    return pd.DataFrame(rows)


def save_json(data: Any, path: str | Path) -> None:
    """Write deterministic, human-readable JSON, converting NumPy scalars."""

    def default(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=default), encoding="utf-8")
