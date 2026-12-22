"""Reproducible end-to-end experiment runner for the BMSP course project."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import (
    DATABASE_URL,
    DATABASE_VERSION,
    DS1_RECORDS,
    DS2_RECORDS,
    EXCLUDED_RECORDS,
    TARGET_CLASSES,
    validate_protocol,
)
from .dataset import FeatureDataset, build_feature_dataset, dataset_summary, fine_label_summary
from .evaluation import (
    classification_metrics,
    cluster_bootstrap_ci,
    fold_metrics,
    per_record_metrics,
    save_json,
)
from .modeling import (
    fit_and_predict,
    lightgbm_gain_importance,
    logistic_coefficients,
    make_pipeline,
    pca_explained_variance,
    random_forest_importance,
)
from . import plotting

SEED = 2026
N_SPLITS = 3


@dataclass(frozen=True)
class CandidateSpec:
    key: str
    display_name: str
    model_name: str
    use_pca: bool
    weight_power: float


CANDIDATES = (
    CandidateSpec(
        "lr_balanced_pca",
        "Logistic regression (balanced, PCA)",
        "logreg_balanced",
        True,
        1.0,
    ),
    CandidateSpec(
        "rf_unweighted_raw",
        "Random forest (unweighted, full features)",
        "rf_unweighted",
        False,
        0.0,
    ),
    CandidateSpec(
        "hgb_raw_p030",
        "HistGradientBoosting (weight power 0.3, full features)",
        "hgb_balanced",
        False,
        0.3,
    ),
    CandidateSpec(
        "lgbm_raw_p030",
        "LightGBM (weight power 0.3, full features)",
        "lgbm_tuned",
        False,
        0.3,
    ),
)

SHORT_NAMES = {
    "lr_balanced_pca": "Logistic regression\n(balanced, PCA)",
    "rf_unweighted_raw": "Random forest\n(unweighted, full)",
    "hgb_raw_p030": "HistGradientBoosting\n(moderate weights, full)",
    "lgbm_raw_p030": "LightGBM\n(moderate weights, full)",
}


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _detection_summary(detection: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("train", detection[detection["split"] == "train"]), ("test", detection[detection["split"] == "test"]), ("all", detection)]
    for label, frame in groups:
        tp, fp, fn = int(frame["tp"].sum()), int(frame["fp"].sum()), int(frame["fn"].sum())
        rows.append(
            {
                "split": label,
                "records": int(len(frame)),
                "reference_beats": int(frame["reference_beats"].sum()),
                "detected_peaks": int(frame["detected_peaks"].sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "sensitivity": tp / (tp + fn),
                "ppv": tp / (tp + fp),
                "f1": 2 * tp / (2 * tp + fp + fn),
                "mean_abs_timing_error_ms_tp_weighted": float(np.average(frame["mean_abs_timing_error_ms"], weights=frame["tp"].clip(lower=1))),
            }
        )
    return pd.DataFrame(rows)


def _flatten_metrics_table(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for cls in TARGET_CLASSES:
        d = metrics["per_class"][cls]
        rows.append({"class": cls, **d})
    return pd.DataFrame(rows)


def run_project(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    seed: int = SEED,
    cache_file: str | Path | None = None,
    reuse_features: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run feature extraction, grouped CV, final training, testing, and figures."""

    run_start = time.perf_counter()
    validate_protocol()
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    for sub in ("figures", "tables", "model"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    if cache_file is not None:
        cache_path = Path(cache_file)
        if reuse_features and cache_path.exists():
            dataset = FeatureDataset.load(cache_path)
            if "target_class" not in dataset.metadata.columns:
                raise ValueError("Cached dataset predates the primary target-class definition; rebuild it.")
            if verbose:
                print(f"Loaded cached features: {cache_path}", flush=True)
        else:
            dataset = build_feature_dataset(data_dir, verbose=verbose)
            dataset.save(cache_path)
    else:
        dataset = build_feature_dataset(data_dir, verbose=verbose)

    summary = dataset_summary(dataset)
    fine_summary = fine_label_summary(dataset)
    # Keep the detection audit synchronized with the subject-disjoint split even
    # when a previously cached feature table is loaded.
    dataset.detection = dataset.detection.copy()
    dataset.detection["split"] = np.where(
        dataset.detection["record_id"].isin(DS1_RECORDS), "train", "test"
    )
    summary.to_csv(output_dir / "tables" / "dataset_distribution.csv", index=False)
    fine_summary.to_csv(output_dir / "tables" / "fine_to_primary_label_mapping.csv", index=False)
    dataset.detection.to_csv(output_dir / "tables" / "qrs_detection_per_record.csv", index=False)
    det_summary = _detection_summary(dataset.detection)
    det_summary.to_csv(output_dir / "tables" / "qrs_detection_summary.csv", index=False)

    X = dataset.design_matrix()
    y = dataset.labels
    records = dataset.records
    is_train = np.isin(records, DS1_RECORDS)
    is_test = np.isin(records, DS2_RECORDS)
    if not np.array_equal(is_train | is_test, np.ones(len(records), dtype=bool)):
        raise AssertionError("Every analyzed beat must belong to DS1 or DS2.")
    X_train = X.loc[is_train].reset_index(drop=True)
    y_train = y[is_train]
    groups = records[is_train]
    X_test = X.loc[is_test].reset_index(drop=True)
    y_test = y[is_test]

    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    split_iter = list(cv.split(X_train, y_train, groups))
    fold_rows: list[dict[str, Any]] = []
    cv_start = time.perf_counter()
    for spec in CANDIDATES:
        if verbose:
            print(f"\n=== CV candidate: {spec.display_name} ===", flush=True)
        for fold_idx, (train_idx, val_idx) in enumerate(split_iter, start=1):
            pipe = make_pipeline(
                spec.model_name,
                use_pca=spec.use_pca,
                weight_power=spec.weight_power,
                seed=seed,
            )
            pred, prob, fit_s = fit_and_predict(pipe, X_train.iloc[train_idx], y_train[train_idx], X_train.iloc[val_idx])
            m = fold_metrics(y_train[val_idx], pred, prob)
            record_support = pd.Series(groups[val_idx]).value_counts().sort_index().to_dict()
            fold_rows.append(
                {
                    "candidate": spec.key,
                    "display_name": spec.display_name,
                    "fold": fold_idx,
                    "n_train": int(len(train_idx)),
                    "n_validation": int(len(val_idx)),
                    "validation_records": " ".join(sorted(map(str, np.unique(groups[val_idx])))),
                    "class_support": ";".join(f"{c}:{int(np.sum(y_train[val_idx] == c))}" for c in TARGET_CLASSES),
                    "fit_time_s": fit_s,
                    **m,
                }
            )
            if verbose:
                print(
                    f"  fold {fold_idx}: acc={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f} "
                    f"balanced-acc={m['balanced_accuracy']:.4f} fit={fit_s:.1f}s",
                    flush=True,
                )
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(output_dir / "tables" / "cv_fold_metrics.csv", index=False)
    metric_cols = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "N_f1", "S_f1", "V_f1", "macro_ovr_auroc"]
    mean_cols = [f"{m}_mean" for m in metric_cols]
    std_cols = [f"{m}_std" for m in metric_cols]
    cv_summary = (
        folds_df.groupby(["candidate", "display_name"], sort=False)[metric_cols]
        .agg(["mean", "std"])
    )
    # pandas returns a MultiIndex (metric, statistic) whose columns are ordered
    # metric-by-metric (mean, std, mean, std, ...); flatten explicitly instead
    # of assuming all means precede all standard deviations.
    cv_summary.columns = [f"{metric}_{stat}" for metric, stat in cv_summary.columns]
    cv_summary = cv_summary.reset_index()
    cv_summary["fit_time_s_mean"] = folds_df.groupby("candidate", sort=False)["fit_time_s"].mean().to_numpy()
    cv_summary["n_splits"] = N_SPLITS
    cv_summary["seed"] = seed
    cv_summary = cv_summary.sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    cv_summary.to_csv(output_dir / "tables" / "cv_model_comparison.csv", index=False)
    if verbose:
        print(f"\nGrouped CV completed in {time.perf_counter() - cv_start:.1f}s", flush=True)

    best_row = cv_summary.iloc[0]
    best_key = str(best_row["candidate"])
    best_spec = next(s for s in CANDIDATES if s.key == best_key)
    best_pipe = make_pipeline(
        best_spec.model_name,
        use_pca=best_spec.use_pca,
        weight_power=best_spec.weight_power,
        seed=seed,
    )
    if verbose:
        print(f"\nSelected model: {best_spec.display_name} (mean validation macro-F1={best_row['macro_f1_mean']:.4f})", flush=True)
        print("Refitting on all DS1 records and evaluating once on held-out DS2...", flush=True)
    pred, prob, final_fit_s = fit_and_predict(best_pipe, X_train, y_train, X_test)
    metrics = classification_metrics(y_test, pred, prob)
    per_class_table = _flatten_metrics_table(metrics)
    per_class_table.to_csv(output_dir / "tables" / "test_per_class_metrics.csv", index=False)
    cm_df = pd.DataFrame(metrics["confusion_matrix"], index=[f"true_{c}" for c in TARGET_CLASSES], columns=[f"pred_{c}" for c in TARGET_CLASSES])
    cm_df.to_csv(output_dir / "tables" / "test_confusion_matrix.csv")

    predictions = dataset.metadata.loc[is_test].reset_index(drop=True).copy()
    predictions["predicted_class"] = pred
    for i, cls in enumerate(TARGET_CLASSES):
        predictions[f"prob_{cls}"] = prob[:, i]
    predictions["correct"] = predictions["predicted_class"] == predictions["true_class"] if "true_class" in predictions else predictions["predicted_class"] == predictions["target_class"]
    predictions = predictions.rename(columns={"target_class": "true_class"})
    predictions.to_csv(output_dir / "tables" / "test_predictions.csv.gz", index=False, compression="gzip")

    record_metrics = per_record_metrics(predictions)
    record_metrics.to_csv(output_dir / "tables" / "test_per_record_metrics.csv", index=False)
    bootstrap = cluster_bootstrap_ci(predictions, n_bootstrap=2000, seed=seed)
    save_json({"overall": metrics, "cluster_bootstrap": bootstrap}, output_dir / "test_metrics.json")

    # Final-model diagnostics and intrinsic importance.
    importance: pd.DataFrame | None = None
    classifier_name = best_pipe.named_steps["classifier"].__class__.__name__
    try:
        if classifier_name == "LGBMClassifier":
            rows = lightgbm_gain_importance(best_pipe, n_components=20, use_pca=best_spec.use_pca)
            importance = pd.DataFrame(rows)
        elif classifier_name == "RandomForestClassifier":
            rows = random_forest_importance(best_pipe, n_components=20, use_pca=best_spec.use_pca)
            importance = pd.DataFrame(rows)
        elif classifier_name == "LogisticRegression":
            rows = logistic_coefficients(best_pipe, n_components=20, use_pca=best_spec.use_pca)
            importance = pd.DataFrame(rows)
    except (TypeError, ValueError, AttributeError) as exc:
        if verbose:
            print(f"Importance extraction skipped: {exc}", flush=True)
    if importance is not None:
        importance.to_csv(output_dir / "tables" / "feature_importance.csv", index=False)

    pca_info = pca_explained_variance(best_pipe) if best_spec.use_pca else None
    model_card = {
        "selected_candidate": best_key,
        "selected_display_name": best_spec.display_name,
        "pipeline_estimator": classifier_name,
        "target_classes": list(TARGET_CLASSES),
        "fusion_policy": "F is merged into the ventricular-origin V target class.",
        "use_pca": best_spec.use_pca,
        "weight_power": best_spec.weight_power,
        "n_training_beats": int(is_train.sum()),
        "n_test_beats": int(is_test.sum()),
        "n_input_columns_before_encoding": int(X.shape[1]),
        "fit_time_s": final_fit_s,
        "cv_macro_f1_mean": float(best_row["macro_f1_mean"]),
        "cv_macro_f1_std": float(best_row["macro_f1_std"]),
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "pca": pca_info,
    }
    save_json(model_card, output_dir / "model" / "model_card.json")
    (output_dir / "model" / "selected_model.txt").write_text(best_key + "\n", encoding="utf-8")
    joblib.dump(best_pipe, output_dir / "model" / "final_model.joblib", compress=3)

    versions = {pkg: _version(pkg) for pkg in ("numpy", "scipy", "pandas", "scikit-learn", "lightgbm", "wfdb", "matplotlib", "joblib")}
    metadata = {
        "project": "Interpretable single-lead ECG beat classification across unseen patients",
        "author": "Anonymous course project author",
        "student_id": "withheld for public release",
        "course": "Biomedical Signal Processing, Fall 2026",
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "data_source": DATABASE_URL,
        "database_version": DATABASE_VERSION,
        "data_directory": str(data_dir),
        "output_directory": str(output_dir),
        "ds1_records": list(DS1_RECORDS),
        "ds2_records": list(DS2_RECORDS),
        "excluded_paced_records": list(EXCLUDED_RECORDS),
        "n_protocol_records": len(DS1_RECORDS) + len(DS2_RECORDS),
        "n_usable_beats": int(len(predictions) + is_train.sum()),
        "sampling_rate_hz": 360,
        "lead": "MLII",
        "bandpass_hz": [0.5, 40.0],
        "filter": "fourth-order zero-phase Butterworth",
        "beat_window_ms": [-250, 400],
        "window_samples": 234,
        "cv": {"type": "StratifiedGroupKFold", "n_splits": N_SPLITS, "shuffle": True, "random_state": seed, "group": "patient record"},
        "candidates": [asdict(c) for c in CANDIDATES],
        "versions": versions,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "final_fit_time_s": final_fit_s,
        "total_pipeline_seconds": float(time.perf_counter() - run_start),
    }
    save_json(metadata, output_dir / "run_metadata.json")

    # ----- Figures generated from the actual run -----
    fig_dir = output_dir / "figures"
    plotting.plot_pipeline_overview(fig_dir / "fig01_pipeline_overview.png")
    plotting.plot_signal_example(dataset.metadata, data_dir, fig_dir / "fig02_ecg_example.png")
    plotting.plot_class_distribution(dataset, fig_dir / "fig03_class_distribution.png")
    plotting.plot_beat_morphology(dataset, fig_dir / "fig04_beat_morphology.png")
    folds_plot = folds_df.copy()
    folds_plot["candidate"] = folds_plot["candidate"].map(SHORT_NAMES).str.replace("\n", " ")
    summary_plot = cv_summary.copy()
    summary_plot["candidate"] = summary_plot["candidate"].map(SHORT_NAMES).str.replace("\n", " ")
    plotting.plot_cv_comparison(summary_plot, folds_plot, fig_dir / "fig05_cv_model_selection.png")
    plotting.plot_confusion_matrix(metrics, fig_dir / "fig06_test_confusion_matrix.png")
    plotting.plot_roc_pr(predictions, metrics, fig_dir / "fig07_roc_pr_curves.png")
    if importance is not None:
        plotting.plot_feature_importance(importance, fig_dir / "fig08_feature_importance.png")

    result = {
        "selected_candidate": best_key,
        "selected_display_name": best_spec.display_name,
        "cv_summary": cv_summary.to_dict(orient="records"),
        "test_metrics": metrics,
        "bootstrap": bootstrap,
        "output_dir": str(output_dir),
    }
    save_json(result, output_dir / "run_summary.json")
    if verbose:
        print(f"\nHeld-out DS2 results — accuracy={metrics['accuracy']:.4f}, macro-F1={metrics['macro_f1']:.4f}, balanced accuracy={metrics['balanced_accuracy']:.4f}", flush=True)
        for cls in TARGET_CLASSES:
            d = metrics["per_class"][cls]
            print(f"  {cls}: precision={d['precision']:.4f} recall={d['recall']:.4f} F1={d['f1']:.4f} support={d['support']}", flush=True)
        print(f"Total runtime: {time.perf_counter() - run_start:.1f}s", flush=True)
        print(f"Artifacts written to {output_dir}", flush=True)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BMSP 2026 reproducible single-lead ECG arrhythmia pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    dl = sub.add_parser("download", help="download MIT-BIH Arrhythmia Database v1.0.0 from PhysioNet")
    dl.add_argument("--data-dir", default="data/mitdb")
    run = sub.add_parser("run", help="run the full experiment from data audit to figures")
    run.add_argument("--data-dir", default="data/mitdb")
    run.add_argument("--output-dir", default="results")
    run.add_argument("--seed", type=int, default=SEED)
    run.add_argument("--cache-file", default="artifacts/cache/feature_dataset.joblib")
    run.add_argument("--reuse-features", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    args = build_arg_parser().parse_args(argv)
    if args.command == "download":
        from .data import download_dataset

        paths = download_dataset(args.data_dir, verbose=True)
        print(f"MIT-BIH download/verification complete: {len(paths)} files in {Path(args.data_dir).resolve()}")
    elif args.command == "run":
        run_project(
            args.data_dir,
            args.output_dir,
            seed=args.seed,
            cache_file=args.cache_file,
            reuse_features=args.reuse_features,
        )


if __name__ == "__main__":
    main()
