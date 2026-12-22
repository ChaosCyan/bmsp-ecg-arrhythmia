"""Publication-quality figures generated from real experiment artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from .data import DS1_RECORDS, SYMBOL_TO_CLASS, TARGET_CLASSES

COLORS = {"N": "#0072B2", "S": "#E69F00", "V": "#D55E00", "F": "#7B3294"}
PRIMARY_COLORS = [COLORS[c] for c in TARGET_CLASSES]
INK = "#17212B"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.edgecolor": "#4A5568",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": "#4A5568",
            "ytick.color": "#4A5568",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 320,
        }
    )


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=320, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_pipeline_overview(path: str | Path) -> None:
    """Schematic of the six-stage, patient-separated workflow."""

    _style()
    fig, ax = plt.subplots(figsize=(7.6, 4.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    boxes = [
        (2, 60, "1  Acquisition & audit", "MIT-BIH v1.0.0 · MLII\n44 non-paced records\n360 Hz · 100,680 beats", "#DCEAF4", "#0072B2"),
        (36, 60, "2  Pre-processing", "Zero-phase Butterworth\n0.5–40 Hz band-pass\nphysical calibration to mV", "#E5F2E8", "#12805C"),
        (70, 60, "3  Detection + segmentation", "5–15 Hz → derivative → square\n→ integrate → adapt threshold\nrefine R; window −250/+400 ms", "#FFF0D6", "#B06400"),
        (70, 8, "4  Feature extraction", "Rhythm · time/energy\nspectral · normalized shape\n45 handcrafted + 234 samples", "#FFF0D6", "#B06400"),
        (36, 8, "5  Model selection (DS1)", "Patient-grouped 3-fold CV\nLR · RF · HGB · LightGBM\nselect by validation macro-F1", "#E8E6F5", "#5146A3"),
        (2, 8, "6  Final DS2 evaluation", "Refit on all DS1 patients\nfreeze model → test once\nper-class metrics · CIs", "#FBE6E2", "#B33A2B"),
    ]
    for x, y, title, body, fill, edge in boxes:
        patch = FancyBboxPatch(
            (x, y), 28, 28, boxstyle="round,pad=0.6,rounding_size=2.4",
            linewidth=1.2, edgecolor=edge, facecolor=fill,
        )
        ax.add_patch(patch)
        ax.text(x + 1.7, y + 23.6, title, fontsize=6.8, fontweight="bold", color=edge, va="top")
        ax.text(x + 1.7, y + 17.2, body, fontsize=6.25, color=INK, va="top", linespacing=1.42)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=12,
                linewidth=1.3, color="#4A5568", shrinkA=0, shrinkB=0,
                connectionstyle="arc3,rad=0",
            )
        )

    arrow(30.8, 74, 35.2, 74)       # 1 -> 2
    arrow(64.8, 74, 69.2, 74)       # 2 -> 3
    arrow(84.5, 58.8, 84.5, 50.2)   # 3 -> 4 (down)
    arrow(69.2, 22.0, 65.8, 22.0)   # 4 -> 5 (left)
    arrow(35.2, 22.0, 31.8, 22.0)   # 5 -> 6 (left)
    ax.text(50, 54, "model development flows 1 → 2 → 3 → 4 → 5 → 6", ha="center", fontsize=6.8, color="#6B7280")
    _save(fig, path)


def plot_signal_example(dataset_meta: pd.DataFrame, data_dir: str | Path, path: str | Path) -> None:
    """Show raw and filtered MLII with reference and detected QRS positions."""

    from .data import load_mlII_record
    from .preprocessing import bandpass_filter
    from .detection import pan_tompkins

    _style()
    record_id = "213"
    record = load_mlII_record(data_dir, record_id)
    fs = record.fs
    filtered = bandpass_filter(record.signal_mv, fs)
    detection = pan_tompkins(filtered, fs)
    start = 1045 * fs
    stop = start + 10 * fs
    t = np.arange(start, stop) / fs - 1045.0
    beat_mask = np.isin(record.annotation_symbols, list(SYMBOL_TO_CLASS))
    times = record.annotation_samples[beat_mask] / fs
    in_window = (times >= 1045.0) & (times < 1055.0)
    btimes = times[in_window] - 1045.0
    bsymbols = record.annotation_symbols[beat_mask][in_window]
    dtimes = detection.peak_indices / fs
    dtimes = dtimes[(dtimes >= 1045.0) & (dtimes < 1055.0)] - 1045.0

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.5), sharex=True, gridspec_kw={"hspace": 0.2})
    axes[0].plot(t, record.signal_mv[start:stop], color="#6B7280", lw=0.75)
    axes[0].set_ylabel("Raw MLII (mV)")
    axes[0].set_title("Record 213 (held-out): a 10-second ECG segment with fusion and ventricular beats", loc="left")
    axes[1].plot(t, filtered[start:stop], color="#0072B2", lw=0.9)
    axes[1].set_ylabel("Filtered ECG (mV)")
    axes[1].set_xlabel("Time within segment (s)")
    axes[0].grid(axis="x", color="#E5E7EB", lw=0.5)
    axes[1].grid(axis="x", color="#E5E7EB", lw=0.5)

    # Reference beat labels, with F shown separately to make the fusion→V merge transparent.
    for symbol in ("N", "S", "V", "F"):
        sel = bsymbols == symbol
        if not np.any(sel):
            continue
        marker = "o" if symbol != "F" else "^"
        label = {"N": "Reference N", "S": "Reference S", "V": "Reference V", "F": "Reference F (fusion → V)"}[symbol]
        for i, tx in enumerate(btimes[sel]):
            yraw = record.signal_mv[int(round((1045.0 + tx) * fs))]
            axes[0].scatter(tx, yraw, marker=marker, s=28, color=COLORS[symbol], edgecolor="white", linewidth=0.45, zorder=5, label=label if i == 0 else None)
            axes[1].axvline(tx, color=COLORS[symbol], alpha=0.16, lw=0.9)
    axes[1].scatter(dtimes, np.full_like(dtimes, axes[1].get_ylim()[0] + 0.08 * np.ptp(filtered[start:stop])), marker="v", s=24, color="#111827", label="Detected QRS", zorder=6, clip_on=False)
    axes[1].set_ylim(axes[1].get_ylim()[0] - 0.02 * np.ptp(filtered[start:stop]), axes[1].get_ylim()[1])
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), fontsize=7.4, handletextpad=0.35, columnspacing=1.1)
    _save(fig, path)


def plot_class_distribution(dataset: Any, path: str | Path) -> None:
    _style()
    meta = dataset.metadata
    train = meta["record_id"].isin(DS1_RECORDS)
    counts = pd.DataFrame(
        {
            "Class": list(TARGET_CLASSES),
            "Train": [int(np.sum(train & (dataset.labels == c))) for c in TARGET_CLASSES],
            "Test": [int(np.sum((~train) & (dataset.labels == c))) for c in TARGET_CLASSES],
        }
    )
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(counts))
    h = 0.36
    ax.barh(y + h / 2, counts["Train"], height=h, color="#4C78A8", label="DS1 (training, 23 records)")
    ax.barh(y - h / 2, counts["Test"], height=h, color="#F58518", label="DS2 (held-out test, 21 records)")
    ax.set_xscale("log")
    ax.set_yticks(y, [f"{c}\n{ {'N':'normal','S':'supraventricular','V':'ventricular-origin'}[c] }" for c in counts["Class"]], fontsize=8)
    for i, (a, b) in enumerate(zip(counts["Train"], counts["Test"])):
        ax.text(a * 1.13, i + h / 2, f"{a:,}", va="center", fontsize=7.2, color="#274C77")
        ax.text(b * 1.13, i - h / 2, f"{b:,}", va="center", fontsize=7.2, color="#9A4D00")
    ax.set_xlim(300, 180000)
    ax.set_xlabel("Number of usable beats (log scale)")
    ax.set_title("Class counts by patient split", loc="left")
    ax.grid(axis="x", color="#E5E7EB", lw=0.6, zorder=0)
    ax.set_axisbelow(True)

    props = counts[["Train", "Test"]].div(counts[["Train", "Test"]].sum(), axis=1) * 100
    ax2.bar(y - 0.19, props["Train"], width=0.36, color="#4C78A8")
    ax2.bar(y + 0.19, props["Test"], width=0.36, color="#F58518")
    for i in y:
        ax2.text(i - 0.19, props.loc[i, "Train"] + 2.0, f"{props.loc[i,'Train']:.1f}", ha="center", va="bottom", fontsize=6.6, color="#274C77")
        ax2.text(i + 0.19, props.loc[i, "Test"] + 2.0, f"{props.loc[i,'Test']:.1f}", ha="center", va="bottom", fontsize=6.6, color="#9A4D00")
    ax2.set_xticks(y, list(counts["Class"]))
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Share within split (%)")
    ax2.set_title("Relative class composition", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.10, 1, 1), w_pad=1.8)
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005), fontsize=7.1, handletextpad=0.5, columnspacing=1.4)
    _save(fig, path)


def plot_beat_morphology(dataset: Any, path: str | Path) -> None:
    _style()
    fs = 360
    pre = 90
    t = (np.arange(dataset.shape.shape[1]) - pre) * 1000.0 / fs
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    labels = {
        "N": "N (normal / BBB)",
        "S": "S (supraventricular ectopic)",
        "V": "V (ventricular ectopic)",
        "F": "F (fusion; merged into V)",
    }
    classes = dataset.metadata["aami_class"].to_numpy()
    for cls in ("N", "S", "V", "F"):
        rows = dataset.shape[classes == cls]
        # Subsample deterministic for speed; 5000 beats is plenty for a stable envelope.
        if len(rows) > 5000:
            rows = rows[:: max(1, len(rows) // 5000)]
        med = np.median(rows, axis=0)
        q25, q75 = np.percentile(rows, [25, 75], axis=0)
        ls = "--" if cls == "F" else "-"
        ax.plot(t, med, color=COLORS[cls], lw=1.6 if cls != "F" else 1.25, ls=ls, label=labels[cls])
        if cls != "F":
            ax.fill_between(t, q25, q75, color=COLORS[cls], alpha=0.10, lw=0)
    ax.axvline(0, color="#9CA3AF", lw=0.7, ls=":")
    ax.axvspan(-70, 80, color="#F3F4F6", alpha=0.8, zorder=0)
    ax.set_xlim(-250, 397)
    ax.set_xlabel("Time relative to annotated R peak (ms)")
    ax.set_ylabel("Per-beat z-normalized amplitude")
    ax.set_title("Median morphology (with 25–75% envelope): why V and F are grouped", loc="left")
    ax.text(-65, ax.get_ylim()[1] * 0.88, "QRS region", fontsize=7, color="#6B7280")
    ax.legend(loc="upper right", fontsize=6.9, ncol=2)
    _save(fig, path)


SHORT_MODEL_NAMES = {
    "logreg_balanced": "Logistic regression\n(balanced, PCA)",
    "rf_unweighted": "Random forest\n(unweighted, PCA)",
    "rf_balanced": "Random forest\n(moderate weights)",
    "hgb_raw_p030": "HistGradientBoosting\n(moderate weights)",
    "hgb_pca_p030": "HistGradientBoosting\n(moderate weights, PCA)",
    "lgbm_raw_p030": "LightGBM\n(moderate weights)",
    "lgbm_raw_p070": "LightGBM\n(stronger weights)",
}


def plot_cv_comparison(summary: pd.DataFrame, folds: pd.DataFrame, path: str | Path, metric_col: str = "macro_f1_mean") -> None:
    _style()
    df = summary.sort_values(metric_col, ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.1, 0.46 * len(df) + 1.65))
    y = np.arange(len(df))
    vals = df[metric_col].to_numpy()
    errs = df[metric_col.replace("_mean", "_std")].to_numpy()
    colors = ["#9CA3AF"] * len(df)
    best_i = int(np.argmax(vals))
    colors[best_i] = "#0072B2"
    ax.barh(y, vals, color=colors, height=0.58, alpha=0.9)
    ax.errorbar(vals, y, xerr=errs, fmt="none", ecolor="#111827", capsize=3, lw=1.1)
    key_col = "candidate"
    for i, row in df.iterrows():
        ax.scatter(folds.loc[folds["candidate"] == row[key_col], "macro_f1"], np.full((folds["candidate"] == row[key_col]).sum(), i), color="#111827", s=9, zorder=4, alpha=0.65)
        ax.text(max(vals + errs) + 0.042, i, f"{vals[i]:.3f}", va="center", fontsize=7.3)
    ax.set_yticks(y, [SHORT_MODEL_NAMES.get(k, str(k).replace("_", " ")) for k in df[key_col]], fontsize=7.8)
    ax.set_xlim(0, max(vals + errs) + 0.11)
    ax.set_xlabel("Patient-grouped validation macro-F1  (mean ± SD; dots = folds)")
    ax.set_title("Model selection on DS1 only (never uses DS2)", loc="left")
    ax.grid(axis="x", color="#E5E7EB", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    _save(fig, path)


def plot_confusion_matrix(metrics: dict[str, Any], path: str | Path) -> None:
    _style()
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    row_sums = matrix.sum(axis=1, keepdims=True)
    norm = matrix / np.maximum(row_sums, 1)
    fig, ax = plt.subplots(figsize=(4.7, 3.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if norm[i, j] > 0.55 else INK
            ax.text(j, i, f"{matrix[i,j]:,}\n{norm[i,j]*100:.1f}%", ha="center", va="center", fontsize=8.2, color=color, linespacing=1.25)
    ax.set_xticks(range(3), list(TARGET_CLASSES), fontsize=10, fontweight="bold")
    ax.set_yticks(range(3), list(TARGET_CLASSES), fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")
    ax.set_title("Held-out DS2 confusion matrix\n(cell: count / row percentage)", loc="left", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-normalized rate", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _save(fig, path)


def plot_roc_pr(predictions: pd.DataFrame, metrics: dict[str, Any], path: str | Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05))
    y = predictions["true_class"].to_numpy()
    for i, cls in enumerate(TARGET_CLASSES):
        prob = predictions[f"prob_{cls}"].to_numpy()
        binary = (y == cls).astype(int)
        fpr, tpr, _ = roc_curve(binary, prob)
        axes[0].plot(fpr, tpr, color=COLORS[cls], lw=1.6, label=f"{cls}: AUROC {metrics['per_class'][cls]['auroc_ovr']:.3f}")
        precision, recall, _ = precision_recall_curve(binary, prob)
        ap = metrics["per_class"][cls]["average_precision"]
        axes[1].plot(recall, precision, color=COLORS[cls], lw=1.6)
    axes[0].plot([0, 1], [0, 1], color="#9CA3AF", lw=0.8, ls="--")
    axes[0].set_xlabel("False-positive rate")
    axes[0].set_ylabel("True-positive rate")
    axes[0].set_title("One-vs-rest ROC curves (DS2)", loc="left")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("One-vs-rest precision–recall curves (DS2)", loc="left")
    for ax in axes:
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.03)
        ax.grid(color="#E5E7EB", lw=0.55)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.4, rect=(0, 0.09, 1, 1))
    handles = [plt.Line2D([0], [0], color=COLORS[c], lw=2) for c in TARGET_CLASSES]
    legend_labels = [
        f"{c}: AUROC {metrics['per_class'][c]['auroc_ovr']:.3f}  ·  AP {metrics['per_class'][c]['average_precision']:.3f}"
        for c in TARGET_CLASSES
    ]
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), fontsize=7.15, handletextpad=0.45, columnspacing=1.0)
    _save(fig, path)


def _pretty_feature(name: str) -> str:
    if name.startswith("shape_"):
        i = int(name.split("_")[1])
        ms = (i - 90) * 1000.0 / 360.0
        return f"Waveform @ R{ms:+.1f} ms"
    if name.startswith("shape_pc"):
        return f"Morphology {name[-2:]} (PC)"
    labels = {
        "amp_r_mv": "R-peak amplitude",
        "amp_mean_mv": "Mean amplitude",
        "amp_std_mv": "Amplitude SD",
        "amp_min_mv": "Minimum amplitude",
        "amp_max_mv": "Maximum amplitude",
        "amp_ptp_mv": "Peak-to-peak amplitude",
        "amp_rms_mv": "RMS amplitude",
        "amp_energy_mv2": "Waveform energy",
        "amp_abs_area_mv": "Absolute area",
        "amp_positive_area_mv": "Positive area",
        "amp_negative_area_mv": "Negative area",
        "amp_skew": "Amplitude skewness",
        "amp_kurtosis": "Amplitude kurtosis",
        "amp_zero_crossing_rate": "Zero-crossing rate",
        "amp_peak_position_ms": "Peak timing",
        "amp_trough_position_ms": "Trough timing",
        "amp_max_abs_slope_mv_per_s": "Maximum |slope|",
        "amp_max_positive_slope_mv_per_s": "Maximum positive slope",
        "amp_max_negative_slope_mv_per_s": "Maximum negative slope",
        "energy_early_pre": "Energy: early pre-QRS",
        "energy_pre_qrs": "Energy: late pre-QRS",
        "energy_qrs_onset": "Energy: QRS onset",
        "energy_qrs_peak": "Energy: QRS peak",
        "energy_qrs_offset": "Energy: QRS offset",
        "energy_st": "Energy: ST segment",
        "energy_t_wave": "Energy: T wave",
        "energy_late": "Energy: late window",
        "spec_log_total_power": "Spectral total power (log)",
        "spec_centroid_hz": "Spectral centroid",
        "spec_bandwidth_hz": "Spectral bandwidth",
        "spec_entropy": "Spectral entropy",
        "spec_peak_frequency_hz": "Peak frequency",
        "spec_fraction_0p5_5": "Power 0.5–5 Hz", "spec_fraction_5_10": "Power 5–10 Hz",
        "spec_fraction_10_15": "Power 10–15 Hz", "spec_fraction_15_25": "Power 15–25 Hz", "spec_fraction_25_40": "Power 25–40 Hz",
        "rr_prev_s": "Previous RR interval", "rr_next_s": "Next RR interval", "rr_local_median_s": "Local median RR",
        "rr_local_std_s": "Local RR variability", "rr_prev_ratio": "Previous RR / local median",
        "rr_next_ratio": "Next RR / local median", "rr_log_next_prev_ratio": "Log next/previous RR ratio",
        "rr_next_minus_prev_s": "Next − previous RR",
    }
    return labels.get(name, name.replace("_", " "))


def _feature_group(name: str) -> str:
    if name.startswith("shape_"):
        return "Waveform shape"
    if name.startswith("rr_"):
        return "Rhythm"
    if name.startswith("spec_"):
        return "Spectral"
    return "Time/energy"


def plot_feature_importance(importance: pd.DataFrame, path: str | Path, top_n: int = 15) -> None:
    _style()
    value_col = "gain_share" if "gain_share" in importance.columns else "importance"
    top = importance.head(top_n).iloc[::-1].copy()
    top["label"] = top["feature"].map(_pretty_feature)
    top["group"] = top["feature"].map(_feature_group)
    group_color = {"Waveform shape": "#0072B2", "Time/energy": "#12805C", "Rhythm": "#C2185B", "Spectral": "#6A3D9A"}
    is_gain = "gain_share" in importance.columns
    fig, ax = plt.subplots(figsize=(7.1, 4.35))
    ax.barh(np.arange(len(top)), top[value_col] * 100, color=[group_color[g] for g in top["group"]], height=0.7)
    ax.set_yticks(np.arange(len(top)), top["label"], fontsize=7.6)
    if is_gain:
        ax.set_xlabel("Share of total split-gain importance (%)")
        ax.set_title(f"LightGBM gain importance: top {top_n} of {len(importance)} input features", loc="left")
    else:
        ax.set_xlabel("Mean decrease in impurity (normalized importance, %)")
        ax.set_title(f"Random-forest impurity importance: top {top_n} of {len(importance)} inputs", loc="left")
    ax.grid(axis="x", color="#E5E7EB", lw=0.55)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=group_color[g]) for g in group_color]
    ax.legend(handles, group_color.keys(), loc="lower right", fontsize=7, ncol=2)
    _save(fig, path)
