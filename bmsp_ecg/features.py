"""Interpretable morphology, spectral, timing, and shape features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.stats import kurtosis, skew

from .data import AAMI_FINE_CLASSES, FINE_TO_TARGET, SYMBOL_TO_CLASS, BeatRecord

RR_FEATURES = (
    "rr_prev_s",
    "rr_next_s",
    "rr_local_median_s",
    "rr_local_std_s",
    "rr_prev_ratio",
    "rr_next_ratio",
    "rr_log_next_prev_ratio",
    "rr_next_minus_prev_s",
)

SUBWINDOW_ENERGY_FEATURES = (
    "energy_early_pre",
    "energy_pre_qrs",
    "energy_qrs_onset",
    "energy_qrs_peak",
    "energy_qrs_offset",
    "energy_st",
    "energy_t_wave",
    "energy_late",
)

BAND_FRACTION_FEATURES = (
    "spec_fraction_0p5_5",
    "spec_fraction_5_10",
    "spec_fraction_10_15",
    "spec_fraction_15_25",
    "spec_fraction_25_40",
)

TIME_FEATURES = (
    "amp_r_mv",
    "amp_mean_mv",
    "amp_std_mv",
    "amp_min_mv",
    "amp_max_mv",
    "amp_ptp_mv",
    "amp_rms_mv",
    "amp_energy_mv2",
    "amp_abs_area_mv",
    "amp_positive_area_mv",
    "amp_negative_area_mv",
    "amp_skew",
    "amp_kurtosis",
    "amp_zero_crossing_rate",
    "amp_peak_position_ms",
    "amp_trough_position_ms",
    "amp_max_abs_slope_mv_per_s",
    "amp_max_positive_slope_mv_per_s",
    "amp_max_negative_slope_mv_per_s",
    *SUBWINDOW_ENERGY_FEATURES,
)

SPECTRAL_FEATURES = (
    *BAND_FRACTION_FEATURES,
    "spec_log_total_power",
    "spec_centroid_hz",
    "spec_bandwidth_hz",
    "spec_entropy",
    "spec_peak_frequency_hz",
)

HANDCRAFTED_FEATURES = (*TIME_FEATURES, *SPECTRAL_FEATURES, *RR_FEATURES)


@dataclass
class BeatFeatureSet:
    """Features and aligned metadata for the usable beats of one record."""

    features: pd.DataFrame
    shape: np.ndarray
    metadata: pd.DataFrame


def extract_windows(
    signal: np.ndarray,
    centers: np.ndarray,
    fs: int,
    pre_ms: int,
    post_ms: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut fixed windows around R peaks and return windows plus a validity mask."""

    pre = int(round(pre_ms * fs / 1000.0))
    post = int(round(post_ms * fs / 1000.0))
    centers = np.asarray(centers, dtype=np.int64)
    valid = (centers - pre >= 0) & (centers + post <= len(signal))
    offsets = np.arange(-pre, post, dtype=np.int64)
    usable = centers[valid][:, None] + offsets[None, :]
    windows = np.asarray(signal[usable], dtype=np.float64)
    return windows, valid


def rr_feature_matrix(beat_positions: np.ndarray, fs: int) -> np.ndarray:
    """Build causal timing features from all annotated beats in a record.

    The rhythm context includes every AAMI beat annotation (including Q-class
    beats) so that intervals are not distorted by excluding intervening beats.
    Missing previous/next intervals at the record edges remain NaN and are
    imputed inside each training fold.
    """

    beat_positions = np.asarray(beat_positions, dtype=np.float64)
    rr = np.diff(beat_positions) / fs
    n = len(beat_positions)
    out = np.full((n, len(RR_FEATURES)), np.nan, dtype=np.float64)
    for i in range(n):
        prev = rr[i - 1] if i > 0 else np.nan
        nxt = rr[i] if i < n - 1 else np.nan
        lo, hi = max(0, i - 2), min(n - 1, i + 3)
        local = rr[lo:hi]
        local_median = float(np.median(local)) if local.size else np.nan
        local_std = float(np.std(local, ddof=0)) if local.size else np.nan
        out[i, 0] = prev
        out[i, 1] = nxt
        out[i, 2] = local_median
        out[i, 3] = local_std
        out[i, 4] = prev / local_median if np.isfinite(prev) and local_median > 0 else np.nan
        out[i, 5] = nxt / local_median if np.isfinite(nxt) and local_median > 0 else np.nan
        out[i, 6] = (
            np.log(nxt / prev)
            if np.isfinite(prev) and np.isfinite(nxt) and prev > 0 and nxt > 0
            else np.nan
        )
        out[i, 7] = nxt - prev if np.isfinite(prev) and np.isfinite(nxt) else np.nan
    return out


def _window_energy(windows: np.ndarray, fs: int, pre: int, lo_ms: float, hi_ms: float) -> np.ndarray:
    offsets_ms = (np.arange(windows.shape[1]) - pre) * 1000.0 / fs
    mask = (offsets_ms >= lo_ms) & (offsets_ms < hi_ms)
    return np.mean(windows[:, mask] ** 2, axis=1)


def handcrafted_features(windows: np.ndarray, fs: int, pre: int) -> pd.DataFrame:
    """Extract time-domain, spectral, and QRS-subwindow energy descriptors."""

    x = np.asarray(windows, dtype=np.float64)
    n, length = x.shape
    eps = 1e-12
    ab = np.abs(x)
    peakpos = np.argmax(x, axis=1)
    troughpos = np.argmin(x, axis=1)
    slope = np.diff(x, axis=1) * fs
    energy = np.mean(x**2, axis=1)
    scale = np.sqrt(energy) + eps

    data: dict[str, np.ndarray] = {
        "amp_r_mv": x[:, pre],
        "amp_mean_mv": np.mean(x, axis=1),
        "amp_std_mv": np.std(x, axis=1),
        "amp_min_mv": np.min(x, axis=1),
        "amp_max_mv": np.max(x, axis=1),
        "amp_ptp_mv": np.ptp(x, axis=1),
        "amp_rms_mv": np.sqrt(energy),
        "amp_energy_mv2": energy,
        "amp_abs_area_mv": np.trapezoid(ab, dx=1.0 / fs, axis=1),
        "amp_positive_area_mv": np.trapezoid(np.maximum(x, 0.0), dx=1.0 / fs, axis=1),
        "amp_negative_area_mv": np.trapezoid(np.minimum(x, 0.0), dx=1.0 / fs, axis=1),
        "amp_skew": skew(x, axis=1, bias=False),
        "amp_kurtosis": kurtosis(x, axis=1, bias=False, fisher=True),
        "amp_zero_crossing_rate": np.sum(x[:, :-1] * x[:, 1:] < 0, axis=1) / (length - 1),
        "amp_peak_position_ms": (peakpos - pre) * 1000.0 / fs,
        "amp_trough_position_ms": (troughpos - pre) * 1000.0 / fs,
        "amp_max_abs_slope_mv_per_s": np.max(np.abs(slope), axis=1),
        "amp_max_positive_slope_mv_per_s": np.max(slope, axis=1),
        "amp_max_negative_slope_mv_per_s": np.min(slope, axis=1),
    }
    energy_bands = {
        "energy_early_pre": (-250.0, -150.0),
        "energy_pre_qrs": (-150.0, -70.0),
        "energy_qrs_onset": (-70.0, -20.0),
        "energy_qrs_peak": (-20.0, 30.0),
        "energy_qrs_offset": (30.0, 80.0),
        "energy_st": (80.0, 150.0),
        "energy_t_wave": (150.0, 250.0),
        "energy_late": (250.0, 400.0),
    }
    for name, (lo, hi) in energy_bands.items():
        data[name] = _window_energy(x, fs, pre, lo, hi)

    freq, power = periodogram(
        x,
        fs=fs,
        axis=1,
        window="hann",
        detrend="constant",
        scaling="spectrum",
    )
    keep = (freq >= 0.5) & (freq <= 40.0)
    f = freq[keep]
    p = power[:, keep]
    total = np.sum(p, axis=1) + eps
    q = p / total[:, None]
    centroid = np.sum(q * f[None, :], axis=1)
    bandwidth = np.sqrt(np.sum(q * (f[None, :] - centroid[:, None]) ** 2, axis=1))
    entropy = -np.sum(np.where(q > 0, q * np.log2(np.maximum(q, eps)), 0.0), axis=1)
    entropy = entropy / np.log2(len(f))
    bands = ((0.5, 5.0), (5.0, 10.0), (10.0, 15.0), (15.0, 25.0), (25.0, 40.0))
    for name, (lo, hi) in zip(BAND_FRACTION_FEATURES, bands):
        band_mask = (f >= lo) & (f < hi)
        data[name] = np.sum(q[:, band_mask], axis=1)
    data.update(
        {
            "spec_log_total_power": np.log10(total),
            "spec_centroid_hz": centroid,
            "spec_bandwidth_hz": bandwidth,
            "spec_entropy": entropy,
            "spec_peak_frequency_hz": f[np.argmax(p, axis=1)],
        }
    )
    frame = pd.DataFrame(data)
    return frame.loc[:, list(TIME_FEATURES) + list(SPECTRAL_FEATURES)]


def normalized_shape(windows: np.ndarray) -> np.ndarray:
    """Return per-beat z-normalized waveforms for unsupervised shape encoding."""

    x = np.asarray(windows, dtype=np.float64)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)


def extract_beat_features(
    record: BeatRecord,
    filtered_signal: np.ndarray,
    *,
    pre_ms: int = 250,
    post_ms: int = 400,
) -> BeatFeatureSet:
    """Extract all features for usable N/S/V/F beats in one recording."""

    fs = record.fs
    beat_mask = np.isin(record.annotation_symbols, list(SYMBOL_TO_CLASS))
    beat_positions = record.annotation_samples[beat_mask]
    beat_symbols = record.annotation_symbols[beat_mask]
    beat_classes = np.array([SYMBOL_TO_CLASS[s] for s in beat_symbols], dtype="U1")
    rr_all = rr_feature_matrix(beat_positions, fs)

    pre = int(round(pre_ms * fs / 1000.0))
    windows, valid_window = extract_windows(filtered_signal, beat_positions, fs, pre_ms, post_ms)
    classes_with_window = beat_classes[valid_window]
    usable = np.isin(classes_with_window, AAMI_FINE_CLASSES)
    windows = windows[usable]
    selected_positions = beat_positions[valid_window][usable]
    selected_symbols = beat_symbols[valid_window][usable]
    selected_classes = classes_with_window[usable]
    rr = rr_all[valid_window][usable]

    time_spec = handcrafted_features(windows, fs, pre)
    rr_frame = pd.DataFrame(rr, columns=RR_FEATURES)
    features = pd.concat([time_spec, rr_frame], axis=1)
    metadata = pd.DataFrame(
        {
            "record_id": record.record_id,
            "sample": selected_positions,
            "rr_time_s": selected_positions / fs,
            "mitbih_symbol": selected_symbols,
            "aami_class": selected_classes,
            "target_class": [FINE_TO_TARGET[c] for c in selected_classes],
        }
    )
    return BeatFeatureSet(
        features=features,
        shape=normalized_shape(windows),
        metadata=metadata,
    )
