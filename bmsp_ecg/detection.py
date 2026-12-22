"""A self-contained, explainable Pan-Tompkins-style QRS detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .preprocessing import bandpass_filter


@dataclass
class DetectionResult:
    """QRS detections and the final location-refined peak indices."""

    integrated: np.ndarray
    candidate_peaks: np.ndarray
    peak_indices: np.ndarray
    adaptive_threshold: np.ndarray


def pan_tompkins(
    signal_mv: np.ndarray,
    fs: int = 360,
    *,
    detection_low_hz: float = 5.0,
    detection_high_hz: float = 15.0,
    integration_window_s: float = 0.150,
    refractory_s: float = 0.200,
    searchback_ratio: float = 1.66,
    threshold_scale: float = 0.25,
    searchback_threshold_scale: float = 0.3,
) -> DetectionResult:
    """Detect QRS complexes using the stages of Pan and Tompkins (1985).

    The stages are: 5--15 Hz band-pass filtering, five-point differentiation,
    squaring, 150 ms moving-window integration, adaptive dual-threshold peak
    classification with a search-back rule, and R-peak localization on the
    filtered ECG. The implementation is vectorized for reproducible offline
    evaluation.

    Parameters
    ----------
    signal_mv:
        One-dimensional ECG signal in mV.
    fs:
        Sampling rate in Hz.
    """

    x = np.asarray(signal_mv, dtype=np.float64)
    if x.ndim != 1 or x.size < fs * 3:
        raise ValueError("Expected a one-dimensional signal of at least 3 seconds.")

    # Stage 1: emphasize the QRS slope while suppressing P/T waves and noise.
    qrs_band = bandpass_filter(x, fs, detection_low_hz, detection_high_hz, order=3)
    # Stage 2: five-point derivative, normalized to unit gain at low frequency.
    derivative = np.convolve(qrs_band, np.array([1, 2, 0, -2, -1]) / 8.0, mode="same")
    # Stage 3: nonlinear squaring amplifies large QRS slopes preferentially.
    squared = derivative**2
    # Stage 4: moving-window integration over one typical QRS complex.
    window = max(1, int(round(integration_window_s * fs)))
    integrated = uniform_filter1d(squared, size=window, mode="nearest")

    # Candidate maxima are separated by an initial refractory period.
    candidates, _ = find_peaks(
        integrated,
        distance=max(1, int(round(refractory_s * fs))),
        height=0.0,
    )
    candidates = candidates[(candidates > fs // 2) & (candidates < len(x) - fs // 2)]
    if candidates.size == 0:
        return DetectionResult(
            integrated=integrated,
            candidate_peaks=np.array([], dtype=np.int64),
            peak_indices=np.array([], dtype=np.int64),
            adaptive_threshold=np.array([], dtype=np.float64),
        )

    # Initialize the signal/noise running levels from the first two seconds.
    initial = candidates[candidates < 2 * fs]
    if initial.size == 0:
        initial = candidates[: max(1, min(candidates.size, 3))]
    spki = float(np.max(integrated[initial]))
    npki = float(np.mean(integrated[initial]))
    threshold = npki + threshold_scale * (spki - npki)
    accepted: list[int] = []
    threshold_history: list[float] = []
    rr_intervals: list[float] = []
    rr_average: float | None = None
    candidate_list = candidates.tolist()
    refractory = int(round(refractory_s * fs))

    for candidate in candidate_list:
        value = float(integrated[candidate])
        is_signal = value > threshold
        if is_signal and accepted and (candidate - accepted[-1]) < refractory:
            is_signal = False
        if is_signal:
            accepted.append(int(candidate))
            spki = 0.125 * value + 0.875 * spki
            if len(accepted) > 1:
                rr = accepted[-1] - accepted[-2]
                rr_intervals.append(float(rr))
                recent = rr_intervals[-8:]
                rr_average = float(np.mean(recent))
        else:
            npki = 0.125 * value + 0.875 * npki
        threshold = npki + threshold_scale * (spki - npki)
        threshold_history.append(threshold)

        # Search-back: if a candidate arrives after a gap exceeding 1.66
        # running RR intervals and was itself rejected, reconsider the best
        # skipped maximum since the last accepted QRS using threshold2.
        if (
            not is_signal
            and accepted
            and rr_average is not None
            and candidate - accepted[-1] > searchback_ratio * rr_average
        ):
            threshold_low = searchback_threshold_scale * threshold
            search_from = accepted[-1] + refractory
            skipped = [
                p
                for p in candidate_list
                if search_from <= p < candidate and integrated[p] > threshold_low
            ]
            if skipped:
                best = int(max(skipped, key=lambda p: integrated[p]))
                accepted.append(best)
                spki = 0.25 * float(integrated[best]) + 0.75 * spki
                rr = accepted[-1] - accepted[-2]
                rr_intervals.append(float(rr))
                rr_average = float(np.mean(rr_intervals[-8:]))

    # Stage 5: locate each QRS on the less aggressively filtered waveform.
    # The integration peak lags/leads the R peak slightly; search +/-100 ms.
    refined: list[int] = []
    refine_radius = int(round(0.100 * fs))
    for peak in accepted:
        lo = max(0, peak - refine_radius)
        hi = min(len(x), peak + refine_radius + 1)
        local = np.abs(qrs_band[lo:hi])
        refined.append(int(lo + np.argmax(local)))

    # Remove duplicates introduced by refinement while preserving order.
    refined_sorted = sorted(dict.fromkeys(refined))
    return DetectionResult(
        integrated=integrated,
        candidate_peaks=np.asarray(candidates, dtype=np.int64),
        peak_indices=np.asarray(refined_sorted, dtype=np.int64),
        adaptive_threshold=np.asarray(threshold_history, dtype=np.float64),
    )


def match_peaks(
    reference: np.ndarray,
    detected: np.ndarray,
    tolerance: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match detections to reference peaks greedily within +/- tolerance.

    Returns ``(matched_reference_indices, matched_detected_indices,
    unmatched_detected_mask)``. Every reference and detection can be used at
    most once.
    """

    reference = np.asarray(reference, dtype=np.int64)
    detected = np.asarray(detected, dtype=np.int64)
    if reference.size == 0 or detected.size == 0:
        return (
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.ones(detected.shape, dtype=bool),
        )
    candidates: list[tuple[int, int, int]] = []
    for i, r in enumerate(reference):
        lo = int(np.searchsorted(detected, r - tolerance, side="left"))
        hi = int(np.searchsorted(detected, r + tolerance, side="right"))
        for j in range(lo, hi):
            candidates.append((abs(int(detected[j]) - int(r)), i, j))
    candidates.sort()
    used_ref: set[int] = set()
    used_det: set[int] = set()
    for _, i, j in candidates:
        if i not in used_ref and j not in used_det:
            used_ref.add(i)
            used_det.add(j)
    matched_ref = np.array(sorted(used_ref), dtype=np.int64)
    matched_det = np.array(sorted(used_det), dtype=np.int64)
    unmatched_det = np.ones(detected.shape, dtype=bool)
    unmatched_det[matched_det] = False
    return matched_ref, matched_det, unmatched_det


def detection_metrics(
    reference: np.ndarray,
    detected: np.ndarray,
    fs: int,
    tolerance_ms: float = 150.0,
) -> dict[str, float | int]:
    """Compute episode-level TP/FP/FN, sensitivity, PPV, F1, and mean timing error."""

    tolerance = int(round(tolerance_ms * fs / 1000.0))
    matched_ref, matched_det, unmatched_det = match_peaks(reference, detected, tolerance)
    tp = int(matched_ref.size)
    fn = int(len(reference) - tp)
    fp = int(unmatched_det.sum())
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    if tp:
        timing = np.asarray(detected)[matched_det] - np.asarray(reference)[matched_ref]
        mean_abs_error_ms = float(np.mean(np.abs(timing)) * 1000.0 / fs)
    else:
        mean_abs_error_ms = float("nan")
    return {
        "reference_beats": int(len(reference)),
        "detected_peaks": int(len(detected)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sensitivity": sensitivity,
        "ppv": ppv,
        "f1": f1,
        "mean_abs_timing_error_ms": mean_abs_error_ms,
    }
