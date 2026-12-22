import numpy as np
import pandas as pd

from bmsp_ecg.detection import detection_metrics, match_peaks, pan_tompkins
from bmsp_ecg.evaluation import classification_metrics, cluster_bootstrap_ci
from bmsp_ecg.features import extract_windows, rr_feature_matrix
from bmsp_ecg.preprocessing import bandpass_filter


def test_zero_phase_bandpass_removes_dc_and_high_frequency():
    fs = 360
    t = np.arange(fs * 20) / fs
    dc = np.ones_like(t) * 2.5
    high = np.sin(2 * np.pi * 60 * t)
    low = np.sin(2 * np.pi * 10 * t)
    y_dc = bandpass_filter(dc, fs)
    y_high = bandpass_filter(high, fs)
    y_low = bandpass_filter(low, fs)
    assert np.max(np.abs(y_dc[fs * 2 : -fs * 2])) < 0.02
    # 60 Hz is outside the 40-Hz cutoff and must be strongly suppressed.
    assert np.std(y_high[fs : -fs]) < 0.08 * np.std(high)
    # 10 Hz passes with roughly unit gain and essentially no phase lag.
    assert 0.85 < np.std(y_low[fs : -fs]) / np.std(low) < 1.15


def test_extract_windows_shapes_and_boundary():
    signal = np.arange(1000, dtype=float)
    windows, valid = extract_windows(signal, np.array([50, 500, 990]), 360, 250, 400)
    assert valid.tolist() == [False, True, False]
    assert windows.shape == (1, 234)
    assert np.all(np.diff(windows[0]) == 1)
    assert windows[0, 90] == 500  # R peak at index pre = 90


def test_rr_feature_matrix_timing():
    fs = 100
    # RR intervals: 1.0 s, 0.5 s, 1.0 s (samples)
    positions = np.array([0, 100, 150, 250])
    rr = rr_feature_matrix(positions, fs)
    assert rr.shape == (4, 8)
    assert np.isnan(rr[0, 0]) and rr[0, 1] == 1.0
    assert rr[1, 0] == 1.0 and rr[1, 1] == 0.5
    assert rr[2, 0] == 0.5 and rr[2, 1] == 1.0
    assert np.isclose(rr[2, 6], np.log(1.0 / 0.5))
    assert rr[3, 1] != rr[3, 1]  # NaN: no next interval


def _synthetic_ecg(fs=360, duration=20.0, bpm=75.0):
    t = np.arange(int(fs * duration)) / fs
    signal = np.zeros_like(t)
    centers = np.arange(0.5, duration - 0.2, 60.0 / bpm)
    for c in centers:
        signal += 1.2 * np.exp(-0.5 * ((t - c) / 0.012) ** 2)
        signal -= 0.25 * np.exp(-0.5 * ((t - c - 0.035) / 0.012) ** 2)
        signal += 0.25 * np.exp(-0.5 * ((t - c - 0.25) / 0.055) ** 2)
    rng = np.random.default_rng(0)
    signal += rng.normal(0, 0.006, size=len(t))
    return signal, centers


def test_pan_tompkins_detects_synthetic_qrs():
    fs = 360
    signal, centers = _synthetic_ecg(fs)
    result = pan_tompkins(signal, fs)
    expected = np.round(centers * fs).astype(int)
    m = detection_metrics(expected, result.peak_indices, fs, tolerance_ms=100)
    assert m["sensitivity"] >= 0.95
    assert m["ppv"] >= 0.95
    assert m["f1"] >= 0.95


def test_greedy_peak_matching_is_one_to_one():
    ref = np.array([100, 200, 300])
    det = np.array([105, 110, 198, 303])
    matched_ref, matched_det, unmatched = match_peaks(ref, det, tolerance=15)
    assert len(matched_ref) == len(matched_det) == 3
    assert unmatched.tolist() == [False, True, False, False]


def test_classification_metrics_perfect_and_bootstrap():
    y = np.array(["N", "N", "S", "S", "V", "V"])
    pred = y.copy()
    prob = np.array([[1, 0, 0]] * 2 + [[0, 1, 0]] * 2 + [[0, 0, 1]] * 2, dtype=float)
    m = classification_metrics(y, pred, prob)
    assert m["accuracy"] == 1 and m["macro_f1"] == 1
    p = pd.DataFrame({"record_id": ["a"] * 3 + ["b"] * 3, "true_class": y, "predicted_class": pred})
    ci = cluster_bootstrap_ci(p, n_bootstrap=20, seed=1)
    assert ci["accuracy"]["ci_lower"] == 1.0
    assert ci["macro_f1"]["estimate"] == 1.0
