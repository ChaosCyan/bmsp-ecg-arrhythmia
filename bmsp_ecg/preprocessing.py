"""ECG filtering and amplitude utilities."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def design_bandpass(low_hz: float, high_hz: float, fs: int, order: int = 4) -> np.ndarray:
    """Design a Butterworth band-pass filter in second-order sections."""

    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Band-pass cutoffs must satisfy 0 < low < high < Nyquist.")
    return butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")


def bandpass_filter(
    signal: np.ndarray,
    fs: int,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply a zero-phase Butterworth band-pass filter along the last axis."""

    signal = np.asarray(signal, dtype=np.float64)
    if signal.shape[-1] <= 3 * (2 * order + 1):
        raise ValueError("Signal is too short for zero-phase band-pass filtering.")
    sos = design_bandpass(low_hz, high_hz, fs, order)
    return sosfiltfilt(sos, signal, axis=-1)

