"""Turn one PPG-BP text segment into the 500-point csv used by the demo.

The raw files are tab-separated, one column, 1000 Hz, about 2.1 seconds.
This is the processing that produced data/waveforms/*.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import cheby2, filtfilt, resample_poly

FS_ORIGINAL = 1000
FS_TARGET = 50
TARGET_LENGTH = 10 * FS_TARGET


def read_segment(path: Path) -> np.ndarray:
    column = pd.read_csv(path, sep="\t", header=None).values.squeeze()
    return np.asarray(column[:-1], dtype=np.float64)


def zscore(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    if std == 0:
        return np.zeros_like(values)
    return (values - float(np.mean(values))) / std


def bandpass(values: np.ndarray, fs: int = FS_ORIGINAL) -> np.ndarray:
    # 4th-order Chebyshev type II, 0.5–12 Hz, then a 50 ms moving average.
    numerator, denominator = cheby2(4, 20, [0.5, 12], btype="bandpass", fs=fs)
    filtered = filtfilt(numerator, denominator, values)
    window = round(fs * 50 / 1000)
    kernel = np.ones(window) / window
    return filtfilt(kernel, [1.0], filtered)


def to_50hz(values: np.ndarray) -> np.ndarray:
    return resample_poly(values, up=1, down=FS_ORIGINAL // FS_TARGET)


def pad_to_10s(values: np.ndarray) -> np.ndarray:
    pad = TARGET_LENGTH - len(values)
    if pad > 0:
        left = pad // 2
        values = np.pad(values, (left, pad - left))
    elif pad < 0:
        values = values[:TARGET_LENGTH]
    return values.astype(np.float32)


def process_segment(path: Path) -> np.ndarray:
    signal = read_segment(path)
    signal = zscore(signal)
    signal = bandpass(signal)
    signal = to_50hz(signal)
    return pad_to_10s(signal)


def write_csv(values: np.ndarray, path: Path) -> None:
    np.savetxt(path, values, fmt="%.8g")
