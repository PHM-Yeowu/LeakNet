"""Measured signals in the form of the simulated ones."""

from pathlib import Path

import numpy as np
import scipy.io
import xlrd
from scipy.signal import butter, sosfiltfilt

from leaknet.samples import G, STEPS, T0, T_ALL


def read_signal(path, rate=1000.0):
    """Time (s) and head (m) of a measured signal.

    A text file has two columns, or one column of heads sampled at `rate` (Hz).
    """
    path = Path(path)
    if path.suffix == ".mat":
        d = scipy.io.loadmat(path)
        return d["t"].ravel(), d["h_MV"].ravel()

    if path.suffix == ".xls":
        s = xlrd.open_workbook(path).sheet_by_index(0)
        x = np.array([s.row_values(i) for i in range(s.nrows)], float)
        return x[:, 0], x[:, 1]

    x = np.loadtxt(path, ndmin=2, delimiter="," if path.suffix == ".csv" else None)
    if x.shape[1] == 1:
        return np.arange(len(x)) / rate, x[:, 0]
    return x[:, 0], x[:, 1]


def convert(t, h, tau):
    """Head change on the time axis of the samples, first rise and steady head.

    The signal is low-pass filtered at 0.4 of the rate of this axis. The
    closure starts where the line through 10 and 50 % of the first rise meets
    the level before it, and time is in travel times of the drawing.
    """
    fs = 1.0 / np.median(np.diff(t))
    sos = butter(4, 0.4 * STEPS / tau, fs=fs, output="sos")
    y = sosfiltfilt(sos, h)
    ref = np.median(h[t < t[0] + 0.3])
    t_half = t[np.argmax(y - ref > 0.5 * (y.max() - ref))]
    before = (t >= t_half - 2.3 * tau) & (t <= t_half - 0.3 * tau)
    h_steady = h[before].mean()
    y = y - h_steady
    front = np.flatnonzero((t >= t_half) & (t <= t_half + 0.4 * tau))
    top = front[np.argmax(y[front])]
    rise = y[top]

    def crossing(level):
        i = np.flatnonzero(y[:top] < level * rise)[-1]
        frac = (level * rise - y[i]) / (y[i + 1] - y[i])
        return t[i] + frac * (t[i + 1] - t[i])

    t10, t50 = crossing(0.1), crossing(0.5)
    t_close = t10 - 0.25 * (t50 - t10)
    times = t_close + (T0 + np.arange(T_ALL) / STEPS) * tau
    x = np.interp(times, t, y)
    x[(times < t[0]) | (times > t[-1])] = 0.0
    return x, rise, h_steady


def load_signals(path, pipeline, flow=None, base_path=None, base_flow=None):
    """Inputs of the network from a signal and an optional baseline signal.

    The steady-state flow rates are in l/s. A flow rate that is not given
    follows from the first rise of the head.
    """

    def load(path, flow):
        h, rise, h_steady = convert(*read_signal(path), pipeline.tau)
        V0 = rise * G / pipeline.a
        if flow is not None:
            V0 = 1e-3 * flow / (np.pi * pipeline.D**2 / 4)
        return h, V0, h_steady

    h, V0, H0 = load(path, flow)
    h_base, V0_base = np.zeros(T_ALL), V0
    if base_path is not None:
        h_base, V0_base, _ = load(base_path, base_flow)
    signals = {"h": h, "h_base": h_base, "V0": V0, "V0_base": V0_base, "H0": H0}
    return {k: np.asarray(v)[None] for k, v in signals.items()}
