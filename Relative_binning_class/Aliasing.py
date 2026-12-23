#!/usr/bin/env python
# coding: utf-8
"""
Finds the samples near the merger where a waveform is aliased.

The likelihood classes evaluate the waveform at the times of the data, without a low-pass filter. Light binaries reach
several kHz at merger, above the Nyquist frequency of 2048 Hz of 4096 Hz data. That part is folded into the band of the
analysis, unlike in the data, which were low-passed before they were sampled. It changes with the arrival time in units of
the sampling interval, so ln L oscillates with a period of one sample. This happens in the exact likelihood too.

The likelihood classes leave these samples out with a gate (Gating.py), unless gate_aliased_merger=False. The gate follows
from the parameters of the injection or reference and is the same for all templates, so it hardly biases the result. It
only works for templates that arrive within about 0.5 ms of the reference, or later. If the arrival time is known less
well, add a gate that starts earlier: gates that overlap are merged.
"""
import numpy as np
from scipy.signal import fftconvolve, firwin

OVERSAMPLING = 16
# Half length of the low-pass filter, in samples of the data
HALF_LENGTH = 20
# Samples that are also left out after the aliased ones, for templates that arrive later
MARGIN = 40


def low_pass_filter():
    """
    Low-pass filter without delay for a waveform with OVERSAMPLING times the sampling frequency of the data. It keeps
    frequencies below about 0.83 of the Nyquist frequency of the data and removes those above 0.98.
    """
    return firwin(2 * HALF_LENGTH * OVERSAMPLING + 1, 0.9 / OVERSAMPLING, window=("kaiser", 9.0))


def get_aliased_interval(waveform, sampling_frequency, threshold=0.15, duration=0.5):
    """
    Interval in which low-passing the waveform before it is sampled changes it by more than `threshold` times the peak of the
    low-passed waveform.

    Parameters
    ----------
    waveform : callable
        Function that returns the complex strain at an array of times in seconds, with the merger at 0.
    sampling_frequency : float
        Sampling frequency of the data.
    threshold : float, optional (default=0.15)
        With 0.15, ln L oscillates by at most about 0.05 (rms) for a signal-to-noise ratio of 32, and by less than 0.02 if
        there is a gate. See tests/compare_aliasing.py.
    duration : float, optional (default=0.5)
        Time before the merger that is searched, in seconds.

    Returns
    -------
    (start, end) : tuple of floats, or None if the waveform is not aliased
        Times in seconds from the merger, with MARGIN samples added at the end.
    """
    step = 1 / (sampling_frequency * OVERSAMPLING)
    times = np.arange(-round(duration / step), round(0.1 * duration / step)) * step
    h = waveform(times)
    # The waveform can start here if the binary is heavy. This step is not aliasing, so leave it out.
    nonzero = np.nonzero(h)[0]
    if not len(nonzero):
        return None
    h, times = h[nonzero[0] :], times[nonzero[0] :]
    half = HALF_LENGTH * OVERSAMPLING
    if len(h) <= 2 * half:
        return None
    low_passed = fftconvolve(h, low_pass_filter(), mode="valid")
    difference = np.abs(h[half:-half] - low_passed)
    aliased = np.nonzero(difference > threshold * np.max(np.abs(low_passed)))[0]
    if not len(aliased):
        return None
    return times[half + aliased[0]], times[half + aliased[-1]] + MARGIN / sampling_frequency
