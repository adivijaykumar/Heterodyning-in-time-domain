#!/usr/bin/env python
# coding: utf-8
"""
Noise model of GW170817 for the time-domain likelihood: a PSD at all frequencies, and the Gohberg-Semencul vectors of
the covariance matrix of N samples.

The data are used as released, without a high-pass filter, downsampling or window, so nothing spreads the glitch in
Livingston beyond the samples it is in. The covariance matrix does the work of the filters instead:

- 23 Hz to f_max: median on-source PSD of BayesWave (LIGO-P1800061), which was estimated without the glitch.
- Below 23 Hz: median Welch PSD of 540 s before the signal, joined smoothly between 23 and 25 Hz. Below its maximum
  near 10 Hz it is held at the maximum, so that it is nowhere below the noise in the data.
- Above f_max: raised smoothly by a factor of 1e4. This is a frequency cut. It is also needed because the 4 kHz files
  of GWOSC are low-pass filtered above about 1.7 kHz, while the templates are not.
"""
import os
import numpy as np
from scipy import fft as sfft
from scipy import signal
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(FOLDER, "data")
FS = 4096
OFF_SOURCE = (1187008200, 1187008740)
PSD_COLUMN = {"H1": 1, "L1": 2, "V1": 3}


def load_strain(detector, release, gps_start, number_of_samples):
    """
    Strain of a release: "R1" (GWTC-1, with the glitch) or "CLN" (glitch subtracted by the LVC). gps_start is an
    integer number of samples after an integer GPS second.
    """
    path = os.path.join(DATA, "npy", f"{detector}_{release}")
    first = (gps_start - np.load(path + "_t0.npy")[0]) * FS
    if first != round(first):
        raise ValueError("gps_start is not on the grid of the data")
    strain = np.load(path + ".npy", mmap_mode="r")[int(first) : int(first) + number_of_samples]
    return np.array(strain, dtype=float)


def smooth_step(x):
    """0 for x < 0, 1 for x > 1, with continuous first and second derivatives in between."""
    x = np.clip(x, 0, 1)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)


def get_psd(detector, frequencies, f_max=1600.0, width=100.0, increase=1e4):
    """
    One-sided PSD at the given frequencies. The rise above f_max is spread over `width` Hz.
    """
    table = np.load(os.path.join(DATA, "npy", "bayeswave_psd.npy"))
    # The frequencies in the file are rounded; the spacing is 1/128 Hz
    f_file = 23 + np.arange(len(table)) / 128
    ln_bayeswave = CubicSpline(f_file, np.log(table[:, PSD_COLUMN[detector]]))(np.clip(frequencies, 23, 2048))

    noise = load_strain(detector, "R1", OFF_SOURCE[0], (OFF_SOURCE[1] - OFF_SOURCE[0]) * FS)
    f_welch, S_welch = signal.welch(noise, FS, "hann", nperseg=8 * FS, average="median")
    use = (f_welch >= 5) & (f_welch <= 40)
    f_welch, ln_welch = f_welch[use], uniform_filter1d(np.log(S_welch[use]), 5)
    highest = np.argmax(np.where(f_welch < 15, ln_welch, -np.inf))
    ln_welch[:highest] = ln_welch[highest]
    ln_low = CubicSpline(f_welch, ln_welch)(np.clip(frequencies, f_welch[0], f_welch[-1]))

    weight = smooth_step((frequencies - 23) / 2)
    ln_S = weight * ln_bayeswave + (1 - weight) * ln_low
    return np.exp(ln_S + np.log(increase) * smooth_step((frequencies - f_max) / width))


def get_spectrum(detector, number_of_samples, **kwargs):
    """
    Eigenvalues of the periodic covariance matrix of 4 times the number of samples, at the frequencies of rfft.
    """
    size = 4 * number_of_samples
    return 0.5 * FS * get_psd(detector, np.fft.rfftfreq(size, 1 / FS), **kwargs)


def get_x(spectrum, number_of_samples, tolerance=1e-11, max_iterations=2000):
    """
    x = C^-1 e_0, the Gohberg-Semencul vector, for the Toeplitz matrix C with this spectrum. It is exact up to the
    tolerance: preconditioned conjugate gradients, with the inverse of the periodic covariance as preconditioner.

    Returns x and the largest element of |C x - e_0|.
    """
    N = number_of_samples
    size = 2 * (len(spectrum) - 1)
    c = sfft.irfft(spectrum, size)
    # Embedding of the N x N Toeplitz matrix in a periodic one of size 2 N
    embedded = sfft.rfft(np.concatenate((c[:N], [0], c[1:N][::-1])))
    inverse = 1 / spectrum[:: size // (2 * N)]
    multiply = lambda v, w: sfft.irfft(sfft.rfft(v, 2 * N) * w, 2 * N)[:N]
    e_0 = np.zeros(N)
    e_0[0] = 1
    x = multiply(e_0, inverse)
    r = e_0 - multiply(x, embedded)
    z = multiply(r, inverse)
    p, rz = z.copy(), r @ z
    for iteration in range(max_iterations):
        q = multiply(p, embedded)
        step = rz / (p @ q)
        x += step * p
        r -= step * q
        if np.max(np.abs(r)) < tolerance:
            break
        z = multiply(r, inverse)
        rz, rz_old = r @ z, rz
        p = z + rz / rz_old * p
    return x, np.max(np.abs(multiply(x, embedded) - e_0)), iteration + 1


def get_noise_model(detector, number_of_samples, **kwargs):
    """
    x and y for the likelihood classes, kept in data/cache.
    """
    name = "_".join([detector, str(number_of_samples)] + [f"{k}{v:g}" for k, v in sorted(kwargs.items())])
    path = os.path.join(DATA, "cache", name + ".npy")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        x, residual, iterations = get_x(get_spectrum(detector, number_of_samples, **kwargs), number_of_samples)
        print(f"{name}: largest element of |C x - e_0| is {residual:.1e} after {iterations} iterations")
        if residual > 1e-7:
            raise RuntimeError("x is not accurate enough")
        np.save(path + ".tmp.npy", x)
        os.replace(path + ".tmp.npy", path)
    x = np.load(path)
    return x, x[::-1].copy()


if __name__ == "__main__":
    import sys
    import time

    start = time.time()
    x, _ = get_noise_model(sys.argv[1], int(float(sys.argv[2]) * FS), f_max=float(sys.argv[3]))
    print(f"{sys.argv[1]}: {time.time() - start:.1f} s")
