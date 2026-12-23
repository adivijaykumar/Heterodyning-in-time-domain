#!/usr/bin/env python
# coding: utf-8
import bilby
import sys
import numpy as np
from scipy.linalg import toeplitz, inv
import dill
from scipy.linalg import solve_toeplitz
import scipy.signal as sig
from pycbc.detector import Detector
from cepstral_x import x_and_y_checked, condition_psd

"""
This script computes vectors x and y, required to compute the inverse of Toeplitz covariance matrix using Gohberg-Semencul method (See https://arxiv.org/pdf/2601.11239). These vectors (x and y) are passed into Time-domain Heterodyned likelihood classes, to compute the matrix vector product of form $C^{-1}h$ efficiently. For more information, see https://arxiv.org/pdf/2601.11239.

For long segments (32 s and up, e.g. BNS), x is computed from the PSD with FFTs (cepstral_x.py) instead of solve_toeplitz, whose cost grows as N^2. See the "method" option below.
"""

Detectors_list = {"L1":Detector("L1"),"H1":Detector("H1"), "V1":Detector("V1")}

def x_and_y_for_C_inv(acf):
    e1 = np.zeros(len(acf))
    e1[0] = 1
    x = solve_toeplitz((acf, acf), e1)
    y = x[::-1]
    return x,y

def compute_autocorrelation(d):
    """
    d : 1D array
        Input time-domain signal (strain data or noise).
    """
    n = len(d)
    rho = sig.correlate(d, d)
    rho = np.fft.ifftshift(rho)
    rho = rho[:n] / len(d)
    return rho

def acf_from_psd(psd_data,fs):
    delta_t = 1/fs
    rho = 0.5 * np.real(np.fft.irfft(a=psd_data,)) / (delta_t)
    return rho

x = {}
y = {}

sampling_frequency = 4096  # in Hz
duration = 2 # length of data segment in seconds
length = max(1024, 4 * duration)  # duration (s) of the PSD grid; the cepstral generator needs length >= 4 * duration

# How x is computed:
#   "toeplitz" : exact; solve_toeplitz on the ACF. Cost grows as N^2: 75 ms at 2 s, 20 s at 32 s, ~5 min at 128 s.
#   "cepstral" : from the PSD with FFTs (cepstral_x.py), ~0.1 s at any duration. Approximate (exact only for an
#                infinitely long segment), so every result is checked (no zeros outside the unit circle, GS residual
#                <= 1e-4) and replaced by the exact "toeplitz" result if a check fails.
#   "auto"     : "toeplitz" below cepstral_min_duration, where it is fast and exact; "cepstral" from there on.
method = "auto"
cepstral_min_duration = 32  # seconds

# Optional PSD files, e.g. {"H1": "H1_GW170817_ligo_psd.txt"}; detectors not listed use bilby's design curve.
# A PSD file is conditioned with condition_psd: cubic spline in ln S, constant below f_min (no jump), and a running
# mean of ln S over smooth_hz. bilby's linear interpolation and the max-fill below 20 Hz break the cepstral generator
# on real PSDs. The smoothing broadens lines; smooth_hz = None keeps them, but then the cepstral generator is only
# reliable from ~512 s (the fallback still gives the exact answer). Use the same f_min and smooth_hz in
# Noise.noise_realisation_from_conditioned_psd, so the injected noise and the likelihood share one noise model.
psd_files = {}
f_min = 20.0
smooth_hz = 0.25

if method not in ("auto", "toeplitz", "cepstral"):
    raise ValueError(f'method must be "auto", "toeplitz" or "cepstral", not {method!r}')
N = duration * sampling_frequency
use_cepstral = method == "cepstral" or (method == "auto" and duration >= cepstral_min_duration)

for k in Detectors_list.keys():
    ifo = bilby.gw.detector.get_empty_interferometer(k)
    ifo.minimum_frequency = 0
    print(ifo)

    ifo.set_strain_data_from_power_spectral_density(
        sampling_frequency=sampling_frequency,
        duration=length
    )

    time_series = ifo.time_array
    noise_series = ifo.strain_data.time_domain_strain
    freq = ifo.frequency_array
    if k in psd_files:
        f_file, S_file = np.loadtxt(psd_files[k], unpack=True)
        psd = condition_psd(f_file, S_file, freq, fmin=f_min, smooth_hz=smooth_hz)
    else:
        psd = ifo.power_spectral_density_array
        idx = np.where(freq<20)[0]
        # idx = np.where(psd==np.inf)[0]
        psd[idx] = 0
        psd[idx] = np.max(psd)
    if use_cepstral:
        x[k], y[k], info = x_and_y_checked(psd, sampling_frequency, N)
        print(f"{k}: x from {info['method']} (cepstral check: GS residual {info['residual']:.1e}, "
              f"zeros outside unit circle {info['zeros']})")
    else:
        ACF = acf_from_psd(psd, fs=4096)
        x[k], y[k] = x_and_y_for_C_inv(ACF[0:duration*sampling_frequency])

Inv_cov_Noise = {"x":x, "y":y}
with open("x_and_y_" + str(duration) + "_sec.pkl", "wb") as f:
    dill.dump(Inv_cov_Noise, f)
