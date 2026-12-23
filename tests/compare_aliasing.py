#!/usr/bin/env python
# coding: utf-8
"""
Compares ways to deal with templates that are aliased near the merger (see Relative_binning_class/Aliasing.py), for one
detector with the design sensitivity of LIGO up to 2048 Hz, 16 s of data at 4096 Hz and a signal-to-noise ratio of 32:

none      the waveform at the times of the data, as it is
gate      the same, with the gate of the likelihood classes
taper     no gate, but each template goes smoothly to zero while its frequency rises from 1200 to 1900 Hz
low-pass  the waveform at 32 times the sampling frequency, low-passed and then sampled. This is the signal in real data, and the
          reference for the others. Relative binning would need bins of less than one sample for it.

For each total mass (mass ratio 0.8, no spin) it prints the rms of the oscillation of ln L with the arrival time, the part of
the squared signal-to-noise ratio that is lost, and the statistical errors (over those of low-pass) and biases (over the errors)
of the chirp mass, mass ratio, spin and arrival time, from the Fisher matrix. The data have no noise.

    python tests/compare_aliasing.py [--processes 6] [--plot FILE]      (about 1 minute)
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("NUMBA_USE_PARALLEL", "0")
import numpy as np
from scipy.signal import fftconvolve, firwin

from comparison_tools import CLASS_DIRECTORY, inverse_covariance

sys.path.insert(0, CLASS_DIRECTORY)
from Aliasing import get_aliased_interval
from bilby.gw.conversion import component_masses_to_chirp_mass
from Gating import GatedInverseCovariance, get_gated_slices
from GS_product import GohbergSemenculProduct
from Waveform_backends import get_waveform_backend

FS, DURATION, SNR, OVERSAMPLING = 4096, 16, 32, 32
TIME = (np.arange(DURATION * FS) - DURATION * FS + 200.37) / FS
FMIN, FREF = 15.0, 20.0
MASSES = (2, 2.4, 2.8, 3.4, 4, 5, 6, 7, 8, 8.5, 9, 9.5, 10, 11, 12, 14, 17, 20)
SHIFTS = np.arange(-12, 13) * 4e-5
FINE_SHIFTS = np.arange(-48, 49) * 1e-5
KEYS = ("chirp_mass", "mass_ratio", "chi", "time", "phase", "log_distance")
METHODS = ("none", "gate", "taper", "low-pass")
BACKEND = get_waveform_backend("phenomxpy")


def strain(p, times, shift=0.0):
    """Signal in a detector with fixed antenna patterns."""
    h = BACKEND.strain(p, times - shift, FMIN, FREF, 1 / FS)
    return 0.8 * h.real - 0.3 * h.imag


def tapered(p, shift=0.0, start=1200.0, end=1900.0):
    model = BACKEND._get_model(p, FMIN, FREF)
    M = (model.pWF.total_mass) * 4.925490947641267e-6
    frequency = np.abs(model.pPhase.imr_omega((TIME - shift) / M)) / (2 * np.pi * M)
    u = np.clip((end - frequency) / (end - start), 0, 1)
    return strain(p, TIME, shift) * u**3 * (10 - 15 * u + 6 * u**2)


def low_passed(p, shift=0.0, before=0.5):
    """Only the last part is low-passed, since the filter does not change the signal earlier."""
    half = 20 * OVERSAMPLING
    taps = firwin(2 * half + 1, 0.9 / OVERSAMPLING, window=("kaiser", 9.0))
    first = np.searchsorted(TIME, -before)
    fine = TIME[first] + np.arange(-half, (len(TIME) - first - 1) * OVERSAMPLING + half + 1) / (FS * OVERSAMPLING)
    h = strain(p, TIME, shift)
    h[first:] = fftconvolve(strain(p, fine, shift), taps, mode="valid")[::OVERSAMPLING]
    return h


def move(p, key, step):
    p, shift = dict(p), 0.0
    if key == "chi":
        p["chi_1"] += step
        p["chi_2"] += step
    elif key == "time":
        shift = step
    elif key == "log_distance":
        p["luminosity_distance"] *= np.exp(step)
    else:
        p[key] += step
    return p, shift


def errors_and_bias(template, covariance, p, data):
    """Statistical errors, and the shift of the maximum of ln L for these data in units of the errors."""
    derivatives = []
    for key in KEYS:
        step = 1e-6
        for _ in range(3):
            up, down = (template(*move(p, key, sign * step)) for sign in (1, -1))
            derivative = (up - down) / (2 * step)
            step = min(0.05 / np.sqrt(covariance.h_C_inv_h(derivative)), 0.02)
        derivatives.append(derivative)
    derivatives = np.array(derivatives).T
    C_inv_derivatives = covariance.C_inv_times(derivatives)
    inverse = np.linalg.inv(derivatives.T @ C_inv_derivatives)
    errors = np.sqrt(np.diag(inverse))
    return errors, inverse @ (C_inv_derivatives.T @ (data - template(p))) / errors


def ln_likelihoods(template, covariance, p, data, shifts):
    C_inv_data, values = covariance.C_inv_times(data), []
    for shift in shifts:
        h = template(p, shift)
        values.append(C_inv_data @ h - 0.5 * covariance.h_C_inv_h(h))
    return np.array(values)


def ripple(values):
    x = SHIFTS / SHIFTS[-1]
    return np.std(values - np.polyval(np.polyfit(x, values, 10), x))


def study(total_mass, mass_ratio=0.8, with_curves=False):
    """Results of each method, with the columns ripple, lost fraction, 6 errors and 6 biases. Also ln L if with_curves."""
    x, y = inverse_covariance(DURATION, ["L1"])
    full = GohbergSemenculProduct(x["L1"], y["L1"])
    p = dict(
        chirp_mass=component_masses_to_chirp_mass(total_mass / (1 + mass_ratio), total_mass * mass_ratio / (1 + mass_ratio)),
        mass_ratio=mass_ratio, chi_1=0.0, chi_2=0.0, luminosity_distance=40.0, theta_jn=2.55, phase=0.4,
    )
    p["luminosity_distance"] *= np.sqrt(full.h_C_inv_h(low_passed(p))) / SNR
    interval = get_aliased_interval(lambda times: BACKEND.strain(p, times, FMIN, FREF, 1 / FS), FS)
    gated = GatedInverseCovariance(full, get_gated_slices(TIME, [interval])) if interval else full
    as_it_is = lambda p, shift=0.0: strain(p, TIME, shift)
    methods = dict(zip(METHODS, ((as_it_is, full), (as_it_is, gated), (tapered, full), (low_passed, full))))
    data, reference, rows, curves = low_passed(p), None, [], []
    for name in reversed(METHODS):
        template, covariance = methods[name]
        errors, bias = errors_and_bias(template, covariance, p, data)
        reference = errors if reference is None else reference
        # An injection with the same code, as in the examples: the aliasing is then also in the data
        injection = data if name == "low-pass" else template(p)
        oscillation = ripple(ln_likelihoods(template, covariance, p, injection, SHIFTS))
        lost = 1 - covariance.h_C_inv_h(template(p)) / full.h_C_inv_h(data)
        rows.append([oscillation, lost, *(errors / reference), *bias])
        if with_curves:
            curves.append(ln_likelihoods(template, covariance, p, injection, FINE_SHIFTS))
    return interval, np.array(rows[::-1]), np.array(curves[::-1])


def plot(path, masses, results, curves):
    import matplotlib.pyplot as plt

    plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "GW170817", "aas.mplstyle"))
    colours = dict(zip(METHODS, ("#eb6834", "#2a78d6", "#1baf7a", "#0b0b0b")))
    markers = dict(zip(METHODS, "osD^"))
    labels = {"none": "no fix", "gate": "gate", "taper": "taper", "low-pass": "low-passed template"}
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), layout="constrained")
    for name, curve in zip(METHODS, curves):
        if name in ("none", "gate", "low-pass"):
            style = dict(color=colours[name], ls="--" if name == "low-pass" else "-", zorder=1 if name == "none" else 2)
            axes[0].plot(1e3 * FINE_SHIFTS, curve - curve[len(curve) // 2], label=labels[name], **style)
    axes[0].set(xlabel=r"$t_c - t_\mathrm{true}$ [ms]", ylabel=r"$\ln\mathcal{L} - \ln\mathcal{L}(t_\mathrm{true})$", xlim=(-0.48, 0.48))
    for i, name in enumerate(METHODS):
        style = dict(color=colours[name], marker=markers[name], label=labels[name])
        axes[1].semilogy(masses, results[:, i, 0], **style)
        if name != "low-pass":
            axes[2].plot(masses, np.abs(results[:, i, 8:12]).max(axis=1), **style)
    axes[1].set(xlabel=r"total mass [$M_\odot$]", ylabel=r"rms oscillation of $\ln\mathcal{L}$")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside upper center", ncols=4)
    axes[2].set(xlabel=r"total mass [$M_\odot$]", ylabel=r"largest bias [$\sigma$]", ylim=(0, None))
    for ax, letter in zip(axes, "abc"):
        ax.set_title(f"({letter})", loc="left", fontsize=8)
    fig.savefig(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processes", type=int, default=6)
    parser.add_argument("--plot", help="file for a figure of ln L for a total mass of 2.8, the oscillation and the bias")
    arguments = parser.parse_args()
    inverse_covariance(DURATION, ["L1"])  # once, before the processes are forked
    import multiprocessing

    with ProcessPoolExecutor(arguments.processes, mp_context=multiprocessing.get_context("fork")) as pool:
        results = list(pool.map(study, MASSES, [0.8] * len(MASSES), [M == 2.8 for M in MASSES]))
    print("errors over those of low-pass and biases over the errors: chirp mass, mass ratio, spin, arrival time")
    for M, (interval, rows, _) in zip(MASSES, results):
        print(f"M = {M:g}: " + (f"gate from {1e3 * interval[0]:.2f} to {1e3 * interval[1]:.2f} ms" if interval else "no gate"))
        for name, row in zip(METHODS, rows):
            errors, bias = (" ".join(f"{v:{f}}" for v in values) for values, f in ((row[2:6], "5.2f"), (row[8:12], "+6.3f")))
            print(f"    {name:8s} oscillation {row[0]:.4f}  lost {100 * row[1]:+.3f}%  errors {errors}  biases {bias}")
    if arguments.plot:
        plot(arguments.plot, MASSES, np.array([rows for _, rows, _ in results]), next(c for M, (_, _, c) in zip(MASSES, results) if M == 2.8))
