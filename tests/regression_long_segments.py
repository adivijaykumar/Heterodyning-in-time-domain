#!/usr/bin/env python
# coding: utf-8
"""
Compares the cepstral x with the exact solve_toeplitz x, up to 128 s.

    python tests/regression_long_segments.py solve FOLDER PSD SECONDS [SECONDS ...]    exact x, saved in FOLDER
    python tests/regression_long_segments.py compare FOLDER                           all saved cases

"compare" also solves for the exact x with FFTs, by preconditioned conjugate gradients, and checks that this agrees with the
saved solve_toeplitz results. Lengths without a saved result use the FFT result, or solve_toeplitz up to 8 s.

PSD is one of design_H1, design_V1, GW170817_H1, GW190425_L1. An exact solve takes about 20 s for 32 s, and 16 times
longer for each factor of 4 in length. Needs bilby.
"""
import glob
import json
import os
import re
import sys
import time
import numpy as np
from scipy.linalg import matmul_toeplitz
from reference import FS, GW170817, GW190425, acf_from_psd, design_psd, exact_x, file_psd
from cepstral_x import GS_RESIDUAL_TOL, gs_residual, x_and_y_from_psd_cepstrum, zeros_outside_unit_circle
from GS_product import GohbergSemenculProduct

PSDS = {
    "design_H1": lambda: design_psd("H1"),
    "design_V1": lambda: design_psd("V1"),
    "GW170817_H1": lambda: file_psd(GW170817),
    "GW190425_L1": lambda: file_psd(GW190425),
}


def chirp(N, chirp_mass, end, f_low=20.0):
    """Newtonian chirp that merges `end` seconds before the end of the segment, with a 0.1 s taper at its start."""
    t = np.arange(N) / FS
    M = chirp_mass * 4.925490947e-6
    tau = np.clip(t[-1] - end - t, 1e-6, None)
    f = (5 / (256 * tau)) ** (3 / 8) * M ** (-5 / 8) / np.pi
    on = (f > f_low) & (f < 1000) & (t < t[-1] - end)
    h = np.where(on, f ** (2 / 3) * np.cos(-2 * (tau / (5 * M)) ** (5 / 8)), 0.0)
    if on.any():
        first = np.argmax(on)
        n = min(int(0.1 * FS), N - first)
        h[first:first + n] *= 0.5 * (1 - np.cos(np.pi * np.arange(n) / n))
    return h


def burst(N, t0, f0, width=0.05):
    t = np.arange(N) / FS
    return np.exp(-0.5 * ((t - t0) / width) ** 2) * np.cos(2 * np.pi * f0 * (t - t0))


def signals(N):
    """Signals in the bulk of the segment and at its two edges."""
    T = N / FS
    out = {f"chirp, Mc = {m}, merger {e} s before the end": chirp(N, m, e)
           for m, e in ((1.2, 0.1), (1.2, 0.5), (1.4, 0.0), (10.0, 0.5), (28.0, 0.5), (28.0, T / 2))}
    for f0 in (25.0, 60.0, 200.0):
        out[f"burst at {f0:g} Hz, first sample"] = burst(N, 0.0, f0)
        out[f"burst at {f0:g} Hz, last sample"] = burst(N, (N - 1) / FS, f0)
        out[f"burst at {f0:g} Hz, middle"] = burst(N, T / 2, f0)
    return {k: v for k, v in out.items() if np.any(v)}


def delta_lnL(exact, approximate, psd, N, seed=0, snr=20.0):
    """|change of ln L = <d|h> - <h|h>/2| at d = h + noise, for each signal scaled to the given SNR."""
    L = 2 * (len(psd) - 1)
    white = np.fft.rfft(np.random.default_rng(seed).standard_normal(L))
    noise = np.fft.irfft(white * np.sqrt(0.5 * FS * psd), n=L)[:N]
    noise_exact, noise_approximate = exact.C_inv_times(noise), approximate.C_inv_times(noise)
    out = {}
    for name, h in signals(N).items():
        h = h * snr / np.sqrt(exact.h_C_inv_h(h))
        change = (approximate.h_C_inv_h(h) - exact.h_C_inv_h(h)) / 2 + np.dot(noise_approximate - noise_exact, h)
        out[name] = abs(change)
    return out


def exact_x_fft(acf, start, steps=60, tol=1e-14):
    """
    Solves T x = e_0 by conjugate gradients with FFT products, starting from and preconditioned by the cepstral x. If the
    cepstral x is poor (short segments), the preconditioner is not positive definite and this can stop early. So check
    gs_residual(acf, x) of the result: it is about 1e-14 after convergence.
    """
    N = len(start)
    preconditioner = GohbergSemenculProduct(start, start[::-1])
    T = lambda v: matmul_toeplitz((acf[:N], acf[:N]), v)
    e0 = np.zeros(N)
    e0[0] = 1.0
    x, best = start.copy(), (np.inf, start)
    for _ in range(3):  # restarts remove the drift of the recursive residual
        r = e0 - T(x)
        z = preconditioner.C_inv_times(r)
        p, rz = z, r @ z
        for _ in range(steps):
            if not rz > 0:
                break
            Tp = T(p)
            step = rz / (p @ Tp)
            x, r = x + step * p, r - step * Tp
            z = preconditioner.C_inv_times(r)
            rz, previous = r @ z, rz
            p = z + rz / previous * p
            if np.max(np.abs(r)) < tol:
                break
        true = np.max(np.abs(e0 - T(x)))
        if true < best[0]:
            best = (true, x)
    return best[1]


def solve(folder, name, durations):
    os.makedirs(folder, exist_ok=True)
    acf = acf_from_psd(PSDS[name]())
    for T in durations:
        start = time.perf_counter()
        x = exact_x(acf, T * FS)
        seconds = time.perf_counter() - start
        np.savez(os.path.join(folder, f"{name}_{T}.npz"), x=x, seconds=seconds)
        print(f"{name} {T} s: exact solve took {seconds:.1f} s, residual {gs_residual(acf, x):.1e}", flush=True)


def compare(folder):
    rows, failed = [], 0
    print(f"{'PSD':12s} {'T (s)':>5s} {'residual':>9s} {'zeros':>5s} {'accepted':>8s} {'x error':>8s} {'max |dlnL|':>10s} {'FFT-direct':>10s}  worst signal")
    for name in PSDS:
        psd = PSDS[name]()
        acf = acf_from_psd(psd)
        files = {int(re.search(r"_(\d+)\.npz$", f).group(1)): f for f in glob.glob(os.path.join(folder, name + "_*.npz"))}
        for T in (1, 2, 4, 8, 16, 32, 64, 128):
            N = T * FS
            xc, yc = x_and_y_from_psd_cepstrum(psd, FS, N)
            zeros = zeros_outside_unit_circle(xc)
            x_fft = exact_x_fft(acf, xc) if zeros == 0 else None  # the preconditioner must be positive definite
            if T in files:
                saved = np.load(files[T])
                x, seconds, solver = saved["x"], float(saved["seconds"]), "direct"
            elif T <= 8:
                x, seconds, solver = exact_x(acf, N), None, "direct"
            elif zeros == 0:
                x, seconds, solver = x_fft, None, "fft"
            else:
                continue
            converged = x_fft is not None and gs_residual(acf, x_fft) < 1e-10
            difference = float(np.max(np.abs(x_fft - x)) / np.max(np.abs(x))) if solver == "direct" and converged else None
            row = dict(psd=name, T=T, residual=gs_residual(acf, xc), zeros=zeros, solver=solver, fft_minus_direct=difference,
                       exact_residual=gs_residual(acf, x), x_error=np.max(np.abs(xc - x)) / np.max(np.abs(x)),
                       exact_seconds=seconds)
            row["accepted"] = bool(row["zeros"] == 0 and row["residual"] <= GS_RESIDUAL_TOL)
            row["dlnL"] = delta_lnL(GohbergSemenculProduct(x, x[::-1]), GohbergSemenculProduct(xc, yc), psd, N)
            worst = max(row["dlnL"], key=row["dlnL"].get)
            row["max_dlnL"] = row["dlnL"][worst]
            failed += ((row["accepted"] and row["max_dlnL"] > 1e-2) + (difference is not None and difference > 1e-9)
                       + (solver == "fft" and not converged))
            rows.append(row)
            print(f"{name:12s} {T:5d} {row['residual']:9.1e} {row['zeros']:5d} {str(row['accepted']):>8s} {row['x_error']:8.1e} "
                  f"{row['max_dlnL']:10.1e} {'-' if difference is None else format(difference, '.0e'):>10s}  {worst} ({solver})", flush=True)
    json.dump(rows, open(os.path.join(folder, "long_segments.json"), "w"), indent=1)
    print(f"{failed} accepted cases with |dlnL| > 1e-2, or disagreement of the two exact solvers above 1e-9 where both converged")
    return failed


if __name__ == "__main__":
    if sys.argv[1] == "solve":
        solve(sys.argv[2], sys.argv[3], [int(T) for T in sys.argv[4:]])
    else:
        sys.exit(compare(sys.argv[2]))
