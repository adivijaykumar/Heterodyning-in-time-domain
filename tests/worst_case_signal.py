#!/usr/bin/env python
# coding: utf-8
"""
Largest |d ln L| over ALL signals of SNR 20 when the cepstral x replaces the exact x, for the detector PSDs that
x_and_y_checked accepts, and what the worst signal looks like. Reported, not a pass or fail: the worst signal is a line-like
oscillation at the frequency of a narrow spectral line, not a binary. For binaries see regression_long_segments.py.

    python tests/worst_case_signal.py SECONDS[,SECONDS...] [PSD ...]        e.g. 32,64 design_H1

Takes about 10 s per PSD at 32 s and a minute at 128 s. Needs bilby.
"""
import sys
import numpy as np
from scipy.linalg import eigh_tridiagonal, matmul_toeplitz
from reference import FS, PSDS_V1, acf_from_psd, file_psd
import regression_long_segments as rl
from GS_product import GohbergSemenculProduct as G

psds = dict(rl.PSDS)
psds["GW170817_V1"] = lambda: file_psd(PSDS_V1)


def worst_signal(exact, approx, acf, N, steps=60):
    """The Lanczos iteration of regression_acceptance.largest_relative_change, which also returns the signal."""
    v = np.random.default_rng(1).normal(size=N)
    B = exact.C_inv_times(v)
    n = np.sqrt(v @ B)
    V, D, al, be = [v / n], [B / n], [], []
    for _ in range(steps):
        r = approx.C_inv_times(V[-1]) - D[-1]
        al.append(V[-1] @ r)
        for _ in range(2):
            for b, d in zip(V, D):
                r = r - d * (b @ r)
        w = matmul_toeplitz((acf[:N], acf[:N]), r)
        n = np.sqrt(max(w @ r, 0))
        if n < 1e-14 * max(np.max(np.abs(al)), 1e-300):
            break
        be.append(n)
        V.append(w / n)
        D.append(r / n)
    e, U = eigh_tridiagonal(np.array(al), np.array(be[:len(al) - 1]))
    k = np.argmax(np.abs(e))
    return 200 * abs(e[k]), sum(u * v for u, v in zip(U[:, k], V))


for name in sys.argv[2:] or psds:
    psd = psds[name]()
    acf = acf_from_psd(psd)
    for T in [int(t) for t in sys.argv[1].split(",")]:
        N = T * FS
        xc, yc = rl.x_and_y_from_psd_cepstrum(psd, FS, N)
        res = rl.gs_residual(acf, xc)
        if rl.zeros_outside_unit_circle(xc) or res > 1e-4:
            print(f"{name} {T} s: rejected, exact x used", flush=True)
            continue
        x = rl.exact_x_fft(acf, xc)
        assert rl.gs_residual(acf, x) < 1e-10
        b, h = worst_signal(G(x, x[::-1]), G(xc, yc), acf, N)
        c, F, fr = np.cumsum(h ** 2) / np.sum(h ** 2), np.abs(np.fft.rfft(h)) ** 2, np.fft.rfftfreq(N, 1 / FS)
        print(f"{name} {T} s: residual {res:.1e}, worst |dlnL| {b:.2g}; signal peaks at {fr[np.argmax(F)]:.1f} Hz, "
              f"{100 * F[fr < 20].sum() / F.sum():.0f}% of its power is below 20 Hz, 90% lies between {np.searchsorted(c, .05) / FS:.2f} and {np.searchsorted(c, .95) / FS:.2f} s", flush=True)
