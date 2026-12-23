#!/usr/bin/env python
# coding: utf-8
"""
Tests the acceptance test of cepstral_x.x_and_y_checked on many random PSDs: does an accepted x always give a small
change of ln L compared with the exact x?

    python tests/regression_acceptance.py [number of PSDs] [seed] [output.json] [log2 of the shortest N] [of the longest N]

Each PSD is a smooth broken power law with a random dynamic range, plus random narrow lines, jumps or notches. The segment
length N is random too, so that good and bad cases both occur. Two measures of the change are used, for signals of SNR 20:
  sampled : largest |d ln L| over chirps and bursts in the bulk and at both edges, in one noise realisation
  bound   : half of 20^2 times the largest |relative change of <h|h>| over ALL signals h, i.e. the largest generalised
            eigenvalue of (C_cepstral^-1 - C_exact^-1, C_exact^-1), from a Lanczos iteration.
The largest |d ln L| that counts as small is 0.1. Needs only numpy and scipy, and about a minute for 150 PSDs at the default
lengths of 256 to 10000 samples; different seeds can run at the same time. Above 50000 samples solve_toeplitz is slow, so there the exact x of accepted PSDs
comes from the FFT solver of regression_long_segments.py, which agrees with solve_toeplitz to 2e-14, and rejected PSDs are
only counted. N = 2^17 (32 s) then takes a few seconds per PSD.
"""
import json
import sys
import numpy as np
from scipy.linalg import eigh_tridiagonal, matmul_toeplitz
from scipy.ndimage import gaussian_filter1d
from reference import acf_from_psd, exact_x
from cepstral_x import GS_RESIDUAL_TOL, gs_residual, x_and_y_checked, x_and_y_from_psd_cepstrum, zeros_outside_unit_circle
from GS_product import GohbergSemenculProduct
from regression_long_segments import exact_x_fft

SNR = 20.0
FS = 4096
KINDS = ("smooth", "lines", "jump", "notch", "lines and jump", "rough")


def random_psd(rng, kind, L):
    f = np.arange(L // 2 + 1) * FS / L
    g = np.maximum(f, 1.0)
    knee, slope = 10 ** rng.uniform(1.3, 2.3), rng.uniform(1, 8)
    lnS = np.log(1 + (knee / np.maximum(g, rng.uniform(5, 25))) ** slope + (g / 10 ** rng.uniform(2.3, 3)) ** 2)
    if "lines" in kind:
        for _ in range(rng.integers(1, 12)):
            width = 10 ** rng.uniform(-1.5, 1)
            lnS += rng.uniform(1, 12) / (1 + ((f - rng.uniform(20, 1500)) / width) ** 2)
    if "jump" in kind:
        lnS += rng.uniform(-8, 8) * (f < rng.uniform(10, 1000))
    if kind == "notch":
        f0, width = rng.uniform(20, 1500), 10 ** rng.uniform(-1, 1)
        lnS -= rng.uniform(1, 10) * np.exp(-0.5 * ((f - f0) / width) ** 2)
    if kind == "rough":
        lnS += 10 ** rng.uniform(-2, 0) * gaussian_filter1d(rng.normal(size=len(f)), 10 ** rng.uniform(0, 2)) * 10
    return 1e-46 * np.exp(lnS)


def signals(N):
    t = np.arange(N) / FS
    T = N / FS
    for f0 in (15.0, 40.0, 150.0, 600.0):
        for t0 in (0.0, 0.02 * T, T / 2, 0.98 * T, (N - 1) / FS):
            for width in (3 / FS, 0.02 * T, 0.2 * T):
                yield np.exp(-0.5 * ((t - t0) / width) ** 2) * np.cos(2 * np.pi * f0 * (t - t0))
    for tc in (T, 0.9 * T, 0.5 * T):
        tau = np.maximum(tc - t, 1e-4)
        yield np.where(t < tc, tau ** -0.25 * np.cos(2 * np.pi * 60 * tau ** 0.625), 0.0)
    for i in (0, 1, N // 2, N - 2, N - 1):
        yield np.eye(1, N, i)[0]


def sampled_change(exact, approximate, psd, N, rng):
    L = 2 * (len(psd) - 1)
    noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(L)) * np.sqrt(0.5 * FS * psd), n=L)[:N]
    dn = approximate.C_inv_times(noise) - exact.C_inv_times(noise)
    worst = 0.0
    for h in signals(N):
        h = h * SNR / np.sqrt(exact.h_C_inv_h(h))
        worst = max(worst, abs((approximate.h_C_inv_h(h) - exact.h_C_inv_h(h)) / 2 + np.dot(dn, h)))
    return worst


def largest_relative_change(exact, approximate, acf, N, rng, steps=40):
    """max over h of |h^T (A - B) h| / h^T B h with B = C^-1: Lanczos for C (A - B) in the inner product of B."""
    C = lambda v: matmul_toeplitz((acf[:N], acf[:N]), v)
    v = rng.normal(size=N)
    B_v = exact.C_inv_times(v)
    norm = np.sqrt(v @ B_v)
    v, B_v = v / norm, B_v / norm
    basis, duals, alpha, beta = [v], [B_v], [], []
    for _ in range(min(steps, N)):
        r = approximate.C_inv_times(basis[-1]) - duals[-1]  # B times the operator applied to v
        alpha.append(basis[-1] @ r)
        for _ in range(2):  # full reorthogonalisation
            for b, d in zip(basis, duals):
                r = r - d * (b @ r)
        w = C(r)
        norm = np.sqrt(max(w @ r, 0))
        if norm < 1e-14 * max(np.max(np.abs(alpha)), 1e-300):
            break
        beta.append(norm)
        basis.append(w / norm)
        duals.append(r / norm)
    return np.max(np.abs(eigh_tridiagonal(np.array(alpha), np.array(beta[:len(alpha) - 1]), eigvals_only=True)))


def run(n_psd=150, seed=0, output=None, shortest=8, longest=13.3):
    rows = []
    for i in range(int(n_psd)):
        rng = np.random.default_rng([int(seed), i])
        kind = KINDS[i % len(KINDS)]
        N = int(2 ** rng.uniform(float(shortest), float(longest)))
        psd = random_psd(rng, kind, 2 ** max(17, int(np.ceil(np.log2(4 * N)))))
        acf = acf_from_psd(psd)
        if N > 50000:
            x = x_and_y_from_psd_cepstrum(psd, FS, N)[0]
            info = {"residual": gs_residual(acf, x), "zeros": zeros_outside_unit_circle(x)}
            if info["zeros"] != 0 or not info["residual"] <= GS_RESIDUAL_TOL:
                rows.append(dict(kind=kind, N=N, accepted=False, residual=float(info["residual"]), zeros=info["zeros"],
                                 dynamic_range=float(psd.max() / psd.min()), sampled=None))
                continue
            x, y, info = x_and_y_checked(psd, FS, N)
            assert info["method"] == "cepstral"
            xe = exact_x_fft(acf, x)
            assert gs_residual(acf, xe) < 1e-10, "the FFT solver did not converge"
        else:
            x, y, info = x_and_y_checked(psd, FS, N)
            xe = exact_x(acf, N)
        row = dict(kind=kind, N=N, accepted=info["method"] == "cepstral", residual=float(info["residual"]), zeros=info["zeros"],
                   dynamic_range=float(psd.max() / psd.min()), exact_residual=float(gs_residual(acf, xe)))
        exact = GohbergSemenculProduct(xe, xe[::-1])
        xc, yc = x_and_y_from_psd_cepstrum(psd, FS, N)
        cepstral = GohbergSemenculProduct(xc, yc)
        row["sampled"] = float(sampled_change(exact, cepstral, psd, N, rng))
        row["bound"] = float(0.5 * SNR ** 2 * largest_relative_change(exact, cepstral, acf, N, rng))
        if not row["accepted"]:  # the fallback must be the exact x
            row["fallback_error"] = float(np.max(np.abs(x - xe)) / np.max(np.abs(xe)))
        rows.append(row)
    accepted = [r for r in rows if r["accepted"]]
    print(f"{len(rows)} PSDs, {len(accepted)} accepted, {len(rows) - len(accepted)} replaced by the exact x "
          f"(largest error of these {max([r['fallback_error'] for r in rows if 'fallback_error' in r], default=0):.0e})")
    print(f"{'kind':16s} {'PSDs':>5s} {'accepted':>8s} {'max sampled |dlnL|':>19s} {'max bound':>10s}")
    for kind in KINDS:
        some = [r for r in accepted if r["kind"] == kind]
        print(f"{kind:16s} {sum(r['kind'] == kind for r in rows):5d} {len(some):8d} {max([r['sampled'] for r in some], default=0):19.1e} "
              f"{max([r['bound'] for r in some], default=0):10.1e}")
    for r in sorted(accepted, key=lambda r: -r["sampled"])[:5]:
        print("   worst accepted:", {k: (f"{v:.2g}" if isinstance(v, float) else v) for k, v in r.items()})
    if output:
        json.dump(rows, open(output, "w"))
    # rounding of the ACF changes the exact x by up to about machine precision times the dynamic range of the PSD
    wrong = [r for r in rows if r.get("fallback_error", 0) > 10 * np.finfo(float).eps * r["dynamic_range"]]
    large = [r for r in accepted if r["sampled"] > 0.1]
    for limit in (1.4e-3, 1e-2, 0.1, 1.0):
        print(f"   accepted PSDs above {limit:g}: sampled {sum(r['sampled'] > limit for r in accepted)}, bound {sum(r['bound'] > limit for r in accepted)}")
    print(f"{len(large)} accepted PSDs with sampled |dlnL| > 0.1, {len(wrong)} wrong fallbacks (threshold on the residual: {GS_RESIDUAL_TOL:g})")
    return len(large) + len(wrong)


if __name__ == "__main__":
    sys.exit(bool(run(*sys.argv[1:])))
