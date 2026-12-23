#!/usr/bin/env python
# coding: utf-8
"""
What happens with several gates. GW170817-like signal in the Livingston noise of August 2017, 128 s at 4096 Hz, unless
noted. With Q = C^-1, u = (Q h)_G and gates G_a, the squared SNR lost to the gates is u^T Q_GG^-1 u.

coupling   two gates against their separation: the exact loss against the sum over the gates
island     what the data kept between two gates are worth
chirp      loss and parameter errors against the position, width and number of gates
cost       cost of Q_GG^-1 against the number of gated samples, and an iterative solution for many gates
segments   errors if the segments between gates are treated as independent
modes      profile of ln L over the chirp mass with gates: extra maxima
profiles   the same with the real data and 24 further gates

    python GW170817/several_gates.py NAME

Each part writes data/gates_NAME.npz, and plot_gates.py makes the figures.
"""
import os
import sys
import time as clock
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve_triangular, svdvals

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "Relative_binning_class")]
import analysis as A
import noise
from Gating import GatedInverseCovariance, get_block_of_inverse, get_gated_slices
from GS_product import GohbergSemenculProduct

FS, N = A.FS, A.DURATION * A.FS
TIME = A.get_time()


def product_of(detector="L1", f_max=400.0):
    return GohbergSemenculProduct(*noise.get_noise_model(detector, N, f_max=f_max))


def merger_time(detector="L1"):
    from pycbc.detector import Detector

    delay = Detector(detector).time_delay_from_earth_center(A.RA, A.DEC, A.REFERENCE_TIME)
    return delay + A.FIDUCIAL["geocent_time"] - A.REFERENCE_TIME


def frequency(tau, chirp_mass=1.1974):
    """Frequency at time tau before merger, leading order."""
    return (5 / (256 * tau)) ** 0.375 * (chirp_mass * 4.925490947e-6) ** -0.625 / np.pi


def slices_of(gates, t_c):
    """Slices of gates given as (start, end) in time before merger, positive and with start > end."""
    return get_gated_slices(TIME, [(t_c - a, t_c - b) for a, b in gates])


def lost(product, slices, Q_D):
    """Lost inner products of the columns whose products with Q are Q_D."""
    G = np.concatenate([np.arange(s.start, s.stop) for s in slices])
    return Q_D[G].T @ cho_solve(cho_factor(get_block_of_inverse(product, slices)), Q_D[G])


def coupling():
    """
    Two gates of 0.2 s around 12 s before merger (about 54 Hz), against the kept time between them. For Livingston as it was,
    without its lines, and with an additional strong line at the frequency of the signal.
    """
    t_c, h, width, center = merger_time(), A.get_signal(A.FIDUCIAL, ["L1"])["L1"], 0.2, 12.0
    f = np.fft.rfftfreq(4 * N, 1 / FS)
    spectrum = noise.get_spectrum("L1", N, f_max=400.0)
    smooth = spectrum.copy()
    # Without lines: the median over 4 Hz, only above 20 Hz
    from scipy.ndimage import median_filter

    n = int(4 / f[1])
    rough = median_filter(np.log(spectrum[::64]), 2 * (n // 128) + 1)
    use = f > 20
    smooth[use] = np.exp(np.interp(f[use], f[::64], rough))
    line = smooth * (1 + 1e4 / (1 + ((f - frequency(center)) / 0.02) ** 2))
    gaps = np.geomspace(1 / FS, 20, 34)
    out = dict(gaps=gaps)
    for name, S in (("lines", spectrum), ("smooth", smooth), ("strong", line)):
        path = HERE / "data" / "cache" / f"x_coupling_{name}.npy"
        if not path.exists():
            np.save(path, noise.get_x(S, N)[0])
        x = np.load(path)
        product = GohbergSemenculProduct(x, x[::-1])
        Q_h = product.C_inv_times(h)
        rows = []
        for gap in gaps:
            gates = [(center + gap / 2 + width, center + gap / 2), (center - gap / 2, center - gap / 2 - width)]
            s = slices_of(gates, t_c)
            if len(s) == 1:
                rows.append([np.nan] * 4)
                continue
            Q_GG = get_block_of_inverse(product, s)
            n1 = s[0].stop - s[0].start
            u = np.concatenate([Q_h[a] for a in s])
            L1, L2 = np.linalg.cholesky(Q_GG[:n1, :n1]), np.linalg.cholesky(Q_GG[n1:, n1:])
            v1, v2 = solve_triangular(L1, u[:n1], lower=True), solve_triangular(L2, u[n1:], lower=True)
            K = solve_triangular(L2, solve_triangular(L1, Q_GG[:n1, n1:], lower=True).T, lower=True).T
            exact = u @ cho_solve(cho_factor(Q_GG), u)
            rows.append([exact, v1 @ v1 + v2 @ v2, -2 * v1 @ K @ v2, svdvals(K)[0]])
        rows = np.array(rows)
        out[name] = rows
        q = np.fft.irfft(1 / S)[: 40 * FS]
        out["q_" + name] = np.abs(q) / q[0]
        change = np.abs(rows[:, 0] / rows[:, 1] - 1)
        print(f"{name}: change of the loss by the coupling, and largest canonical correlation")
        for i in range(0, len(gaps), 3):
            print(f"   gap {gaps[i]:8.4f} s: {change[i]:.1e}  {rows[i, 3]:.3f}")
    np.savez(HERE / "data" / "gates_coupling.npz", **out)


def island():
    """
    Gain of the squared SNR from the data kept between two gates of 0.3 s, over the SNR^2 that the same time brings on
    average without gates, against the length of the kept stretch and at several frequencies of the signal.
    """
    t_c, h, product = merger_time(), A.get_signal(A.FIDUCIAL, ["L1"])["L1"], product_of()
    Q_h = product.C_inv_times(h)
    lengths, taus, width = np.geomspace(2 / FS, 1.0, 22), np.array([60.0, 12.0, 3.0, 1.0]), 0.3
    ratio = np.full((len(taus), len(lengths)), np.nan)
    for i, tau in enumerate(taus):
        # Average rate at which SNR^2 accumulates, from a wide gate and a wider one
        rate = lost(product, slices_of([(tau + 0.35, tau - 0.35)], t_c), Q_h[:, None]) - lost(product, slices_of([(tau + 0.15, tau - 0.15)], t_c), Q_h[:, None])
        rate = rate.item() / 0.4
        for j, length in enumerate(lengths):
            if tau - length / 2 - width < 0.05:
                continue
            apart = lost(product, slices_of([(tau + length / 2 + width, tau + length / 2), (tau - length / 2, tau - length / 2 - width)], t_c), Q_h[:, None]).item()
            merged = lost(product, slices_of([(tau + length / 2 + width, tau - length / 2 - width)], t_c), Q_h[:, None]).item()
            ratio[i, j] = (merged - apart) / (rate * length)
        print(f"tau {tau:g} s, f {frequency(tau):.0f} Hz: " + " ".join(f"{1e3 * l:.0f}ms:{r:.2f}" for l, r in zip(lengths[::3], ratio[i, ::3])))
    np.savez(HERE / "data" / "gates_island.npz", lengths=lengths, taus=taus, frequencies=frequency(taus), ratio=ratio)


def get_derivatives():
    """Signal in L1 and its derivatives with respect to ln A, phase, time, chirp mass and mass ratio."""
    path = HERE / "data" / "cache" / "derivatives.npy"
    if not path.exists():
        s = A.get_signal(A.FIDUCIAL, ["L1"])["L1"]
        columns = [s]
        for k, e in (("phase", 1e-3), ("geocent_time", 2 ** -17), ("chirp_mass", 1e-6), ("mass_ratio", 1e-3)):
            up, down = (A.get_signal(dict(A.FIDUCIAL, **{k: A.FIDUCIAL[k] + d}), ["L1"])["L1"] for d in (e, -e))
            columns.append((up - down) / (2 * e))
        np.save(path, np.array(columns).T)
    return np.load(path)


def errors(fisher):
    """Standard deviations, with the prior width of the mass ratio."""
    prior = np.zeros_like(fisher)
    prior[4, 4] = 0.25 ** -2
    return np.sqrt(np.diag(np.linalg.inv(fisher + prior)))


def chirp():
    t_c, product, D = merger_time(), product_of(), get_derivatives()
    Q_D = product.C_inv_times(D)
    # Without the last 3 ms, which are aliased (see analysis.merger_gates) and would add false information on the time
    end = (0.003, -0.06)
    total_fisher = D.T @ Q_D
    fisher = total_fisher - lost(product, slices_of([end], t_c), Q_D)
    rho2, reference = fisher[0, 0], errors(fisher)
    print(f"L1 alone: SNR {np.sqrt(rho2):.2f}, errors of ln A, phase, time [ms], chirp mass, mass ratio: {reference * [1, 1, 1e3, 1, 1]}")
    out = dict(reference=reference, rho2=rho2)

    # Position and width of one gate
    taus, widths = np.geomspace(0.03, 110, 45), np.array([0.05, 0.2, 0.8])
    loss, inflation = np.full((len(widths), len(taus)), np.nan), np.full((len(widths), len(taus), 5), np.nan)
    for i, width in enumerate(widths):
        for j, tau in enumerate(taus):
            if tau + width / 2 > 126 or tau - width / 2 < -0.04:
                continue
            change = lost(product, slices_of([(tau + width / 2, tau - width / 2), end], t_c), Q_D) - (total_fisher - fisher)
            loss[i, j], inflation[i, j] = change[0, 0] / rho2, errors(fisher - change) / reference
    out.update(taus=taus, widths=widths, loss=loss, inflation=inflation)
    # Loss without the coupling to the data around the gate: the SNR^2 in the band that the gate covers
    psd = noise.get_psd("L1", f := np.linspace(15, 500, 40000), f_max=400.0)
    cumulative = np.cumsum(f ** (-7 / 3) / psd)
    fraction = lambda tau: np.interp(frequency(np.maximum(tau, 1e-4)), f, cumulative / cumulative[-1])
    out["band"] = np.array([fraction(taus - w / 2) - fraction(taus + w / 2) for w in widths])
    for i, w in enumerate(widths):
        j = np.nanargmax(loss[i])
        print(f"width {w} s: largest loss {loss[i, j]:.4f} at {taus[j]:.2f} s ({frequency(taus[j]):.0f} Hz); time error up by {np.nanmax(inflation[i, :, 2]):.2f}, chirp mass by {np.nanmax(inflation[i, :, 3]):.3f}")

    # The same total time in 1 to 32 gates, spread evenly between 2 and 34 s before merger
    numbers, totals = np.array([1, 2, 4, 8, 16, 32]), np.array([0.4, 1.6])
    split_loss, split_inflation = np.empty((2, len(numbers))), np.empty((2, len(numbers), 5))
    band = np.empty((2, len(numbers)))
    for i, total in enumerate(totals):
        for j, n in enumerate(numbers):
            centers, w = 2 + (np.arange(n) + 0.5) * 32 / n, total / n
            gates = [(c + w / 2, c - w / 2) for c in centers]
            change = lost(product, slices_of(gates + [end], t_c), Q_D) - (total_fisher - fisher)
            split_loss[i, j], split_inflation[i, j] = change[0, 0] / rho2, errors(fisher - change) / reference
            band[i, j] = sum(fraction(b) - fraction(a) for a, b in gates)
        print(f"total {total} s in {numbers} gates: loss {np.round(split_loss[i], 4)}, band {np.round(band[i], 4)}, chirp-mass error {np.round(split_inflation[i, :, 3], 3)}")
    out.update(numbers=numbers, totals=totals, split_loss=split_loss, split_inflation=split_inflation, split_band=band)
    np.savez(HERE / "data" / "gates_chirp.npz", **out)


def solve_iteratively(product, slices, u, tolerance=1e-10):
    """
    Q_GG^-1 u by conjugate gradients, with the blocks of the single gates as preconditioner. The products with Q_GG need
    one product with Q each, and only the blocks of single gates are stored.
    """
    offsets = np.concatenate(([0], np.cumsum([s.stop - s.start for s in slices])))
    parts = [slice(a, b) for a, b in zip(offsets[:-1], offsets[1:])]
    factors = [cho_factor(get_block_of_inverse(product, [s])) for s in slices]
    G = np.concatenate([np.arange(s.start, s.stop) for s in slices])

    def multiply(w):
        full = np.zeros(N)
        full[G] = w
        return product.C_inv_times(full)[G]

    precondition = lambda r: np.concatenate([cho_solve(c, r[p]) for c, p in zip(factors, parts)])
    w = precondition(u)
    r = u - multiply(w)
    z = precondition(r)
    p, rz, start = z.copy(), r @ z, np.sqrt(u @ precondition(u))
    for iteration in range(200):
        if np.sqrt(abs(rz)) < tolerance * start:
            break
        q = multiply(p)
        step = rz / (p @ q)
        w += step * p
        r -= step * q
        z = precondition(r)
        rz, old = r @ z, rz
        p = z + rz / old * p
    return w, iteration


def cost():
    t_c, product = merger_time(), product_of()
    u_full = product.C_inv_times(A.load_data("CLN", ["L1"])["L1"])
    start = clock.time()
    for _ in range(3):
        product.C_inv_times(u_full)
    one_product = (clock.time() - start) / 3
    print(f"one product with Q: {one_product:.3f} s")
    rows = []
    for width, number, spacing in ((0.2, 1, 1), (0.2, 2, 1), (0.2, 4, 1), (0.2, 8, 1), (0.2, 16, 1), (0.2, 16, 0.25), (0.2, 16, 4)):
        gates = [(3 + i * (width + spacing) + width, 3 + i * (width + spacing)) for i in range(number)]
        s = slices_of(gates, t_c)
        u = np.concatenate([u_full[a] for a in s])
        t0 = clock.time()
        Q_GG = get_block_of_inverse(product, s)
        t1 = clock.time()
        factor = cho_factor(Q_GG)
        t2 = clock.time()
        w = cho_solve(factor, u)
        t3 = clock.time()
        w_iterative, iterations = solve_iteratively(product, s, u)
        t4 = clock.time()
        error = np.sqrt(abs((w - w_iterative) @ Q_GG @ (w - w_iterative) / (w @ u)))
        rows.append((width, number, spacing, len(u), t1 - t0, t2 - t1, t3 - t2, t4 - t3, iterations, error))
        print("gates %d of %.1f s, %.2f s apart: N_g %d, Q_GG %.2f s, Cholesky %.2f s, solve %.4f s | iterative %.2f s, %d iterations, relative difference %.0e" % (number, width, spacing, *rows[-1][3:]), flush=True)
    np.savez(HERE / "data" / "gates_cost.npz", rows=np.array(rows), one_product=one_product)


def segments():
    """
    Treat the kept segments as independent: C_KK is replaced by its diagonal blocks. The result is still calibrated,
    since each segment has the right covariance, but combines them less well. For this the 16 s that end 1 s before merger are
    used, where the signal is below 140 Hz. At 512 Hz, C_KK can then be inverted directly.
    """
    fs, n = 512, 16 * 512
    # The spectrum up to 256 Hz, on the grid of 4 n samples, with a cut that starts at 150 Hz
    f = np.fft.rfftfreq(4 * n, 1 / fs)
    acf = 0.5 * fs * np.fft.irfft(noise.get_psd("L1", f, f_max=150.0))[:n]
    D = get_derivatives()
    first = np.searchsorted(TIME, merger_time() - 17)
    D = D[first : first + 8 * n : 8]
    from scipy.linalg import toeplitz

    C = toeplitz(acf)
    scale = 1 / np.sqrt(acf[0])
    C, D = C * scale ** 2, D * scale
    rows, t = [], np.arange(n) / fs
    for width in (0.02, 0.05, 0.1, 0.2, 0.5):
        for number in (1, 4, 16):
            kept = np.ones(n, bool)
            for c in 1 + (np.arange(number) + 0.5) * 14 / number:
                kept[(t >= c - width / 2) & (t < c + width / 2)] = False
            K = np.flatnonzero(kept)
            D_K = D[K]
            fisher = D_K.T @ cho_solve(cho_factor(C[np.ix_(K, K)]), D_K)
            ends = np.flatnonzero(np.diff(K) > 1) + 1
            independent = np.zeros((5, 5))
            for a in np.split(K, ends):
                independent += D[a].T @ cho_solve(cho_factor(C[np.ix_(a, a)]), D[a])
            # Actual covariance of the estimates with the independent weights
            weighted = np.concatenate([cho_solve(cho_factor(C[np.ix_(a, a)]), D[a]) for a in np.split(K, ends)])
            middle = weighted.T @ (C[np.ix_(K, K)] @ weighted)
            prior = np.zeros((5, 5))
            prior[4, 4] = 0.25 ** -2
            claimed = np.linalg.inv(independent + prior)
            actual = claimed @ (middle + prior) @ claimed
            best = np.sqrt(np.diag(np.linalg.inv(fisher + prior)))
            rows.append((width, number, *(np.sqrt(np.diag(actual)) / best), *(np.sqrt(np.diag(actual)) / np.sqrt(np.diag(claimed)))))
            print("width %.2f s, %2d gates: actual/optimal error" % rows[-1][:2], np.round(rows[-1][2:7], 4), " actual/claimed", np.round(rows[-1][7:], 4), flush=True)
    np.savez(HERE / "data" / "gates_segments.npz", rows=np.array(rows))


def modes():
    """
    Extra maxima of ln L. In the stationary-phase approximation, a gate removes the band of frequencies that the signal
    crosses in it, and the match of the signal with a template is O = int w(f) exp(i dPsi(f)) df over what is left, with w
    normalized to one. ln L is 0.5 rho^2 (|O|^2 - 1) below the peak, maximized over the amplitude and phase.

    With L_1, L_2 the fractions of SNR^2 that the gates take from the signal and the template, and O_0 the match without
    gates, |O| <= (|O_0| + sqrt(L_1 L_2)) / sqrt((1 - L_1) (1 - L_2)).
    """
    from scipy.signal import find_peaks

    mc, eta = A.FIDUCIAL["chirp_mass"] * 4.925490947e-6, 0.8 / 1.8 ** 2
    tau_of_f = lambda f: 5 / 256 * mc * (np.pi * mc * f) ** (-8 / 3)
    # Points every 0.05 s and every 0.25 Hz
    f = np.unique(np.concatenate([np.arange(20, 400, 0.25), frequency(np.arange(tau_of_f(400), tau_of_f(20), 0.05), A.FIDUCIAL["chirp_mass"])]))
    psd = {k: noise.get_psd(k, f, f_max=400.0) for k in ("H1", "L1")}
    # Squares of the SNR of the two detectors
    weights = {k: f ** (-7 / 3) / S * np.gradient(f) for k, S in psd.items()}
    weights = {k: w * {"H1": 18.54, "L1": 25.74}[k] ** 2 / w.sum() for k, w in weights.items()}
    rho2 = sum(w.sum() for w in weights.values())
    tau = tau_of_f(f)

    def psi(mc):
        v = (np.pi * mc * eta ** -0.6 * f) ** (1 / 3)
        return 3 / (128 * eta) * v ** -5 * (1 + (3715 / 756 + 55 / 9 * eta) * v ** 2 - 16 * np.pi * v ** 3)

    offsets = np.linspace(-3e-3, 3e-3, 601)
    phases = np.exp(1j * np.array([psi(mc * (1 + o / A.FIDUCIAL["chirp_mass"])) - psi(mc) for o in offsets]))
    # Shifts of the time of arrival up to 30 ms, in steps of 0.08 ms
    shifts = np.exp(2j * np.pi * np.outer(f, np.arange(-375, 376) * 8e-5)).astype(np.complex64)
    phases = phases.astype(np.complex64)

    def profile(w):
        """|O|^2 against the chirp mass, maximized over the time with a parabola through the highest points."""
        P = np.abs((phases * (w / w.sum()).astype(np.float32)) @ shifts) ** 2
        top = P.argmax(1)
        j = np.clip(top, 1, P.shape[1] - 2)
        a, b, c = (P[np.arange(len(P)), j + d] for d in (-1, 0, 1))
        # No parabola if the highest point is at the edge of the grid
        return np.where(j == top, b + 0.125 * (a - c) ** 2 / np.maximum(2 * b - a - c, 1e-12), P.max(1))

    def second(P, left):
        """The highest maximum other than the main one, with a dip of at least 1 in ln L between them."""
        found, _ = find_peaks(np.concatenate([[0], P, [0]]), prominence=1 / (0.5 * rho2 * left))
        found = found[(found > 1) & (found < len(P))] - 1
        found = found[np.abs(offsets[found]) > 2e-5]
        i = found[np.argmax(P[found])] if len(found) else 0
        return (P[i], offsets[i]) if len(found) else (0.0, np.nan)

    def comb(period, duty, phase=0.5):
        return ((tau / period + phase) % 1) < duty

    out, rows = dict(offsets=offsets, rho2=rho2), []
    everywhere = weights["H1"] + weights["L1"]
    out["profile_none"] = profile(everywhere)
    value = second(out["profile_none"], 1.0)[0]
    print(f"no gates: second maximum {value:.3f} of the peak in |O|^2, {0.5 * rho2 * (1 - value):.0f} below in ln L")
    for where in ("both", "L1"):
        for period in (0.5, 2.0, 8.0, 32.0, 64.0):
            for duty in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95):
                keep = ~comb(period, duty)
                w = (weights["H1"] * (keep if where == "both" else 1)) + weights["L1"] * keep
                P, left = profile(w), w.sum() / rho2
                value, offset = second(P, left)
                rows.append((where == "both", period, duty, 1 - left, value, 0.5 * rho2 * left * (1 - value), offset))
        # One gate that ends at merger, or starts far from it
        for limit in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            for late in (True, False):
                keep = tau > limit if late else tau < limit
                w = (weights["H1"] * (keep if where == "both" else 1)) + weights["L1"] * keep
                P, left = profile(w), w.sum() / rho2
                value, offset = second(P, left)
                rows.append((where == "both", -limit if late else limit, np.nan, 1 - left, value, 0.5 * rho2 * left * (1 - value), offset))
    rows = np.array(rows)
    print("gates in both (1) or L1 (0) | period, duty cycle (or one gate from merger to -period, or before period) | lost SNR^2 | second peak in |O|^2 | below the peak in ln L")
    for row in rows[np.argsort(rows[:, 5])][:14]:
        print("  %d | %6.1f %5.2f | %.3f | %.3f | %.1f | offset %.1e" % tuple(row))
    for limit in (0.1, 0.3, 0.5, 0.7):
        small = rows[rows[:, 3] < limit]
        print(f"less than {limit:.0%} of SNR^2 lost ({len(small)} cases): the second peak is at least {small[:, 5].min():.0f} below the first one")
    for name, w in (("comb", everywhere * ~comb(2.0, 0.2)), ("heavy", everywhere * ~comb(32.0, 0.8)), ("merger", everywhere * (tau > 0.3))):
        out["profile_" + name], out["left_" + name] = profile(w), w.sum() / rho2
    np.savez(HERE / "data" / "gates_modes.npz", rows=rows, **out)


def profiles():
    """
    The same with the real data and the heterodyned likelihood: ln L marginalized over phase and distance, maximized over
    the time, against the chirp mass, for the runs "gated" and "many" of run_pe.py (their likelihoods must have been set up).
    """
    import run_pe
    from marginalized import MarginalizedLikelihood

    offsets, times = np.linspace(-1.5e-3, 1.5e-3, 101), np.linspace(-0.012, 0.012, 161)
    out = dict(offsets=offsets)
    for name in ("gated", "many"):
        likelihood = MarginalizedLikelihood(run_pe.get_likelihood(name), A.RA, A.DEC, A.get_priors()["luminosity_distance"])
        value = lambda o, t: likelihood.log_likelihood_ratio(dict(A.FIDUCIAL, chirp_mass=A.FIDUCIAL["chirp_mass"] + o, geocent_time=A.FIDUCIAL["geocent_time"] + t))
        # Follow the time of the maximum with a finer grid around the best point of the coarse one
        rows = []
        for o in offsets:
            best = times[np.argmax([value(o, t) for t in times])]
            rows.append(max(value(o, best + t) for t in np.linspace(-1.5e-4, 1.5e-4, 13)))
        out[name] = np.array(rows)
        peak = np.argmax(rows)
        away = np.abs(offsets - offsets[peak]) > 3e-4
        print(f"{name}: largest ln L {max(rows):.1f}; more than 3e-4 away from it in chirp mass at most {max(np.array(rows)[away]):.1f}")
    np.savez(HERE / "data" / "gates_profiles.npz", **out)


if __name__ == "__main__":
    start = clock.time()
    globals()[sys.argv[1]]()
    print(f"{sys.argv[1]}: {clock.time() - start:.0f} s")
