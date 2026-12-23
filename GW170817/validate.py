#!/usr/bin/env python
# coding: utf-8
"""
Checks of the gated likelihood on the real configuration (three detectors, 128 s at 4096 Hz):

1. relative against exact ln L, at samples of the posterior and at points further away (needs importance.py or run_pe.py gated)
2. ln L does not change if the samples inside the gate are replaced
3. SNR in each detector, and the squared SNR lost to gates of several widths
4. residual of the maximum-likelihood signal: chi^2 of the kept samples, and by frequency band
5. how much of the glitch is left outside the gate, from the release with the glitch subtracted

    python GW170817/validate.py NAME, with NAME one of accuracy, replace, snr, residual, leakage
"""
import sys
from pathlib import Path
import numpy as np
from scipy import fft as sfft
from scipy import stats
from scipy.linalg import cho_solve, solve_triangular

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis as A
import noise

GATE = {"L1": [A.glitch_gate()]}
# Rough widths of the posterior
WIDTHS = dict(chirp_mass=1e-4, mass_ratio=0.1, chi_1=0.02, chi_2=0.02, luminosity_distance=6, theta_jn=0.25, psi=0.8, phase=1.5, geocent_time=3e-4)


def draw(scale, rng):
    """A point around the fiducial one. The chirp mass follows the mass ratio and spins, as in the posterior."""
    p = dict(A.FIDUCIAL)
    for k, w in WIDTHS.items():
        p[k] = p[k] + scale * w * rng.normal()
    p["mass_ratio"] = float(np.clip(p["mass_ratio"], 0.4, 1))
    p["theta_jn"] = float(np.clip(p["theta_jn"], 0.01, np.pi - 0.01))
    p["luminosity_distance"] = max(p["luminosity_distance"], 12.0)
    for k in ("chi_1", "chi_2"):
        p[k] = float(np.clip(p[k], -0.05, 0.05))
    return p


def accuracy(f_max=400.0, number=60):
    """
    Relative against exact ln L, with gates in L1 only: at samples of the posterior, at these samples with the deviations from
    their mean enlarged by factors of 2 and 4, and at the points of draw().
    """
    data = A.load_data("R1")
    exact, relative = (A.get_likelihood(kind, data, GATE, f_max=f_max) for kind in ("exact", "relative"))
    rng = np.random.default_rng(0)
    name = "gated" if f_max == 400 else f"gated_{f_max:g}Hz"
    path = HERE / "runs" / f"{name}_is" / "samples.npz"
    samples = np.load(path if path.exists() else HERE / "runs" / name / "samples.npz")
    keys = [k for k in WIDTHS if k in samples]
    posterior = np.array([samples[k] for k in keys]).T
    points = [(1, dict(A.FIDUCIAL))]
    for i in range(number):
        factor = (1, 1, 2, 4, 0)[i % 5]
        if factor:
            x = posterior.mean(0) + factor * (posterior[rng.integers(len(posterior))] - posterior.mean(0))
            p = dict(A.FIDUCIAL, **dict(zip(keys, map(float, x))))
            p["mass_ratio"] = float(np.clip(p["mass_ratio"], 0.2, 1))
            p["theta_jn"] = float(np.clip(p["theta_jn"], 0.01, np.pi - 0.01))
            p["luminosity_distance"] = max(p["luminosity_distance"], 10.0)
        else:
            p = draw(1.0, rng)
        points.append((factor, p))
    rows = np.array([(factor, exact.log_likelihood_ratio(p), relative.log_likelihood_ratio(p)) for factor, p in points])
    np.save(HERE / "data" / f"accuracy_{f_max:g}.npy", rows)
    error, best = rows[:, 2] - rows[:, 1], rows[:, 1].max()
    for factor in (1, 2, 4, 0):
        use = rows[:, 0] == factor
        what = {1: "posterior samples", 0: "uncorrelated draws"}.get(factor, f"deviations times {factor}")
        print(f"{what}: {use.sum()} points, 0 to {np.max(best - rows[use, 1]):.0f} below the best one, error {error[use].mean():+.1e} +- {error[use].std():.1e}, largest {np.abs(error[use]).max():.1e}")


def replace():
    data = A.load_data("R1", ["L1"])
    points = [draw(1.0, np.random.default_rng(i)) for i in range(5)]
    results = []
    for value in ("data", 0, 1e-15, np.nan):
        d = data["L1"].copy()
        likelihood_gate = (A.get_time() >= GATE["L1"][0][0]) & (A.get_time() < GATE["L1"][0][1])
        if value != "data":
            d[likelihood_gate] = value
        likelihood = A.get_likelihood("exact", {"L1": d}, GATE, detectors=["L1"])
        results.append([likelihood.noise_log_likelihood()] + [likelihood.log_likelihood_ratio(p) for p in points])
        print(value, results[-1][:3], "identical" if results[-1] == results[0] else "DIFFERENT")


def snr():
    from GS_product import GohbergSemenculProduct
    from Gating import GatedInverseCovariance, get_gated_slices

    data, signal = A.load_data("R1"), A.get_signal(A.FIDUCIAL)
    clean = A.load_data("CLN")
    for f_max in (400.0, 1600.0):
        for k in A.DETECTORS:
            product = GohbergSemenculProduct(*noise.get_noise_model(k, A.DURATION * A.FS, f_max=f_max))
            rho2 = product.h_C_inv_h(signal[k])
            line = f"f_max {f_max:g} {k}: optimal SNR {np.sqrt(rho2):.2f}, matched filter: "
            if k != "L1":
                print(line + f"{np.dot(signal[k], product.C_inv_times(data[k])) / np.sqrt(rho2):.2f}")
                continue
            print(line + f"R1 without gate {np.dot(signal[k], product.C_inv_times(data[k])) / np.sqrt(rho2):.2f}, CLN {np.dot(signal[k], product.C_inv_times(clean[k])) / np.sqrt(rho2):.2f}")
            for half in (0.05, 0.1, 0.15, 0.25, 0.5):
                gated = GatedInverseCovariance(product, get_gated_slices(A.get_time(), [A.glitch_gate(half)]))
                kept = gated.h_C_inv_h(signal[k])
                matched = [np.dot(signal[k], gated.C_inv_times(d[k])) / np.sqrt(kept) for d in (data, clean)]
                print(f"   gate +-{half} s: lost {1 - kept / rho2:.4f} of rho^2, optimal SNR {np.sqrt(kept):.2f}, matched filter: R1 {matched[0]:.2f}, CLN {matched[1]:.2f}")


def fill_gate(gated, r, rng):
    """
    Fill the gate with a draw from the noise given the kept samples. If the kept samples are noise with covariance C,
    so is the result, and it can be whitened like data without a gate.
    """
    r = np.where(gated.gated, 0, r)
    Q_r = gated.product.C_inv_times(r)[gated.gated]
    factor, lower = gated.Q_GG_cholesky
    r[gated.gated] = -cho_solve((factor, lower), Q_r) + solve_triangular(factor, rng.normal(size=len(Q_r)), lower=True, trans="T")
    return r


def residual(f_max=1600.0):
    """f_max is high here to test the noise model at all frequencies. The GWOSC files have less noise above 1.7 kHz."""
    from GS_product import GohbergSemenculProduct
    from Gating import GatedInverseCovariance, get_gated_slices

    data, signal = A.load_data("R1"), A.get_signal(A.FIDUCIAL)
    N, rng, out = A.DURATION * A.FS, np.random.default_rng(1), {}
    bands = ((23, 30), (30, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 1500))
    print("detector: mean squared whitened residual by band, with the expected scatter\n" + " " * 12 + "  ".join(f"{a}-{b} Hz" for a, b in bands))
    for k in A.DETECTORS:
        x, y = noise.get_noise_model(k, N, f_max=f_max)
        r = data[k] - signal[k]
        if k in GATE:
            r = fill_gate(GatedInverseCovariance(GohbergSemenculProduct(x, y), get_gated_slices(A.get_time(), GATE[k])), r, rng)
        size = sfft.next_fast_len(2 * N, real=True)
        # The filter needs earlier samples, so leave out the first 16 s
        z = sfft.irfft(sfft.rfft(r, size) * sfft.rfft(x / np.sqrt(x[0]), size), size)[16 * A.FS : N]
        power, f = np.abs(np.fft.rfft(z)) ** 2 / len(z), np.fft.rfftfreq(len(z), 1 / A.FS)
        out[k] = z
        line = []
        for a, b in bands:
            use = (f >= a) & (f < b)
            line.append(f"{power[use].mean():.3f}+-{1 / np.sqrt(use.sum()):.3f}")
        # Band-limited series, normalized, for a test of Gaussianity
        band = np.fft.irfft(np.fft.rfft(z) * ((f > 30) & (f < 400)), len(z))[:: A.FS // 800]
        print(f"{k}: " + "  ".join(line) + f"   kurtosis 30-400 Hz {stats.kurtosis(band):+.3f}+-{np.sqrt(24 / len(band)):.3f}, largest {np.abs(band / band.std()).max():.1f} sigma")
    np.savez(HERE / "data" / "residual.npz", **out)


def leakage():
    """The difference of the two releases outside the gate, as seen by the likelihood."""
    from GS_product import GohbergSemenculProduct
    from Gating import GatedInverseCovariance, get_gated_slices

    difference = A.load_data("R1", ["L1"])["L1"] - A.load_data("CLN", ["L1"])["L1"]
    signal, t = A.get_signal(A.FIDUCIAL, ["L1"])["L1"], A.get_time() + A.REFERENCE_TIME - A.GLITCH_TIME
    # Only the part near the glitch, tapered: elsewhere the releases differ in the cleaning of the noise
    near = noise.smooth_step((2.0 - np.abs(t)) / 1.0)
    for f_max in (400.0, 1600.0):
        product = GohbergSemenculProduct(*noise.get_noise_model("L1", A.DURATION * A.FS, f_max=f_max))
        for half in (0.05, 0.1, 0.15, 0.25, 0.5):
            gated = GatedInverseCovariance(product, get_gated_slices(A.get_time(), [A.glitch_gate(half)]))
            left = difference * near
            C_inv_left = gated.C_inv_times(left)
            print(f"f_max {f_max:g}, gate +-{half} s: (g|h)/sqrt(h|h) = {np.dot(C_inv_left, signal) / np.sqrt(gated.h_C_inv_h(signal)):+.3f}, sqrt(g|g) = {np.sqrt(np.dot(C_inv_left, left)):.2f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*map(float, sys.argv[2:]))
