#!/usr/bin/env python
# coding: utf-8
"""
Tests of the likelihood classes with the covariance solvers of covariance_solver.py, for noise that is not stationary,
with and without gates. The reference is the inverse of the dense covariance matrix. The waveforms are those of phenomxpy.
Run with `python tests/test_solver_in_likelihood.py` or with pytest.
"""
import os
import sys
import types
import numpy as np
from scipy.linalg import solve_toeplitz, toeplitz

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for folder in ("Relative_binning_class", "ACF_noise_and_covariance_matrix_data"):
    sys.path.append(os.path.join(ROOT, folder))
from Compute_generic_solver import make_woodbury_solver_glitch
from covariance_solver import CholeskySolver, PCGSolver, ToeplitzSolver, WoodburySolver

FS, N = 2048, 1024
TIME = np.arange(N) / FS - 0.45
DETECTORS = ("H1", "L1")
MODES = [(2, 2), (3, 3)]
INJECTION = dict(
    chirp_mass=30.0, mass_ratio=0.7, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.9, phase=0.4, psi=0.7,
    ra=1.3, dec=-0.4, geocent_time=1126259462.4,
)
POINTS = [{}, dict(chirp_mass=30.1), dict(geocent_time=INJECTION["geocent_time"] + 5e-4), dict(ra=1.32, psi=0.8)]
GATES = {"H1": [(-0.2, -0.17), (-0.15, -0.14)]}

f = np.fft.rfftfreq(16 * N, 1 / FS)
ACF = 0.5 * FS * np.fft.irfft(1e-46 * (1 + (30 / np.maximum(f, 15)) ** 8 + (f / 300) ** 2))[:N]
T = toeplitz(ACF)
X = solve_toeplitz(ACF, np.eye(1, N)[0])
# Excess noise with a random amplitude and phase at 45 Hz, about 75 ms before the merger, when the signal is at 47 Hz
WINDOW = np.exp(-0.5 * ((TIME + 0.075) / 0.012) ** 2)
U = np.stack([WINDOW * np.cos(2 * np.pi * 45 * TIME), WINDOW * np.sin(2 * np.pi * 45 * TIME)], axis=1)
D = np.full(2, 30 * ACF[0])
C_BURST = T + (U * D) @ U.T
# The noise level rises by a factor of two during the segment
LEVEL = np.sqrt(1 + 3 * (TIME - TIME[0]) / (TIME[-1] - TIME[0]))
C_LEVEL = T * np.outer(LEVEL, LEVEL)


def set_up(kind, modes=MODES, **kwargs):
    from pycbc.detector import Detector
    from exact import ExactLikelihoodTimeDomain
    from relative_binning import RelativeBinningLikelihood22
    from Relative_HM import RelativeBinningLikelihoodHM

    cls = dict(exact=ExactLikelihoodTimeDomain, relative=RelativeBinningLikelihood22, higher_modes=RelativeBinningLikelihoodHM)[kind]
    if kind != "relative":
        kwargs["modes_to_activate"] = modes
    if kind != "exact":
        kwargs.update(fiducial_parameters=INJECTION, epsilon_array_per_detector=dict.fromkeys(DETECTORS, np.array([0.25, 0.1])))
    kwargs.setdefault("x", dict.fromkeys(DETECTORS, X))
    kwargs.setdefault("y", dict.fromkeys(DETECTORS, X[::-1]))
    return cls(
        time=TIME, Detectors_list={k: Detector(k) for k in DETECTORS}, injection_parameters=INJECTION, Data_list={},
        Noise=dict.fromkeys(DETECTORS, 0), fmin=12, fref=20, **kwargs,
    )


def lnl(likelihood):
    return np.array([likelihood.log_likelihood_ratio(dict(INJECTION, **p)) for p in POINTS])


def dense_lnl(likelihood, covariances, gates=()):
    """ln L from the dense inverse of the covariance of the samples that are kept, with the waveform of an exact likelihood."""
    total = np.zeros(len(POINTS))
    for k, det in likelihood.Detectors_list.items():
        kept = np.ones(N, dtype=bool)
        for start, end in dict(gates).get(k, []):
            kept[(TIME >= start) & (TIME < end)] = False
        inverse = np.linalg.inv(covariances[k][np.ix_(kept, kept)] / ACF[0]) / ACF[0]
        data = likelihood.Data_list[k][kept]
        for i, p in enumerate(POINTS):
            p = dict(INJECTION, **p)
            # In the order of the class, since the rounding error of the GPS time is about 1e-7 s
            shift = likelihood._time_delay(p, det) + p["geocent_time"] - INJECTION["geocent_time"]
            h = likelihood.waveform(p, likelihood.Time_array_per_detector[k] - shift)
            F_plus, F_cross = likelihood._antenna_pattern(p, det)
            signal = (F_plus * h.real - F_cross * h.imag)[kept]
            total[i] += data @ inverse @ signal - 0.5 * signal @ inverse @ signal
    return total


def noise_models():
    toeplitz_solver = ToeplitzSolver(X, X[::-1])
    yield "Woodbury", WoodburySolver(toeplitz_solver, U, D), C_BURST
    yield "PCG", PCGSolver(lambda v: C_LEVEL @ v, toeplitz_solver, N, tol=1e-11), C_LEVEL
    yield "Cholesky", CholeskySolver(C_LEVEL), C_LEVEL


def test_toeplitz_solver_gives_the_default_likelihood():
    solver = dict.fromkeys(DETECTORS, ToeplitzSolver(X, X[::-1]))
    for kind in ("exact", "relative", "higher_modes"):
        for gates in (None, GATES):
            default, with_solver = set_up(kind, gates=gates), set_up(kind, gates=gates, solver=solver)
            np.testing.assert_allclose(lnl(with_solver), lnl(default), rtol=1e-8)
            assert np.isclose(with_solver.noise_log_likelihood(), default.noise_log_likelihood(), rtol=1e-8)


def test_exact_likelihood_matches_dense_inversion():
    stationary = lnl(set_up("exact"))
    for name, solver, C in noise_models():
        for gates in (None, GATES):
            # Only H1 has other noise, and its x and y are not used
            exact = set_up("exact", solver={"H1": solver}, gates=gates, x={"H1": None, "L1": X}, y={"H1": None, "L1": X[::-1]})
            expected = dense_lnl(exact, {"H1": C, "L1": T}, gates or {})
            np.testing.assert_allclose(lnl(exact), expected, rtol=1e-6, err_msg=name)
            assert np.min(np.abs(expected - stationary)) > 1, name


def test_relative_likelihoods_match_the_exact_one():
    for name, solver, _ in noise_models():
        # PCG solves for one column at a time, which is slow, and has the covariance of the Cholesky solver
        for gates in (None, GATES)[: 1 if name == "PCG" else 2]:
            kwargs = dict(solver=dict.fromkeys(DETECTORS, solver), gates=gates)
            for kind, modes in (("relative", [(2, 2)]), ("higher_modes", MODES))[: 1 if name == "PCG" else 2]:
                exact, relative = lnl(set_up("exact", modes, **kwargs)), lnl(set_up(kind, modes, **kwargs))
                np.testing.assert_allclose(relative, exact, rtol=0, atol=0.05, err_msg=f"{name}, {kind}")


def test_glitch_solver():
    """The solver for a window of excess noise is the inverse of T + sigma^2 u u^T."""
    solver = make_woodbury_solver_glitch(ACF / ACF[0], TIME, -0.1, -0.05, 3.0)
    u = solver.U[:, 0]
    v = np.random.default_rng(0).normal(size=N)
    expected = np.linalg.solve(T / ACF[0] + 9 * np.outer(u, u), v)
    np.testing.assert_allclose(solver.apply_C_inv(v), expected, rtol=0, atol=1e-7 * np.max(np.abs(expected)))
    assert np.all(u[(TIME < -0.1) | (TIME > -0.05)] == 0)


def test_unknown_detector():
    try:
        set_up("exact", solver={"V1": ToeplitzSolver(X, X[::-1])})
    except ValueError as error:
        assert "V1" in str(error)
    else:
        raise AssertionError("a solver for a detector that is not in Detectors_list must be an error")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and isinstance(test, types.FunctionType):
            test()
            print("passed", name)
