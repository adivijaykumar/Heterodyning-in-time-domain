#!/usr/bin/env python
# coding: utf-8
"""
Find the parameters of maximum likelihood, which become FIDUCIAL in analysis.py. It maximizes the relative likelihood,
and repeats this once with the result as the fiducial waveform.
"""
import numpy as np
from scipy.optimize import differential_evolution, minimize
import analysis as A

BOUNDS = dict(
    chirp_mass=(1.196, 1.199), mass_ratio=(0.6, 1), chi_1=(-0.05, 0.05), chi_2=(-0.05, 0.05), luminosity_distance=(10, 80),
    theta_jn=(np.pi / 2, np.pi), psi=(0, np.pi), phase=(0, 2 * np.pi), geocent_time=(-0.02, 0.02),
)


def maximize(likelihood, seed=0, workers=1):
    def negative(v):
        p = dict(zip(BOUNDS, v), ra=A.RA, dec=A.DEC)
        p["geocent_time"] += A.REFERENCE_TIME
        return -likelihood.log_likelihood_ratio(p)

    result = differential_evolution(negative, list(BOUNDS.values()), seed=seed, popsize=12, maxiter=500, tol=1e-6, polish=False)
    result = minimize(negative, result.x, method="Nelder-Mead", bounds=list(BOUNDS.values()), options=dict(maxiter=6000, xatol=1e-7, fatol=1e-4))
    best = {k: float(v) for k, v in zip(BOUNDS, result.x)}
    best.update(geocent_time=best["geocent_time"] + A.REFERENCE_TIME, ra=A.RA, dec=A.DEC)
    return best, -result.fun


if __name__ == "__main__":
    data, fiducial = A.load_data("R1"), A.FIDUCIAL
    for _ in range(2):
        likelihood = A.get_likelihood("relative", data, {"L1": [A.glitch_gate()]}, fiducial=fiducial)
        fiducial, lnl = maximize(likelihood)
        print(f"ln L = {lnl:.3f}, SNR about {np.sqrt(2 * lnl):.2f}\n{fiducial}", flush=True)
