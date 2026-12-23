#!/usr/bin/env python
# coding: utf-8
"""
Second sampler, independent of run_pe.py and much faster when a similar posterior is known: adaptive importance sampling.

    python GW170817/importance.py START NAME [NAME ...]

The first proposal is a mixture of Student-t kernels around the samples of the run START, in the parameters of
ShiftedLikelihood, or around points drawn with a rough guess of the posterior if START is "guess". The weighted samples give the centers of the next proposal. All rounds after the first are combined, each
with a weight proportional to its effective number of samples, until this number is large enough. The result is in runs/NAME_is/samples.npz, with the format of run_pe.py. It finds only the maximum that the
proposal covers, so it does not replace nested sampling in the search for other maxima.
"""
import sys
import time as clock
from pathlib import Path
import analysis as A  # sets the number of threads, so it comes before numpy
import numpy as np
import run_pe
from marginalized import MarginalizedLikelihood, ShiftedLikelihood
from scipy.special import gammaln, logsumexp

HERE = Path(__file__).resolve().parent
KEYS = ["chirp_mass_shift", "mass_ratio", "spin_sum", "chi_2", "theta_jn", "psi", "time_shift"]
PSI = KEYS.index("psi")


def to_shifted(s, reference_time):
    """Inverse of ShiftedLikelihood.get_parameters."""
    S = ShiftedLikelihood
    q, chi_1, chi_2 = s["mass_ratio"], s["chi_1"], s["chi_2"]
    d = ((1 - q) / (1 + q)) ** 2
    terms = (d, d ** 2, chi_1, chi_2, d * chi_1, d * chi_2, np.sqrt(d) * chi_2)
    return np.array([
        s["chirp_mass"] - sum(c * t for c, t in zip(S.CHIRP_MASS, terms)), q, chi_1 + q * chi_2 - S.SPIN[0] * d - S.SPIN[1] * d ** 2, chi_2,
        s["theta_jn"], s["psi"] % (np.pi / 2), s["geocent_time"] - reference_time - sum(c * t for c, t in zip(S.TIME, terms)),
    ]).T


def guess(n, rng):
    """Points spread more widely than the posterior of GW170817 in the parameters of ShiftedLikelihood."""
    return np.array([
        rng.normal(1.19762, 3e-5, n), rng.uniform(0.6, 1, n), rng.normal(-0.008, 0.01, n), rng.uniform(-0.05, 0.05, n),
        rng.uniform(1.8, 3.1, n), rng.uniform(0, np.pi / 2, n), rng.normal(2e-4, 1.5e-4, n),
    ]).T


class Mixture:
    """Equal mixture of multivariate Student-t distributions, periodic in psi."""

    def __init__(self, centers, scale, nu=5):
        self.nu, self.centers = nu, centers
        covariance = np.cov(centers.T) * scale ** 2
        # psi is on a circle, so its correlations with the other parameters are not used
        covariance[PSI], covariance[:, PSI] = 0, 0
        covariance[PSI, PSI] = (0.3 * scale) ** 2
        self.L = np.linalg.cholesky(covariance)
        self.inverse = np.linalg.inv(self.L)

    def draw(self, n, rng):
        z = rng.normal(size=(n, len(KEYS))) / np.sqrt(rng.chisquare(self.nu, n) / self.nu)[:, None]
        x = self.centers[rng.integers(len(self.centers), size=n)] + z @ self.L.T
        x[:, PSI] %= np.pi / 2
        return x

    def ln_density(self, x):
        n, k = len(KEYS), self.nu
        constant = gammaln((k + n) / 2) - gammaln(k / 2) - n / 2 * np.log(k * np.pi) - np.log(np.diag(self.L)).sum()
        out = np.empty(len(x))
        for i in range(0, len(x), 500):
            total = []
            for turn in (-1, 0, 1):
                shifted = x[i : i + 500].copy()
                shifted[:, PSI] += turn * np.pi / 2
                a, b = shifted @ self.inverse.T, self.centers @ self.inverse.T
                r2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
                total.append(logsumexp(-(k + n) / 2 * np.log1p(np.maximum(r2, 0) / k), axis=1))
            out[i : i + 500] = logsumexp(total, axis=0)
        return out + constant - np.log(len(self.centers))


def run(name, start, number=12000, target=4000, rounds=12):
    began = clock.time()
    likelihood = run_pe.get_likelihood(name)
    marginalized = MarginalizedLikelihood(likelihood, A.RA, A.DEC, A.get_priors()["luminosity_distance"])
    shifted, rng = ShiftedLikelihood(marginalized), np.random.default_rng(5)
    priors = shifted.get_priors()
    if start == "guess":
        x = guess(1500, rng)
    else:
        path = HERE / "runs" / f"{start}_is" / "samples.npz"
        path = path if path.exists() else HERE / "runs" / start / "samples.npz"
        x = to_shifted({k: v for k, v in np.load(path).items() if v.ndim}, marginalized.reference_time)
    centers = x[rng.choice(len(x), min(1500, len(x)), replace=False)]
    calls, kept = 0, []
    for i in range(rounds):
        # The kernels have to be wide to cover a posterior that has moved, and narrow for a good efficiency
        proposal = Mixture(centers, 0.8 if i == 0 else 0.4)
        x = proposal.draw(number, rng)
        ln_prior = np.sum([priors[k].ln_prob(x[:, j]) for j, k in enumerate(KEYS)], axis=0)
        ln_L = np.full(number, -np.inf)
        for j in np.flatnonzero(np.isfinite(ln_prior)):
            ln_L[j] = shifted.log_likelihood_ratio(dict(zip(KEYS, x[j].tolist())))
            calls += 1
        ln_w = ln_L + ln_prior - proposal.ln_density(x)
        ln_evidence = logsumexp(ln_w) - np.log(number)
        w = np.exp(ln_w - logsumexp(ln_w))
        effective = 1 / np.sum(w ** 2)
        print(f"{name}, round {i}: effective samples {effective:.0f} of {number}, ln Z/Z_n {ln_evidence:.3f} +- {np.sqrt(1 / effective - 1 / number):.3f}, largest ln L {ln_L.max():.2f}", flush=True)
        if i > 0 and effective > 100:
            kept.append((x, w, effective, ln_evidence))
        if sum(k[2] for k in kept) > target:
            break
        # Flatter weights if only a few samples dominate
        power = 1.0
        while 1 / np.sum((w ** power / np.sum(w ** power)) ** 2) < 200:
            power *= 0.7
        centers = x[rng.choice(number, 1500, p=w ** power / np.sum(w ** power))]
    if not kept:
        raise RuntimeError(f"{name}: no proposal covers the posterior, which is far from that of {start} or has a different shape")
    share = np.array([k[2] for k in kept]) / sum(k[2] for k in kept)
    x, w = np.concatenate([k[0] for k in kept]), np.concatenate([a * k[1] for a, k in zip(share, kept)])
    effective, ln_evidence = 1 / np.sum(w ** 2), share @ [k[3] for k in kept]
    print(f"{name}: {effective:.0f} effective samples, ln Z/Z_n {ln_evidence:.3f}; scatter between rounds {np.std([k[3] for k in kept]):.3f}", flush=True)
    rows = [shifted.get_parameters(dict(zip(KEYS, x[j].tolist()))) for j in rng.choice(len(x), 2 * int(effective), p=w)]
    for row in rows:
        row["psi"] += np.pi / 2 * rng.integers(2)
    out = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    out["phase"], out["luminosity_distance"] = np.array([marginalized.draw_phase_and_distance(row, rng) for row in rows]).T
    out["marginalized_log_likelihood_ratio"] = np.array([marginalized.log_likelihood_ratio(row) for row in rows])
    out["log_likelihood_ratio"] = np.array([
        likelihood.log_likelihood_ratio(dict(row, phase=p, luminosity_distance=D, ra=A.RA, dec=A.DEC)) for row, p, D in zip(rows, out["phase"], out["luminosity_distance"])
    ])
    folder = HERE / "runs" / f"{name}_is"
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "samples.npz", log_evidence_ratio=ln_evidence, log_evidence_error=np.sqrt(1 / effective - 1 / len(x)), number_of_calls=calls,
             effective_samples=effective, sampling_time=clock.time() - began, **out)


if __name__ == "__main__":
    for name in sys.argv[2:]:
        run(name, sys.argv[1])
