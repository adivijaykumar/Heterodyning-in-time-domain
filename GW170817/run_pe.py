#!/usr/bin/env python
# coding: utf-8
"""
Sample the posterior of one analysis: python GW170817/run_pe.py NAME [NAME ...], with the names in RUNS. Several names
are run one after the other. The results are in runs/NAME, which git ignores. NLIVE, NACCEPT and NPOOL can be set in the
environment, and SUFFIX is added to the name of the folder.
"""
import os
import pickle
import sys
from pathlib import Path
import analysis as A  # sets the number of threads, so it comes before numpy
import numpy as np
import noise
from marginalized import MarginalizedLikelihood, ShiftedLikelihood

HERE = Path(__file__).resolve().parent
L1 = lambda *gates: {"L1": list(gates)}
# Centers of simulated glitches that are added to the data of August 2017, in seconds from REFERENCE_TIME
SEVERAL = {"L1": [-30.0, -8.0, -3.0, -0.4], "H1": [-12.0, -1.6]}
_rng = np.random.default_rng(3)
# One glitch per 4 s in both LIGO detectors over the last 48 s, except next to the real one. The matrix of the gated samples
# takes 1.7 GB per detector, and four times more with twice as many gates
MANY = {k: [t for t in -np.arange(2.0, 48.0, 4.0) + _rng.uniform(-1.2, 1.2, 12) if k == "H1" or abs(t + 1.04) > 0.4] for k in ("H1", "L1")}


def around(centers):
    """Gates of 0.3 s around the simulated glitches, and the one of the real glitch."""
    gates = {k: [(t - 0.15, t + 0.15) for t in c] for k, c in centers.items()}
    gates["L1"].append(A.glitch_gate())
    return gates


RUNS = {
    # Data with the glitch
    "gated": dict(gates=L1(A.glitch_gate())),
    "gate_0.10": dict(gates=L1(A.glitch_gate(0.10))),
    "gate_0.25": dict(gates=L1(A.glitch_gate(0.25))),
    "gate_0.50": dict(gates=L1(A.glitch_gate(0.50))),
    "gated_1600Hz": dict(gates=L1(A.glitch_gate()), f_max=1600.0),
    # Zeros in the gate, with the covariance of data without a gate. This has no useful posterior: the released strain rings
    # at 8 Hz around the glitch, and the steps at the edges of the gate dominate ln L
    "zeroed": dict(zero=A.glitch_gate()),
    # Data from which the LVC subtracted the glitch. "subtracted" uses it only within 2 s of the glitch, and R1 elsewhere
    "subtracted": dict(release="R1_subtracted"),
    "cleaned": dict(release="CLN"),
    "cleaned_gated": dict(release="CLN", gates=L1(A.glitch_gate())),
    "cleaned_1600Hz": dict(release="CLN", f_max=1600.0),
    # Further glitches added to the real data, and a gate on each
    "several": dict(glitches=SEVERAL, gates=around(SEVERAL)),
    "many": dict(glitches=MANY, gates=around(MANY)),
    # Simulated signal and noise, without and with a simulated glitch
    "injection_clean": dict(injection=True),
    "injection_gated": dict(injection=True, glitch=True, gates=L1(A.glitch_gate())),
    "injection_zeroed": dict(injection=True, glitch=True, zero=A.glitch_gate()),
}
INJECTION = dict(A.FIDUCIAL, mass_ratio=0.85, chi_1=0.01, chi_2=0.0, luminosity_distance=40.0, theta_jn=2.6)
INJECTION_SEED = 1


def simulate_glitch(time, center, seed=0, amplitude=2e-18, width=0.02):
    """A broadband burst, about as loud as the glitch in Livingston, that ends 0.1 s from its center."""
    t = time - center
    rng = np.random.default_rng(seed)
    burst = sum(a * np.cos(2 * np.pi * f * t + p) for a, f, p in zip(rng.normal(size=12), np.geomspace(15, 600, 12), rng.uniform(0, 2 * np.pi, 12)))
    return amplitude * burst * np.exp(-0.5 * (t / width) ** 2) * (np.abs(t) < 0.1)


def get_data(name):
    settings = RUNS[name]
    if settings.get("injection"):
        background, signal = A.simulate_noise(INJECTION_SEED, f_max=settings.get("f_max", 400.0)), A.get_signal(INJECTION)
        data = {k: background[k] + signal[k] for k in A.DETECTORS}
        if settings.get("glitch"):
            data["L1"] = data["L1"] + simulate_glitch(A.get_time(), A.GLITCH_TIME - A.REFERENCE_TIME)
    else:
        release = settings.get("release", "R1")
        data = A.load_data(release.split("_")[0])
        if release == "R1_subtracted":
            distance = np.abs(A.get_time() + A.REFERENCE_TIME - A.GLITCH_TIME)
            data["L1"] += noise.smooth_step((2.0 - distance) / 1.0) * (A.load_data("CLN", ["L1"])["L1"] - data["L1"])
    for i, (k, centers) in enumerate(settings.get("glitches", {}).items()):
        for j, center in enumerate(centers):
            data[k] = data[k] + simulate_glitch(A.get_time(), center, seed=[i, j])
    if "zero" in settings:
        start, end = settings["zero"]
        data["L1"] = np.where((A.get_time() >= start) & (A.get_time() < end), 0, data["L1"])
    return data


def get_likelihood(name):
    """The relative likelihood of a run. It is kept in data/cache."""
    path = HERE / "data" / "cache" / f"likelihood_{name}.pkl"
    if not path.exists():
        settings = RUNS[name]
        likelihood = A.get_likelihood("relative", get_data(name), settings.get("gates"), f_max=settings.get("f_max", 400.0))
        with open(f"{path}.tmp", "wb") as f:
            pickle.dump(likelihood, f)
        os.replace(f"{path}.tmp", path)
    with open(path, "rb") as f:
        return pickle.load(f)


def run(name):
    """
    Sample the posterior marginalized over the reference phase and the distance, and then draw these two for each sample.
    The samples are saved in runs/NAME/samples.npz.
    """
    import bilby

    likelihood = get_likelihood(name)
    marginalized = MarginalizedLikelihood(likelihood, A.RA, A.DEC, A.get_priors()["luminosity_distance"])
    shifted = ShiftedLikelihood(marginalized)
    bilby.core.utils.random.seed(1)
    folder = HERE / "runs" / (name + os.environ.get("SUFFIX", ""))
    result = bilby.run_sampler(
        shifted, shifted.get_priors(), sampler="dynesty", nlive=int(os.environ.get("NLIVE", 1000)), sample="acceptance-walk",
        naccept=int(os.environ.get("NACCEPT", 60)), npool=int(os.environ.get("NPOOL", 4)), outdir=str(folder), label=name,
        check_point_plot=False, check_point_delta_t=600, resume=False,
    )
    rng = np.random.default_rng(2)
    rows = [shifted.get_parameters(row) for row in result.posterior[list(shifted.get_priors())].to_dict("records")]
    for row in rows:
        row["psi"] += np.pi / 2 * rng.integers(2)
    samples = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    samples["phase"], samples["luminosity_distance"] = np.array([marginalized.draw_phase_and_distance(row, rng) for row in rows]).T
    samples["marginalized_log_likelihood_ratio"] = np.array(result.posterior["log_likelihood"])
    samples["log_likelihood_ratio"] = np.array([
        likelihood.log_likelihood_ratio(dict(row, phase=phase, luminosity_distance=distance, ra=A.RA, dec=A.DEC))
        for row, phase, distance in zip(rows, samples["phase"], samples["luminosity_distance"])
    ])
    np.savez(folder / "samples.npz", log_evidence_ratio=result.log_bayes_factor, log_evidence_error=result.log_evidence_err,
             number_of_calls=result.num_likelihood_evaluations or 0, sampling_time=float(getattr(result.sampling_time, "total_seconds", lambda: result.sampling_time)()), **samples)
    return result


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        for name in sys.argv[2:]:
            get_likelihood(name)
            print("ready", name, flush=True)
    else:
        for name in sys.argv[1:]:
            run(name)
