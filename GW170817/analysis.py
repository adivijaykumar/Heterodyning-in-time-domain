#!/usr/bin/env python
# coding: utf-8
"""
Likelihoods, priors and simulated data for GW170817 with the time-domain heterodyned likelihood.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(name, "1")
import numpy as np
from scipy import signal

FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [FOLDER, os.path.join(FOLDER, "..", "Relative_binning_class")]
import noise as noise_model

FS = noise_model.FS
DETECTORS = ("H1", "L1", "V1")
# Reference for the times of the data, the bins and the gates. The sky position is that of the counterpart (AT 2017gfo).
REFERENCE_TIME = 1187008882.43
RA, DEC = 3.44616, -0.408084
DURATION, POST_TRIGGER = 128, 0.05
GLITCH_TIME = 1187008881.389  # GWOSC
F_MIN, F_REF = 18.0, 20.0

# Maximum likelihood for the published inclination of 146 degrees, equal to within 0.1 Mpc to the published distance.
# The likelihood hardly changes along lines of distance and inclination, and of mass ratio and spin (see optimize.py).
FIDUCIAL = dict(
    chirp_mass=1.1974485, mass_ratio=0.8, chi_1=0.0, chi_2=0.0, luminosity_distance=40.0, theta_jn=2.55, phase=0.41696,
    psi=1.97629, ra=RA, dec=DEC, geocent_time=1187008882.429956,
)


def get_first_sample(duration=DURATION):
    """GPS time of the first sample, on the grid of the data. The last one is POST_TRIGGER after the reference time."""
    second = np.floor(REFERENCE_TIME)
    n = np.floor((REFERENCE_TIME - second + POST_TRIGGER) * FS) + 1
    return second - duration + n / FS


def get_time(duration=DURATION):
    """Times of the samples minus the reference time."""
    second = np.floor(REFERENCE_TIME)
    first = get_first_sample(duration) - second
    return first + np.arange(duration * FS) / FS - (REFERENCE_TIME - second)


def merger_gates(f_max=400.0, detectors=DETECTORS):
    """
    A gate from shortly before the merger to the end of the data. The template passes 2 kHz about 1 ms before the merger and
    reaches several kHz. With samples at 4096 Hz and no low-pass filter, that part is aliased into the band of the analysis,
    unlike in the data, and ln L then changes by about one if the time of arrival moves by a fraction of a sample. The gate
    starts where the signal passes about 1.2 kHz (f_max = 400 Hz) or 1.7 kHz (1600 Hz). It takes less than 0.1% of SNR^2 for
    f_max = 400 Hz. The likelihood classes now add a similar gate themselves (Aliasing.py). It is turned off here, so that the
    results do not change.
    """
    from pycbc.detector import Detector

    before = 0.003 if f_max <= 400 else 0.0012
    gates = {}
    for k in detectors:
        merger = Detector(k).time_delay_from_earth_center(RA, DEC, REFERENCE_TIME) + FIDUCIAL["geocent_time"] - REFERENCE_TIME
        gates[k] = (merger - before, POST_TRIGGER + 0.01)
    return gates


def glitch_gate(half_width=0.15, center=GLITCH_TIME):
    return (center - half_width - REFERENCE_TIME, center + half_width - REFERENCE_TIME)


def load_data(release="R1", detectors=DETECTORS, duration=DURATION, high_pass=None):
    """
    Data of a release. The cleaned release ("CLN") has large noise below 8 Hz, which R1 does not have, so it is
    high-passed at 8 Hz. The glitch is not in these data, so the filter cannot spread it.
    """
    if high_pass is None:
        high_pass = 8 if release == "CLN" else 0
    margin = 16 if high_pass else 0
    data = {}
    for k in detectors:
        strain = noise_model.load_strain(k, release, get_first_sample(duration) - margin, (duration + 2 * margin) * FS)
        if high_pass:
            strain = signal.sosfiltfilt(signal.butter(4, high_pass, "highpass", fs=FS, output="sos"), strain)
            strain = strain[margin * FS : -margin * FS]
        data[k] = strain
    return data


def simulate_noise(seed, detectors=DETECTORS, duration=DURATION, **kwargs):
    """Gaussian noise with exactly the covariance matrix of the likelihood."""
    noise = {}
    N = duration * FS
    for i, k in enumerate(detectors):
        spectrum = noise_model.get_spectrum(k, N, **kwargs)
        white = np.random.default_rng([seed, i]).normal(size=4 * N)
        noise[k] = np.fft.irfft(np.fft.rfft(white) * np.sqrt(spectrum))[:N]
    return noise


def get_bins(detectors=DETECTORS, epsilon=(0.25, 0.1), split=-0.02, spacing=(1, 8, 64), spacing_times=(0.005, 0.02)):
    return dict(
        epsilon_array_per_detector={k: np.array(epsilon) for k in detectors},
        time_split_per_detector={k: split for k in detectors},
        spacing=np.array(spacing),
        spacing_times=np.array(spacing_times),
    )


def get_likelihood(kind, data, gates=None, f_max=400.0, detectors=DETECTORS, duration=DURATION, fiducial=FIDUCIAL, bins=None, parallel=True):
    """
    Relative-binning ("relative") or exact ("exact") likelihood. Gates are given relative to REFERENCE_TIME. The gates of
    merger_gates() are added to them.
    The summary data of the detectors are independent, so with `parallel` each detector has its own process.
    """
    if parallel and kind == "relative" and len(detectors) > 1:
        arguments = [("relative", {k: data[k]}, gates, f_max, (k,), duration, fiducial, bins, False) for k in detectors]
        with ProcessPoolExecutor(len(detectors)) as pool:
            parts = list(pool.map(_get_likelihood_of_tuple, arguments))
        likelihood = parts[0]
        for part in parts[1:]:
            for name, value in vars(part).items():
                # Everything that depends on the detector is a dictionary with the detectors as keys
                if isinstance(value, dict) and value and set(value) <= set(detectors):
                    getattr(likelihood, name).update(value)
        likelihood.noise_log_likelihood_value = None
        return likelihood
    from pycbc.detector import Detector
    from exact import ExactLikelihoodTimeDomain
    from relative_binning import RelativeBinningLikelihood22

    xy = {k: noise_model.get_noise_model(k, duration * FS, f_max=f_max) for k in detectors}
    merger = merger_gates(f_max, detectors)
    gates = {k: list((gates or {}).get(k, [])) + [merger[k]] for k in detectors}
    # Only a reference for the times of the data and the bins
    reference = dict(fiducial, ra=RA, dec=DEC, geocent_time=REFERENCE_TIME)
    kwargs = dict(
        time=get_time(duration), Detectors_list={k: Detector(k) for k in detectors}, injection_parameters=reference,
        Data_list={k: data[k] for k in detectors}, x={k: v[0] for k, v in xy.items()}, y={k: v[1] for k, v in xy.items()},
        Noise={}, fmin=F_MIN, fref=F_REF, gates=gates, data_times="common",
        gate_aliased_merger=False,
    )
    if kind == "exact":
        return ExactLikelihoodTimeDomain(**kwargs)
    return RelativeBinningLikelihood22(fiducial_parameters=dict(reference), **kwargs, **(bins or get_bins(detectors)))


def _get_likelihood_of_tuple(arguments):
    return get_likelihood(*arguments)


def get_signal(parameters, detectors=DETECTORS, duration=DURATION, backend=None):
    """Signal in each detector at the times of the data."""
    from pycbc.detector import Detector
    from Waveform_backends import get_waveform_backend

    backend = backend or get_waveform_backend("phenomxpy")
    time, strain = get_time(duration), {}
    for k in detectors:
        detector, t_c = Detector(k), parameters["geocent_time"]
        delay = detector.time_delay_from_earth_center(parameters["ra"], parameters["dec"], t_c)
        h = backend.strain(parameters, time - (delay + (t_c - REFERENCE_TIME)), F_MIN, F_REF, 1 / FS)
        F_plus, F_cross = detector.antenna_pattern(parameters["ra"], parameters["dec"], parameters["psi"], t_c)
        strain[k] = F_plus * h.real - F_cross * h.imag
    return strain


def get_priors():
    """
    Low-spin priors, as in the older GW170817 script of this repository. The sky position is fixed to the counterpart.
    The ranges of the chirp mass and the time are more than ten times the width of the posterior on each side.
    """
    import bilby

    prior = bilby.core.prior
    return bilby.gw.prior.CBCPriorDict(dict(
        chirp_mass=prior.Uniform(1.196, 1.199, "chirp_mass"),
        mass_ratio=prior.Uniform(1 / 6, 1, "mass_ratio"),
        chi_1=prior.Uniform(-0.05, 0.05, "chi_1"),
        chi_2=prior.Uniform(-0.05, 0.05, "chi_2"),
        luminosity_distance=bilby.gw.prior.UniformSourceFrame(10, 300, name="luminosity_distance", unit="Mpc"),
        theta_jn=prior.Sine(name="theta_jn"),
        psi=prior.Uniform(0, np.pi, "psi", boundary="periodic"),
        phase=prior.Uniform(0, 2 * np.pi, "phase", boundary="periodic"),
        geocent_time=prior.Uniform(REFERENCE_TIME - 0.01, REFERENCE_TIME + 0.01, "geocent_time"),
        ra=RA, dec=DEC,
    ))
