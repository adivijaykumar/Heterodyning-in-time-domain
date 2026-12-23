#!/usr/bin/env python
# coding: utf-8
"""
Tests of Aliasing.py and of the gate that the likelihood classes add where the waveform of a light binary is aliased.
Run with `python tests/test_Aliasing.py` or with pytest. The last test needs the modified lalsuite and is skipped without it.
"""
import os
import sys
import types
import unittest
import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import fftconvolve

sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Relative_binning_class")
)
from Aliasing import HALF_LENGTH, MARGIN, OVERSAMPLING, get_aliased_interval, low_pass_filter

FS = 4096
N = 2 * FS
# The merger is between two samples
TIME = (np.arange(N) - N + 200.37) / FS
NEUTRON_STARS = dict(
    chirp_mass=1.1975, mass_ratio=0.8, chi_1=0.0, chi_2=0.0, luminosity_distance=10.0, theta_jn=0.5, phase=1.0,
    psi=0.7, ra=1.375, dec=-1.2108, geocent_time=1187008882.0, H1_time=1187008882.0,
)
BLACK_HOLES = dict(NEUTRON_STARS, chirp_mass=20.0, luminosity_distance=300.0)
# Multiples of 2^-15 s: GPS times in double precision are not rounded
SHIFTS = np.arange(-14, 15) * 2.0**-15


def chirp(final_frequency):
    """Signal whose frequency rises up to a final value at t = 0, and that decays smoothly around this time."""

    def waveform(times):
        frequency = final_frequency / (1 + np.maximum(-times, 0) / 5e-4) ** 0.375
        phase = 2 * np.pi * np.cumsum(frequency) * (times[1] - times[0])
        return frequency ** (2 / 3) / (1 + np.exp(np.minimum(times / 4e-4, 700))) * np.exp(-1j * phase)

    return waveform


def test_interval_of_a_chirp():
    assert get_aliased_interval(chirp(800.0), FS) is None
    for final_frequency in (3000.0, 6000.0):
        start, end = get_aliased_interval(chirp(final_frequency), FS)
        # Time at which the chirp passes a fraction of the Nyquist frequency
        passes = lambda x: -5e-4 * ((final_frequency / (x * FS / 2)) ** (1 / 0.375) - 1)
        assert passes(0.7) < start < passes(1.0)
        assert MARGIN / FS < end < (MARGIN + HALF_LENGTH) / FS
    # The same signal is not aliased at a higher sampling frequency
    assert get_aliased_interval(chirp(3000.0), 4 * FS) is None


def test_start_of_the_waveform_is_not_aliasing():
    def starts_late(times):
        return np.where(times > -0.02, chirp(100.0)(times), 0)

    assert get_aliased_interval(starts_late, FS) is None
    assert get_aliased_interval(lambda times: np.zeros(len(times), dtype=complex), FS) is None


# ----------------------------------------------------------------------
# Likelihood classes
# ----------------------------------------------------------------------


def classes():
    from exact import ExactLikelihoodTimeDomain
    from relative_binning import RelativeBinningLikelihood22

    return ExactLikelihoodTimeDomain, RelativeBinningLikelihood22


_x = []


def set_up(cls, injection=NEUTRON_STARS, data=None, time=TIME, detectors=("H1", "L1"), **kwargs):
    from pycbc.detector import Detector

    if not _x:
        f = np.fft.rfftfreq(16 * N, 1 / FS)
        S = 1e-46 * (1 + (25 / np.maximum(f, 12)) ** 8 + (f / 300) ** 2)
        _x.append(solve_toeplitz(0.5 * FS * np.fft.irfft(S)[:N], np.eye(1, N)[0]))
    if "Exact" not in cls.__name__:
        kwargs.setdefault("fiducial_parameters", injection)
        kwargs.setdefault("epsilon_array_per_detector", dict.fromkeys(detectors, np.array([0.25, 0.1])))
    return cls(
        time=time, Detectors_list={k: Detector(k) for k in detectors}, injection_parameters=injection,
        Data_list=data or {}, x=dict.fromkeys(detectors, _x[0]), y=dict.fromkeys(detectors, _x[0][::-1]),
        Noise=dict.fromkeys(detectors, 0), fmin=15, fref=20, **kwargs,
    )


def low_passed_data(likelihood, parameters=NEUTRON_STARS):
    """Signal at the times of a likelihood with data_times="arrival", low-passed before it is sampled as real data are."""
    data, half = {}, HALF_LENGTH * OVERSAMPLING
    fine = likelihood.time[0] + np.arange(-half, (N - 1) * OVERSAMPLING + half + 1) / (FS * OVERSAMPLING)
    h = fftconvolve(likelihood.waveform(parameters, fine), low_pass_filter(), mode="valid")[::OVERSAMPLING]
    for k, det in likelihood.Detectors_list.items():
        F_plus, F_cross = likelihood._antenna_pattern(parameters, det)
        data[k] = F_plus * h.real - F_cross * h.imag
    return data


def lnl(likelihood, injection=NEUTRON_STARS):
    key = likelihood._time_key
    return np.array([likelihood.log_likelihood_ratio(dict(injection, **{key: injection[key] + s})) for s in SHIFTS])


def ripple(values):
    """Rms difference from a smooth function of the arrival time."""
    x = SHIFTS / SHIFTS[-1]
    return np.std(values - np.polyval(np.polyfit(x, values, 10), x))


def test_neutron_stars_do_not_oscillate():
    Exact, Relative = classes()
    for kwargs in (dict(), dict(data_times="common"), dict(frame="H1")):
        for cls in (Exact, Relative):
            aliased, gated = set_up(cls, gate_aliased_merger=False, **kwargs), set_up(cls, **kwargs)
            snr = np.sqrt(2 * lnl(gated).max())
            assert 30 < snr < 300
            # For a signal-to-noise ratio of 32
            assert ripple(lnl(aliased)) * (32 / snr) ** 2 > 0.3
            assert ripple(lnl(gated)) * (32 / snr) ** 2 < 0.02
            assert set(gated.merger_gates) == {"H1", "L1"} and not aliased.merger_gates
            lost = 1 - lnl(gated).max() / lnl(aliased).max()
            assert 0 < lost < 0.015


def test_low_passed_signal_is_recovered():
    """Data without aliasing: with the gate, ln L is largest at the true arrival time, and equal to half the squared SNR."""
    Exact, _ = classes()
    data = low_passed_data(set_up(Exact))
    gated = set_up(Exact, data={k: d.copy() for k, d in data.items()})
    aliased = set_up(Exact, data={k: d.copy() for k, d in data.items()}, gate_aliased_merger=False)
    half_snr2 = lambda likelihood: 0.5 * sum(likelihood.data_times_C_inv_times_data.values())
    centre = len(SHIFTS) // 2
    assert np.argmax(lnl(gated)) == centre
    scale = 512 / half_snr2(gated)
    assert abs(half_snr2(gated) - lnl(gated)[centre]) * scale < 0.02
    assert abs(half_snr2(aliased) - lnl(aliased)[centre]) * scale > 0.5


def test_relative_matches_exact():
    Exact, Relative = classes()
    fiducial = dict(NEUTRON_STARS, chirp_mass=NEUTRON_STARS["chirp_mass"] + 1e-4, mass_ratio=0.85)
    exact, relative = set_up(Exact), set_up(Relative, fiducial_parameters=fiducial)
    assert exact.gates == relative.gates
    np.testing.assert_allclose(lnl(relative), lnl(exact), rtol=0, atol=1e-3 * lnl(exact).max() ** 0.5)


def test_heavy_binaries_do_not_change():
    for cls in classes():
        default, without = set_up(cls, BLACK_HOLES), set_up(cls, BLACK_HOLES, gate_aliased_merger=False)
        assert default.gates == default.merger_gates == default.gated_covariance == {}
        assert np.array_equal(lnl(default, BLACK_HOLES), lnl(without, BLACK_HOLES))
        assert default.noise_log_likelihood() == without.noise_log_likelihood()


def test_position_of_the_gate():
    Exact, _ = classes()
    arrival, common = set_up(Exact), set_up(Exact, data_times="common")
    start, end = arrival.merger_gates["H1"]
    assert arrival.merger_gates["L1"] == (start, end)
    assert -0.003 < start < -0.001 and 0.009 < end < 0.012
    for k, delay in common.t_delay_injection_dict.items():
        np.testing.assert_allclose(common.merger_gates[k], (start + delay, end + delay), rtol=0, atol=1e-12)
    # The gates of the user stay, and are merged with the new one
    gates = {"H1": [(-0.3, -0.2), (-0.01, 0.0)]}
    both = set_up(Exact, gates=gates)
    assert gates == {"H1": [(-0.3, -0.2), (-0.01, 0.0)]}
    assert both.gates["H1"] == gates["H1"] + [(start, end)] and both.gates["L1"] == [(start, end)]
    gated = both.gated_covariance["H1"].gated
    expected = ((TIME >= -0.3) & (TIME < -0.2)) | ((TIME >= -0.01) & (TIME < end))
    assert np.array_equal(gated, expected)
    # The merger is after the end of the data
    assert set_up(Exact, time=TIME - 0.5).gates == {}


def test_fiducial_optimization_has_the_same_gate():
    from relative_binning import Set_Fiducial_parameters

    class ExactFiducial(Set_Fiducial_parameters):
        pass

    Exact, _ = classes()
    kwargs = dict(fiducial_parameters=NEUTRON_STARS, priors={}, parameters_to_be_updated=["chirp_mass"])
    exact, optimizer = set_up(Exact), set_up(ExactFiducial, **kwargs)
    assert optimizer.gates == exact.gates
    assert np.array_equal(lnl(optimizer), lnl(exact))
    assert set_up(ExactFiducial, gate_aliased_merger=False, **kwargs).gates == {}


def check_higher_modes(waveform_backend):
    from Relative_HM import RelativeBinningLikelihoodHM

    Exact, _ = classes()
    kwargs = dict(modes_to_activate=[(2, 2), (3, 3)], waveform_backend=waveform_backend)
    injection = dict(NEUTRON_STARS, mass_ratio=0.6, theta_jn=1.2)
    relative = set_up(RelativeBinningLikelihoodHM, injection, **kwargs)
    exact = set_up(Exact, injection, **kwargs)
    aliased = set_up(RelativeBinningLikelihoodHM, injection, gate_aliased_merger=False, **kwargs)
    assert exact.gates == relative.gates and len(exact.gates) == 2
    scale = 512 / lnl(exact, injection).max()
    assert ripple(lnl(relative, injection)) * scale < 0.02 < 0.3 < ripple(lnl(aliased, injection)) * scale
    np.testing.assert_allclose(lnl(relative, injection), lnl(exact, injection), rtol=0, atol=0.02 / scale)
    heavy = set_up(RelativeBinningLikelihoodHM, dict(BLACK_HOLES, mass_ratio=0.6), **kwargs)
    assert heavy.gates == {}


def test_higher_modes_phenomxpy():
    check_higher_modes("phenomxpy")


def test_higher_modes_lalsimulation():
    from Waveform_backends import LALSimulationBackend

    try:
        LALSimulationBackend()
    except ImportError as error:
        if "modified lalsuite, http" not in str(error):
            raise
        raise unittest.SkipTest("needs the modified lalsuite")
    check_higher_modes("lalsimulation")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and isinstance(test, types.FunctionType):
            try:
                test()
            except unittest.SkipTest as reason:
                print("skipped", name, "-", reason)
            else:
                print("passed", name)
