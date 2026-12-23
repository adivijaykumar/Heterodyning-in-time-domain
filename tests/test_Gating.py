#!/usr/bin/env python
# coding: utf-8
"""
Tests of Gating.py against direct inversion of the covariance matrix of the samples that are kept, and of the likelihood
classes with gates. The latter use the waveforms of phenomxpy.
Run with `python tests/test_Gating.py` or with pytest.
"""
import os
import sys
import types
import numpy as np
from scipy.linalg import solve_toeplitz, toeplitz

sys.path.append(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Relative_binning_class")
)
from Gating import GatedInverseCovariance, get_block_of_inverse, get_gated_slices, merge_gates
from GS_product import GohbergSemenculProduct

FS = 1024
N = 1024
TIME = np.arange(N) / FS - 0.9
ONE_GATE = [(-0.3, -0.2)]
# Includes a short stretch of kept data, a gate of one sample, and gates at both ends of the data
MANY_GATES = [(-0.9, -0.85), (-0.5, -0.45), (-0.44, -0.4), (-0.2, -0.1995), (0.05, 1.0)]


def autocovariance(wall=8, line=True):
    """Noise with a steep wall at low frequencies and a spectral line."""
    f = np.fft.rfftfreq(16 * N, 1 / FS)
    S = 1 + (20 / np.maximum(f, 10)) ** wall + (f / 300) ** 2
    if line:
        S = S * (1 + 300 / (1 + ((f - 60) / 0.5) ** 2))
    return 0.5 * FS * np.fft.irfft(S)[:N]


def gs_product(acf):
    x = solve_toeplitz(acf, np.eye(len(acf))[0])
    return GohbergSemenculProduct(x, x[::-1])


def direct_inverse(acf, gated):
    C, inverse = toeplitz(acf), np.zeros((N, N))
    kept = np.ix_(~gated, ~gated)
    inverse[kept] = np.linalg.inv(C[kept])
    return inverse


def cases():
    for wall in (0, 8, 14):
        acf = autocovariance(wall)
        for gates in (ONE_GATE, MANY_GATES):
            yield acf, GatedInverseCovariance(gs_product(acf), get_gated_slices(TIME, gates))


def test_products_match_direct_inversion():
    rng = np.random.default_rng(0)
    for acf, gated in cases():
        inverse = direct_inverse(acf, gated.gated)
        v = rng.normal(size=(N, 3)) + 1j * rng.normal(size=(N, 3))
        product, expected = gated.C_inv_times(v), inverse @ v
        assert np.max(np.abs(product - expected)) < 1e-7 * np.max(np.abs(expected))
        assert np.all(product[gated.gated] == 0)
        h = rng.normal(size=N)
        assert np.isclose(gated.h_C_inv_h(h), h @ inverse @ h, rtol=1e-8)
        assert np.isclose(gated.inner_product(h, h), h @ inverse @ h, rtol=1e-8)
        assert np.isclose(gated.inner_product(h, v[:, 0].real), h @ inverse @ v[:, 0].real, rtol=1e-6, atol=1e-8 * (h @ inverse @ h))


def test_values_inside_the_gates_do_not_matter():
    rng = np.random.default_rng(1)
    for _, gated in cases():
        v = rng.normal(size=N)
        reference, norm = gated.C_inv_times(v), gated.h_C_inv_h(v)
        for replacement in (0, 1e6 * rng.normal(size=gated.gated.sum()), 1e30, np.nan, np.inf):
            w = v.copy()
            w[gated.gated] = replacement
            assert np.array_equal(gated.C_inv_times(w), reference)
            assert gated.h_C_inv_h(w) == norm


def test_lost_inner_product_and_determinant():
    rng = np.random.default_rng(2)
    for acf, gated in cases():
        h = rng.normal(size=N)
        C, kept = toeplitz(acf), ~gated.gated
        lost = h @ np.linalg.solve(C, h) - h @ direct_inverse(acf, gated.gated) @ h
        assert np.isclose(gated.lost_inner_product(h), lost, rtol=1e-6)
        change = np.linalg.slogdet(C[np.ix_(kept, kept)])[1] - np.linalg.slogdet(C)[1]
        assert np.isclose(gated.log_determinant_change(), change, rtol=0, atol=1e-5)


def test_recursion_matches_columns():
    for wall in (0, 8, 14):
        product = gs_product(autocovariance(wall))
        slices = get_gated_slices(TIME, MANY_GATES)
        gated = np.concatenate([np.arange(s.start, s.stop) for s in slices])
        columns = product.C_inv_times(np.eye(N)[:, gated])[gated]
        assert np.max(np.abs(get_block_of_inverse(product, slices) - columns)) < 1e-10 * np.max(np.abs(columns))


def test_merging_and_slices():
    assert merge_gates([(3, 4), (0, 1), (0.5, 2)]) == [(0, 2), (3, 4)]
    assert merge_gates([(0, 1), (1, 2)]) == [(0, 2)]
    time = np.arange(10.0)
    assert get_gated_slices(time, [(2, 4), (6.5, 7.5)]) == [slice(2, 4), slice(7, 8)]
    assert get_gated_slices(time, [(2, 3.5), (3.6, 5)]) == [slice(2, 5)]
    for gates in ([(2, 1)], [(2.2, 2.8)], [(20, 30)], [(-1, 20)]):
        try:
            get_gated_slices(time, gates)
        except ValueError:
            continue
        raise AssertionError(f"ValueError not raised for {gates}")


# ----------------------------------------------------------------------
# Likelihood classes
# ----------------------------------------------------------------------

INJECTION = dict(
    chirp_mass=20.0, mass_ratio=0.8, chi_1=0.1, chi_2=0.0, luminosity_distance=600.0, theta_jn=0.5, phase=1.0,
    psi=0.7, ra=1.375, dec=-1.2108, geocent_time=1126259462.4,
)
LIKELIHOOD_GATES = {"L1": [(-0.4, -0.3), (-0.29, -0.25)], "H1": [(-0.02, 0.0)]}


def set_up(cls, data=None, gates=LIKELIHOOD_GATES, **kwargs):
    from pycbc.detector import Detector

    fs, n = 4096, 4096
    f = np.fft.rfftfreq(16 * n, 1 / fs)
    S = 1e-46 * (1 + (20 / np.maximum(f, 10)) ** 8 + (f / 300) ** 2)
    x = solve_toeplitz(0.5 * fs * np.fft.irfft(S)[:n], np.eye(n)[0])
    names = ("H1", "L1")
    if "fiducial_parameters" in kwargs.pop("also", ()):
        kwargs["fiducial_parameters"] = dict(INJECTION, chirp_mass=20.05)
    return cls(
        time=np.arange(n) / fs - 0.9, Detectors_list={k: Detector(k) for k in names}, injection_parameters=INJECTION,
        Data_list=data or {}, x=dict.fromkeys(names, x), y=dict.fromkeys(names, x[::-1]), Noise=dict.fromkeys(names, 0),
        fmin=15, fref=20, gates=gates, **kwargs,
    )


def points():
    shifts = ({}, dict(ra=0.03), dict(geocent_time=3e-4), dict(chirp_mass=0.05), dict(mass_ratio=-0.05, chi_1=0.1), dict(theta_jn=0.3, phase=0.7, psi=0.3))
    return [dict(INJECTION, **{k: INJECTION[k] + v for k, v in s.items()}) for s in shifts]


def lnl(likelihood):
    return np.array([likelihood.log_likelihood_ratio(p) for p in points()])


def classes():
    from exact import ExactLikelihoodTimeDomain
    from relative_binning import RelativeBinningLikelihood22

    return ExactLikelihoodTimeDomain, RelativeBinningLikelihood22


def test_relative_matches_exact_with_gates():
    Exact, Relative = classes()
    for data_times in ("arrival", "common"):
        exact = set_up(Exact, data_times=data_times)
        relative = set_up(Relative, data_times=data_times, also=["fiducial_parameters"])
        np.testing.assert_allclose(lnl(relative), lnl(exact), rtol=0, atol=0.02)
        assert np.isclose(relative.noise_log_likelihood(), exact.noise_log_likelihood(), rtol=1e-10)


def test_likelihood_does_not_depend_on_a_glitch_inside_the_gates():
    rng = np.random.default_rng(3)
    for cls, also in zip(classes(), ([], ["fiducial_parameters"])):
        clean = set_up(cls, also=also)
        data = {k: d.copy() for k, d in clean.Data_list.items()}
        for k, covariance in clean.gated_covariance.items():
            data[k][covariance.gated] += 1e-17 * rng.normal(size=covariance.gated.sum())
        for value in ("glitch", np.nan):
            if value != "glitch":
                for k, covariance in clean.gated_covariance.items():
                    data[k][covariance.gated] = value
            glitchy = set_up(cls, data=data, also=also)
            assert np.array_equal(lnl(glitchy), lnl(clean))
            assert glitchy.noise_log_likelihood() == clean.noise_log_likelihood()


def test_no_gates_changes_nothing():
    for cls, also in zip(classes(), ([], ["fiducial_parameters"])):
        assert np.array_equal(lnl(set_up(cls, gates=None, also=also)), lnl(set_up(cls, gates={"H1": []}, also=also)))


def test_gates_lose_the_expected_snr():
    Exact, _ = classes()
    gated, full = set_up(Exact), set_up(Exact, gates=None)
    # Without noise, ln L at the injection is half the squared SNR
    lost = 0
    for k, covariance in gated.gated_covariance.items():
        lost += covariance.lost_inner_product(full.Data_list[k])
    assert lost > 1
    assert np.isclose(lnl(full)[0] - lnl(gated)[0], lost / 2, rtol=1e-6)


def test_common_times_are_the_same_as_arrival_times_for_shifted_data():
    """The same samples of the same signal, described with either convention, give the same ln L."""
    Exact, _ = classes()
    common = set_up(Exact, gates=None, data_times="common")
    # Evaluate the signal on the grid of 'common' by hand
    for k, det in common.Detectors_list.items():
        delay = det.time_delay_from_earth_center(INJECTION["ra"], INJECTION["dec"], INJECTION["geocent_time"])
        h = common.waveform(INJECTION, common.time - delay)
        F_plus, F_cross = det.antenna_pattern(INJECTION["ra"], INJECTION["dec"], INJECTION["psi"], INJECTION["geocent_time"])
        np.testing.assert_allclose(common.Data_list[k], F_plus * h.real - F_cross * h.imag, rtol=1e-12)
    # GPS times in double precision are rounded to 2.4e-7 s, which limits this to about 1e-8
    assert np.isclose(lnl(common)[0], 0.5 * sum(common.data_times_C_inv_times_data.values()), rtol=1e-7)
    assert lnl(common)[1:].max() < lnl(common)[0]


def test_invalid_arguments_raise():
    Exact, _ = classes()
    for kwargs in (dict(gates={"V1": [(-0.3, -0.2)]}), dict(data_times="gps"), dict(gates={"H1": [(5, 6)]})):
        try:
            set_up(Exact, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"ValueError not raised for {kwargs}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_") and isinstance(test, types.FunctionType):
            test()
            print("passed", name)
