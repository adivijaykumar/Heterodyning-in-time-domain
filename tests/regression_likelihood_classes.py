#!/usr/bin/env python
# coding: utf-8
"""
Compares the four likelihood classes and Set_Fiducial_parameters with the reference commit, on the same inputs.

    python tests/regression_likelihood_classes.py H1|geocent [detectors|lengths|all] [output.json]

The waveforms come from the modified lalsimulation if it is installed. Otherwise set PHENOMT_SHIM to a compiled copy
of its PhenomT functions (libshim.dylib), or a simple analytic stand-in is used, which is enough to compare two versions
of the classes. pycbc is not needed. "detectors" compares detector sets, noise and supplied data for 2 s segments;
"lengths" compares other segment lengths, the default bins and Set_Fiducial_parameters. They are independent, so they can
run at the same time, and take one to two minutes each.
"""
import contextlib
import ctypes
import io
import itertools
import json
import os
import sys
import types
import warnings
import numpy as np
import lal
import lalsimulation as ls
from reference import CLASSES, FS, acf_from_psd, design_psd, exact_x, reference_checkout

warnings.filterwarnings("ignore")
T_GPS = 1126259462.4


class Detector:
    """The three methods of pycbc.detector.Detector that the classes use."""

    def __init__(self, name):
        self.name, self.lal = name, lal.cached_detector_by_prefix[name]

    def antenna_pattern(self, right_ascension, declination, polarization, t_gps):
        gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(t_gps))
        return lal.ComputeDetAMResponse(self.lal.response, right_ascension, declination, polarization, gmst)

    def time_delay_from_detector(self, other_detector, right_ascension, declination, t_gps):
        return lal.ArrivalTimeDiff(self.lal.location, other_detector.lal.location, right_ascension, declination,
                                   lal.LIGOTimeGPS(t_gps))

    def time_delay_from_earth_center(self, right_ascension, declination, t_gps):
        return lal.TimeDelayFromEarthCenter(self.lal.location, right_ascension, declination, lal.LIGOTimeGPS(t_gps))


def install_waveforms():
    """Make sure lalsimulation has the SimIMRPhenomT_neha functions, and return a name for where they come from."""
    if hasattr(ls, "SimIMRPhenomT_neha_truncate"):
        return "modified lalsimulation"
    box = types.SimpleNamespace
    series = lambda a: box(data=box(data=a))
    shim = os.environ.get("PHENOMT_SHIM")
    if shim:
        lib, real, ptr = ctypes.CDLL(shim), ctypes.c_double, np.ctypeslib.ndpointer
        lib.shim_modes.argtypes = [real] * 9 + [ctypes.c_int, ptr(np.float64), ptr(np.complex128), ctypes.c_int]
        lib.shim_pol.argtypes = [real] * 10 + [ctypes.c_int, ptr(np.float64), ptr(np.float64), ptr(np.float64)]

    def mode(m1, m2, c1, c2, distance, dT, fmin, fref, phase, seq, params, truncate):
        t = np.ascontiguousarray(seq.data, dtype=float)
        if shim:
            out = np.empty(len(t), complex)
            assert lib.shim_modes(m1, m2, c1, c2, distance, dT, fmin, fref, phase, len(t), t, out, truncate) == 0
            return out
        eta, before = m1 * m2 / (m1 + m2) ** 2, np.maximum(-t, 0) + 5
        amplitude = np.sqrt(eta) * (m1 + m2) / lal.MSUN_SI * lal.MRSUN_SI / distance * before ** -0.25
        amplitude = amplitude * np.exp(-np.maximum(t, 0) / 60)
        angle = -2 * (eta * before / 5) ** 0.625 / eta * (1 + 0.1 * (c1 + c2)) + 0.5 * np.maximum(t, 0) + 2 * phase
        return amplitude * np.exp(-1j * angle) * ((t < 500) | (not truncate))

    def polarizations(m1, m2, c1, c2, distance, inclination, dT, fmin, fref, phase, seq, params):
        t = np.ascontiguousarray(seq.data, dtype=float)
        if shim:
            plus, cross = np.empty(len(t)), np.empty(len(t))
            assert lib.shim_pol(m1, m2, c1, c2, distance, inclination, dT, fmin, fref, phase, len(t), t, plus, cross) == 0
        else:
            h = mode(m1, m2, c1, c2, distance, dT, fmin, fref, phase, seq, params, 1)
            plus, cross = (1 + np.cos(inclination) ** 2) / 2 * h.real, np.cos(inclination) * h.imag
        return series(plus), series(cross)

    ls.SimIMRPhenomT_neha_just_modes = lambda *a: box(mode=series(mode(*a, 0)))
    ls.SimIMRPhenomT_neha_just_modes_truncate = lambda *a: box(mode=series(mode(*a, 1)))
    ls.SimIMRPhenomT_neha_truncate = ls.SimIMRPhenomTHM_neha_truncate = polarizations
    return "compiled PhenomT functions" if shim else "analytic stand-in"


def load(folder, frame):
    """Relative, exact and fiducial-parameter classes from a folder, without mixing the two versions."""
    names = ("GS_product", "base", "exact", "relative_binning", "Exact_H1_frame", "Exact_geocent_time", "Relative_22_H1_frame",
             "Relative_22_geocent_time")
    for name in names:
        sys.modules.pop(name, None)
    sys.path.insert(0, folder)
    try:
        module = __import__("Relative_22_H1_frame" if frame == "H1" else "Relative_22_geocent_time")
        exact = __import__("Exact_H1_frame" if frame == "H1" else "Exact_geocent_time")
    finally:
        sys.path.remove(folder)
    for name in names:
        if name in sys.modules:
            assert os.path.dirname(os.path.abspath(sys.modules[name].__file__)) == os.path.abspath(folder), name
    suffix = "H1detectorframe" if frame == "H1" else "GeocentTimeFrame"
    return (getattr(module, "RelativeBinningTimeDomain" + suffix), getattr(exact, "ExactLikelihoodTimeDomain" + suffix),
            module.Set_Fiducial_parameters)


def draws(injection, key, n, seed):
    """Half of the draws near the injection, half over the whole parameter space."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        p = dict(injection)
        if i % 2:
            p.update(chirp_mass=p["chirp_mass"] + rng.uniform(-2, 2), mass_ratio=rng.uniform(1 / 6, 1), chi_1=rng.uniform(-0.99, 0.99),
                     chi_2=rng.uniform(-0.99, 0.99), theta_jn=np.arccos(rng.uniform(-1, 1)), ra=rng.uniform(0, 2 * np.pi),
                     dec=np.arcsin(rng.uniform(-1, 1)), luminosity_distance=rng.uniform(300, 3000))
            p[key] += rng.uniform(-0.01, 0.01)
        else:
            p.update(chirp_mass=p["chirp_mass"] * (1 + 0.005 * rng.normal()), mass_ratio=rng.uniform(0.6, 1), chi_1=0.1 * rng.normal(),
                     chi_2=0.1 * rng.normal(), luminosity_distance=p["luminosity_distance"] * np.exp(0.2 * rng.normal()))
            p[key] += 5e-4 * rng.normal()
        p.update(phase=rng.uniform(0, 2 * np.pi), psi=rng.uniform(0, np.pi))
        out.append(p)
    return out


results, scatter = {}, []


def record(name, new, old, tol, absolute=False):
    """Largest difference, relative to the largest reference value unless absolute."""
    new, old = np.asarray(new), np.asarray(old)
    nan = np.isnan(old)
    if new.shape != old.shape or not np.array_equal(np.isnan(new), nan):
        value = np.inf
    elif nan.all():
        value = 0.0
    else:
        value = np.max(np.abs(new - old)[~nan]) / (1.0 if absolute else max(np.max(np.abs(old[~nan])), 1e-300))
    n, bad, worst, _ = results.get(name, (0, 0, 0.0, tol))
    results[name] = (n + 1, bad + int(not value <= tol), max(worst, float(value)), tol)


def record_dict(name, new, old, tol):
    if list(new) != list(old):
        results[name + ": same detectors"] = (1, 1, np.inf, 0)
    for k in old:
        record(name, new[k], old[k], tol)


def lnL(likelihood, points):
    out = []
    for p in points:
        out.append((likelihood.log_likelihood_ratio(**p), likelihood.log_likelihood(**p)))
    return np.array(out).T


def compare_case(old, new, frame, T, names, noise, user_data, binning, vectors, n_draws=40):
    key = "H1_time" if frame == "H1" else "geocent_time"
    rng = np.random.default_rng(len(names) + 10 * T)
    injection = dict(chirp_mass=28.0, mass_ratio=0.8, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.6, phase=1.1,
                     psi=0.7, ra=1.3, dec=-0.4)
    injection[key] = T_GPS
    fiducial = dict(injection, chirp_mass=28.05, mass_ratio=0.75, ra=1.31)
    x = {k: vectors[k, T] for k in names}
    y = {k: v[::-1] for k, v in x.items()}
    time = np.arange(-T + 0.5, 0.5, 1 / FS)
    noise_series = {k: 1e-23 * rng.normal(size=len(time)) if noise else 0 for k in names}
    data = {k: 2e-23 * rng.normal(size=len(time)) for k in names} if user_data else {}
    detectors = {k: Detector(k) for k in names}
    relative, exact = {}, {}
    for label, (Relative, Exact, _) in (("old", old), ("new", new)):
        copied = lambda: {k: v.copy() for k, v in data.items()}
        with contextlib.redirect_stdout(io.StringIO()):
            exact[label] = Exact(time, detectors, injection, copied(), x, y, noise_series, fmin=10, fref=20)
            try:
                relative[label] = Relative(time=time, Detectors_list=detectors, fiducial_parameters=fiducial, injection_parameters=injection,
                                           Data_list=copied(), x=x, y=y, Noise=noise_series, fmin=10, fref=20, **binning)
            except KeyError as e:  # the geocentric class on main needs H1 among the detectors
                relative[label] = repr(e)
    points = [injection, fiducial] + draws(injection, key, n_draws, seed=T)
    works = not any(isinstance(r, str) for r in relative.values())
    if not works:
        same = relative["old"] == relative["new"]
        record("relative: same exception as main without H1", 0.0 if same else np.inf, 0.0, 0, absolute=True)
    for kind, pair in (("exact", exact), ("relative", relative))[:1 + works]:
        o, n = pair["old"], pair["new"]
        snr_o, snr_n = o.compute_SNR_TD_and_waveform_data(), n.compute_SNR_TD_and_waveform_data()
        record_dict(f"{kind}: SNR of each detector", snr_n[0], snr_o[0], 1e-11)
        record(f"{kind}: network SNR", snr_n[1], snr_o[1], 1e-11)
        record_dict(f"{kind}: injected waveform", n.h_injection, o.h_injection, 0)
        record_dict(f"{kind}: data", n.Data_list, o.Data_list, 0)
        record_dict(f"{kind}: C^-1 d", n.data_times_C_inv, o.data_times_C_inv, 1e-11)
        record_dict(f"{kind}: d^T C^-1 d", n.data_times_C_inv_times_data, o.data_times_C_inv_times_data, 1e-11)
        record(f"{kind}: noise_log_likelihood", n.noise_log_likelihood(), o.noise_log_likelihood(), 1e-11)
        (ratio_o, full_o), (ratio_n, full_n) = lnL(o, points), lnL(n, points)
        record(f"{kind}: ln L ratio (absolute)", ratio_n, ratio_o, 1e-8, absolute=True)
        record(f"{kind}: ln L (absolute)", full_n, full_o, 1e-8, absolute=True)
        scatter.extend((frame, kind, float(a), float(b - a)) for a, b in zip(ratio_o, ratio_n) if np.isfinite(a))
    if not works:
        return
    o, n = relative["old"], relative["new"]
    for name in ("number_of_bins", "bin_edge_index", "time_on_edge", "bin_centre", "bin_width", "h22_fiducial"):
        record_dict(f"relative: {name}", getattr(n, name), getattr(o, name), 0)
    for k in names:
        for name, a, b in zip(("A_0", "A_1", "B_0", "B_1", "B_2", "B_3"), n.Summary_data_dict[k], o.Summary_data_dict[k]):
            record(f"relative: summary data {name}", a, b, 1e-10)


def compare_fiducial(old, new, frame, vectors):
    """Set_Fiducial_parameters: the function it minimises, and the optimum for the same random numbers, or the same exception."""
    import bilby
    key, T = "H1_time" if frame == "H1" else "geocent_time", 2
    injection = dict(chirp_mass=28.0, mass_ratio=0.8, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.6, phase=1.1,
                     psi=0.7, ra=1.3, dec=-0.4)
    injection[key] = T_GPS
    names = ("H1", "L1")
    x = {k: vectors[k, T] for k in names}
    y = {k: v[::-1] for k, v in x.items()}
    time = np.arange(-T + 0.5, 0.5, 1 / FS)
    noise = {k: 1e-23 * np.random.default_rng(3).normal(size=len(time)) for k in names}
    priors = dict(chirp_mass=bilby.core.prior.Uniform(27, 29), mass_ratio=bilby.core.prior.Uniform(0.5, 1))
    optimum, value, exceptions = [], [], []
    for classes in (old, new):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                obj = classes[2](time, {k: Detector(k) for k in names}, injection, injection, {}, x, y, noise, priors, 10, 20)
                value.append([obj.lnlike_scipy_maximize([mc, q]) for mc in (27.2, 28.0, 28.7) for q in (0.55, 0.8, 0.99)])
                np.random.seed(7)
                optimum.append(obj.optimize_fiducial_parameters(iterations=1))
            except KeyError as e:  # as on upstream/main at a56f245
                exceptions.append(repr(e))
    if exceptions:
        same = len(exceptions) == 2 and exceptions[0] == exceptions[1]
        record(f"Set_Fiducial_parameters: same exception as the reference, {exceptions[0]}", 0.0 if same else np.inf, 0.0, 0, absolute=True)
        return
    record("Set_Fiducial_parameters: function minimised (absolute)", value[1], value[0], 1e-8, absolute=True)
    record("Set_Fiducial_parameters: optimum", [optimum[1][k] for k in priors], [optimum[0][k] for k in priors], 1e-6)


def compare_higher_modes(old, new, frame, vectors, modes=((2, 2), (2, 1), (3, 3), (4, 4), (5, 5)), n_draws=20):
    """The exact class with more modes. Only the modified lalsimulation has them."""
    key, T, names = "H1_time" if frame == "H1" else "geocent_time", 2, ("H1", "L1", "V1")
    injection = dict(chirp_mass=28.0, mass_ratio=0.4, chi_1=0.3, chi_2=-0.2, luminosity_distance=700.0, theta_jn=1.1, phase=1.1,
                     psi=0.7, ra=1.3, dec=-0.4)
    injection[key] = T_GPS
    x = {k: vectors[k, T] for k in names}
    y = {k: v[::-1] for k, v in x.items()}
    time = np.arange(-T + 0.5, 0.5, 1 / FS)
    noise = {k: 1e-23 * np.random.default_rng(5).normal(size=len(time)) for k in names}
    make = lambda Exact, m: Exact(time, {k: Detector(k) for k in names}, injection, {}, x, y, noise, 10, 20, modes_to_activate=list(m))
    o, n, only_22 = make(old[1], modes), make(new[1], modes), make(new[1], modes[:1])
    size = np.linalg.norm
    assert size(n.h_injection["H1"] - only_22.h_injection["H1"]) > 0.05 * size(only_22.h_injection["H1"]), "no higher modes in the waveform"
    points = [injection] + draws(injection, key, n_draws, seed=11)
    (ratio_o, full_o), (ratio_n, full_n) = lnL(o, points), lnL(n, points)
    record("exact, 5 modes: ln L ratio (absolute)", ratio_n, ratio_o, 1e-8, absolute=True)
    record("exact, 5 modes: ln L (absolute)", full_n, full_o, 1e-8, absolute=True)
    record("exact, 5 modes: network SNR", n.compute_SNR_TD_and_waveform_data()[1], o.compute_SNR_TD_and_waveform_data()[1], 1e-11)


def main(frame, part="all", output=None):
    source = install_waveforms()
    old = load(os.path.join(reference_checkout("Relative_binning_class"), "Relative_binning_class"), frame)
    new = load(CLASSES, frame)
    for c in old + new:  # the two versions must not be mixed
        uses_scipy = "matmul_toeplitz" in c.Inner_product_C_inv_vector.__code__.co_names
        assert uses_scipy == (c in old), c
    vectors = {}
    for k in ("H1", "L1", "V1"):
        acf = acf_from_psd(design_psd(k))
        for T in (1, 2, 4, 8):
            vectors[k, T] = exact_x(acf, T * FS)
    few = dict(epsilon_array_per_detector={k: np.array([3.0, 0.8]) for k in ("H1", "L1", "V1")}, spacing=[8, 16, 200], spacing_times=[0.02, 0.05])
    sets = (("H1",), ("H1", "L1"), ("H1", "L1", "V1"))
    if part in ("detectors", "all"):
        alone = (("V1",),) if frame != "H1" else ()  # in the H1 frame, delays are relative to H1, so it is always needed
        for names, noise, user_data in itertools.product(alone + sets, (False, True), (False, True)):
            compare_case(old, new, frame, 2, names, noise, user_data, few, vectors)
    if part in ("lengths", "all"):
        for T in (1, 4, 8):
            compare_case(old, new, frame, T, sets[1], True, False, few, vectors)
        compare_case(old, new, frame, 2, sets[0], True, False, {}, vectors)  # default bins
        compare_fiducial(old, new, frame, vectors)
        if source == "modified lalsimulation":
            compare_higher_modes(old, new, frame, vectors)
    failed = 0
    for name, (n, bad, worst, tol) in results.items():
        failed += bad
        print(f"{'FAIL' if bad else 'pass'}  {name:55s} cases {n:4d}  failed {bad:3d}  worst {worst:.1e}  allowed {tol:.0e}")
    print(f"{frame} frame, {part}, waveforms: {source}. {failed} failures in {sum(r[0] for r in results.values())} comparisons, "
          f"{len(scatter)} finite ln L values")
    if output:
        json.dump(dict(results=results, scatter=scatter, waveforms=source), open(output, "w"))
    return failed


if __name__ == "__main__":
    sys.exit(bool(main(*sys.argv[1:])))
