#!/usr/bin/env python
# coding: utf-8
"""
Regression tests of Compute_x_and_y.py and Noise.py, run as a user would run them, against the reference commit.

    python tests/regression_pipeline.py [script|noise|spacing|rate ...]      (all four if none is given)

  script  : pickles of Compute_x_and_y.py at 1 to 16 s are identical to the reference; at 32 s they pass the checks
  noise   : Noise.noise_realisation_from_psd is identical for the same seed; for the new function and the x, y made
            from the same PSD files, d^T C^-1 d has the mean N and variance 2N of a chi-squared variable
  spacing : what condition_psd does to a PSD file that is not uniformly spaced (reported, not a pass or fail)
  rate    : exact and cepstral paths at other sampling frequencies (reported, not a pass or fail)
Needs git, dill and bilby. pycbc is replaced by a stub.
"""
import contextlib
import io
import os
import re
import sys
import tempfile
import types
import numpy as np
import bilby
import dill
from reference import (FS, GW170817, GW190425, PIPELINE, PSD_FILES, PSDS_V1, acf_from_psd, reference_checkout)
from GS_product import GohbergSemenculProduct

bilby.core.utils.logger.setLevel("ERROR")
failures = []


def report(ok, text):
    print(("pass  " if ok else "FAIL  ") + text, flush=True)
    if not ok:
        failures.append(text)


def run_script(folder, **settings):
    """Run Compute_x_and_y.py with some of its settings replaced. Returns its pickle and printed output."""
    pycbc, detector = types.ModuleType("pycbc"), types.ModuleType("pycbc.detector")
    detector.Detector = pycbc.detector = lambda name: name
    sys.modules.update({"pycbc": pycbc, "pycbc.detector": detector})
    path = os.path.join(folder, "Compute_x_and_y.py")
    source = open(path).read()
    for key, value in settings.items():
        source, n = re.subn(rf"^{key} = .*$", lambda _: f"{key} = {value!r}", source, flags=re.M)
        assert n == 1, key
    here, printed = os.getcwd(), io.StringIO()
    with tempfile.TemporaryDirectory() as out:
        os.chdir(out)
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(source, path, "exec"), {"__name__": "__main__"})
            with open(f"x_and_y_{settings.get('duration', 2)}_sec.pkl", "rb") as f:
                return dill.load(f), printed.getvalue()
        finally:
            os.chdir(here)


def load_noise(folder):
    module = types.ModuleType("Noise")
    exec(compile(open(os.path.join(folder, "Noise.py")).read(), "Noise.py", "exec"), module.__dict__)
    return module


def script(main_folder):
    for T in (1, 2, 4, 8, 16):
        old, new = run_script(main_folder, duration=T)[0], run_script(PIPELINE, duration=T)[0]
        same = all(np.array_equal(old[a][k], new[a][k]) for a in "xy" for k in old["x"])
        report(same and list(old["x"]) == list(new["x"]), f"Compute_x_and_y.py, default settings, {T} s: x and y identical to the reference")
    printed = run_script(PIPELINE, duration=32)[1]
    report(printed.count("x from cepstral") == 3, "Compute_x_and_y.py, default settings, 32 s: cepstral x accepted for all three detectors")
    for method in ("toeplitz", "cepstral"):
        new = run_script(PIPELINE, duration=2, method=method)[0]
        old = run_script(main_folder, duration=2)[0]
        worst = max(np.max(np.abs(old["x"][k] - new["x"][k])) / old["x"][k][0] for k in old["x"])
        report(worst < 1e-9, f'method = "{method}", 2 s: x equals the reference to {worst:.0e} (the cepstral x is rejected at 2 s)')
    try:
        run_script(PIPELINE, method="exact")
        report(False, "an unknown method raises ValueError")
    except ValueError:
        report(True, "an unknown method raises ValueError")


def noise(main_folder):
    files = {"H1": os.path.join(PSD_FILES, GW170817), "L1": os.path.join(PSD_FILES, GW190425), "V1": os.path.join(PSD_FILES, PSDS_V1)}
    old, new = load_noise(main_folder), load_noise(PIPELINE)
    old.Psd_files = new.Psd_files = files
    for T in (2, 8):
        for seed in (0, 1):
            series = []
            for module in (old, new):
                bilby.core.utils.random.seed(seed)
                series.append({k: v.copy() for k, v in module.noise_realisation_from_psd(T, files).items()})
            report(all(np.array_equal(series[0][k], series[1][k]) for k in files), f"noise_realisation_from_psd, {T} s, seed {seed}: identical to the reference")
    a, b, c = (new.noise_realisation_from_conditioned_psd(2, files, seed=s) for s in (5, 5, 6))
    report(all(np.array_equal(a[k], b[k]) and not np.array_equal(a[k], c[k]) and len(a[k]) == 2 * FS for k in files),
           "noise_realisation_from_conditioned_psd: reproducible for a seed, different for another seed, right length")
    n_seeds = 30
    for T in (2, 8, 32):
        xy, printed = run_script(PIPELINE, duration=T, psd_files=files)
        products = {k: GohbergSemenculProduct(xy["x"][k], xy["y"][k]) for k in files}
        z = {k: [] for k in files}
        for seed in range(n_seeds):
            d = new.noise_realisation_from_conditioned_psd(T, files, seed=seed)
            for k in files:
                z[k].append((products[k].h_C_inv_h(d[k]) / (T * FS) - 1) / np.sqrt(2 / (T * FS)))
        for k in files:
            mean, std = np.mean(z[k]), np.std(z[k], ddof=1)
            ok = abs(mean) < 4 / np.sqrt(n_seeds) and 0.5 < std < 1.6
            report(ok, f"d^T C^-1 d / N, {k}, {T} s, {n_seeds} seeds: mean {1 + mean * np.sqrt(2 / (T * FS)):.5f}, "
                       f"offset {mean:+.2f} and scatter {std:.2f} in units of the expected scatter")
        if T == 32:
            print("      " + "\n      ".join(l for l in printed.splitlines() if "x from" in l))


def spacing(_):
    from cepstral_x import condition_psd, gs_residual, x_and_y_from_psd_cepstrum, zeros_outside_unit_circle
    folder = os.path.join(os.path.dirname(bilby.__file__), "gw", "detector", "noise_curves")
    grid = np.arange(1024 * FS // 2 + 1) / 1024
    for name in ("aLIGO_ZERO_DET_high_P_psd.txt", "AdV_psd.txt", "aLIGO_late_psd.txt"):
        f, S = np.loadtxt(os.path.join(folder, name), unpack=True)
        band = f >= 20
        step = np.diff(f[band])
        points = max(1, int(round(0.25 / step[0])))
        used, right = condition_psd(f, S, grid, fmin=20.0), condition_psd(f, S, grid, fmin=20.0, smooth_hz=None)
        inside = (grid >= 20) & (grid <= min(f[-1], FS / 2))
        change = np.abs(np.log(used / right))[inside]
        x = x_and_y_from_psd_cepstrum(used, FS, 32 * FS)[0]
        print(f"note  {name}: spacing {step[0]:.3f} to {step[f[band][:-1] < 2048][-1]:.2f} Hz, so 0.25 Hz becomes {points} points = {points * step[0]:.2f} Hz at 20 Hz and "
              f"{points * step[f[band][:-1] < 2048][-1]:.1f} Hz at 2 kHz; largest change of S {100 * (np.exp(change.max()) - 1):.1f}% at {grid[inside][change.argmax()]:.0f} Hz, "
              f"median {100 * np.median(change):.2f}%; 32 s: residual {gs_residual(acf_from_psd(used), x):.0e}, zeros {zeros_outside_unit_circle(x)}")
    # a uniform file with a narrow line, and the same file with a gap in its frequencies
    f = np.arange(20 * 64, 1024 * 64) / 64
    S = 1e-46 * (1 + 1e4 / (1 + ((f - 300) / 0.05) ** 2))
    keep = (f < 100) | (f > 101)
    a, b = condition_psd(f, S, grid, fmin=20.0), condition_psd(f[keep], S[keep], grid, fmin=20.0)
    print(f"note  uniform file with 1 Hz missing: largest change of S {np.max(np.abs(b / a - 1)):.1e}")


def rate(main_folder):
    for fs in (2048, 4096, 8192):
        T = 2 if fs == 8192 else 4  # the script cuts the ACF at duration * sampling_frequency samples
        exact = run_script(PIPELINE, duration=T, sampling_frequency=fs, method="toeplitz")[0]
        main = run_script(main_folder, duration=T, sampling_frequency=fs)[0]
        cepstral, printed = run_script(PIPELINE, duration=T, sampling_frequency=fs, method="cepstral")
        ratio = [cepstral["x"][k][0] / exact["x"][k][0] for k in exact["x"]]
        same = all(np.array_equal(main["x"][k], exact["x"][k]) for k in main["x"])
        print(f"note  sampling_frequency = {fs}: x[0] of the cepstral path (same PSD, checked) / exact path = {min(ratio):.4f} to {max(ratio):.4f}, "
              f"exact path identical to the reference: {same}")


if __name__ == "__main__":
    main_folder = os.path.join(reference_checkout("ACF_noise_and_covariance_matrix_data"), "ACF_noise_and_covariance_matrix_data")
    for name in sys.argv[1:] or ("script", "noise", "spacing", "rate"):
        {"script": script, "noise": noise, "spacing": spacing, "rate": rate}[name](main_folder)
    print(f"{len(failures)} failures")
    sys.exit(bool(failures))
