#!/usr/bin/env python
# coding: utf-8
"""
Compares GS_product.py with the product on the reference commit and with a direct Toeplitz solve.
Run with `python tests/regression_GS_product.py [output.json]`. Needs git, bilby and about a minute.
"""
import copy
import json
import multiprocessing
import pickle
import sys
import numpy as np
from scipy.linalg import solve_toeplitz
from reference import (FS, GW170817, GW190425, acf_from_psd, design_psd, exact_x, file_psd, reference_product)
from cepstral_x import x_and_y_from_psd_cepstrum
from GS_product import GohbergSemenculProductCache

main_product = reference_product()
TOL = 1e-11
results, failures = {}, []


def record(name, value, tol=TOL):
    n, worst = results.get(name, (0, 0.0))
    results[name] = (n + 1, max(worst, float(value)) if np.isfinite(value) else np.inf)
    if not value <= tol:
        failures.append((name, float(value)))


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or np.iscomplexobj(a) != np.iscomplexobj(b):
        return np.inf
    return np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)


def vectors(N, rng, big):
    real, imag = rng.normal(size=(2, N))
    t = np.arange(N) / FS
    first, last = np.zeros(N), np.zeros(N)
    first[0] = last[-1] = 1.0
    yield "real", real
    yield "complex", real + 1j * imag
    yield "strain scale", 1e-23 * real
    yield "chirp", np.sin(2 * np.pi * (30 * t + 20 * t ** 2)) * np.hanning(N + 2)[1:-1]
    yield "first sample only", first
    yield "last sample only", last
    yield "reversed view", real[::-1]
    yield "every second sample", np.repeat(real, 2)[::2]
    yield "float32", real.astype(np.float32)
    yield "float32 strain scale", (1e-23 * real).astype(np.float32)
    yield "complex64", (real + 1j * imag).astype(np.complex64)
    yield "integer", np.round(10 * real).astype(int)
    if not big:
        matrix = rng.normal(size=(N, 4)) + 1j * rng.normal(size=(N, 4))
        yield "real matrix", matrix.real
        yield "complex matrix", matrix
        yield "complex matrix, Fortran order", np.asfortranarray(matrix)
        yield "one-column matrix", matrix[:, :1]


def products(curve):
    rng = np.random.default_rng(0)
    acf_fft = {"white": np.full(FS * 512 + 1, 2 / FS)}
    w = np.linspace(0, np.pi, FS * 512 + 1)
    acf_fft["AR(1)"] = 2 / FS / np.abs(1 - 0.9 * np.exp(-1j * w)) ** 2
    acf_fft["design H1"], acf_fft["design V1"] = design_psd("H1"), design_psd("V1")
    acf_fft["GW170817 H1"], acf_fft["GW190425 L1"] = file_psd(GW170817), file_psd(GW190425)
    for label, psd in acf_fft.items():
        acf = acf_from_psd(psd)
        for N in (1, 2, 3, 4, 5, 8, 31, 64, 101, 511, 1000, 4095, 4096, 8191, 8192, 12289, 32768, 65536, 131072):
            exact = N <= 8192
            x = exact_x(acf, N) if exact else x_and_y_from_psd_cepstrum(psd, FS, N)[0]
            y = x[::-1]
            cache, big, worst = GohbergSemenculProductCache(), N > 40000, 0.0
            for kind, v in vectors(N, rng, big):
                if big and kind not in ("real", "complex", "chirp", "float32", "last sample only"):
                    continue
                old, new = main_product(x, y, v), cache.C_inv_times(x, y, v)
                error = rel(new, old)
                record(f"C^-1 v vs main: {kind}", error)
                if "32" not in kind and "64" not in kind:
                    worst = max(worst, error)
                if v.ndim == 1:
                    u = rng.normal(size=N)
                    for name, a in (("h1 is h2", v), ("h1 is not h2", u)):
                        b, c = np.dot(a, old), cache.inner_product(x, y, a, v)
                        # the all-zero vector (chirp at N = 1) must give exactly zero
                        scale = max(np.linalg.norm(a.astype(complex)) * np.linalg.norm(old) if a is not v else abs(b), 1e-300)
                        record(f"inner product vs main: {name}" + (" (float32)" if "32" in kind or "64" in kind else ""), abs(c - b) / scale)
                if exact and kind in ("real", "complex", "chirp", "last sample only"):
                    direct = solve_toeplitz((acf[:N], acf[:N]), v)
                    e_new, e_old = rel(new, direct), rel(old, direct)
                    record("C^-1 v vs direct solve", e_new, 1e-8)
                    record("error vs direct solve, relative to main's error", e_new / max(e_old, 1e-14), 10)
            curve.append((label, N, worst))


def cache_behaviour():
    rng = np.random.default_rng(1)
    psd = design_psd("H1")
    x = exact_x(acf_from_psd(psd), 1000)
    y, v = x[::-1].copy(), rng.normal(size=1000)
    check = lambda name, c, x, y: record("cache: " + name, max(rel(c.C_inv_times(x, y, v), main_product(x, y, v)),
                                                              abs(c.inner_product(x, y, v, v) / np.dot(v, main_product(x, y, v)) - 1)))
    cache = GohbergSemenculProductCache()
    check("first use", cache, x, y)
    x2, y2 = 2 * x, 3 * y
    check("x and y replaced", cache, x2, y2)
    check("only y replaced", cache, x2, y)
    x2[5] *= 1.5
    check("x modified in place", cache, x2, y)
    y[-3] *= 0.7
    check("y modified in place", cache, x, y)
    x3 = x.copy()
    y3 = x3[::-1]  # a view, as made by Compute_x_and_y.py
    check("y is a view of x", cache, x3, y3)
    x3 *= 1.1
    check("x and its view y modified in place", cache, x3, y3)
    many = [(x * (1 + 0.1 * i), y * (1 + 0.1 * i)) for i in range(20)]
    for _ in range(3):
        for i in rng.permutation(20):
            check("20 pairs in random order", cache, *many[i])
    for name, clone in (("pickle", lambda o: pickle.loads(pickle.dumps(o))), ("deepcopy", copy.deepcopy)):
        xc, yc, cc = clone((x, y, cache))
        check(name, cc, xc, yc)
        check(name + ", other arrays", cc, *many[3])
    for method in ("fork", "spawn"):
        with multiprocessing.get_context(method).Pool(3) as pool:
            for i, r in enumerate(pool.map(worker, [(cache, *many[i % 4], v) for i in range(12)])):
                record(f"cache: 3 processes ({method})", rel(r, main_product(*many[i % 4], v)))


def worker(args):
    cache, x, y, v = args
    return cache.C_inv_times(x, y, v)


def errors():
    """Bad input: the same exception as main, or NaN in the same places."""
    x = exact_x(0.5 ** np.arange(64.0), 64)
    nan, inf = np.ones(64), np.ones(64)
    nan[7], inf[7] = np.nan, np.inf
    cache = GohbergSemenculProductCache()
    for v in (nan, inf, nan * 1j, np.outer(nan, [1, 2]), np.ones(63), np.ones(65), np.ones((63, 2)), np.ones((64, 2, 2)), 1.0):
        out = []
        for f in (main_product, cache.C_inv_times):
            try:
                with np.errstate(invalid="ignore"):
                    out.append(np.isnan(f(x, x[::-1], v)))
            except Exception as e:
                out.append(type(e))
        same = out[0] is out[1] if isinstance(out[0], type) else np.array_equal(*out)
        record("same exception or NaN as main for bad input", 0.0 if same else np.inf)


if __name__ == "__main__":
    curve = []
    products(curve)
    cache_behaviour()
    errors()
    for name, (n, worst) in results.items():
        bad = sum(f[0] == name for f in failures)
        print(f"{'FAIL' if bad else 'pass'}  {name:55s} cases {n:4d}  failed {bad:3d}  worst {worst:.1e}")
    if len(sys.argv) > 1:
        json.dump(dict(results=results, curve=curve), open(sys.argv[1], "w"), indent=1)
    print(f"{len(failures)} failures in {sum(n for n, _ in results.values())} comparisons")
    sys.exit(bool(failures))
