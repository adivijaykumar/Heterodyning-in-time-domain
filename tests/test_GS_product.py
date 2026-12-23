#!/usr/bin/env python
# coding: utf-8
"""
Tests of GS_product.py against the dense inverse and the same formula in scipy. These need only numpy and scipy.
Run with `python tests/test_GS_product.py` or with pytest.
"""
import os
import pickle
import sys
import numpy as np
from scipy.linalg import matmul_toeplitz, solve_toeplitz, toeplitz

sys.path.append(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "Relative_binning_class"
    )
)
from GS_product import GohbergSemenculProduct, GohbergSemenculProductCache


def x_and_y(N):
    """Exact x and y of a noise model with a decaying oscillation, and its autocovariance."""
    k = np.arange(N)
    acf = 0.95 ** k * np.cos(0.3 * k) + 0.2 * (k == 0)
    x = solve_toeplitz((acf, acf), (k == 0).astype(float))
    return x, x[::-1], acf


def matmul_toeplitz_product(x, y, v):
    """The Gohberg-Semencul formula with four scipy Toeplitz products."""
    zeros = np.zeros(len(x) - 1)
    z = np.concatenate(([0.0], y[:-1]))
    first = matmul_toeplitz((np.r_[x[0], zeros], x), v)
    second = matmul_toeplitz((np.zeros(len(x)), z), v)
    return (
        matmul_toeplitz((x, np.r_[x[0], zeros]), first)
        - matmul_toeplitz((z, np.zeros(len(x))), second)
    ) / x[0]


def assert_close(a, b, rtol=1e-12):
    assert np.shape(a) == np.shape(b)
    assert np.max(np.abs(a - b)) <= rtol * np.max(np.abs(b))


def raises_value_error(function, *args):
    try:
        function(*args)
    except ValueError:
        return True
    return False


def test_matches_dense_inverse():
    rng = np.random.default_rng(0)
    for N in (1, 2, 3, 64, 257, 600):
        x, y, acf = x_and_y(N)
        C_inv = np.linalg.inv(toeplitz(acf))
        product = GohbergSemenculProduct(x, y)
        v = rng.normal(size=N)
        assert_close(product.C_inv_times(v), C_inv @ v, 1e-11)
        assert_close(product.h_C_inv_h(v), v @ C_inv @ v, 1e-11)


def test_matches_matmul_toeplitz():
    rng = np.random.default_rng(1)
    for N in (4096, 8192, 10000):
        x, y, _ = x_and_y(N)
        product = GohbergSemenculProduct(x, y)
        v = rng.normal(size=N)
        expected = matmul_toeplitz_product(x, y, v)
        assert_close(product.C_inv_times(v), expected)
        assert_close(product.h_C_inv_h(v), v @ expected)


def test_y_need_not_be_reversed_x():
    rng = np.random.default_rng(2)
    x, _, _ = x_and_y(500)
    y = x[::-1] + 0.1 * rng.normal(size=500)
    v = rng.normal(size=500)
    product = GohbergSemenculProduct(x, y)
    expected = matmul_toeplitz_product(x, y, v)
    assert_close(product.C_inv_times(v), expected)
    assert_close(product.h_C_inv_h(v), v @ expected, 1e-11)


def test_complex_and_matrix_input():
    rng = np.random.default_rng(3)
    x, y, _ = x_and_y(500)
    product = GohbergSemenculProduct(x, y)
    real = rng.normal(size=(500, 7))
    matrix = real + 1j * rng.normal(size=(500, 7))
    for v in (real, matrix, matrix[:, 0], np.asfortranarray(matrix)):
        assert_close(product.C_inv_times(v), matmul_toeplitz_product(x, y, v))


def test_inner_product():
    rng = np.random.default_rng(4)
    x, y, _ = x_and_y(500)
    cache = GohbergSemenculProductCache()
    h1, h2 = rng.normal(size=(2, 500))
    h_complex = h1 + 1j * h2
    for a, b in ((h1, h2), (h1, h1), (h1, h1.copy()), (h_complex, h_complex)):
        expected = np.dot(a, matmul_toeplitz_product(x, y, b))
        assert abs(cache.inner_product(x, y, a, b) - expected) <= 1e-11 * abs(expected)


def test_cache_uses_the_right_vectors():
    rng = np.random.default_rng(5)
    v = rng.normal(size=300)
    x, y, _ = x_and_y(300)
    pairs = [(x * s, y * s) for s in range(1, 13)]  # more pairs than the cache holds
    cache = GohbergSemenculProductCache()
    for _ in range(2):
        for a, b in pairs:
            assert_close(cache.C_inv_times(a, b, v), matmul_toeplitz_product(a, b, v))
            assert len(cache._products) <= cache.max_size
    assert cache._get(*pairs[-1]) is cache._get(*pairs[-1])
    assert cache._get(pairs[-1][0].copy(), pairs[-1][1]) is not cache._get(*pairs[-1])


def test_cache_can_be_pickled():
    x, y, _ = x_and_y(300)
    v = np.arange(300.0)
    cache = GohbergSemenculProductCache()
    expected = cache.C_inv_times(x, y, v)
    x2, y2, cache2 = pickle.loads(pickle.dumps((x, y, cache)))
    assert cache2._products[0].x is x2
    assert_close(cache2.C_inv_times(x2, y2, v), expected)


def test_cache_notices_changes_in_place():
    x, _, _ = x_and_y(300)
    y = x[::-1]  # a view of x, as made by Compute_x_and_y.py
    v = np.arange(300.0)
    cache = GohbergSemenculProductCache()
    cache.C_inv_times(x, y, v)
    x[4] *= 1.5
    expected = matmul_toeplitz_product(x, y, v)
    assert_close(cache.C_inv_times(x, y, v), expected)
    assert_close(cache.inner_product(x, y, v, v), v @ expected)
    assert len(cache._products) == 1


def test_single_precision_input_is_computed_in_double_precision():
    rng = np.random.default_rng(6)
    x, y, _ = x_and_y(500)
    cache = GohbergSemenculProductCache()
    real = (1e-23 * rng.normal(size=500)).astype(np.float32)
    for v in (real, (real + 1j * real[::-1]).astype(np.complex64)):
        expected = matmul_toeplitz_product(x, y, v)
        assert_close(cache.C_inv_times(x, y, v), expected)
    assert_close(cache.inner_product(x, y, real, real), real @ matmul_toeplitz_product(x, y, real))


def test_nan_gives_nan():
    # As with matmul_toeplitz: a NaN waveform must give a NaN likelihood, not stop the sampler with an exception
    x, y, _ = x_and_y(100)
    cache = GohbergSemenculProductCache()
    for value in (np.nan, np.inf):
        bad = np.ones(100)
        bad[3] = value
        assert np.all(np.isnan(cache.C_inv_times(x, y, bad)))
        assert np.isnan(cache.inner_product(x, y, bad, bad))


def test_rejects_wrong_shapes():
    x, y, _ = x_and_y(100)
    product = GohbergSemenculProduct(x, y)
    for function in (product.C_inv_times, product.h_C_inv_h):
        for shape in (99, 101, (100, 2, 2)):
            assert raises_value_error(function, np.ones(shape))
    assert raises_value_error(GohbergSemenculProduct, x, y[:-1])


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, test in tests:
        test()
        print("ok  ", name)
    print(f"{len(tests)} passed")
