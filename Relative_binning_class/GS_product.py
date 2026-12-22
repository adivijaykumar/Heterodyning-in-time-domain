#!/usr/bin/env python
# coding: utf-8
"""
Products with the inverse covariance matrix from its Gohberg-Semencul vectors x and y.

    C^-1 = (L_x L_x^T - L_z L_z^T) / x[0],        z = (0, y[0], ..., y[N-2]),

where L_a is the lower triangular Toeplitz matrix with first column a. Each triangular product is a convolution, so
it is done with FFTs. The spectra of x and z are computed once per (x, y) pair and reused:

    C^-1 v       6 FFTs per call
    h^T C^-1 h   3 FFTs per call, since it equals (|L_x^T h|^2 - |L_z^T h|^2) / x[0]

Both agree with the same formula written with scipy.linalg.matmul_toeplitz to rounding error.
"""
import numpy as np
from scipy import fft as sfft


class GohbergSemenculProduct:
    """
    Parameters
    ----------
    x, y : 1D arrays
        Gohberg-Semencul vectors of one detector, from Compute_x_and_y.py.
    """

    def __init__(self, x, y):
        self.x = x
        self.y = y
        x = np.asarray_chkfinite(x, dtype=float)
        y = np.asarray_chkfinite(y, dtype=float)
        if x.ndim != 1 or x.shape != y.shape:
            raise ValueError("x and y must be 1D arrays of the same length")
        self.N = len(x)
        self.x0 = x[0]
        # Long enough that the first N samples of each convolution do not wrap around
        self.n_fft = sfft.next_fast_len(2 * self.N - 1, real=True)
        self.x_spectrum = sfft.rfft(x, self.n_fft)
        self.z_spectrum = sfft.rfft(np.concatenate(([0.0], y[:-1])), self.n_fft)

    def _check(self, v):
        v = np.asarray_chkfinite(v)
        if v.shape[0] != self.N:
            raise ValueError(
                f"vector has {v.shape[0]} samples, but x and y have {self.N}"
            )
        return v

    def _transpose_products(self, v):
        """L_x^T v and L_z^T v, both with the order of the samples reversed."""
        spectrum = sfft.rfft(v[::-1], self.n_fft)
        return (
            sfft.irfft(spectrum * self.x_spectrum, self.n_fft)[: self.N],
            sfft.irfft(spectrum * self.z_spectrum, self.n_fft)[: self.N],
        )

    def _C_inv_times_real_vector(self, v):
        a, b = self._transpose_products(v)
        spectrum = sfft.rfft(a[::-1], self.n_fft) * self.x_spectrum
        spectrum -= sfft.rfft(b[::-1], self.n_fft) * self.z_spectrum
        return sfft.irfft(spectrum, self.n_fft)[: self.N] / self.x0

    def C_inv_times(self, v):
        """
        C^-1 v for a real or complex v, of shape (N,) or (N, K). The K columns are done one at a time, which is no
        slower than one batched FFT along the first axis and needs little memory beyond the result.
        """
        v = self._check(v)
        is_complex = np.iscomplexobj(v)
        columns = v.reshape(self.N, -1)
        product = np.empty(columns.shape, dtype=complex if is_complex else float)
        for i in range(columns.shape[1]):
            if is_complex:
                product[:, i].real = self._C_inv_times_real_vector(columns[:, i].real)
                product[:, i].imag = self._C_inv_times_real_vector(columns[:, i].imag)
            else:
                product[:, i] = self._C_inv_times_real_vector(columns[:, i])
        return product.reshape(v.shape)

    def h_C_inv_h(self, h):
        """h^T C^-1 h for a real h of shape (N,)."""
        a, b = self._transpose_products(self._check(h))
        return (np.dot(a, a) - np.dot(b, b)) / self.x0


class GohbergSemenculProductCache:
    """
    Keeps one GohbergSemenculProduct for each (x, y) pair, so that the spectra are computed once per detector.
    A pair is recognised by the array objects, not their values: assign new arrays to change x or y, do not modify
    them in place.
    """

    max_size = 8

    def __init__(self):
        self._products = []

    def _get(self, x, y):
        for product in self._products:
            if product.x is x and product.y is y:
                return product
        product = GohbergSemenculProduct(x, y)
        self._products = self._products[-(self.max_size - 1) :] + [product]
        return product

    def C_inv_times(self, x, y, v):
        """C^-1 v"""
        return self._get(x, y).C_inv_times(v)

    def inner_product(self, x, y, h1, h2):
        """h1^T C^-1 h2. If h1 and h2 are the same real array, this takes half as many FFTs."""
        if h1 is h2 and np.ndim(h1) == 1 and not np.iscomplexobj(h1):
            return self._get(x, y).h_C_inv_h(h1)
        return np.dot(h1, self.C_inv_times(x, y, h2))
