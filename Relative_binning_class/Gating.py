#!/usr/bin/env python
# coding: utf-8
"""
Inverse covariance with gates: samples of the data that are left out of the likelihood, such as those with a glitch.

Leaving out the samples G of stationary noise means deleting their rows and columns from the covariance matrix C, not
from its inverse. With Q = C^-1, the inverse covariance of the samples that are kept, padded with zeros at G, is

    C_g^-1 v = Q (v - E w),        w = Q_GG^-1 (Q v)_G,

where E w is w at the samples G and zero elsewhere. Then C_g^-1 E = 0: the values of the data and of the signal inside
a gate do not matter. It is the same as marginalizing over an arbitrary glitch inside the gates with a flat prior.

G can be the union of several gates. Q_GG then also has the blocks between different gates, so noise that is correlated
across the short stretch between two gates is treated correctly.

Q is applied with the Gohberg-Semencul vectors x and y (GS_product.py), so nothing of size N x N or N x N_g is stored,
with N_g the number of gated samples. The cost of C_g^-1 v is two products with Q, and that of the set-up is one product
for each gate plus a Cholesky factorization of the N_g x N_g matrix Q_GG.

The formula holds for any covariance matrix. For noise that is not stationary, Q comes from a covariance solver
(SolverProduct), and the set-up needs one product for each gated sample.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def merge_gates(gates):
    """
    Sort the gates (start, end), and merge those that overlap or touch.
    """
    merged = []
    for start, end in sorted((float(start), float(end)) for start, end in gates):
        if not start < end:
            raise ValueError(f"The start of the gate ({start}, {end}) must be before its end.")
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [tuple(gate) for gate in merged]


def get_gated_slices(time, gates):
    """
    Slices of the time array inside each gate, start <= time < end. Gates without any sample are an error.

    Parameters
    ----------
    time : 1D array
    gates : list of tuples
        Start and end of each gate, in the units of `time`.
    """
    slices = []
    for start, end in merge_gates(gates):
        first, last = np.searchsorted(time, (start, end), side="left")
        if first == last:
            raise ValueError(f"The gate ({start}, {end}) contains no sample of the time array.")
        if slices and slices[-1].stop == first:
            slices[-1] = slice(slices[-1].start, int(last))
        else:
            slices.append(slice(int(first), int(last)))
    if sum(s.stop - s.start for s in slices) == len(time):
        raise ValueError("The gates cover all the data.")
    return slices


def get_block_of_inverse(product, slices):
    """
    Q_GG, the rows and columns of Q = C^-1 inside the gates.

    The first column of each block comes from a product with Q. The others follow from

        Q[i+1, j+1] = Q[i, j] + (x[i+1] x[j+1] - x[N-1-i] x[N-1-j]) / x[0],

    which only runs over the length of a gate, so rounding errors do not build up over the time array.

    Parameters
    ----------
    product : GohbergSemenculProduct or SolverProduct
    slices : list of slices
    """
    if isinstance(product, SolverProduct):
        return product.get_block_of_inverse(slices)
    x, N = np.asarray(product.x, dtype=float), product.N
    offsets = np.concatenate(([0], np.cumsum([s.stop - s.start for s in slices])))
    Q_GG = np.empty((offsets[-1], offsets[-1]))
    unit_vector = np.zeros(N)
    first_columns = []
    for s in slices:
        unit_vector[s.start] = 1
        first_columns.append(product.C_inv_times(unit_vector))
        unit_vector[s.start] = 0

    for a, rows in enumerate(slices):
        for b, columns in enumerate(slices[: a + 1]):
            block = np.empty((rows.stop - rows.start, columns.stop - columns.start))
            block[:, 0] = first_columns[b][rows]
            block[0] = first_columns[a][columns]
            i, j = np.arange(rows.start, rows.stop - 1), np.arange(columns.start, columns.stop - 1)
            for n in range(len(i)):
                block[n + 1, 1:] = block[n, :-1] + (
                    x[i[n] + 1] * x[j + 1] - x[N - 1 - i[n]] * x[N - 1 - j]
                ) / x[0]
            where = slice(offsets[a], offsets[a + 1]), slice(offsets[b], offsets[b + 1])
            Q_GG[where] = block
            Q_GG[where[::-1]] = block.T
    return (Q_GG + Q_GG.T) / 2


class SolverProduct:
    """
    Products with the inverse covariance from a covariance solver. It has the methods of GohbergSemenculProduct.

    Parameters
    ----------
    solver : object with a method apply_C_inv(v)
        Such as those of ACF_noise_and_covariance_matrix_data/covariance_solver.py. v has shape (N,) or (N, K), and is
        real or complex.
    N : int
        Number of samples.
    """

    def __init__(self, solver, N):
        self.solver = solver
        self.N = N

    def C_inv_times(self, v):
        """C^-1 v for a real or complex v, of shape (N,) or (N, K)."""
        return self.solver.apply_C_inv(np.asarray(v))

    def inner_product(self, h1, h2):
        """h1^T C^-1 h2"""
        return np.dot(h1, self.C_inv_times(h2))

    def get_block_of_inverse(self, slices, chunk_size=64):
        """The rows and columns of C^-1 inside the gates, from its products with unit vectors."""
        gated = np.concatenate([np.arange(s.start, s.stop) for s in slices])
        block = np.empty((len(gated), len(gated)))
        for i in range(0, len(gated), chunk_size):
            columns = gated[i : i + chunk_size]
            unit_vectors = np.zeros((self.N, len(columns)))
            unit_vectors[columns, np.arange(len(columns))] = 1
            block[:, i : i + chunk_size] = self.C_inv_times(unit_vectors)[gated]
        return (block + block.T) / 2


class GatedInverseCovariance:
    """
    Products with the inverse covariance of the samples outside the gates. It has the methods of GohbergSemenculProduct.

    Parameters
    ----------
    product : GohbergSemenculProduct or SolverProduct
        Products with the inverse covariance Q of all the samples.
    slices : list of slices
        Samples inside each gate, from get_gated_slices.
    """

    def __init__(self, product, slices):
        self.product = product
        self.slices = slices
        self.N = product.N
        self.gated = np.zeros(self.N, dtype=bool)
        for s in slices:
            self.gated[s] = True
        self.Q_GG_cholesky = cho_factor(get_block_of_inverse(product, slices), lower=True)

    @property
    def number_of_gated_samples(self):
        return len(self.Q_GG_cholesky[0])

    def _set_to_zero(self, v):
        """
        Copy of v that is zero inside the gates. The result does not depend on these values, and without them a loud
        glitch causes no rounding errors.
        """
        v = np.array(v, dtype=complex if np.iscomplexobj(v) else float)
        if v.ndim not in (1, 2) or v.shape[0] != self.N:
            raise ValueError(f"expected shape ({self.N},) or ({self.N}, K) to match x and y, not {v.shape}")
        v[self.gated] = 0
        return v

    def C_inv_times(self, v):
        """
        C_g^-1 v for a real or complex v, of shape (N,) or (N, K). It is zero inside the gates.
        """
        v = self._set_to_zero(v)
        Q_v = self.product.C_inv_times(v)
        # In place of v, since v is zero inside the gates
        v[self.gated] = -cho_solve(self.Q_GG_cholesky, Q_v[self.gated])
        product = self.product.C_inv_times(v)
        product[self.gated] = 0
        return product

    def h_C_inv_h(self, h):
        """
        h^T C_g^-1 h for a real h of shape (N,). This needs one product with Q instead of two.
        """
        h = self._set_to_zero(h)
        Q_h = self.product.C_inv_times(h)
        return np.dot(h, Q_h) - self._lost(Q_h)

    def _lost(self, Q_h):
        Q_h_gated = Q_h[self.gated]
        return np.dot(Q_h_gated, cho_solve(self.Q_GG_cholesky, Q_h_gated))

    def lost_inner_product(self, h):
        """
        h^T Q h - h^T C_g^-1 h = (Q h)_G^T Q_GG^-1 (Q h)_G: the part of the squared optimal SNR of a real h that
        is lost to the gates. Unlike the products above, it depends on h inside the gates.
        """
        return self._lost(self.product.C_inv_times(np.asarray(h, dtype=float)))

    def inner_product(self, h1, h2):
        """h1^T C_g^-1 h2"""
        if h1 is h2 and np.ndim(h1) == 1 and not np.iscomplexobj(h1):
            return self.h_C_inv_h(h1)
        return np.dot(h1, self.C_inv_times(h2))

    def log_determinant_change(self):
        """
        ln|C_KK| - ln|C| = ln|Q_GG|, with C_KK the covariance matrix of the samples that are kept. The likelihood
        classes leave it out, since it does not depend on the signal. It is needed to compare different gates.
        """
        return 2 * np.sum(np.log(np.diag(self.Q_GG_cholesky[0])))
