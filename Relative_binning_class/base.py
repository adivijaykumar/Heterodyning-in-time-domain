#!/usr/bin/env python
# coding: utf-8
"""
Shared base class for all time-domain likelihood implementations.

Provides:
- Gohberg-Semencul C^{-1} v computation (Inner_product_C_inv_vector), see GS_product.py
- weighted_inner_product
- C_inv_times / inner_product of one detector, which leave out the samples inside gates, see Gating.py, and use the
  covariance solver of the detector if it has one
- a gate where the waveform of a light binary is aliased, see Aliasing.py
- injection_parameters / Data_list properties
- noise_log_likelihood / log_likelihood
- _time_delay / _t_gps helpers (frame-dependent, used by subclasses)
"""
import bilby
import numpy as np

from Aliasing import get_aliased_interval
from GS_product import GohbergSemenculProduct, GohbergSemenculProductCache
from Gating import GatedInverseCovariance, SolverProduct, get_gated_slices


class TimeDomainLikelihoodBase(bilby.Likelihood):
    """
    Abstract base for time-domain GW likelihoods.

    Subclasses must set self._time_key and implement _time_delay().
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keeps the FFTs of x and y of each detector
        self.gs_products = GohbergSemenculProductCache()
        self.solver_products = {}
        self.gated_covariance = {}

    # ------------------------------------------------------------------
    # Gohberg-Semencul C^{-1} v
    # ------------------------------------------------------------------

    def Inner_product_C_inv_vector(self, x, y, v):
        """
        Compute C^{-1} v using the Gohberg-Semencul representation.

        C^{-1} v = (1/x[0]) [ L(x) L(x)^T v - L(Jy) L(Jy)^T v ]

        where L(w) is the lower-triangular Toeplitz matrix with first column w.
        Each matrix-vector product is O(N log N) via FFT. The FFTs of x and y
        are computed once per detector and reused.
        """
        return self.gs_products.C_inv_times(x, y, v)

    def weighted_inner_product(self, x, y, h1, h2):
        """Return (h1, C^{-1} h2). Faster if h1 and h2 are the same real array."""
        return self.gs_products.inner_product(x, y, h1, h2)

    # ------------------------------------------------------------------
    # Inner products of one detector, without the samples inside its gates
    # ------------------------------------------------------------------

    def set_solver(self, solver):
        """
        Set the covariance solver of each detector whose noise is not described by x and y. Call it before set_gates.

        Parameters
        ----------
        solver : dict or None
            Mapping detector name -> object with a method apply_C_inv(v) that returns C^-1 v, such as those of
            ACF_noise_and_covariance_matrix_data/covariance_solver.py. The other detectors use x and y.
        """
        self.solver = dict(solver or {})
        unknown = set(self.solver) - set(self.Detectors_list)
        if unknown:
            raise ValueError(f"Solvers for detectors that are not in Detectors_list: {sorted(unknown)}")
        self.solver_products = {k: SolverProduct(s, len(self.time)) for k, s in self.solver.items()}

    def set_gates(self, gates, gate_aliased_merger=False):
        """
        Set up the inverse covariance of each detector that has gates. Call it before any inner product is computed.

        Parameters
        ----------
        gates : dict or None
            Mapping detector name -> list of (start, end), in the units of `time`.
        gate_aliased_merger : bool, optional (default=False)
            If True, add a gate where the waveform of `injection_parameters` is aliased, see get_merger_gates.
        """
        self.gates = {k: list(g) for k, g in (gates or {}).items() if len(g)}
        unknown = set(self.gates) - set(self.Detectors_list)
        if unknown:
            raise ValueError(f"Gates for detectors that are not in Detectors_list: {sorted(unknown)}")
        self.merger_gates = self.get_merger_gates() if gate_aliased_merger else {}
        for k, gate in self.merger_gates.items():
            self.gates[k] = self.gates.get(k, []) + [gate]
        self.gated_covariance = {
            k: GatedInverseCovariance(
                self.solver_products[k] if k in self.solver_products else GohbergSemenculProduct(self.x[k], self.y[k]),
                get_gated_slices(self.time, g),
            )
            for k, g in self.gates.items()
        }

    def get_merger_gates(self):
        """
        Gate of each detector, as (start, end) in the units of `time`, where the waveform of `injection_parameters` is
        aliased. It is empty if the waveform stays below the Nyquist frequency, or if the merger is not in the data.
        """
        sampling_frequency = (len(self.time) - 1) / (self.time[-1] - self.time[0])
        interval = get_aliased_interval(
            lambda times: self.waveform(self.injection_parameters, times), sampling_frequency
        )
        if interval is None:
            return {}
        gates = {}
        for k, det in self.Detectors_list.items():
            merger = 0 if self.data_times == "arrival" else self._time_delay(self.injection_parameters, det)
            start, end = merger + interval[0], merger + interval[1]
            if np.any((self.time >= start) & (self.time < end)):
                gates[k] = (start, end)
        if gates:
            bilby.core.utils.logger.info(
                f"The waveform is aliased at {sampling_frequency:g} Hz. The data from {-1e3 * interval[0]:.1f} ms before to "
                f"{1e3 * interval[1]:.1f} ms after the merger are left out (gate_aliased_merger)."
            )
        return gates

    def _data_outside_gates(self, detector):
        """Data of a detector, with zeros inside its gates. The data can be NaN there, as in the gaps of GWOSC files."""
        data = self.Data_list[detector]
        if detector in self.gated_covariance:
            data = np.where(self.gated_covariance[detector].gated, 0, data)
        return data

    def C_inv_times(self, detector, v):
        """C^{-1} v for the noise of a detector, given by its name. Samples inside its gates are left out."""
        if detector in self.gated_covariance:
            return self.gated_covariance[detector].C_inv_times(v)
        if detector in self.solver_products:
            return self.solver_products[detector].C_inv_times(v)
        return self.Inner_product_C_inv_vector(self.x[detector], self.y[detector], v)

    def inner_product(self, detector, h1, h2):
        """(h1, C^{-1} h2) for the noise of a detector, given by its name. Samples inside its gates are left out."""
        if detector in self.gated_covariance:
            return self.gated_covariance[detector].inner_product(h1, h2)
        if detector in self.solver_products:
            return self.solver_products[detector].inner_product(h1, h2)
        return self.weighted_inner_product(self.x[detector], self.y[detector], h1, h2)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def injection_parameters(self):
        return self._injection_parameters

    @injection_parameters.setter
    def injection_parameters(self, new_params):
        self._injection_parameters = new_params.copy()
        self._Data_list = {}

    @property
    def Data_list(self):
        return self._Data_list

    # ------------------------------------------------------------------
    # Frame-dependent time helpers (overridden/used by subclasses)
    # ------------------------------------------------------------------

    def _time_delay(self, params, detector):
        """
        Return the time delay to `detector` for the given parameter dict.
        Dispatches on self._time_key set by the subclass constructor.
        """
        if self._time_key == "geocent_time":
            return detector.time_delay_from_earth_center(
                right_ascension=params["ra"],
                declination=params["dec"],
                t_gps=params["geocent_time"],
            )
        else:
            return detector.time_delay_from_detector(
                other_detector=self.Detectors_list["H1"],
                right_ascension=params["ra"],
                declination=params["dec"],
                t_gps=params["H1_time"],
            )

    def _set_data_times(self, data_times):
        if data_times not in ("arrival", "common"):
            raise ValueError(f"data_times must be 'arrival' or 'common', got {data_times!r}")
        self.data_times = data_times

    def _data_times_of_detector(self, t_delay_injection):
        """
        Times of the data of a detector, minus the time of the injection at the geocentre or in H1 (see `frame`).
        """
        return self.time + t_delay_injection if self.data_times == "arrival" else self.time

    def _antenna_pattern(self, params, detector):
        """Return (F_plus, F_cross) for detector at the given parameters."""
        return detector.antenna_pattern(
            right_ascension=params["ra"],
            declination=params["dec"],
            polarization=params["psi"],
            t_gps=params[self._time_key],
        )

    # ------------------------------------------------------------------
    # Likelihoods
    # ------------------------------------------------------------------

    def noise_log_likelihood(self):
        if self.noise_log_likelihood_value is None:
            self.noise_log_likelihood_value = -0.5 * sum(
                self.data_times_C_inv_times_data[k]
                for k in self.Detectors_list
            )
        return self.noise_log_likelihood_value

    def _get_parameters(self, parameters, keywords):
        """
        Parameters of a likelihood call, given as a dict (bilby >= 2.7), as keywords, or in self.parameters (older bilby).
        """
        if parameters is None and not keywords:
            return self.parameters
        return {**(parameters or {}), **keywords}

    def log_likelihood(self, parameters=None, **keywords):
        return self.log_likelihood_ratio(parameters, **keywords) + self.noise_log_likelihood()
