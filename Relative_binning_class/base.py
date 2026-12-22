#!/usr/bin/env python
# coding: utf-8
"""
Shared base class for all time-domain likelihood implementations.

Provides:
- Gohberg-Semencul C^{-1} v computation (Inner_product_C_inv_vector), see GS_product.py
- weighted_inner_product
- injection_parameters / Data_list properties
- create_lalparams_with_modes (for exact-likelihood subclasses)
- noise_log_likelihood / log_likelihood
- _time_delay / _t_gps helpers (frame-dependent, used by subclasses)
"""
import bilby
import lalsimulation as ls
import lal

from GS_product import GohbergSemenculProductCache


class TimeDomainLikelihoodBase(bilby.Likelihood):
    """
    Abstract base for time-domain GW likelihoods.

    Subclasses must set self._time_key and implement _time_delay().
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Keeps the FFTs of x and y of each detector
        self.gs_products = GohbergSemenculProductCache()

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
    # LAL mode setup (used by exact-likelihood subclasses)
    # ------------------------------------------------------------------

    def create_lalparams_with_modes(self):
        lalParams = lal.CreateDict()
        ModeArray = ls.SimInspiralCreateModeArray()
        for l, m in self.modes_to_activate:
            ls.SimInspiralModeArrayActivateMode(ModeArray, l, m)
            ls.SimInspiralModeArrayActivateMode(ModeArray, l, -m)
        ls.SimInspiralWaveformParamsInsertModeArray(lalParams, ModeArray)
        self.lalParams = lalParams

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

    def log_likelihood(self, **parameters):
        return self.log_likelihood_ratio(**parameters) + self.noise_log_likelihood()
