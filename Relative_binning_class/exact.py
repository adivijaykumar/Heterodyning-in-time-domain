#!/usr/bin/env python
# coding: utf-8
"""
Exact time-domain likelihood (no heterodyning).

A single class parameterised by `frame`:
  frame='geocent'  → time delays from geocentre, samples geocent_time
  frame='H1'       → time delays relative to H1 detector, samples H1_time
"""
import numpy as np

from base import TimeDomainLikelihoodBase
from Waveform_backends import get_waveform_backend


class ExactLikelihoodTimeDomain(TimeDomainLikelihoodBase):
    """
    Exact time-domain Gaussian likelihood using Gohberg-Semencul C^{-1}.

    Parameters
    ----------
    time : 1D array
        Time samples at which data are defined.
    Detectors_list : dict
        Mapping detector name -> pycbc.detector.Detector instance.
    injection_parameters : dict
        True signal parameters.
    Data_list : dict or None
        Pre-computed data per detector.  If None or empty the data are
        generated from the injection.
    x, y : dict
        Gohberg-Semencul vectors per detector (keyed by detector name).
    Noise : dict
        Noise realisations per detector.
    fmin, fref : float
    modes_to_activate : list of (l, m) tuples
    frame : {'geocent', 'H1'}
        Reference frame for the arrival time parameter.
    waveform_backend : {'phenomxpy', 'lalsimulation'}
        Code that generates the waveforms, see Waveform_backends.py.
    gates : dict or None
        Mapping detector name -> list of (start, end), in the units of `time`. The samples with start <= time < end are
        left out of the likelihood, for example those with a glitch. See Gating.py.
    gate_aliased_merger : bool
        If True, the samples near the merger where the waveform of `injection_parameters` is aliased are left out too. This
        concerns light binaries only, with a total mass below about 10 solar masses at 4096 Hz. See Aliasing.py.
    data_times : {'arrival', 'common'}
        How `time` is related to the data. With 'arrival', it is measured from the arrival of the injection in each
        detector, so the data of the detectors start at different times. With 'common', as for real data, it is the same
        in all detectors and is measured from the time in `injection_parameters` at the geocentre or in H1 (see `frame`).
        `injection_parameters` is then only a reference for the times of the data and the bins.
    solver : dict or None
        Mapping detector name -> covariance solver, for noise that is not stationary. See
        ACF_noise_and_covariance_matrix_data/covariance_solver.py. A detector with a solver does not use its x and y.
    """

    def __init__(
        self,
        time,
        Detectors_list,
        injection_parameters,
        Data_list,
        x,
        y,
        Noise,
        fmin=10,
        fref=10,
        modes_to_activate=[(2, 2)],
        frame="geocent",
        waveform_backend="phenomxpy",
        gates=None,
        data_times="arrival",
        gate_aliased_merger=True,
        solver=None,
    ):
        super().__init__()
        if frame not in ("geocent", "H1"):
            raise ValueError(f"frame must be 'geocent' or 'H1', got {frame!r}")
        self.frame = frame
        self._time_key = "geocent_time" if frame == "geocent" else "H1_time"
        self.waveform_backend = get_waveform_backend(waveform_backend)

        self.time = time
        self.Detectors_list = Detectors_list
        self.injection_parameters = injection_parameters.copy()
        self.x = x
        self.y = y
        self.Noise = Noise
        self._Data_list = Data_list if Data_list else {}
        self.modes_to_activate = modes_to_activate
        self.noise_log_likelihood_value = None
        self.fmin = fmin
        self.fref = fref

        self._set_data_times(data_times)
        self.set_solver(solver)
        self.set_gates(gates, gate_aliased_merger)
        self.compute_SNR_TD_and_waveform_data()

    # ------------------------------------------------------------------
    # Waveform
    # ------------------------------------------------------------------

    def waveform(self, parameters, Time_array, fmin=None, fref=None, dT=1 / 4096.0):
        """Return complex time-domain waveform (h+ - i hx) for given parameters."""
        fmin = fmin if fmin is not None else self.fmin
        fref = fref if fref is not None else self.fref
        return self.waveform_backend.strain(
            parameters, Time_array, fmin, fref, dT, modes=self.modes_to_activate
        )

    # ------------------------------------------------------------------
    # SNR / data setup (called once at construction)
    # ------------------------------------------------------------------

    def compute_SNR_TD_and_waveform_data(self):
        data_times_C_inv = {}
        data_times_C_inv_times_data = {}
        antenna_patterns = {}
        h_injection = {}
        Time_array_per_detector = {}
        t_delay_injection_dict = {}

        for k, det in self.Detectors_list.items():
            t_delay = self._time_delay(self.injection_parameters, det)
            Time_array_per_detector[k] = self._data_times_of_detector(t_delay)
            t_delay_injection_dict[k] = t_delay

            h_injection[k] = self.waveform(
                self.injection_parameters, Time_array_per_detector[k] - t_delay
            )
            F_plus, F_cross = self._antenna_pattern(self.injection_parameters, det)
            antenna_patterns[k] = (F_plus, F_cross)

            if k not in self.Data_list or not len(self.Data_list.get(k, [])):
                self.Data_list[k] = (
                    F_plus * np.real(h_injection[k])
                    - F_cross * np.imag(h_injection[k])
                    + self.Noise[k]
                )

            data_times_C_inv[k] = self.C_inv_times(k, self.Data_list[k])
            data_times_C_inv_times_data[k] = np.dot(
                data_times_C_inv[k], self._data_outside_gates(k)
            )

        self.Time_array_per_detector = Time_array_per_detector
        self.t_delay_injection_dict = t_delay_injection_dict
        self.data_times_C_inv = data_times_C_inv
        self.data_times_C_inv_times_data = data_times_C_inv_times_data
        self.h_injection = h_injection

        SNR_dict = {}
        SNR_arr = []
        for k, det in self.Detectors_list.items():
            F_plus, F_cross = antenna_patterns[k]
            signal = F_plus * np.real(self.h_injection[k]) + F_cross * (
                -np.imag(self.h_injection[k])
            )
            hh = self.inner_product(k, signal, signal)
            dh = np.dot(self.data_times_C_inv[k], signal)
            SNR = np.abs(dh) / np.sqrt(np.abs(hh))
            SNR_arr.append(SNR)
            SNR_dict[k] = SNR

        return (
            SNR_dict,
            np.sqrt(np.sum(np.array(SNR_arr) ** 2)),
            self.h_injection,
            self.Data_list,
            self.data_times_C_inv,
            self.data_times_C_inv_times_data,
        )

    # ------------------------------------------------------------------
    # Likelihood
    # ------------------------------------------------------------------

    def log_likelihood_ratio(self, parameters=None, **keywords):
        """Exact log-likelihood ratio ln L(d|θ) - ln L(d|noise)."""
        parameters = self._get_parameters(parameters, keywords)
        log_like = 0.0
        for k, det in self.Detectors_list.items():
            t_delay = self._time_delay(parameters, det)
            h = self.waveform(
                parameters,
                self.Time_array_per_detector[k]
                - (
                    t_delay
                    + parameters[self._time_key]
                    - self.injection_parameters[self._time_key]
                ),
            )
            F_plus, F_cross = self._antenna_pattern(parameters, det)
            signal = F_plus * np.real(h) + F_cross * (-np.imag(h))
            log_like += np.dot(self.data_times_C_inv[k], signal) - 0.5 * self.inner_product(
                k, signal, signal
            )
        return log_like


# ---------------------------------------------------------------------------
# Backward-compatible aliases (subclass so isinstance checks still pass)
# ---------------------------------------------------------------------------

class ExactLikelihoodTimeDomainGeocentTimeFrame(ExactLikelihoodTimeDomain):
    """Alias for ExactLikelihoodTimeDomain(frame='geocent')."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("frame", "geocent")
        super().__init__(*args, **kwargs)


class ExactLikelihoodTimeDomainH1detectorframe(ExactLikelihoodTimeDomain):
    """Alias for ExactLikelihoodTimeDomain(frame='H1')."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("frame", "H1")
        super().__init__(*args, **kwargs)
