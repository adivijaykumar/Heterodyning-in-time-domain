#!/usr/bin/env python
# coding: utf-8
"""
Relative likelihood of the (2,2) mode, marginalized over the reference phase and the luminosity distance, at a fixed
sky position. It uses the summary data of a RelativeBinningLikelihood22 object, so gates are included.

The signal in detector k is s_k = Re[e^(-2 i phase) G_k h22], with G_k the factor from the inclination and the antenna
pattern at phase = 0. With r = h22 / h22_fiducial at the bin edges,

    (d, s) = Re[e^(-2 i phase) Z],              Z = sum_k G_k A_k r_k
    (s, s) = H + Re[e^(-4 i phase) W],          H = sum_k |G_k|^2 r_k^dag B*_k r_k / 2,   W = sum_k G_k^2 r_k^T B_k r_k / 2

W is the overlap of h22 with its conjugate. It is about 1e-3 of H for a signal with thousands of cycles, but of order one,
so it is kept at the phase where the integrand peaks, 2 phase = arg Z. The width of the peak is 1 / sqrt(|Z|). Then the
integral over the phase is I_0(|Z|) exp(-H' / 2) with H' = H + Re[W Z*^2] / |Z|^2, and the one over the distance is done
on a grid. The time of
arrival cannot be marginalized in a similar way with FFTs, since (s, s) depends on it if there are gates.
"""
import numpy as np
import bilby
from scipy.special import i0e, logsumexp


class MarginalizedLikelihood(bilby.Likelihood):
    """
    Parameters
    ----------
    likelihood : RelativeBinningLikelihood22
    ra, dec : float
        Sky position.
    distance_prior : bilby prior
    number_of_distances : int
        Points of the grid, uniform in ln(distance).
    """

    def __init__(self, likelihood, ra, dec, distance_prior, number_of_distances=600):
        super().__init__()
        self.backend, self.fmin, self.fref = likelihood.waveform_backend, likelihood.fmin, likelihood.fref
        self.reference_time = likelihood.injection_parameters["geocent_time"]
        self.noise_value = likelihood.noise_log_likelihood()
        self.detectors = []
        for k, detector in likelihood.Detectors_list.items():
            # Antenna factor at psi = 0. It turns with psi as exp(-2 i psi)
            F_plus, F_cross = detector.antenna_pattern(ra, dec, 0.0, self.reference_time)
            delay = detector.time_delay_from_earth_center(ra, dec, self.reference_time)
            edges = likelihood.Time_array_per_detector[k][likelihood.bin_edge_index[k]] - delay
            A, B, B_conj = likelihood.Summary_data_dict[k]
            fiducial = likelihood.h22_fiducial_on_edge[k]
            # Include the fiducial mode in the summary data
            self.detectors.append((F_plus + 1j * F_cross, edges, A / fiducial, B / np.outer(fiducial, fiducial), B_conj / np.outer(fiducial.conj(), fiducial)))
        self.distances = np.geomspace(distance_prior.minimum, distance_prior.maximum, number_of_distances)
        step = np.log(self.distances[1] / self.distances[0])
        with np.errstate(divide="ignore"):
            self.ln_weights = np.log(distance_prior.prob(self.distances) * self.distances * step)

    def get_inner_products(self, parameters, distance=1.0):
        """Z, H and W for a signal at the given distance in Mpc."""
        parameters = dict(parameters, luminosity_distance=distance)
        c, turn = np.cos(parameters["theta_jn"]), np.exp(-2j * parameters["psi"])
        # exp(2 i pi / 2) = -1 from the convention for the reference phase
        Y_22, Y_2_minus_2 = (-np.sqrt(5 / (64 * np.pi)) * (1 + sign * c) ** 2 for sign in (1, -1))
        shift = parameters["geocent_time"] - self.reference_time
        Z, H, W = 0, 0, 0
        for F, edges, A, B, B_conj in self.detectors:
            h = self.backend.mode_22(parameters, edges - shift, self.fmin, self.fref, 1 / 4096)
            G = F * turn * Y_22 + np.conj(F * turn * Y_2_minus_2)
            Z += G * (A @ h)
            H += 0.5 * abs(G) ** 2 * np.real(h.conj() @ (B_conj @ h))
            W += 0.5 * G ** 2 * (h @ (B @ h))
        return Z, H, W

    def _ln_integrand(self, parameters):
        """Phase-marginalized likelihood ratio times the prior weight, at each distance."""
        # The distance of the waveform is 40 Mpc, to stay away from very small or large numbers
        Z, H, W = self.get_inner_products(parameters, distance=40.0)
        H += np.real(W * np.exp(-2j * np.angle(Z)))
        ratio = 40.0 / self.distances
        x = abs(Z) * ratio
        return np.log(i0e(x)) + x - 0.5 * H * ratio ** 2 + self.ln_weights, Z

    def log_likelihood_ratio(self, parameters=None):
        value = logsumexp(self._ln_integrand(parameters or self.parameters)[0])
        return float(value) if np.isfinite(value) else -1e300

    def noise_log_likelihood(self):
        return self.noise_value

    def log_likelihood(self, parameters=None):
        return self.log_likelihood_ratio(parameters) + self.noise_value

    def draw_phase_and_distance(self, parameters, rng):
        """A draw of (phase, luminosity distance) given the other parameters."""
        ln_integrand, Z = self._ln_integrand(parameters)
        weights = np.exp(ln_integrand - ln_integrand.max())
        # Each weight belongs to the cell centered on its distance
        cumulative = np.cumsum(weights) - 0.5 * weights
        ln_distance = np.interp(rng.uniform() * weights.sum(), cumulative, np.log(self.distances))
        distance = np.exp(ln_distance)
        # cos(arg Z - 2 phase): the phase is only defined up to pi for the (2, 2) mode
        two_phase = rng.vonmises(np.angle(Z), abs(Z) * 40.0 / distance)
        return float((two_phase / 2 + np.pi * rng.integers(2)) % (2 * np.pi)), float(distance)


class ShiftedLikelihood(bilby.Likelihood):
    """
    The same likelihood with parameters that are nearly independent in the posterior of GW170817. Chirp mass, mass ratio,
    spins and time are strongly correlated, along curved lines, which makes the sampler slow. With d = ((1 - q) / (1 + q))^2,

        spin_sum          = chi_1 + q chi_2 - a(d)
        chirp_mass_shift  = chirp_mass - b(d, chi_1, chi_2)
        time_shift        = geocent_time - reference_time - c(d, chi_1, chi_2)

    replace chi_1, chirp_mass and geocent_time. Each shift depends only on the other parameters, so the Jacobian is 1 and a
    uniform prior stays uniform. The coefficients were fitted to live points of a run with the original parameters.
    They change the efficiency, not the posterior. The parameter psi is sampled from 0 to pi / 2: adding pi / 2 changes the
    sign of the signal, like adding pi / 2 to the phase, so psi and psi + pi / 2 are equally likely.
    """

    SPIN = (1.24027254, -2.65417015)
    CHIRP_MASS = (-0.01074526, -0.00519608, 0.00890762, 0.00875631, 0.0508125, 0.02798666, -0.01630381)
    TIME = (-33.67105052e-3, -34.3673572e-3, 27.00467841e-3, 21.15664805e-3)

    def __init__(self, likelihood, spin_limit=0.05):
        super().__init__()
        self.likelihood, self.spin_limit = likelihood, spin_limit

    @staticmethod
    def get_priors():
        """
        The ranges of the three shifted parameters contain the posterior with a margin of more than ten standard deviations.
        """
        prior = bilby.core.prior
        return prior.PriorDict(dict(
            chirp_mass_shift=prior.Uniform(1.1966, 1.1986), mass_ratio=prior.Uniform(1 / 6, 1), spin_sum=prior.Uniform(-0.1, 0.1),
            chi_2=prior.Uniform(-0.05, 0.05), theta_jn=prior.Sine(), psi=prior.Uniform(0, np.pi / 2, boundary="periodic"),
            time_shift=prior.Uniform(-0.006, 0.006),
        ))

    def get_parameters(self, p):
        """The original parameters."""
        q, chi_2 = p["mass_ratio"], p["chi_2"]
        d = ((1 - q) / (1 + q)) ** 2
        chi_1 = p["spin_sum"] - q * chi_2 + self.SPIN[0] * d + self.SPIN[1] * d ** 2
        terms = (d, d ** 2, chi_1, chi_2, d * chi_1, d * chi_2, np.sqrt(d) * chi_2)
        return dict(
            chirp_mass=p["chirp_mass_shift"] + sum(c * t for c, t in zip(self.CHIRP_MASS, terms)), mass_ratio=q, chi_1=chi_1, chi_2=chi_2,
            theta_jn=p["theta_jn"], psi=p["psi"], geocent_time=self.likelihood.reference_time + p["time_shift"] + sum(c * t for c, t in zip(self.TIME, terms)),
        )

    def log_likelihood_ratio(self, parameters=None):
        p = self.get_parameters(parameters or self.parameters)
        excess = abs(p["chi_1"]) - self.spin_limit
        if excess > 0:
            # Outside the prior of chi_1. Not constant, since equal values slow down nested sampling
            return -1e10 * (1 + excess)
        return self.likelihood.log_likelihood_ratio(p)

    def noise_log_likelihood(self):
        return self.likelihood.noise_log_likelihood()

    def log_likelihood(self, parameters=None):
        return self.log_likelihood_ratio(parameters) + self.noise_log_likelihood()
