#!/usr/bin/env python
# coding: utf-8
import bilby
import sys
import numpy as np
from cepstral_x import condition_psd

"""
Noise Realisation for Injection studies:
----------------------------------------
This script generates synthetic stationary Gaussian noise realisation for specified gravitational wave detectors. User can use any psd files by simply updating the "Psd_files" dictionary with filenames against the corresponding detector.

Important Note: The PSD files mentioned in this script contain power spectrak densities that have been padded with large values below a minimum frequency of 10 Hz.
"""

Psd_files = {"H1":"aLIGO_psd_padded.txt", "L1":"aLIGO_psd_padded.txt","V1":"aVirgo_psd.txt"}

Noise = {}

def noise_realisation_from_psd(length_of_noise_segment, Detectors_list, sampling_frequency = 4096):
    for k in Detectors_list.keys():
        ifo = bilby.gw.detector.get_empty_interferometer(k)
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(psd_file=Psd_files[k])
        ifo.minimum_frequency = 0

        ifo.set_strain_data_from_power_spectral_density(
            sampling_frequency=sampling_frequency,
            duration=length_of_noise_segment
        )
        noise_series = ifo.strain_data.time_domain_strain
        Noise[ifo.name] = noise_series[0:length_of_noise_segment*sampling_frequency]
    return Noise

def noise_realisation_from_conditioned_psd(length_of_noise_segment, Detectors_list, sampling_frequency = 4096, f_min = 20.0, smooth_hz = 0.25, seed = None):
    """
    Same as noise_realisation_from_psd, but draws the noise from the conditioned PSD (cepstral_x.condition_psd) that
    Compute_x_and_y.py builds when it is given PSD files. Use the same f_min and smooth_hz as there, so the injected
    noise and the likelihood share one noise model. The noise is drawn on a PSD grid at least 4 times the segment
    length (as in Compute_x_and_y.py) and the first segment is kept, so wrap-around correlation is negligible.
    """
    rng = np.random.default_rng(seed)
    N = length_of_noise_segment * sampling_frequency
    L = max(1024, 4 * length_of_noise_segment) * sampling_frequency
    freq = np.arange(L // 2 + 1) * sampling_frequency / L
    noise = {}
    for k in Detectors_list.keys():
        f_file, S_file = np.loadtxt(Psd_files[k], unpack=True)
        psd = condition_psd(f_file, S_file, freq, fmin=f_min, smooth_hz=smooth_hz)
        white = np.fft.rfft(rng.standard_normal(L))
        noise[k] = np.fft.irfft(white * np.sqrt(0.5 * sampling_frequency * psd), n=L)[:N]   # ACF = acf_from_psd(psd)
    return noise
