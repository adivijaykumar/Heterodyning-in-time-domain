#!/usr/bin/env python
# coding: utf-8
"""Reference code and PSDs for the regression scripts. The reference is read from git, not from the working tree."""
import atexit
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import numpy as np
from scipy.linalg import matmul_toeplitz, solve_toeplitz

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
REFERENCE = os.environ.get("REFERENCE", "a56f245")  # commit to compare with; the default is main before this branch
CLASSES = os.path.join(ROOT, "Relative_binning_class")
PIPELINE = os.path.join(ROOT, "ACF_noise_and_covariance_matrix_data")
PSD_FILES = os.path.join(ROOT, "Notebooks", ".ipynb_checkpoints")
FS = 4096
for path in (CLASSES, PIPELINE):
    if path not in sys.path:
        sys.path.append(path)


def reference_checkout(*folders):
    """Export folders of the reference commit to a temporary directory, which is removed at exit."""
    out = tempfile.mkdtemp(prefix="reference_")
    atexit.register(shutil.rmtree, out, ignore_errors=True)
    tar = subprocess.run(["git", "-C", ROOT, "archive", REFERENCE, *folders], check=True, capture_output=True).stdout
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(out, filter="data")
    return out


def reference_product():
    """Inner_product_C_inv_vector(x, y, v) of the reference commit, taken from its base.py."""
    source = subprocess.run(["git", "-C", ROOT, "show", f"{REFERENCE}:Relative_binning_class/base.py"],
                            check=True, capture_output=True, text=True).stdout
    start = source.index("    def Inner_product_C_inv_vector(self, x, y, v):")
    end = source.index("    def weighted_inner_product(", start)
    namespace = {"np": np, "matmul_toeplitz": matmul_toeplitz}
    exec("class Reference:\n" + source[start:end], namespace)
    return namespace["Reference"]().Inner_product_C_inv_vector


def exact_x(acf, N):
    e0 = np.zeros(N)
    e0[0] = 1.0
    return solve_toeplitz((acf[:N], acf[:N]), e0)


def design_psd(detector, grid=1024, fs=FS):
    """bilby design curve on f_j = j / grid with the maximum filled in below 20 Hz, as in Compute_x_and_y.py."""
    import bilby
    bilby.core.utils.logger.setLevel("ERROR")
    ifo = bilby.gw.detector.get_empty_interferometer(detector)
    ifo.minimum_frequency = 0
    ifo.set_strain_data_from_zero_noise(sampling_frequency=fs, duration=grid)
    psd = ifo.power_spectral_density_array.copy()
    low = ifo.frequency_array < 20
    psd[low] = 0
    psd[low] = np.max(psd)
    return psd


def file_psd(name, grid=1024, fs=FS, fmin=20.0, smooth_hz=0.25):
    """A PSD file of the repo, conditioned as in Compute_x_and_y.py."""
    from cepstral_x import condition_psd
    f, S = np.loadtxt(os.path.join(PSD_FILES, name), unpack=True)
    return condition_psd(f, S, np.arange(grid * fs // 2 + 1) / grid, fmin=fmin, smooth_hz=smooth_hz)


GW170817 = "H1_GW170817_ligo_psd-checkpoint.txt"
GW190425 = "L1_GW190425_thin_psd-checkpoint.txt"
PSDS_V1 = "V1_GW170817_ligo_psd-checkpoint.txt"


def acf_from_psd(psd, fs=FS):
    return np.fft.irfft(0.5 * fs * psd)
