"""Checks of cepstral_x.py.  Run with `python test_cepstral_x.py` or `pytest test_cepstral_x.py` (~5 s)."""
import os
import numpy as np
from scipy.linalg import solve_toeplitz
from cepstral_x import (x_and_y_from_psd_cepstrum, x_and_y_checked, gs_residual, zeros_outside_unit_circle,
                        logdet_from_psd_cepstrum, condition_psd)

fs, L = 4096.0, 2**16
w = 2 * np.pi * np.arange(L // 2 + 1) / L
s2, phi = 3.0, 0.9
LAM_AR1 = s2 / np.abs(1 - phi * np.exp(-1j * w))**2          # AR(1): x = (1, -phi, 0, ...)/s2 exactly, any N >= 2
CHECKPOINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Notebooks", ".ipynb_checkpoints")


def exact_x(acf, N):
    return solve_toeplitz((acf[:N], acf[:N]), np.r_[1.0, np.zeros(N - 1)])


def test_white_noise_is_exact():
    x, y = x_and_y_from_psd_cepstrum(np.full(L // 2 + 1, 2 * s2 / fs), fs, 64)
    assert abs(x[0] * s2 - 1) < 1e-12 and np.abs(x[1:]).max() < 1e-12


def test_ar1_is_exact():
    N = 64
    x, y = x_and_y_from_psd_cepstrum(2 * LAM_AR1 / fs, fs, N)
    ref = np.zeros(N)
    ref[0], ref[1] = 1 / s2, -phi / s2
    acf = np.fft.irfft(LAM_AR1, n=L)
    assert np.abs(x - ref).max() < 1e-12
    assert np.abs(x - exact_x(acf, N)).max() < 1e-12
    assert gs_residual(acf, x) < 1e-12 and zeros_outside_unit_circle(x) == 0
    assert np.array_equal(y, x[::-1])


def test_logdet_ar1():
    N = 64
    assert abs(logdet_from_psd_cepstrum(2 * LAM_AR1 / fs, fs, N) - (N * np.log(s2) - np.log(1 - phi**2))) < 1e-10


def test_rejects_bad_input():
    for psd, N in [(2 * LAM_AR1 / fs, L // 4 + 1),                        # grid too coarse: needs L >= 4N
                   (np.r_[0.0, 2 * LAM_AR1[1:] / fs], 64),               # ln 0
                   (np.r_[np.inf, 2 * LAM_AR1[1:] / fs], 64)]:           # ln inf
        try:
            x_and_y_from_psd_cepstrum(psd, fs, N)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_checked_accepts_good_psd():
    x, y, info = x_and_y_checked(2 * LAM_AR1 / fs, fs, 64)
    assert info["method"] == "cepstral" and info["zeros"] == 0 and info["residual"] < 1e-12


def test_checked_falls_back_on_jump():
    # a jump in ln S (what the repo's max-fill below 20 Hz does to a real PSD): the cepstral x fails its checks
    lam = np.where(w < np.pi / 2, 1.0, 1e5)
    N = 256
    x, y, info = x_and_y_checked(2 * lam / fs, fs, N)
    assert info["method"] == "toeplitz" and (info["zeros"] > 0 or info["residual"] > 1e-4)
    xr = exact_x(np.fft.irfft(lam, n=L), N)
    assert np.abs(x - xr).max() < 1e-9 * np.abs(xr).max()
    assert np.array_equal(y, x[::-1])


def test_condition_psd_is_continuous_and_interpolating():
    f_in = np.arange(0, 1024, 0.125)
    S_in = np.where(f_in < 20, 1e-36, 1e-46 * (1 + (50 / np.maximum(f_in, 1))**4))   # padded below 20 Hz
    f_out = np.arange(L // 2 + 1) * fs / L
    S = condition_psd(f_in, S_in, f_out, fmin=20.0, smooth_hz=None)
    assert np.all(np.isfinite(S)) and S.min() > 0
    assert np.allclose(S[f_out < 20], S_in[f_in == 20.0][0])                         # constant fill, no jump
    assert np.allclose(S[f_out >= 1023.875], S_in[-1])                               # constant above last node
    on_node = np.isin(f_out, f_in) & (f_out >= 20)
    assert np.allclose(S[on_node], np.interp(f_out[on_node], f_in, S_in), rtol=1e-12)  # spline hits the nodes


def test_real_psd_files_pass_after_conditioning():
    # GW190425 L1 at 128 s with the recommended conditioning: residual ~6e-6, no zeros (diagnostics only, no Levinson)
    path = os.path.join(CHECKPOINTS, "L1_GW190425_thin_psd-checkpoint.txt")
    if not os.path.exists(path):
        return
    fs_, D, T = 4096, 1024, 128
    f_file, S_file = np.loadtxt(path, unpack=True)
    psd = condition_psd(f_file, S_file, np.arange(D * fs_ // 2 + 1) / D, fmin=20.0, smooth_hz=0.25)
    x, y = x_and_y_from_psd_cepstrum(psd, fs_, T * fs_)
    assert zeros_outside_unit_circle(x) == 0
    assert gs_residual(np.fft.irfft(0.5 * fs_ * psd), x) < 1e-4


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, test in tests:
        test()
        print("ok  ", name)
    print(f"{len(tests)} passed")
