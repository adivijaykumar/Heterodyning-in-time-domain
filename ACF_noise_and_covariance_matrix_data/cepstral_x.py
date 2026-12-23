"""
Cepstral Gohberg-Semencul generator: an FFT replacement for solve_toeplitz in Compute_x_and_y.py.

x_and_y_from_psd_cepstrum() computes the GS generator x = C^{-1} e_0 directly from the PSD with three FFTs. It
costs ~0.1 s at L = 2**22 for any segment length, where solve_toeplitz scales as N^2 (75 ms at 2 s, 1.2 s at 8 s,
20 s at 32 s, minutes at 128 s). It returns the same (x, y = x[::-1]) pair, so the likelihood classes are unchanged.

It is an approximation: x is the one-step predictor of an infinitely long segment, which is accurate only when the
segment is much longer than the noise memory. Accept it only when zeros_outside_unit_circle(x) == 0 and
gs_residual(acf, x) <= 1e-4, and fall back to solve_toeplitz otherwise. x_and_y_checked() does exactly that.

PSD files must be conditioned first (condition_psd). A jump in ln S, such as filling f < f_min with max(psd), or
linear interpolation of S between file nodes, as bilby does, makes the generator fail at every segment length.

Method: C^{-1} e_0 is the one-step prediction-error filter divided by the error variance. For a long segment that
filter is the causal, minimum-phase whitening filter A with |A|^2 = 1/Lambda, and the log of a minimum-phase filter
is causal. So: take the real cepstrum of ln Lambda, keep its causal half, exponentiate, transform back.
"""
import numpy as np
from scipy import fft as sfft
from scipy.linalg import matmul_toeplitz, solve_toeplitz
from scipy.interpolate import CubicSpline
from scipy.ndimage import uniform_filter1d

GS_RESIDUAL_TOL = 1e-4      # acceptance threshold on gs_residual: at or below it |dlnL| <= 1.4e-3 in the benchmarks


def x_and_y_from_psd_cepstrum(psd, fs, N):
    """Gohberg-Semencul generator x = C^{-1} e_0 for an N-sample segment, built straight from the PSD.

    psd : one-sided PSD on f_j = j * fs / L, j = 0..L/2 -- the same array acf_from_psd() takes
          (len(psd) = L/2 + 1).  Must be finite and > 0 everywhere.
    fs  : sampling frequency [Hz].   N : segment length [samples].
    Returns (x, y) with y = x[::-1]: a drop-in for x_and_y_for_C_inv(ACF[:N]).
    Approximation: x is the infinite-segment (minimum-phase) predictor.  Accurate only when N is much
    longer than the noise memory -- check with gs_residual() below.
    """
    psd = np.asarray(psd, dtype=float)
    L = 2 * (len(psd) - 1)
    if L < 4 * N:
        raise ValueError(f"PSD grid too coarse for N = {N}: need len(psd) >= 2N + 1; interpolate ln S onto a finer grid")
    if not np.all(np.isfinite(psd)) or psd.min() <= 0:
        raise ValueError("PSD must be finite and > 0 everywhere: fill/floor it first (ln 0 and ln inf break the cepstrum)")
    lam = 0.5 * fs * psd                                    # per-sample spectrum, same normalisation as acf_from_psd
    c = sfft.irfft(np.log(lam), n=L)                        # real cepstrum
    c[1:L // 2] *= 2.0                                      # fold: c_0 and c_{L/2} once, causal part twice,
    c[L // 2 + 1:] = 0.0                                    #       negative quefrencies zeroed
    a = sfft.irfft(np.exp(-0.5 * sfft.rfft(c)), n=L)        # minimum-phase whitening filter, a_0 = 1/sigma
    x = a[0] * a[:N]                                        # x_0 = 1/sigma^2  (do NOT halve c_0 again)
    return x, x[::-1].copy()


def gs_residual(acf, x):
    """max |T x - e_0|: how well x solves the Toeplitz system it stands in for.  O(N log N), any N."""
    r = matmul_toeplitz((acf[:len(x)], acf[:len(x)]), x)
    r[0] -= 1.0
    return np.max(np.abs(r))


def zeros_outside_unit_circle(x, oversample=4):
    """Winding number of X(e^{iw}) = sum_k x_k e^{-iwk}.  0 = minimum phase; > 0 means the GS matrix built
    from x has that many negative eigenvalues (Schur-Cohn) and must not be used."""
    X = sfft.fft(x, oversample * len(x))
    ph = np.unwrap(np.angle(np.r_[X, X[0]]))
    return -int(round((ph[-1] - ph[0]) / (2 * np.pi)))


def x_and_y_checked(psd, fs, N, tol=GS_RESIDUAL_TOL):
    """Cepstral generator with the acceptance test, falling back to the exact solve_toeplitz when it fails.

    Accepts the cepstral x only if it is minimum phase (no zeros outside the unit circle) and
    gs_residual <= tol.  Otherwise solves the Toeplitz system exactly for the ACF of the same psd, so both
    paths share one noise model.  Arguments as in x_and_y_from_psd_cepstrum.
    Returns (x, y, info) with info = {"method": "cepstral" or "toeplitz", "residual": ..., "zeros": ...};
    residual and zeros are those of the cepstral x, whichever x is returned.
    """
    psd = np.asarray(psd, dtype=float)
    acf = sfft.irfft(0.5 * fs * psd, n=2 * (len(psd) - 1))      # = acf_from_psd(psd, fs) in Compute_x_and_y.py
    x, y = x_and_y_from_psd_cepstrum(psd, fs, N)
    info = {"method": "cepstral", "residual": gs_residual(acf, x), "zeros": zeros_outside_unit_circle(x)}
    if info["zeros"] != 0 or not info["residual"] <= tol:      # `not <=` also rejects a NaN residual
        e0 = np.zeros(N)
        e0[0] = 1.0
        x = solve_toeplitz((acf[:N], acf[:N]), e0)
        y = x[::-1]
        info["method"] = "toeplitz"
    return x, y, info


def logdet_from_psd_cepstrum(psd, fs, N):
    """ln det C for N samples (strong Szego): N c_0 + sum_k k c_k^2.  Needed only if the PSD is a sampled
    parameter.  Same validity condition as the generator."""
    psd = np.asarray(psd, dtype=float)
    L = 2 * (len(psd) - 1)
    c = sfft.irfft(np.log(0.5 * fs * psd), n=L)
    k = np.arange(1, L // 2)
    return N * c[0] + np.sum(k * c[1:L // 2]**2)


def condition_psd(f_in, S_in, f_out, fmin, smooth_hz=0.25):
    """Put a PSD file (uniform grid f_in, values S_in) onto the cepstral grid f_out = j * fs / L.
    - cubic spline in ln S (linear interpolation in S, as bilby does, leaves kinks at every file node and
      makes the noise memory very long);
    - optional running mean of ln S over smooth_hz: caps how sharp a line can be, so the memory stays short.
      This changes the noise model a little (lines broadened, peaks lowered).  smooth_hz=None keeps it as is;
    - constant continuation below fmin and above the last frequency: continuous, no jump (a max-fill below
      fmin is a jump in ln S, which the cepstral generator could not handle at any N tried, up to 512 s)."""
    f_in, S_in = np.asarray(f_in, dtype=float), np.asarray(S_in, dtype=float)
    keep = (f_in >= fmin) & np.isfinite(S_in) & (S_in > 0)
    fb, lnS = f_in[keep], np.log(S_in[keep])
    if smooth_hz:
        lnS = uniform_filter1d(lnS, max(1, int(round(smooth_hz / (fb[1] - fb[0])))), mode='nearest')
    return np.exp(CubicSpline(fb, lnS)(np.clip(f_out, fb[0], fb[-1])))
