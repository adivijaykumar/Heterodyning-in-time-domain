#!/usr/bin/env python
# coding: utf-8
"""
Two figures of the data.

noise_model: the noise model of the covariance matrix against the PSD of the data, and the bias of the masses that is
expected from templates without tides, as a function of the frequency cut f_max.

glitch: Livingston data around the glitch. (a) Raw strain. (b) Innovations of the data, in units of their standard
deviation: the residual of the prediction from all earlier samples (forward) or from all later samples (backward).
The forward ones show where the glitch starts, and the backward ones where it ends. (c) rms of the leave-one-out
residuals of the kept samples closest to the gate, against the half-width of the gate.

    python GW170817/plot_data.py [--pdf]
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import fft as sfft
from scipy import signal
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "Relative_binning_class")]
import analysis as A
import noise
from Gating import get_block_of_inverse
from GS_product import GohbergSemenculProduct

plt.style.use(HERE / "aas.mplstyle")
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994", "#0b0b0b"
FS = noise.FS


def save(fig, name):
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots" / f"{name}.{EXT}")
    print(HERE / "plots" / f"{name}.{EXT}")


def tidal_shift(f_max, Lambda, snr=32.4):
    """Shift of (chirp mass, mass ratio) in standard deviations. TaylorF2 phase, linear in the parameters, H1 and L1."""
    table = np.load(HERE / "data/npy/bayeswave_psd.npy")
    f = 23 + np.arange(len(table)) / 128
    w = f ** (-7 / 3) * (1 / table[:, 1] + 1 / table[:, 2])
    w *= snr ** 2 / w.sum()

    def phase(mc, q, chi, L):
        eta = q / (1 + q) ** 2
        v = (np.pi * mc * eta ** -0.6 * 4.925490947e-6 * f) ** (1 / 3)
        beta = 113 / 12 * chi * (1 - 76 * eta / 113)
        s = 1 + (3715 / 756 + 55 / 9 * eta) * v ** 2 + (4 * beta - 16 * np.pi) * v ** 3
        s += (15293365 / 508032 + 27145 / 504 * eta + 3085 / 72 * eta ** 2) * v ** 4
        s += np.pi * (38645 / 756 - 65 / 9 * eta) * (1 + 3 * np.log(v)) * v ** 5
        s += -39 / 2 * L * v ** 10 - 3115 / 64 * L * v ** 12
        return 3 / (128 * eta) * v ** -5 * s

    p, steps = np.array([1.1975, 0.86, 0.003]), np.diag([1e-6, 1e-4, 1e-4])
    D = np.array([(phase(*(p + s), 0) - phase(*(p - s), 0)) / (2 * s.sum()) for s in steps] + [f, np.ones_like(f)])
    use = f < f_max
    fisher = (D[:, use] * w[use]) @ D[:, use].T + np.diag([0, 0.15 ** -2, 0.02 ** -2, 0, 0])
    shift = np.linalg.solve(fisher, D[:, use] @ (w * (phase(*p, Lambda) - phase(*p, 0)))[use])
    return (shift / np.sqrt(np.diag(np.linalg.inv(fisher))))[:2], w[use].sum() / snr ** 2


def plot_noise_model():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), width_ratios=(1.25, 1, 1))
    f = np.geomspace(3, 2047, 6000)
    ax = axes[0]
    for k, c in zip(("H1", "L1", "V1"), (ORANGE, BLUE, GREEN)):
        off = noise.load_strain(k, "R1", noise.OFF_SOURCE[0], 540 * FS)
        f_w, S_w = signal.welch(off, FS, nperseg=8 * FS, average="median")
        ax.loglog(f_w[24:], np.sqrt(S_w[24:]), color=c, alpha=0.3, lw=0.4)
        ax.loglog(f, np.sqrt(noise.get_psd(k, f, f_max=400.0)), color=c, label=k)
    ax.set(xlabel=r"$f$ [Hz]", ylabel=r"$S^{1/2}(f)$ [Hz$^{-1/2}$]", xlim=(3, 2048), ylim=(1e-24, 3e-18))
    ax.legend(loc="upper right")
    ax.set_title("(a)", loc="left", fontsize=8)

    cuts = np.array([250, 300, 400, 500, 600, 800, 1000, 1300, 1600])
    for Lambda, style in ((300, "-"), (700, "--")):
        shifts = np.array([tidal_shift(c, Lambda)[0] for c in cuts])
        axes[1].plot(cuts, shifts[:, 0], style, color=BLUE, label=rf"$\mathcal{{M}}$, $\tilde\Lambda={Lambda}$")
        axes[1].plot(cuts, shifts[:, 1], style, color=ORANGE, label=rf"$q$, $\tilde\Lambda={Lambda}$")
    axes[1].axvline(400, color=GREY, lw=0.6)
    axes[1].set(xlabel=r"$f_\mathrm{max}$ [Hz]", ylabel=r"expected shift [$\sigma$]")
    low, high = axes[1].get_ylim()
    axes[1].set_ylim(low - 0.55 * (high - low), high)
    axes[1].legend(loc="lower left", ncols=2, columnspacing=0.8, handlelength=1.4, handletextpad=0.4, borderaxespad=0.2, fontsize=6)
    axes[1].set_title("(b)", loc="left", fontsize=8)
    axes[2].semilogy(cuts, [1 - tidal_shift(c, 0)[1] for c in cuts[:-1]] + [np.nan], color=INK)
    axes[2].axvline(400, color=GREY, lw=0.6)
    axes[2].set(xlabel=r"$f_\mathrm{max}$ [Hz]", ylabel=r"fraction of $\rho^2$ above $f_\mathrm{max}$")
    axes[2].set_title("(c)", loc="left", fontsize=8)
    save(fig, "noise_model")


def plot_glitch(f_max=1600.0):
    N = A.DURATION * FS
    x, y = noise.get_noise_model("L1", N, f_max=f_max)
    t = A.get_time() + A.REFERENCE_TIME - A.GLITCH_TIME
    data = A.load_data("R1", ["L1"])["L1"]
    size = sfft.next_fast_len(2 * N, real=True)
    whiten = lambda v: sfft.irfft(sfft.rfft(v, size) * sfft.rfft(x / np.sqrt(x[0]), size), size)[:N]
    forward, backward = whiten(data), whiten(data[::-1])[::-1]

    near = (t > -0.45) & (t < 0.45)
    indices = np.flatnonzero(near)
    Q = get_block_of_inverse(GohbergSemenculProduct(x, y), [slice(indices[0], indices[-1] + 1)])
    Q_data = GohbergSemenculProduct(x, y).C_inv_times(np.where(near, 0, data))[near]
    widths, excess = np.array([5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200, 250]) / 1e3, []
    for half in widths:
        G = np.abs(t[near]) < half
        S = cho_solve(cho_factor(Q[np.ix_(G, G)]), Q[np.ix_(G, ~G)])
        Q_kept = Q[np.ix_(~G, ~G)] - Q[np.ix_(~G, G)] @ S
        residual = (Q_kept @ data[near][~G] + Q_data[~G] - S.T @ Q_data[G]) / np.sqrt(np.diag(Q_kept))
        distance = np.abs(t[near][~G]) - half
        excess.append([np.sqrt(np.mean(residual[(distance >= a) & (distance < b)] ** 2)) for a, b in ((0, 0.003), (0.003, 0.03))])

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.4))
    m = np.abs(t) < 0.35
    gate = dict(color=GREY, alpha=0.25, lw=0)
    axes[0].plot(t[m], data[m] * 1e19, color=INK, lw=0.5)
    axes[0].set(xlabel=r"$t - t_\mathrm{glitch}$ [s]", ylabel=r"L1 strain [$10^{-19}$]")
    b = 1 / 200
    bins = np.arange(-0.35, 0.35 + b, b)
    rms = lambda v: np.sqrt([np.mean(v[(t >= a) & (t < a + b)] ** 2) for a in bins[:-1]])
    axes[1].stairs(rms(forward), bins, color=BLUE, label="forward")
    axes[1].stairs(rms(backward), bins, color=ORANGE, ls="--", label="backward")
    axes[1].set(yscale="log", xlabel=r"$t - t_\mathrm{glitch}$ [s]", ylabel=r"rms innovation [$\sigma$]")
    axes[1].axhline(1, color=GREY, lw=0.6)
    axes[1].legend(loc="upper left")
    for ax in axes[:2]:
        ax.axvspan(-0.15, 0.15, **gate)
        ax.set_xlim(-0.35, 0.35)
    excess = np.array(excess)
    axes[2].loglog(widths, excess[:, 0], "o-", color=BLUE, label=r"0--3 ms from the gate")
    axes[2].loglog(widths, excess[:, 1], "s--", color=ORANGE, label=r"3--30 ms")
    axes[2].axhline(1, color=GREY, lw=0.6)
    axes[2].axvline(0.15, color=GREY, lw=0.6, ls=":")
    axes[2].set(xlabel=r"gate half-width [s]", ylabel=r"rms residual of kept samples [$\sigma$]")
    axes[2].set_ylim(None, 4 * np.nanmax(excess) ** 1.3)
    axes[2].legend(loc="upper right")
    for ax, letter in zip(axes, "abc"):
        ax.set_title(f"({letter})", loc="left", fontsize=8)
    save(fig, "glitch")


if __name__ == "__main__":
    {"noise": plot_noise_model, "glitch": plot_glitch}[sys.argv[1]]()
