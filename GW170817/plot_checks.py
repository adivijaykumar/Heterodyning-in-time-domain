#!/usr/bin/env python
# coding: utf-8
"""
Figure of the checks in validate.py (accuracy and residual must have been run): python GW170817/plot_checks.py [--pdf]

(a) Error of the relative ln L with the gate against the exact one, at posterior samples and further away. (b) Mean squared
residual of the whitened data in frequency bands, after subtracting the maximum-likelihood signal, with the gate filled by
noise conditional on the kept data. (c) Distribution of the whitened residual between 30 and 400 Hz.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "aas.mplstyle")
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994", "#0b0b0b"
COLORS = {"H1": ORANGE, "L1": BLUE, "V1": GREEN}
FS = 4096


def main():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.5), layout="constrained")
    rows = np.load(HERE / "data" / "accuracy_400.npy")
    best = rows[:, 1].max()
    for factor, label, color, marker in ((1, r"posterior", BLUE, "o"), (2, r"$2\times$ wider", ORANGE, "s"), (4, r"$4\times$ wider", GREEN, "^"), (0, r"uncorrelated", GREY, "x")):
        use = rows[:, 0] == factor
        a.loglog(best - rows[use, 1] + 0.1, np.abs(rows[use, 2] - rows[use, 1]), marker, ms=3, color=color, label=label)
    a.set(xlabel=r"$\ln L_\mathrm{max}-\ln L$", ylabel=r"$|\Delta\ln L|$")
    a.legend(loc="upper left")
    residual = np.load(HERE / "data" / "residual.npz")
    edges = np.array([23, 30, 50, 100, 200, 400, 800, 1500])
    grid = np.linspace(-5.5, 5.5, 56)
    for k, marker in zip(("H1", "L1", "V1"), "os^"):
        z = residual[k]
        power, f = np.abs(np.fft.rfft(z)) ** 2 / len(z), np.fft.rfftfreq(len(z), 1 / FS)
        values = [power[(f >= low) & (f < high)] for low, high in zip(edges[:-1], edges[1:])]
        b.errorbar(np.sqrt(edges[:-1] * edges[1:]), [v.mean() for v in values], [1 / np.sqrt(len(v)) for v in values], fmt=marker, ms=3, lw=1, color=COLORS[k], label=k)
        band = np.fft.irfft(np.fft.rfft(z) * ((f > 30) & (f < 400)), len(z))[:: FS // 800]
        c.stairs(np.histogram(band / band.std(), grid, density=True)[0], grid, color=COLORS[k], label=k)
    b.axhline(1, color=INK, lw=0.5)
    b.set(xscale="log", xlabel=r"$f$ [Hz]", ylabel=r"mean squared residual", ylim=(0.4, 1.4))
    b.legend(loc="lower right")
    c.plot(grid, np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi), "--", color=INK, lw=0.7, label=r"Gaussian")
    c.set(yscale="log", xlabel=r"whitened residual [$\sigma$]", ylabel=r"density", ylim=(1e-5, 8))
    c.legend(loc="upper right", ncols=2)
    for ax, letter in zip((a, b, c), "abc"):
        ax.set_title(f"({letter})", loc="left", fontsize=8)
    fig.savefig(HERE / "plots" / f"checks.{EXT}")
    print(HERE / "plots" / f"checks.{EXT}")


if __name__ == "__main__":
    main()
