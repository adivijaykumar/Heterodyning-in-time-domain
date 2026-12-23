#!/usr/bin/env python
# coding: utf-8
"""
Figures of several_gates.py: python GW170817/plot_gates.py [coupling] [loss] [cost] [modes] [--pdf]

gates_coupling: (a) decay of the whitening filter Q = C^-1. (b) Error of the lost SNR^2 if each gate is treated alone, for
two gates of 0.2 s. (c) SNR^2 that the data between two gates of 0.3 s add, over the average for this time.
gates_loss: (a) SNR^2 lost to one gate against its time before merger. (b) Increase of the errors of the time of arrival and
the chirp mass. (c) SNR^2 lost to the same total time in 1 to 32 gates.
gates_cost: (a) time to apply Q_GG^-1. (b) Increase of the errors if the segments between gates are taken as independent.
gates_modes: (a) ln L against the chirp mass, maximized over the time, phase and amplitude, for a signal without noise.
(b) Height of the second maximum against the lost SNR^2. (c) The same as (a) for the data of GW170817, with the heterodyned
likelihood (several_gates.py profiles).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "aas.mplstyle")
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994", "#0b0b0b"
DATA = lambda name: np.load(HERE / "data" / f"gates_{name}.npz")


def save(fig, name):
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots" / f"{name}.{EXT}")
    print(HERE / "plots" / f"{name}.{EXT}")


def panels(n, height=2.5, width=7.1):
    fig, axes = plt.subplots(1, n, figsize=(width, height), layout="constrained")
    for ax, letter in zip(np.atleast_1d(axes), "abcd"):
        ax.set_title(f"({letter})", loc="left", fontsize=8)
    return fig, np.atleast_1d(axes)


def coupling():
    d, e = DATA("coupling"), DATA("island")
    fig, (a, b, c) = panels(3)
    cases = (("lines", "Livingston noise", BLUE, "-"), ("smooth", "without lines", GREY, "--"), ("strong", r"extra line at $54\,\mathrm{Hz}$", ORANGE, "-."))
    for name, label, color, style in cases:
        q = d["q_" + name]
        # Largest value in logarithmic bins
        edges = np.unique(np.geomspace(1, len(q) - 1, 90).astype(int))
        a.loglog(edges[:-1] / 4096, [q[i:j].max() for i, j in zip(edges[:-1], edges[1:])], style, color=color, label=label)
        b.loglog(d["gaps"], np.abs(d[name][:, 0] / d[name][:, 1] - 1), style, color=color, label=label)
    a.set(xlabel=r"$\tau$ [s]", ylabel=r"$|Q(\tau)|/Q(0)$", ylim=(1e-7, 1))
    a.legend(loc="lower left")
    b.set(xlabel=r"kept time between the gates [s]", ylabel=r"relative error of the lost $\rho^2$")
    for ratio, f, color, style in zip(e["ratio"], e["frequencies"], (GREY, BLUE, GREEN, ORANGE), (":", "-", "--", "-.")):
        c.semilogx(1e3 * e["lengths"], ratio, style, color=color, label=rf"${f:.0f}\,\mathrm{{Hz}}$")
    c.axhline(1, color=INK, lw=0.5)
    c.set(xlabel=r"kept time between the gates [ms]", ylabel=r"$\rho^2$ gained / average", ylim=(-0.05, 1.15))
    c.legend(title=r"signal at", loc="lower right")
    save(fig, "gates_coupling")


def loss():
    d = DATA("chirp")
    fig, (a, b, c) = panels(3)
    for width, value, band, up, color in zip(d["widths"], d["loss"], d["band"], d["inflation"], (GREEN, BLUE, ORANGE)):
        good = np.isfinite(value)
        a.loglog(d["taus"][good], value[good], color=color, label=rf"${width:g}\,\mathrm{{s}}$")
        a.loglog(d["taus"][good], band[good], ":", color=color)
        b.loglog(d["taus"][good], up[good, 2] - 1, color=color)
        b.loglog(d["taus"][good], up[good, 3] - 1, "--", color=color)
    a.plot([], [], ":", color=INK, label=r"band crossed")
    a.set(xlabel=r"center of the gate before merger [s]", ylabel=r"fraction of $\rho^2$ lost", ylim=(1e-5, 1))
    a.legend(title=r"width", loc="lower left")
    b.plot([], [], color=INK, label=r"$t_c$")
    b.plot([], [], "--", color=INK, label=r"$\mathcal{M}$")
    b.set(xlabel=r"center of the gate before merger [s]", ylabel=r"$\sigma/\sigma_\mathrm{no\,gate}-1$", ylim=(1e-5, 30))
    b.legend(loc="upper right")
    for total, value, band, color, marker in zip(d["totals"], d["split_loss"], d["split_band"], (GREEN, ORANGE), "os"):
        c.loglog(d["numbers"], value, "-" + marker, ms=3, color=color, label=rf"${total:g}\,\mathrm{{s}}$ in total")
        c.loglog(d["numbers"], band, ":", color=color)
    c.set(xlabel=r"number of gates", ylabel=r"fraction of $\rho^2$ lost", ylim=(3e-3, 0.1))
    c.set_xticks(d["numbers"], [f"${n}$" for n in d["numbers"]])
    c.minorticks_off()
    c.legend(loc="upper left")
    save(fig, "gates_loss")


def cost():
    d, e = DATA("cost"), DATA("segments")
    fig, (a, b) = panels(2, width=7.1)
    rows = d["rows"]
    use = rows[:, 2] == 1
    a.loglog(rows[use, 3], rows[use, 4] + rows[use, 5], "-o", ms=3, color=BLUE, label=r"$\mathsf{Q}_{GG}$ and its Cholesky factor (once)")
    a.loglog(rows[use, 3], rows[use, 6], "--s", ms=3, color=GREEN, label=r"solution with the factor")
    a.loglog(rows[use, 3], rows[use, 7], "-.^", ms=3, color=ORANGE, label=r"conjugate gradients")
    a.axhline(d["one_product"], color=INK, lw=0.5, ls=":")
    a.text(rows[use, 3].max(), d["one_product"] * 1.15, r"one product with $\mathsf{Q}$", ha="right", fontsize=7)
    a.set(xlabel=r"number of gated samples", ylabel=r"time [s]")
    a.legend()
    r = e["rows"]
    for number, color, style in ((1, GREY, ":"), (4, BLUE, "-"), (16, ORANGE, "--")):
        s = r[r[:, 1] == number]
        b.semilogx(1e3 * s[:, 0], s[:, 2], style, marker="o", ms=3, color=color, label=rf"${number}$ gate" + ("s" if number > 1 else ""))
    b.set(xlabel=r"width of each gate [ms]", ylabel=r"error of $\ln A$ / optimal")
    b.set_xticks(widths := 1e3 * np.unique(r[:, 0]), [f"${w:.0f}$" for w in widths])
    b.minorticks_off()
    b.legend()
    save(fig, "gates_cost")


def modes():
    d, e = DATA("modes"), DATA("profiles")
    fig, (a, b, c) = panels(3)
    rho2, x = d["rho2"], 1e3 * d["offsets"]
    a.plot(x, 0.5 * rho2 * (d["profile_none"] - 1), color=GREY, label=r"no gates")
    for name, label, color, style in (("comb", r"$0.4\,\mathrm{s}$ of every $2\,\mathrm{s}$", BLUE, "--"), ("merger", r"last $0.3\,\mathrm{s}$", GREEN, "-."), ("heavy", r"$26\,\mathrm{s}$ of every $32\,\mathrm{s}$", ORANGE, "-")):
        a.plot(x, 0.5 * rho2 * d["left_" + name] * (d["profile_" + name] - 1), style, color=color, label=label)
    a.set(xlabel=r"$\Delta\mathcal{M}$ [$10^{-3}\,M_\odot$]", ylabel=r"$\ln L-\ln L_\mathrm{max}$", ylim=(-450, 190))
    a.legend(loc="upper center", ncols=2, fontsize=5.5, handlelength=1.4, columnspacing=0.8, handletextpad=0.4)
    rows = d["rows"]
    for both, color, marker, label in ((1, ORANGE, "o", r"gates in H1 and L1"), (0, BLUE, "s", r"gates in L1")):
        use = (rows[:, 0] == both) & (rows[:, 4] > 0)
        b.plot(rows[use, 3], rows[use, 5], marker, ms=3, color=color, label=label)
        none = (rows[:, 0] == both) & (rows[:, 4] == 0)
        b.plot(rows[none, 3], rows[none, 5], marker, ms=3, mfc="none", color=color)
    b.plot([], [], "o", ms=3, mfc="none", color=INK, label=r"no second maximum")
    b.axhline(10, color=INK, lw=0.5, ls=":")
    b.set(xlabel=r"fraction of $\rho^2$ lost", ylabel=r"$\ln L_\mathrm{max}-\ln L_\mathrm{second}$", yscale="symlog", ylim=(-0.2, 1000))
    b.legend(loc="lower left", fontsize=6)
    for name, label, color, style in (("gated", r"glitch gated", BLUE, "-"), ("many", r"24 more gates", ORANGE, "--")):
        c.plot(1e3 * e["offsets"], e[name] - e[name].max(), style, color=color, label=label)
    c.set(xlabel=r"$\Delta\mathcal{M}$ [$10^{-3}\,M_\odot$]", ylabel=r"$\ln L-\ln L_\mathrm{max}$", ylim=(None, 100))
    c.legend(loc="upper center", ncols=2, fontsize=6, handlelength=1.4, columnspacing=0.8)
    save(fig, "gates_modes")


if __name__ == "__main__":
    for name in [a for a in sys.argv[1:] if not a.startswith("--")] or ["coupling", "loss", "cost", "modes"]:
        globals()[name]()
