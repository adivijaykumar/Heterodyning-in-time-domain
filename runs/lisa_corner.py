"""Corner plots of the joint fit of eight LISA sources and the noise (the chains of lisa_noisefit.py). Contours: 50% and 90%; black: truth.
gb1.6 ... gb5.6   galactic binaries by frequency [mHz]: noise fitted, known, and fixed at the (wrong) design level
mbhb1, mbhb2      massive binaries of 2e6 and 9e5 solar masses: the four chains with fitted noise drawn separately, because they have
                  not fully converged (R-hat 1.06 and 1.12; galactic binaries: below 1.01)
noise             noise power over the design at five frequencies, channels A and E, with all sources free
D_L, inclination, phase and polarization of each source are those of the branch nearest to the truth: phi_c + psi and phi_c - psi are only
known modulo pi. A is the amplitude of a galactic binary.

    LISA_LIB=<folder with poc.pkl, pn_*.pkl> python runs/lisa_corner.py NAME [--pdf]
"""
import os
import pickle
import sys
from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

LIB = Path(os.environ["LISA_LIB"])
sys.path.insert(0, str(LIB))
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
NAME = sys.argv[1]
sys.argv = sys.argv[:1] + ["none"]
import __main__  # noqa: E402
import poc  # noqa: E402

__main__.Source = poc.Source
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994"
S = pickle.load(open(LIB / "poc.pkl", "rb"))["S"]
for s in S[:2]:
    s.v[6] = 0.0  # true phase, also in a poc.pkl from before the phase was added to lisamodel.h22
load = lambda mode: [pickle.load(open(p, "rb")) for p in sorted(LIB.glob(f"pn_{mode}_*.pkl"))]  # noqa: E731
SOURCES = ["mbhb1", "mbhb2", "gb1.6", "gb2.1", "gb2.7", "gb3.3", "gb4.2", "gb5.6"]


def columns(k, x):
    """plotted parameters of source k"""
    v = S[k].v
    i = {n: j for j, n in enumerate(S[k].names)}
    wrap = lambda a: (a + np.pi / 2) % np.pi - np.pi / 2  # noqa: E731
    a, b = v[i["phase"]] + v[i["psi"]], v[i["phase"]] - v[i["psi"]]
    a, b = a + wrap(x[:, i["phase"]] + x[:, i["psi"]] - a), b + wrap(x[:, i["phase"]] - x[:, i["psi"]] - b)
    ext = [x[:, i["ci"]], (a + b) / 2, (a - b) / 2, x[:, i["lam"]], x[:, i["sinb"]]]
    if S[k].kind == "MBHB":
        return np.column_stack([x[:, 0] - v[0], x[:, 1:4], x[:, 10] - v[10], np.exp(x[:, 4]) / 1e3, *ext])
    return np.column_stack([x[:, 0] * 10, v[1] - x[:, 1], *ext])


ANGLES = [r"$\cos\iota$", r"$\phi_c$ [rad]", r"$\psi$ [rad]", r"$\lambda$ [rad]", r"$\sin\beta$"]
if NAME == "noise":
    from pn_build import N, TRUE, Grid, basis, parts, psd_A

    f = np.array([0.1, 0.3, 1, 3, 10]) * 1e-3
    g, P, dl = Grid(N), pickle.load(open(LIB / "pn_data.pkl", "rb"))["P"], np.concatenate([c["dl"] for c in load("free")])
    ref = [np.exp(np.interp(f, g.f, np.log(p))) / psd_A(f) for p in P]
    series = [(ref[c] / (1 + dl[:, c] @ basis(f).T), col, ls, f"channel {n}") for c, (n, col, ls) in enumerate((("A", BLUE, "-"), ("E", ORANGE, "--")))]
    truths = [np.array(TRUE[c]) @ parts(f) / psd_A(f) for c in range(2)]
    labels, size, title = [rf"$S/S_\mathrm{{d}}$({1e3 * a:g} mHz)" for a in f], 5.5, None
else:
    k = SOURCES.index(NAME)
    if NAME.startswith("mbhb"):
        series = [(columns(k, c["v"][k]), col, ls, f"chain {n + 1}") for n, (c, col, ls) in enumerate(zip(load("free"), (BLUE, ORANGE, GREEN, GREY), ("-", "--", "-.", ":")))]
    else:
        series = [(np.concatenate([columns(k, c["v"][k]) for c in load(m)]), col, ls, lab) for m, col, ls, lab in (("true", GREY, "-", "noise known"), ("design", ORANGE, "--", "noise fixed at the design"), ("free", BLUE, "-", "noise fitted"))]
    truths = [columns(k, S[k].v[None])[0]]
    mb = S[k].kind == "MBHB"
    labels = [r"$\Delta\mathcal{M}_z$ [$M_\odot$]", "$q$", r"$\chi_1$", r"$\chi_2$", r"$\Delta t_c$ [s]", r"$D_L$ [Gpc]"] if mb else [r"$\Delta f$ [nHz]", r"$\ln(A/A_\mathrm{true})$"]
    labels, size = labels + ANGLES, 9.0 if mb else 7.1
every = np.concatenate([s[0] for s in series] + [np.array(truths)])
lo, hi = np.percentile(every, [0.3, 99.7], axis=0)
lo, hi = np.minimum(lo, np.min(truths, 0)), np.maximum(hi, np.max(truths, 0))
rng = list(zip(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)))
fig = plt.figure(figsize=(size, size), layout="none")
for x, c, ls, _ in series:
    corner.corner(x, fig=fig, color=c, labels=labels, range=rng, bins=30, smooth=1.0, levels=(0.5, 0.9), plot_datapoints=False, plot_density=False, no_fill_contours=True, max_n_ticks=3, labelpad=0.12 if NAME == "noise" else 0.25, hist_kwargs=dict(density=True, ls=ls), contour_kwargs=dict(linestyles=ls, linewidths=0.8))


def ticks(a, b):
    """2 or 3 ticks, none near the corners, where the labels of neighbouring panels meet"""
    for n in range(3, 8):
        x = MaxNLocator(n).tick_values(a, b)
        x = x[(x > a + 0.13 * (b - a)) & (x < b - 0.13 * (b - a))]
        if len(x) > 1:
            return x[:: 2 if len(x) > 3 else 1]
    return x


ax = np.array(fig.axes).reshape(len(labels), -1)
for i in range(len(labels)):
    for a in ax[i:, i]:
        a.set_xticks(ticks(*rng[i]))
    for a in ax[i, :i]:
        a.set_yticks(ticks(*rng[i]))
    y = max(np.histogram(s[0][:, i], 30, rng[i], density=True)[0].max() for s in series)
    ax[i, i].set_ylim(0, 1.1 * y)
    for t, ls in zip(truths, ("-", "--")):
        ax[i, i].axvline(t[i], c="k", lw=0.6, ls=ls)
        for j in range(i):
            ax[i, j].plot(t[j], t[i], "k+" if ls == "-" else "kx", ms=5, mew=0.8)
handles = [Line2D([], [], c=c, ls=ls, label=lab) for _, c, ls, lab in series] + [Line2D([], [], c="k", lw=0.6, marker="+", ms=5, label="truth")]
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.97), fontsize=9)
out = Path(__file__).parent / "plots" / f"lisa_corner_{NAME.replace('.', 'p')}.{EXT}"
fig.savefig(out)
x = np.concatenate([c[0] for c in series]) if NAME.startswith("mbhb") else series[-1][0]
if NAME != "noise":
    print(NAME, "share of samples below the truth:", *(f"{a} {np.mean(x[:, i] < truths[0][i]):.3f}" for i, a in enumerate(labels)))
print("wrote", out)
