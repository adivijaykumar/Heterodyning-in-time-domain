"""Eight overlapping LISA sources and the noise fitted together through the same gaps as lisa_poc.py (30 d, 16% lost). The true noise is
not the design noise: OMS amplitude x1.15 (A) and x0.9 (E), acceleration x1.3 and x1.2, confusion power x0.6.
Noise model: S(f) = S_ref(f) / g(f), g a cubic spline with 16 coefficients per channel, S_ref the maximum-likelihood fit.
(a) Noise power over the design: truth (black) and 90% posterior bands. (b) Error of ln L (channel A, data term) when C^-1 is expanded around
S_ref: to first and second order in 1/S, and to second order in ln S. (c) Posterior widths (central 68%) of the 7 parameters of each galactic binary
over those with the true noise known: noise fitted, and noise fixed at the design (distance, inclination, phase, polarization as 4
amplitudes). Without the 2 MBHBs, whose chains have not fully converged. (d) Compressed minus exact ln L at draws from the joint posterior.

    LISA_LIB=<folder with pn_*.npz, pn_*.pkl, pn_*.npy> python runs/lisa_noisefit.py [--pdf]
"""
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LIB = Path(os.environ["LISA_LIB"])
sys.path.insert(0, str(LIB))
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
sys.argv = sys.argv[:1] + ["none"]
import __main__  # noqa: E402
import poc  # noqa: E402
from pn_build import TRUE, Grid, N, basis, parts, psd_A  # noqa: E402
from pn_run import amp  # noqa: E402

__main__.Source = poc.Source

plt.style.use(Path(__file__).with_name("aas.mplstyle"))
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994"
load = lambda mode: [pickle.load(open(p, "rb")) for p in sorted(LIB.glob(f"pn_{mode}_*.pkl"))]  # noqa: E731
free, true, design = (load(k) for k in ("free", "true", "design"))
fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(7.1, 4.8))
f = np.geomspace(5e-5, 4.9e-2, 500)
g = Grid(N)
q = pickle.load(open(LIB / "pn_data.pkl", "rb"))
dl = np.concatenate([c["dl"] for c in free])
for c, (col, name) in enumerate(((BLUE, "A"), (ORANGE, "E"))):
    ref = np.exp(np.interp(f, g.f, np.log(q["P"][c]))) / psd_A(f)
    s = ref / (1 + basis(f) @ dl[:: max(1, len(dl) // 1000), c].T).T
    ax.fill_between(f * 1e3, *np.percentile(s, [5, 95], axis=0), color=col, alpha=0.45, lw=0, label=name)
    ax.plot(f * 1e3, np.array(TRUE[c]) @ parts(f) / psd_A(f), c="k", lw=0.8, ls=("-", "--")[c])
ax.axhline(1, c=GREY, lw=0.8, ls=":")
ax.set(xscale="log", xlim=(0.05, 49), ylim=(0.5, 2.2), xlabel=r"$f$ [mHz]", ylabel=r"$S / S_\mathrm{design}$")
ax.legend(loc="upper right", ncols=2)
o = np.concatenate([np.load(p) for p in LIB.glob("pn_order_*.npy")])
x = np.unique(o[:, 0])
for k, c, ls, mk, lab in ((1, GREY, "--", "s", r"1st order in $1/S$"), (4, ORANGE, ":", "^", r"2nd order in $\ln S$"), (2, BLUE, "-", "o", r"2nd order in $1/S$")):
    bx.plot(x, [np.abs(o[o[:, 0] == a, k]).max() for a in x], c=c, ls=ls, marker=mk, ms=3, label=lab)
bx.set(xscale="log", yscale="log", ylim=(1e-5, 1e2), xlabel=r"distance from $S_\mathrm{ref}$ [$\sigma$]", ylabel=r"max $|\Delta \ln L|$")
bx.set_xticks(x, [f"{a:g}" for a in x])
bx.set_xticks([], minor=True)
bx.legend(loc="upper left")
S = pickle.load(open(LIB / "poc.pkl", "rb"))["S"]


def widths(chains):
    """half the central 68% range; distance, inclination, phase and polarization as 4 amplitudes, since the angles wrap around"""
    out = []
    for k, s in enumerate(S):
        x = np.concatenate([c["v"][k] for c in chains])
        i = [s.names.index(n) for n in ("lnd", "ci", "phase", "psi")]
        rest = [j for j in range(len(s.names)) if j not in i]
        out.append(np.column_stack([x[:, rest], amp(*x[:, i].T).T]))
        out[-1] = np.diff(np.percentile(out[-1], [16, 84], axis=0), axis=0)[0] / 2
    return np.concatenate(out)


n = np.arange(42)
for C, c, mk, lab in ((design, ORANGE, "s", "fixed at the design"), (free, BLUE, "o", "fitted")):
    r = (widths(C) / widths(true))[22:]
    cx.plot(n, r, ls="", marker=mk, ms=2.5, c=c, label=lab)
    print("noise", lab, "- width ratio: median %.2f, range %.2f to %.2f; per source" % (np.median(r), r.min(), r.max()), np.round(np.median(r.reshape(6, 7), 1), 2))
cx.axhline(1, c="k", lw=0.6)
cx.vlines(7 * np.arange(1, 6) - 0.5, 0.7, 1.4, color=GREY, lw=0.4)
cx.set(xlim=(-1, 42), ylim=(0.7, 1.7), xlabel=r"galactic binary, $f$ [mHz]", ylabel=r"$\sigma / \sigma_\mathrm{known\ noise}$")
cx.set_xticks(3 + 7 * np.arange(6), ["1.6", "2.1", "2.7", "3.3", "4.2", "5.6"])
cx.tick_params(axis="x", which="both", length=0)
cx.legend(loc="upper right", title="noise", title_fontsize=7.5)
e = np.concatenate([np.load(p) for p in LIB.glob("pn_ex_*.npy")])
dx.plot(e[:, 1].max() - e[:, 1], e[:, 0] - e[:, 1], ls="", marker="o", ms=3, c=BLUE)
dx.axhline(0, c="k", lw=0.6)
dx.set(ylim=(-0.3, 0.1), xlabel=r"$\ln L_\mathrm{max} - \ln L$", ylabel=r"$\Delta \ln L$")
print("compressed - exact: mean %.3f, scatter %.3f, n %d" % ((e[:, 0] - e[:, 1]).mean(), (e[:, 0] - e[:, 1]).std(), len(e)))
for a, lab in zip((ax, bx, cx, dx), "abcd"):
    a.set_title(f"({lab})", loc="left", fontsize=8)
out = Path(__file__).parent / "plots" / f"lisa_noisefit.{EXT}"
fig.savefig(out)
print("wrote", out)
