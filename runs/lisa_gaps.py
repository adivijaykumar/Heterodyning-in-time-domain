"""Gapped LISA data, M = 2e6 Msun, SNR 2000, 30 d at 10 s, TDI 1.5. The noise model is exact for the surviving samples
(C_oo^-1 from the Gohberg-Semencul vectors and a Cholesky factorisation of the block of missing samples).
(a) A channel in the last 9 h. Gaps in the 30 d: two 3.5 h antenna repointings, a 12 h outage, 1 h starting 3 h before
merger, and 100 s three times a day.
(b) relative minus exact ln L with and without gaps. (c) time per ln L on one CPU thread, response included. Grey: the
conjugate-gradient solver of Burke et al. (arXiv:2609.31550, Sec. VII D), noise term only, their machine and gap pattern.

    LISA_LIB=<folder with res_*.npz> python runs/lisa_gaps.py [--pdf]
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LIB = Path(os.environ["LISA_LIB"])
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.1, 2.5), width_ratios=(1.25, 1, 1))
r = np.load(LIB / "res_gaps.npz")
t, miss = r["t"] / 3600, r["miss"]
k = t > -9
hide = lambda q: np.where(miss, np.nan, q)[k] / 1e-19  # noqa: E731
ax.plot(t[k], hide(np.convolve(r["data"][0], np.ones(6) / 6, "same")), c="#2a78d6", lw=0.4, label="data, 1 min mean")
ax.plot(t[k], hide(r["s"][0]), c="#eb6834", lw=0.8, label="signal")
edge = np.flatnonzero(np.diff(np.r_[0, miss.astype(int), 0]))
for a, b in zip(edge[::2], edge[1::2]):
    if t[a] > -9:
        ax.axvspan(t[a], t[b - 1], color="#9a9994", alpha=0.5, lw=0.3)
ax.set(xlabel=r"$t - t_c$ [h]", ylabel=r"$d_A$ [$10^{-19}$]", xlim=(-9, 0.5))
ax.legend(loc="upper left")
for tag, c, m, lab in (("base", "#2a78d6", "o", "no gaps"), ("gaps", "#eb6834", "s", "gaps")):
    q = np.load(LIB / f"res_{tag}.npz")
    rel, ex = np.r_[q["rp"], q["rf"]], np.r_[q["ep"], q["ef"]]
    bx.plot(np.maximum(ex.max() - ex, 0.1), np.abs(rel - ex), ls="", marker=m, ms=2.5, c=c, label=lab)
bx.set(xscale="log", yscale="log", ylim=(1e-4, 1e2), xlabel=r"$\ln L_\mathrm{max} - \ln L$", ylabel=r"$|\Delta \ln L|$")
bx.legend(loc="upper left")
T = [np.load(LIB / f"res_t{i}.npz") for i in (1, 2, 3)]
n = [int(q["N"]) for q in T]
cx.plot([2**14, 2**18], [1.9, 60], c="#9a9994", ls=":", marker="x", label="conjugate gradients")
cx.plot(n, [float(q["te"]) for q in T], c="#eb6834", ls="--", marker="s", label="exact, this work")
cx.plot(n, [float(q["tr"]) for q in T], c="#2a78d6", marker="o", label="relative")
cx.set(xscale="log", yscale="log", ylim=(1e-4, 5e4), xlabel=r"samples $N$", ylabel=r"time per $\ln L$ [s]")
cx.legend(loc="upper left")
for a, lab in zip((ax, bx, cx), "abc"):
    a.set_title(f"({lab})", loc="left", fontsize=8)
for q in T:
    print("N", int(q["N"]), "relative %.2f ms, exact %.0f ms, summary data %.0f s" % (1e3 * q["tr"], 1e3 * q["te"], q["setup"]))
out = Path(__file__).parent / "plots" / f"lisa_gaps.{EXT}"
fig.savefig(out)
print("wrote", out)
