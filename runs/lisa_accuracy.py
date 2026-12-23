"""Relative minus exact ln L for LISA massive black hole binaries (A + E channels, full TDI response, Gaussian noise).
(a) M = 2e6 Msun, 30 d, TDI 1.5: against the depth below the peak, for two spacings of the bins around merger and for a
fiducial 5 sigma from the truth at SNR 5000. (b) scatter over the posterior against mass for TDI 2.0 (SNR 1000, 1% arm
mismatch): fine bins around merger only, and extended on both sides by the TDI light-travel time 8 L / c = 67 s.
(c) galactic binary, 3 mHz, 1 yr, SNR 50: largest error within 200 of the peak against the number of bins.

    LISA_LIB=<folder with res_*.npz> python runs/lisa_accuracy.py [--pdf]
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LIB = Path(os.environ["LISA_LIB"])
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.1, 2.5))
for tag, c, m, lab in (("coarse", "#9a9994", "x", r"$3\,GM/c^3$"), ("base", "#2a78d6", "o", r"$1.5\,GM/c^3$"),
                       ("loud", "#eb6834", "s", r"$1.5\,GM/c^3$, SNR 5000")):
    r = np.load(LIB / f"res_{tag}.npz")
    rel, ex = np.r_[r["rp"], r["rf"]], np.r_[r["ep"], r["ef"]]
    ax.plot(np.maximum(ex.max() - ex, 0.1), np.abs(rel - ex), ls="", marker=m, ms=2.5, mew=0.6, c=c, label=lab)
ax.set(xscale="log", yscale="log", ylim=(1e-3, 1e5), xlabel=r"$\ln L_\mathrm{max} - \ln L$", ylabel=r"$|\Delta \ln L|$")
ax.legend(loc="upper left", title="merger bins", title_fontsize=7.5)
for tags, c, ls, m, lab in ((("a3", "a1"), "#9a9994", "--", "x", "merger only"), (("p3", "p1", "p4"), "#2a78d6", "-", "o", r"extended by $8L/c$")):
    rs = [np.load(LIB / f"res_{k}.npz") for k in tags]
    y = [(r["rp"] - r["ep"]).std() for r in rs]
    bx.plot([float(r["a_M"]) for r in rs], y, c=c, ls=ls, marker=m, label=lab)
    print(lab, y)
bx.set(xscale="log", yscale="log", ylim=(1e-4, 1e6), xlabel=r"$M$ [$M_\odot$]", ylabel=r"posterior scatter of $\Delta \ln L$")
bx.legend(loc="upper right", title="fine bins", title_fontsize=7.5)
g = np.load(LIB / "res_gb.npz")
cx.plot(g["n"], g["d"].max(axis=1), c="#1baf7a", marker="o")
cx.set(xscale="log", yscale="log", xlabel=r"bins per year", ylabel=r"$\max |\Delta \ln L|$")
cx.set_xticks(g["n"], [str(i) for i in g["n"]])
cx.set_xticks([], minor=True)
for a, lab in zip((ax, bx, cx), ("(a) MBHB", "(b) MBHB, TDI 2.0", "(c) galactic binary")):
    a.set_title(lab, loc="left", fontsize=8)
out = Path(__file__).parent / "plots" / f"lisa_accuracy.{EXT}"
fig.savefig(out)
print("wrote", out)
