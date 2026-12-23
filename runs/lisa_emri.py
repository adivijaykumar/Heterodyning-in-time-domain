"""An EMRI is smooth once it is split into harmonics ("voices"): h = sum_V Re[z_V(t) exp(-i Phi_V(t))], Phi_V = m Phi_phi + n Phi_r.
1e6 + 20 Msun, no spin, e = 0.4 -> 0.24, 1 yr of data (dt = 20 s) that end 3 d before plunge, SNR 50, TDI 1.5 A + E, 40 voices.
(a) Voice frequencies (m, n) against time before plunge; grey: after the end of the data. The radial frequency rises and then
falls, so a voice can pass the same f twice, but it has one frequency at each t. (b) The slow factor z in the A
channel, for a template 3 sigma away: with one reference phase, that of (2, 1), for the whole signal (dots), and with one
reference phase per voice (lines). Only the lines can be interpolated. (c) Largest error of the
relative ln L (its constant offset at the fiducial removed) for templates within about 1 sigma and at 3 to 6 sigma, against the
number of bins shared by all voices. Grey: reference phase without the Doppler shift of LISA's orbit.

    LISA_LIB=<folder with figdata.npz, ex_*.npy, rel*_*.npz from emri_lnl.py and figdata.py> python runs/lisa_emri.py [--pdf]
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LIB = Path(os.environ["LISA_LIB"])
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994"
d = np.load(LIB / "figdata.npz")
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(7.1, 2.4))
for (m, n), f, c, ls in zip(d["fv"], d["f"], (GREEN, GREEN, BLUE, BLUE, ORANGE), ("--", "-", "-", "--", "-")):
    ax.plot(d["tau"] / 86400, f * 1e3, c=c, ls=ls, label=f"$({m}, {n})$")
    if (m, n) in ((2, 4), (0, 1)):
        i = np.argmax(f)
        ax.plot(d["tau"][i] / 86400, f[i] * 1e3, c=c, marker="o", ms=3)
ax.axvspan(d["tau"][-1] / 86400, (d["tp"] - d["T"]) / 86400, color=GREY, alpha=0.3, lw=0)
ax.set(xscale="log", xlim=(365, 0.01), ylim=(0, 11), xlabel="time before plunge [d]", ylabel=r"$f$ [mHz]")
ax.legend(loc="upper left", title="$(m, n)$", title_fontsize=7.5, ncols=2)
V = [tuple(v) for v in d["V"]]
t, z = d["tt"] / 86400, d["z"]
A = np.abs(z[V.index((2, 1))]).max()
bx.plot(t, d["tot"].real / A, ls="", marker=".", ms=1.2, mew=0, c=GREY, label="all voices")
for v, c, ls in zip(((2, 1), (2, 3), (3, 2)), (BLUE, ORANGE, GREEN), ("-", "--", ":")):
    bx.plot(t, z[V.index(v)].real / A, c=c, ls=ls, label=f"$({v[0]}, {v[1]})$")
bx.set(xlim=(0, 365), ylim=(-3, 5), xlabel=r"$t$ [d]", ylabel=r"Re$\,z$ [arb.]")
bx.legend(loc="upper left", ncols=2, columnspacing=1).legend_handles[0].set_markersize(4)
ex = np.empty(16)
for k in range(3):
    ex[k::3] = np.load(LIB / f"ex_{k}.npy")
for tag, c, name in (("rel", GREY, "no Doppler shift"), ("reld", BLUE, "Doppler shift")):
    r = [np.load(p) for p in LIB.glob(f"{tag}_*.npz")]
    r.sort(key=lambda q: q["n"])
    e = np.array([q["r"] - ex for q in r])
    e = np.abs(e - e[:, :1])
    for s, ls, mk, lab in ((slice(1, 9), "-", "o", r"$1\sigma$"), (slice(9, None), "--", "s", r"$3$--$6\sigma$")):
        cx.plot([q["n"] for q in r], e[:, s].max(1), c=c, ls=ls, marker=mk, ms=3)
    cx.text(125, {"rel": 100, "reld": 1.6e-5}[tag], name, c=c, ha="right", fontsize=7.5)
    print(name, [int(q["n"]) for q in r], e[:, 1:9].max(1), e[:, 9:].max(1))
cx.set(xscale="log", yscale="log", ylim=(1e-5, 1e3), xlabel="bins", ylabel=r"max $|\Delta \ln L|$", xticks=(16, 31, 61, 121))
cx.set_xticks([], minor=True)
cx.set_xticklabels(("16", "31", "61", "121"))
for ls, mk, lab in (("-", "o", r"$1\sigma$"), ("--", "s", r"$3$--$6\sigma$")):
    cx.plot([], [], c="k", ls=ls, marker=mk, ms=3, label=lab)
cx.legend(loc="lower left")
for a, lab in zip((ax, bx, cx), "abc"):
    a.set_title(f"({lab})", loc="left", fontsize=8)
out = Path(__file__).parent / "plots" / f"lisa_emri.{EXT}"
fig.savefig(out)
print("wrote", out)
