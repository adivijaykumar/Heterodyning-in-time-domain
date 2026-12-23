"""Eight overlapping LISA sources through realistic gaps: 30 d, 10 s, TDI 1.5 A + E, 16% of the data lost, Gaussian noise.
(a) Frequency tracks and gaps (grey). MBHBs: 2e6 and 9e5 Msun, SNR 1000 and 600. Six galactic binaries, SNR 25 to 60.
(b) Conjugate gradients on the covariance of the surviving samples, to solve C_oo u = n for one noise vector: Whittle
preconditioner, and the exact inverse of each stretch between long gaps. (c) The 2.7 mHz galactic binary (SNR 40) from the
joint fit and from a fit that leaves the other seven sources in the data. (d) Joint relative minus exact ln L.

    LISA_LIB=<folder with poc.pkl, poc_*.npz, gapsolver_1.npz> python runs/lisa_poc.py [--pdf]
"""
import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LIB = Path(os.environ["LISA_LIB"])
sys.path.insert(0, str(LIB))
sys.argv, args = sys.argv[:1] + ["none"], sys.argv
import __main__  # noqa: E402
import poc  # noqa: E402

__main__.Source = poc.Source
EXT = "pdf" if "--pdf" in args else "jpg"
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
BLUE, ORANGE, GREEN, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994"
d = pickle.load(open(LIB / "poc.pkl", "rb"))
fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(7.1, 4.8))
t = poc.t / 86400
for a, b in poc.runs(d["m"]):
    ax.axvspan(t[a], t[b - 1], color=GREY, alpha=0.45, lw=0.2)
for s, ls in zip(d["S"], ("-", "--") + (":",) * 6):
    if s.kind == "MBHB":
        x = poc.t[poc.t < s.v[-1] + 100 * s.k["M"] * poc.MT]
        ph = np.unwrap(np.angle(s.h0(s.v, x)))
        ax.plot(x / 86400, np.abs(np.gradient(ph, x)) / 2 / np.pi * 1e3, c=BLUE, ls=ls, label=rf"MBHB, SNR {s.snr}")
    else:
        ax.axhline(s.k["f0"] * 1e3, c=GREEN, lw=0.8, label="galactic binaries" if s.k["f0"] < 1.7e-3 else None)
ax.set(yscale="log", xlim=(0, 30), ylim=(0.1, 100), xlabel=r"$t$ [d]", ylabel=r"$f$ [mHz]")
ax.legend(loc="upper left")
g = np.load(LIB / "gapsolver_1.npz")
bx.plot(g["h2"], c=GREY, ls="--", label="Whittle")
bx.plot(g["h1"], c=BLUE, marker="o", label="inverse of each stretch")
bx.set(yscale="log", xlabel="iterations", ylabel=r"$|C_{oo} u - n| \, / \, |n|$")
bx.legend(loc="upper right", title="preconditioner", title_fontsize=7.5)
k = 4
s = d["S"][k]
joint = np.concatenate([pickle.load(open(LIB / f"poc_joint_{i}.pkl", "rb"))[k] for i in (1, 2)])
alone = pickle.load(open(LIB / "poc_alone_1.pkl", "rb"))[k]
for q, c, m, lab in ((alone, ORANGE, "s", "others ignored"), (joint, BLUE, "o", "joint fit")):
    q = q[:: max(1, len(q) // 600)]
    cx.plot(q[:, 0] * 10, q[:, 2], ls="", marker=m, ms=1.5, mew=0, c=c, alpha=0.6, label=lab)
cx.plot(s.v[0] * 10, s.v[2], ls="", marker="+", ms=9, mew=1.2, c="k", label="truth")
cx.set(xlabel=r"$f - f_\mathrm{true}$ [nHz]", ylabel=r"$\cos\iota$")
leg = cx.legend(loc="lower left", markerscale=3)
leg.legend_handles[-1].set_markersize(7)
for tag, c, m, lab in (("ex", GREY, "x", "Gaussian draws"), ("post", BLUE, "o", "joint posterior")):
    q = [np.load(LIB / f"poc_{tag}_{i}.npz") for i in range(3)]
    r, e = np.concatenate([i["r"] for i in q]), np.concatenate([i["ex"] for i in q])
    top = max(np.concatenate([np.load(LIB / f"poc_post_{i}.npz")["ex"] for i in range(3)]))
    dx.plot(np.maximum(top - e, 0.1), np.abs(r - e), ls="", marker=m, ms=3, mew=0.6, c=c, label=lab)
    print(lab, "scatter %.3f, max %.2f" % ((r - e).std(), np.abs(r - e).max()))
dx.set(xscale="log", yscale="log", ylim=(1e-3, 1e2), xlabel=r"$\ln L_\mathrm{max} - \ln L$", ylabel=r"$|\Delta \ln L|$")
dx.legend(loc="upper left")
for a, lab in zip((ax, bx, cx, dx), "abcd"):
    a.set_title(f"({lab})", loc="left", fontsize=8)
out = Path(__file__).parent / "plots" / f"lisa_poc.{EXT}"
fig.savefig(out)
print("wrote", out)
