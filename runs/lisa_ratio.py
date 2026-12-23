"""What is interpolated for LISA. The A channel is Re[z_A(t) h_0(t)], with h_0 the fiducial (2,2) mode at the constellation
centre and z_A(t) = (full TDI 1.5 response of the template) / h_0. M = 2e6 Msun (detector frame), q = 1/2, 30 d.
Fiducial itself, and a template offset by 5 sigma of an SNR 2000 posterior in a random direction. Dots: bin edges.

    LISA_LIB=<folder with het.py, ...> python runs/lisa_ratio.py [--pdf]     (needs LISA_LIB/res_base.npz from run.py)
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LIB = Path(os.environ["LISA_LIB"])
sys.path.insert(0, str(LIB))
from het import MT, channels, mode_at_centre, pdict, set_amplitude_floor  # noqa: E402

EXT = "pdf" if "--pdf" in sys.argv else "jpg"
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
r = np.load(LIB / "res_base.npz")
v, t, e = r["v"], r["t"], r["edges"]
u = np.random.default_rng(5).standard_normal(11)
far = v + np.linalg.cholesky(r["C"]) @ (5 * u / np.linalg.norm(u))
h0 = set_amplitude_floor(mode_at_centre(pdict(v), t), 1e-8)
k = np.unique(np.concatenate([np.unique(np.geomspace(1, len(t), 4000).astype(int)) * -1 + len(t), e]))
x = lambda i: -t[i] / 86400  # noqa: E731
fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.6), sharex=True)
for q, c, ls, lab in ((v, "#2a78d6", "-", "fiducial"), (far, "#eb6834", "--", r"$5\sigma$ away")):
    z = channels(pdict(q), t, h0)[0]
    ph = np.unwrap(np.angle(z))
    ax[0].plot(x(k), np.abs(z[k]), c=c, ls=ls, label=lab)
    ax[1].plot(x(k), ph[k] - ph[0], c=c, ls=ls)
    ax[0].plot(x(e), np.abs(z[e]), ".", c=c, ms=2)
    ax[1].plot(x(e), ph[e] - ph[0], ".", c=c, ms=2)
    b = t < 0
    total = np.ptp(np.unwrap(np.angle(h0[b])))
    print(lab, "phase of h_0 over the segment [rad] %.0f, phase of z_A %.1f" % (total, np.ptp(ph[b])))
ax[0].set(yscale="log", ylabel=r"$|z_A|$")
ax[1].set(xscale="log", xlim=(30, 30 * v[0] * MT / 86400), xlabel=r"time before merger [d]", ylabel=r"$\arg z_A$ [rad]")
ax[1].text(0.97, 0.06, rf"$\arg h_0$ changes by {total:.0f} rad", transform=ax[1].transAxes, ha="right", fontsize=7.5)
ax[0].legend(loc="upper left")
for a, lab in zip(ax, "ab"):
    a.set_title(f"({lab})", loc="left", fontsize=8)
out = Path(__file__).parent / "plots" / f"lisa_ratio.{EXT}"
fig.savefig(out)
print("wrote", out)
