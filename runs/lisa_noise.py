"""Does the stationary covariance step carry over? (a) TDI A-channel PSD (SciRD levels + galactic confusion, equal arms).
(b) residual max|C x - e_0| of the cepstral Gohberg-Semencul vector (branch claude/cepstral-gs-generator-2cbd9e) against
the sampling interval, for a 5 d segment. It fails once a zero of the TDI transfer function is below the Nyquist frequency.

    LISA_LIB=<folder with lisanoise.py, cepstral_x.py> python runs/lisa_noise.py [--pdf]
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import fft as sfft

sys.path.insert(0, os.environ["LISA_LIB"])
from cepstral_x import gs_residual, x_and_y_from_psd_cepstrum  # noqa: E402
from lisanoise import TL, psd_A  # noqa: E402

EXT = "pdf" if "--pdf" in sys.argv else "jpg"
plt.style.use(Path(__file__).with_name("aas.mplstyle"))
SERIES = {1: ("#2a78d6", "-", "o", "TDI 1.5"), 2: ("#eb6834", "--", "s", "TDI 2.0")}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.6))
f = np.logspace(-4.5, -1, 20000)
dts = np.array([5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30.0])
for gen, (c, ls, m, lab) in SERIES.items():
    ax.plot(f, np.sqrt(psd_A(f, gen)), c=c, ls=ls, label=lab)
    res = []
    for dt in dts:
        N, n = int(5 * 86400 / dt), 2 * sfft.next_fast_len(int(30 * 86400 / dt))
        S = psd_A(np.arange(n // 2 + 1) / (n * dt), gen)
        res.append(gs_residual(sfft.irfft(0.5 / dt * S, n=n), x_and_y_from_psd_cepstrum(S, 1 / dt, N)[0]))
    bx.plot(dts, res, c=c, ls=ls, marker=m, label=lab)
    null = 1 / (2 * gen * TL)  # first zero of the transfer function
    bx.axvline(0.5 / null, c=c, ls=":", lw=0.7)
    print(lab, "first null %.1f mHz, needs dt > %.2f s" % (1e3 * null, 0.5 / null), dict(zip(dts, ["%.0e" % r for r in res])))
bx.axhline(1e-4, c="#9a9994", lw=0.7)
bx.text(29.5, 1.6e-4, "accepted below", c="#9a9994", ha="right", va="bottom", fontsize=7.5)
ax.set(xscale="log", yscale="log", ylim=(1e-23, 1e-18), xlabel=r"$f$ [Hz]", ylabel=r"$S_A^{1/2}$ [Hz$^{-1/2}$]")
bx.set(yscale="log", xlabel=r"$\Delta t$ [s]", ylabel=r"$\max |C x - e_0|$")
ax.set_title("(a)", loc="left", fontsize=8)
bx.set_title("(b)", loc="left", fontsize=8)
ax.legend(loc="upper left")
bx.legend(loc="upper right")
out = Path(__file__).parent / "plots" / f"lisa_noise.{EXT}"
fig.savefig(out)
print("wrote", out)
