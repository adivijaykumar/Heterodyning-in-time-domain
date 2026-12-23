#!/usr/bin/env python
# coding: utf-8
"""
Compare the posteriors of run_pe.py: python GW170817/plot_pe.py [table] [lvc] [gates] [injection] [several] [runs] [--pdf]

table      medians and 90% intervals of all runs, and the shift between runs from reweighting (see reweight())
lvc        gated run, and the run with the subtracted glitch, against the low-spin samples of the LVC (LIGO-P1800061)
gates      gates of several widths
injection  simulated signal, with the gate, without the glitch, and with zeros in place of the gate
several    one gate against 6 and 24 more
runs       intervals of all runs

A second run differs from the first one also by the scatter of the sampler. The scatter cancels if the samples of the first
run are reweighted to the likelihood of the second one.
"""
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
plt.style.use(HERE / "aas.mplstyle")
EXT = "pdf" if "--pdf" in sys.argv else "jpg"
BLUE, ORANGE, GREEN, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9994", "#0b0b0b"
LABELS = dict(
    chirp_mass=r"$\mathcal{M}\ [M_\odot]$", mass_ratio=r"$q$", chi_eff=r"$\chi_\mathrm{eff}$",
    luminosity_distance=r"$D_L\ [\mathrm{Mpc}]$", theta_jn=r"$\theta_{JN}\ [\mathrm{deg}]$", geocent_time=r"$t_c-t_0\ [\mathrm{ms}]$",
)
KEYS = ["chirp_mass", "mass_ratio", "chi_eff", "luminosity_distance", "theta_jn"]
RANGES = dict(chirp_mass=(1.19715, 1.19785), mass_ratio=(0.4, 1), chi_eff=(-0.025, 0.045), luminosity_distance=(10, 58), theta_jn=(90, 180))


def derived(s):
    """Add chi_eff, and use degrees and milliseconds."""
    s = dict(s)
    s["chi_eff"] = (s["chi_1"] + s["mass_ratio"] * s["chi_2"]) / (1 + s["mass_ratio"])
    s["theta_jn"] = np.degrees(s["theta_jn"])
    s["geocent_time"] = 1e3 * (s["geocent_time"] - 1187008882.43)
    return s


def find(name):
    """The samples of importance.py if there are any, since they are more numerous, or else those of nested sampling (run_pe.py)."""
    path = HERE / "runs" / f"{name}_is" / "samples.npz"
    return path if path.exists() else HERE / "runs" / name / "samples.npz"


def load(name):
    path = find(name)
    return derived({k: v for k, v in np.load(path).items() if v.ndim}) if path.exists() else None


def load_lvc():
    with gzip.open(HERE / "data/dcc/low_spin_PhenomPNRT_posterior_samples.dat.gz", "rt") as f:
        names = f.readline().split()
        s = dict(zip(names, np.loadtxt(f).T))
    m1, m2 = s["m1_detector_frame_Msun"], s["m2_detector_frame_Msun"]
    chi_1, chi_2 = s["spin1"] * s["costilt1"], s["spin2"] * s["costilt2"]
    return dict(
        chirp_mass=(m1 * m2) ** 0.6 / (m1 + m2) ** 0.2, mass_ratio=m2 / m1, chi_eff=(m1 * chi_1 + m2 * chi_2) / (m1 + m2),
        luminosity_distance=s["luminosity_distance_Mpc"], theta_jn=np.degrees(np.arccos(s["costheta_jn"])),
    )


def lvc_prior_weights(s):
    """
    Weights from our prior, uniform in (chirp mass, q, chi_1, chi_2), to the one of the LVC: uniform in the component masses and
    the spin magnitudes, with isotropic spins.
    """
    q = s["mass_ratio"]
    w = (1 + q) ** 0.4 * q ** -1.2
    for k in ("chi_1", "chi_2"):
        w = w * -np.log(np.maximum(np.abs(s[k]) / 0.05, 1e-6))
    return w / w.sum()


def quantiles(x, w=None, q=(0.05, 0.5, 0.95)):
    if w is None:
        return np.quantile(x, q)
    order = np.argsort(x)
    c = np.cumsum(w[order])
    return np.interp(q, c / c[-1], x[order])


def corner_plot(name, sets, keys=KEYS, ranges=RANGES, truths=None, width=7.1, legend=None):
    """sets: list of (samples, weights, color, line style, label). The first one is filled."""
    import corner

    # Show the chirp mass as 10^4 (M / M_sun - 1.197), since the tick labels are too long otherwise
    scaled = lambda k, x: 1e4 * (np.asarray(x) - 1.197) if k == "chirp_mass" else np.asarray(x)
    labels = dict(LABELS, chirp_mass=r"$10^4(\mathcal{M}/M_\odot-1.197)$")
    fig = plt.figure(figsize=(width, width), layout="none")
    for i, (s, w, color, style, label) in enumerate(sets):
        corner.corner(
            np.array([scaled(k, s[k]) for k in keys]).T, weights=w, fig=fig, color=color, bins=30, smooth=1.3, levels=(0.5, 0.9), plot_datapoints=False,
            plot_density=False, fill_contours=i == 0, no_fill_contours=i > 0, range=[tuple(scaled(k, ranges[k])) for k in keys], labels=[labels[k] for k in keys], max_n_ticks=4,
            hist_kwargs=dict(density=True, ls=style, lw=1), contour_kwargs=dict(linestyles=style, linewidths=1),
            truths=[float(scaled(k, truths[k])) for k in keys] if truths and i == 0 else None, truth_color=INK, labelpad=0.12,
        )
    axes = np.array(fig.axes).reshape(len(keys), len(keys))
    # Each call of corner scales the histograms to its own samples
    for j, k in enumerate(keys):
        axes[j, j].relim()
        axes[j, j].set_ylim(0, 1.08 * max(max(p.get_xy()[:, 1].max() for p in axes[j, j].patches), 1e-12))
        axes[j, j].set_title("")
    for _, _, color, style, label in sets:
        axes[0, -1].plot([], [], style, color=color, label=label)
    axes[0, -1].legend(loc="upper right", fontsize=8, title=legend, title_fontsize=8)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.085, top=0.985, wspace=0.06, hspace=0.06)
    (HERE / "plots").mkdir(exist_ok=True)
    fig.savefig(HERE / "plots" / f"{name}.{EXT}")
    print(HERE / "plots" / f"{name}.{EXT}")


def lvc():
    s, r = load("gated"), load("subtracted")
    corner_plot("posterior", [
        (s, lvc_prior_weights(s), BLUE, "-", r"glitch gated ($0.3\,\mathrm{s}$)"),
        *([(r, lvc_prior_weights(r), ORANGE, "--", r"glitch subtracted, no gate")] if r else []),
        (load_lvc(), None, GREY, "-.", r"LVC, PhenomPNRT, tides"),
    ])


def gates():
    names = [("gated", BLUE, "-", r"$\pm0.15\,\mathrm{s}$"), ("gate_0.10", GREEN, "--", r"$\pm0.10\,\mathrm{s}$"), ("gate_0.25", ORANGE, "-."  , r"$\pm0.25\,\mathrm{s}$"), ("gate_0.50", INK, ":", r"$\pm0.50\,\mathrm{s}$")]
    corner_plot("posterior_gate_width", [(load(n), None, c, l, t) for n, c, l, t in names], legend=r"gate")


def injection():
    import run_pe

    truth = derived({k: np.array(v) for k, v in run_pe.INJECTION.items()})
    keys, ranges = KEYS[:3] + ["geocent_time"] + KEYS[3:], dict(RANGES, chirp_mass=(1.19695, 1.19775), geocent_time=(-2.4, 0.6))
    names = [("injection_gated", BLUE, "-", r"glitch gated"), ("injection_clean", ORANGE, "--", r"no glitch, no gate"), ("injection_zeroed", GREEN, "-.", r"glitch set to zero")]
    corner_plot("posterior_injection", [(load(n), None, c, l, t) for n, c, l, t in names], keys=keys, ranges=ranges, truths=truth)


def several():
    names = [("gated", BLUE, "-", r"real glitch, 1 gate"), ("several", ORANGE, "--", r"6 more glitches and gates"), ("many", GREEN, "-.", r"24 more glitches and gates")]
    corner_plot("posterior_several_gates", [(load(n), None, c, l, t) for n, c, l, t in names])


def runs():
    names = [
        ("gated", r"gate $\pm0.15\,\mathrm{s}$"), ("gate_0.10", r"gate $\pm0.10\,\mathrm{s}$"), ("gate_0.25", r"gate $\pm0.25\,\mathrm{s}$"), ("gate_0.50", r"gate $\pm0.50\,\mathrm{s}$"),
        ("several", r"6 more glitches, gated"), ("many", r"24 more glitches, gated"), ("subtracted", r"glitch subtracted"), ("cleaned", r"2017 release"), ("cleaned_gated", r"2017 release, gated"),
        ("gated_1600Hz", r"gated, to $1600\,\mathrm{Hz}$"), ("cleaned_1600Hz", r"2017 release, to $1600\,\mathrm{Hz}$"),
    ]
    rows = [(label, load(name)) for name, label in names]
    rows = [(label, s) for label, s in rows if s is not None] + [(r"LVC, with tides", load_lvc())]
    keys = KEYS
    for _, s in rows:
        s["chirp_mass"] = 1e4 * (s["chirp_mass"] - 1.197)
    fig, axes = plt.subplots(1, len(keys), figsize=(7.1, 3.2), sharey=True, layout="constrained")
    for ax, k, letter in zip(axes, keys, "abcde"):
        for i, (label, s) in enumerate(rows):
            low, middle, high = quantiles(s[k])
            color = BLUE if i == 0 else GREY if "LVC" in label else ORANGE if "zero" in label or "1600" in label else INK
            ax.plot([low, high], [-i, -i], color=color, lw=1)
            ax.plot(middle, -i, "o", ms=3, color=color)
        ax.axvline(quantiles(rows[0][1][k])[1], color=BLUE, lw=0.5, ls=":")
        ax.set_xlabel(r"$10^4(\mathcal{M}/M_\odot-1.197)$" if k == "chirp_mass" else LABELS[k])
        ax.set_title(f"({letter})", loc="left", fontsize=8)
    axes[0].set_yticks(-np.arange(len(rows)), [label for label, _ in rows])
    axes[0].minorticks_off()
    fig.savefig(HERE / "plots" / f"runs.{EXT}")
    print(HERE / "plots" / f"runs.{EXT}")


def reweight(first, second):
    """
    Shift of the mean and ratio of the standard deviations if the samples of the first run are reweighted to the likelihood
    of the second one, in units of the standard deviation of the first run, and the effective number of samples.
    """
    import analysis as A
    import run_pe
    from marginalized import MarginalizedLikelihood

    path = HERE / "runs" / second / f"on_{first}.npz"
    s = np.load(HERE / "runs" / first / "samples.npz")
    if not path.exists():
        likelihood = MarginalizedLikelihood(run_pe.get_likelihood(second), A.RA, A.DEC, A.get_priors()["luminosity_distance"])
        keys = ("chirp_mass", "mass_ratio", "chi_1", "chi_2", "theta_jn", "psi", "geocent_time")
        rng, rows = np.random.default_rng(3), []
        for row in zip(*(s[k] for k in keys)):
            p = dict(zip(keys, map(float, row)))
            rows.append((likelihood.log_likelihood_ratio(p), *likelihood.draw_phase_and_distance(p, rng)))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, values=np.array(rows))
    values = np.load(path)["values"]
    ln_w = values[:, 0] - s["marginalized_log_likelihood_ratio"]
    w = np.exp(ln_w - ln_w.max())
    w /= w.sum()
    a = derived({k: v for k, v in s.items() if v.ndim})
    b = dict(a, luminosity_distance=values[:, 2])
    out = {"effective samples": 1 / np.sum(w ** 2), "samples": len(w)}
    for k in KEYS:
        mean = w @ b[k]
        out[k] = ((mean - a[k].mean()) / a[k].std(), np.sqrt(w @ (b[k] - mean) ** 2) / a[k].std())
    return out


def table():
    found = sorted(p.parent.name for p in (HERE / "runs").glob("*/samples.npz"))
    print(f"{'':16s} {'samples':>7s} {'max ln L':>8s} {'ln Z/Z_n':>9s} " + " ".join(f"{k:>26s}" for k in KEYS))
    for name in found + ["LVC"]:
        s = load_lvc() if name == "LVC" else load(name)
        raw = {} if name == "LVC" else np.load(find(name))
        line = f"{name:16s} {len(s['chirp_mass']):7d} " + (f"{raw['log_likelihood_ratio'].max():8.2f} {float(raw['log_evidence_ratio']):9.2f} " if raw else " " * 19)
        for k in KEYS:
            low, middle, high = quantiles(s[k])
            digits = {"chirp_mass": 6, "mass_ratio": 3, "chi_eff": 4}.get(k, 1)
            line += f"{middle:12.{digits}f} -{middle - low:.{digits}f} +{high - middle:.{digits}f}".rjust(27)
        print(line)
    out = {}
    for first, second in (("gated", "subtracted"), ("gated", "gate_0.10"), ("gated", "gate_0.25"), ("gated", "gate_0.50"), ("gated", "several"), ("gated", "many"), ("gated", "zeroed"), ("cleaned", "cleaned_gated"), ("injection_gated", "injection_clean"), ("injection_gated", "injection_zeroed")):
        if first in found and (HERE / "data" / "cache" / f"likelihood_{second}.pkl").exists():
            r = out[f"{first} to {second}"] = reweight(first, second)
            print(f"{first} -> {second}: effective samples {r['effective samples']:.0f} of {r['samples']}; shift of the mean / sigma (ratio of sigma): " + ", ".join(f"{k} {r[k][0]:+.2f} ({r[k][1]:.2f})" for k in KEYS), flush=True)
    with open(HERE / "runs" / "reweighting.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    for name in [a for a in sys.argv[1:] if not a.startswith("--")]:
        globals()[name]()
