#!/usr/bin/env python
# coding: utf-8
"""
Runs the scripts in Examples/ end to end on the reference commit and on the working tree, with the same random seeds, and
compares every nested sample and its ln L. The reference is run twice, to show that the runs are reproducible.

The sampler sometimes visits two points that differ only in the last digit of a parameter. Whether their ln L values are equal
then depends on rounding, and so does the choice of the next point. Changing ln L of the reference by 2e-16 of its value is enough
to change its own chain. So if the chains differ, both versions are run again with ln L rounded to 8 decimals, and then every
sample must agree.

bilby 2.8 passes the parameters as one dictionary, parameters={...}, to any method with an argument of that name, and this includes
the log_likelihood_ratio(self, **parameters) of the classes. They then fail with KeyError, on the reference a56f245 too. The relative
binning example fails before that, because it sets Likelihood_obj.parameters and calls log_likelihood_ratio() without arguments. So
the examples do not run as they are. Here both versions are wrapped so that they accept the dictionary and the call without arguments.

    python tests/regression_examples.py Exact_PE|PE_relative_binning_22_mode_H1_time [npool] [likelihood calls]

Only these other things are changed: the sampler settings (40 live points, a seed, and a fixed number of likelihood calls instead of
convergence, so ln Z has no meaning), and the number of processes. pycbc is replaced by a stub with the detector functions of
lal. The waveforms are chosen as in regression_likelihood_classes.py. Needs dynesty and a few minutes.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from reference import CLASSES, PIPELINE, ROOT, reference_checkout

INJECTION = dict(chirp_mass=28.0, mass_ratio=0.8, chi_1=0.1, chi_2=-0.1, luminosity_distance=900.0, theta_jn=0.6, phase=1.1,
                 psi=0.7, ra=1.3, dec=-0.4, H1_time=1126259462.4)
STUB = """
import atexit, multiprocessing, os, sys
path = list(sys.path)
sys.path.append({tests!r})
from regression_likelihood_classes import Detector, install_waveforms
sys.path[:] = path  # the line above adds the working tree's classes, which must not be used instead of the example's own
CLASSES = ("GS_product", "base", "exact", "relative_binning", "Exact_H1_frame", "Relative_22_H1_frame")
assert not any(name in sys.modules for name in CLASSES)
atexit.register(lambda: print("\\nmodules:", *[sys.modules[name].__file__ for name in CLASSES if name in sys.modules], sep="|"))
print("waveforms:", install_waveforms())
import bilby
bilby.core.utils.random.seed(1234)
def adapt(cls, **kwargs):
    import inspect
    for name in ("log_likelihood_ratio", "log_likelihood"):
        method = cls.__dict__.get(name)
        if method is None:
            continue
        takes_keywords = any(p.kind is p.VAR_KEYWORD for p in inspect.signature(method).parameters.values())
        def call(self, parameters=None, method=method, takes_keywords=takes_keywords, name=name, **separate):
            parameters = parameters or separate or dict(self.parameters)
            lnL = method(self, **parameters) if takes_keywords else method(self, parameters)
            return round(float(lnL), 8) if os.environ.get("ROUND_LNL") and name == "log_likelihood_ratio" else lnL
        setattr(cls, name, call)
bilby.Likelihood.__init_subclass__ = classmethod(adapt)
if {fork}: multiprocessing.set_start_method("fork", force=True)
"""


def run(folder, script, stubs, npool, calls, rounded=False):
    """Run one example below `folder`, which has the layout of the repo. Returns the result file and the seconds it took."""
    path = os.path.join(folder, "Examples", script + ".py")
    source = open(path).read()
    for old, new in ((r"nlive=500", "nlive=40"), (r"naccept=60", f"naccept=3, seed=1234, maxcall={calls}, check_point=False, check_point_plot=False, resume=False"), (r"npool=16", f"npool={npool}")):
        source, n = re.subn(old, new, source)
        assert n == 1, old
    run_path = os.path.join(folder, "Examples", "run_" + script + ".py")
    open(run_path, "w").write(source)
    json.dump(INJECTION, open(os.path.join(folder, "injection.json"), "w"))
    shutil.rmtree(os.path.join(folder, "Test_1"), ignore_errors=True)  # bilby returns an existing result instead of sampling
    start = time.time()
    done = subprocess.run([sys.executable, "-W", "ignore", run_path, os.path.join(folder, "injection.json")], cwd=folder, text=True,
                          capture_output=True, env=dict(
                              os.environ, PYTHONPATH=os.pathsep.join([stubs, os.environ.get("PYTHONPATH", "")]), PYTHONDONTWRITEBYTECODE="1",
                              ROUND_LNL="1" if rounded else ""))
    seconds = time.time() - start
    if done.returncode:
        print(done.stdout[-1500:], done.stderr[-3000:])
        raise SystemExit(f"{script} failed in {folder}")
    modules = re.search(r"modules:\|(.*)", done.stdout).group(1).split("|")
    assert len(modules) >= 3 and all(os.path.realpath(m).startswith(os.path.realpath(folder) + os.sep) for m in modules), modules
    assert any(m.endswith("GS_product.py") for m in modules) == os.path.exists(os.path.join(folder, "Relative_binning_class", "GS_product.py")), modules
    label = "Exact" if script == "Exact_PE" else "Relative_binning"
    result = json.load(open(os.path.join(folder, "Test_1", label + "_result.json")))
    return result, seconds, re.search(r"waveforms: (.*)", done.stdout).group(1)


def chain(result):
    content = result["nested_samples"]["content"]
    return {k: np.array(content[k], dtype=float) for k in list(INJECTION) + ["log_likelihood"]}


def difference(first, second):
    """Largest relative difference of the parameters and largest absolute difference of ln L, or None if the chains differ."""
    p, q = chain(first), chain(second)
    if first["num_likelihood_evaluations"] != second["num_likelihood_evaluations"] or len(p["log_likelihood"]) != len(q["log_likelihood"]):
        return None
    return max(np.max(np.abs(p[k] / q[k] - 1)) for k in INJECTION), np.max(np.abs(p["log_likelihood"] - q["log_likelihood"]))


def main(script, npool=1, calls=4000):
    npool, calls = int(npool), int(calls)
    stubs = tempfile.mkdtemp(prefix="stubs_")
    old, repeated = (reference_checkout("Relative_binning_class", "ACF_noise_and_covariance_matrix_data", "Examples") for _ in range(2))
    new = tempfile.mkdtemp(prefix="working_tree_")
    try:
        for source in (CLASSES, PIPELINE, os.path.join(ROOT, "Examples")):
            shutil.copytree(source, os.path.join(new, os.path.basename(source)), ignore=shutil.ignore_patterns("__pycache__", "*.ipynb"))
        os.makedirs(os.path.join(stubs, "pycbc"))
        open(os.path.join(stubs, "pycbc", "__init__.py"), "w").write(STUB.format(tests=os.path.dirname(os.path.abspath(__file__)), fork=npool > 1))
        open(os.path.join(stubs, "pycbc", "detector.py"), "w").write("from pycbc import Detector\n")
        open(os.path.join(stubs, "pycbc", "waveform.py"), "w").write("def get_td_waveform(*args, **kwargs):\n    raise NotImplementedError\n")
        with ThreadPoolExecutor(2 if npool == 1 else 1) as pool:
            start = lambda folder, rounded=False: pool.submit(run, folder, script, stubs, npool, calls, rounded)
            (a, ta, waveforms), (b, tb, _), control = (job.result() for job in [start(old), start(new), start(repeated)])
            repeat, branch = difference(control[0], a), difference(b, a)
            rounded = None
            if branch is None:
                rounded = difference(*(job.result()[0] for job in [start(new, True), start(old, True)]))
    finally:
        shutil.rmtree(new, ignore_errors=True)
        shutil.rmtree(stubs, ignore_errors=True)
    lnL = chain(a)["log_likelihood"]
    print(f"{script}, npool = {npool}, {waveforms}: {a['num_likelihood_evaluations']} likelihood calls, {len(lnL)} nested samples, "
          f"ln L from {lnL.min():.3g} to {lnL.max():.3g}; {ta:.0f} s (reference) and {tb:.0f} s")
    show = lambda d: "different chains" if d is None else f"parameters {d[0]:.1e} (relative), ln L {d[1]:.1e}"
    print("   reference repeated:", show(repeat))
    print("   working tree      :", show(branch))
    limit = 1e-8
    if branch is None:
        print("   ln L rounded      :", show(rounded))
        branch, limit = rounded, 2e-8  # two values that agree to rounding can still be rounded to neighbouring decimals
    ok = repeat == (0.0, 0.0) and branch is not None and branch[0] < 1e-9 and branch[1] < limit
    print("pass" if ok else "FAIL")
    return not ok


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
