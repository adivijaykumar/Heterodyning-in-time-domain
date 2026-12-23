#!/usr/bin/env python
# coding: utf-8
"""
Download the public data of GW170817 to data/ (590 MB) and convert them to npy files. Files that exist are kept.

    python GW170817/get_data.py

R1: strain of GWTC-1 (v3), with the glitch in Livingston. CLN: strain of the 2017 release (v2), from which the LVC
subtracted the glitch. The on-source PSDs and the posterior samples are from LIGO-P1800061.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path
import numpy as np

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "data"
GWOSC = "https://gwosc.org/eventapi/json/"
R1, CLN = GWOSC + "GWTC-1-confident/GW170817/v3/", GWOSC + "O1_O2-Preliminary/GW170817/v2/"
DCC = "https://dcc.ligo.org/public/0150/P1800061/011/"
# Address, folder and SHA-256
FILES = [
    (R1 + "H-H1_GWOSC_4KHZ_R1-1187006835-4096.hdf5", "gwosc", "167fb934a7468d1879b273e9fd6b2f88be028f1511d5aabf82ed36aeaa74703c"),
    (R1 + "L-L1_GWOSC_4KHZ_R1-1187006835-4096.hdf5", "gwosc", "667ed4f972e24b456c7abffefe7524395535e92314e6a2314fa2a963abf0bff3"),
    (R1 + "V-V1_GWOSC_4KHZ_R1-1187006835-4096.hdf5", "gwosc", "7e6bf08ddb9ba1af1415828c96dcaef5046f9d53ec73e707587ed9993cc56ac3"),
    (CLN + "H-H1_LOSC_CLN_4_V1-1187007040-2048.hdf5", "gwosc", "27c47e0620a4668d63d13b49e3a9291a9f73ba4ea56e745999d997f6ea0b2ff6"),
    (CLN + "L-L1_LOSC_CLN_4_V1-1187007040-2048.hdf5", "gwosc", "f6bad02d25ffd645048d56e34f941b0a219a34afac2170f658151c5b7e71fea2"),
    (CLN + "V-V1_LOSC_CLN_4_V1-1187007040-2048.hdf5", "gwosc", "31626b9ea4b63cf35a163b95dc8c315162585d9e48d3c5a82332ffa069c1877d"),
    (DCC + "GW170817_PSDs.dat", "dcc", "eedbaf2fbcaaa6b0cf5b5314f6469a745a8b8388dda302fe1b627a8bf717fbae"),
    (DCC + "low_spin_PhenomPNRT_posterior_samples.dat.gz", "dcc", "c641b776bc4a65fc101d84989b8f12597d2936031219c65d69a5c824d69c464a"),
]


def download():
    for address, folder, expected in FILES:
        path = DATA / folder / address.rsplit("/", 1)[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            print("downloading", address, flush=True)
            urllib.request.urlretrieve(address, f"{path}.part")
            Path(f"{path}.part").rename(path)
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"{path} is not the file that was used for this analysis")


def convert():
    import h5py

    (DATA / "npy").mkdir(exist_ok=True)
    for path in sorted((DATA / "gwosc").glob("*.hdf5")):
        name = f"{path.name[2:4]}_{'CLN' if 'CLN' in path.name else 'R1'}"
        if (DATA / "npy" / f"{name}_t0.npy").exists():
            continue
        with h5py.File(path, "r") as f:
            strain = f["strain/Strain"][:]
            start = np.array([f["meta/GPSstart"][()], 1 / f["strain/Strain"].attrs["Xspacing"]], dtype=float)
        np.save(DATA / "npy" / f"{name}.npy", strain)
        np.save(DATA / "npy" / f"{name}_t0.npy", start)
        print(f"{name}: {len(strain)} samples from GPS {start[0]:.0f}, {np.isnan(strain).sum()} of them NaN")
    if not (DATA / "npy" / "bayeswave_psd.npy").exists():
        np.save(DATA / "npy" / "bayeswave_psd.npy", np.loadtxt(DATA / "dcc" / "GW170817_PSDs.dat"))


if __name__ == "__main__":
    download()
    convert()
