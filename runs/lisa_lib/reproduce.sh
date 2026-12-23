#!/bin/bash
# Makes the res_*.npz files and figures of runs/lisa_*.py. Usage: PYTHON=<python with phenomxpy, bilby> bash runs/lisa_lib/reproduce.sh FOLDER
# The summary-data, GS and waveform modules are taken unmodified from ec2f577, on the branch claude/gw170817-glitch-gating-e303b5, which merges PRs 2, 3, 4 and the GS generator.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$1; B=ec2f577; PY=${PYTHON:-python}; mkdir -p "$OUT"
for f in Relative_binning_class/{Spline_summary_data,GS_product,Waveform_backends}.py ACF_noise_and_covariance_matrix_data/cepstral_x.py; do git -C "$HERE" show "$B:$f" > "$OUT/$(basename $f)"; done
cp "$HERE"/*.py "$OUT"; cd "$OUT"; export OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=1 LISA_LIB="$OUT"
L="gen=2 snr=1000 nfar=25 npost=30 ns=240"; T="gaps=1 ns=11 npost=3 nfar=3"
printf '%s\n' "0 tag=base" "0 tag=coarse dm=3" "0 tag=loud snr=5000 off=5" "0 tag=gaps gaps=1" \
  "0.01 tag=a1 M=3e5 D=3 dt=5 $L" "0.01 tag=a3 M=1e5 D=1.5 dt=2.5 $L" "0.01 tag=p1 M=3e5 D=3 dt=5 pad=70 $L" \
  "0.01 tag=p3 M=1e5 D=1.5 dt=2.5 pad=70 $L" "0.01 tag=p4 M=1e6 D=7 dt=5 pad=70 $L" "0 tag=t1 D=1.86 $T" "0 tag=t2 D=7.5 $T" "0 tag=t3 D=30 $T" |
  xargs -P 4 -L 1 sh -c 'A=$1; shift; ARMS=$A '"$PY"' run.py "$@"' _
$PY gb.py
for f in noise ratio accuracy gaps; do $PY "$HERE/../lisa_$f.py"; done
