#!/bin/bash
# Data and figures of runs/lisa_poc.py and runs/lisa_emri.py. Run reproduce.sh FOLDER first (it copies the shared modules).
# Usage: PYTHON=<python with phenomxpy, bilby> FEW=<python with fastemriwaveforms 2.2.1> bash runs/lisa_lib/reproduce_poc.sh FOLDER
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$1; PY=${PYTHON:-python}; FEW=${FEW:-python}
git -C "$HERE" show ec2f577:Relative_binning_class/Gating.py > "$OUT/Gating.py"; cp "$HERE"/*.py "$OUT"
mkdir -p "$OUT/emri"; cp "$HERE"/emri/*.py "$OUT"/{lisanoise,GS_product,cepstral_x}.py "$OUT/emri"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
cd "$OUT"; $PY gs_test.py 1; $PY poc.py build
printf '%s\n' "exact 0 3 7" "exact 1 3 7" "exact 2 3 7" "sample 1 joint 75" "sample 2 joint 75" "sample 1 alone 75" | xargs -P 3 -L 1 "$PY" poc_run.py
printf '%s\n' "post 0 3 7" "post 1 3 7" "post 2 3 7" | xargs -P 3 -L 1 "$PY" poc_run.py
cd emri; $FEW emri_lnl.py setup
printf '%s\n' "1 exact 0 3" "1 exact 1 3" "1 exact 2 3" "1 bins 15" "1 bins 30" "1 bins 60" "1 bins 120" "0 bins 30" "0 bins 60" "0 bins 120" |
  xargs -P 3 -L 1 sh -c 'D=$1; shift; DOP=$D '"$FEW"' emri_lnl.py "$@"' _
$FEW figdata.py
LISA_LIB="$OUT" $PY "$HERE/../lisa_poc.py"; LISA_LIB="$OUT/emri" $PY "$HERE/../lisa_emri.py"
