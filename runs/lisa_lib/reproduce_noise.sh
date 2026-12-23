#!/bin/bash
# Data and figure of runs/lisa_noisefit.py. Run reproduce.sh FOLDER and reproduce_poc.sh FOLDER first (this needs their poc.pkl).
# Usage: PYTHON=<python with phenomxpy, bilby> bash runs/lisa_lib/reproduce_noise.sh FOLDER      Not yet run end to end.
set -e
HERE=$(cd "$(dirname "$0")" && pwd); OUT=$1; PY=${PYTHON:-python}; cp "$HERE"/*.py "$OUT"; cd "$OUT"; export OMP_NUM_THREADS=2 PYTHONWARNINGS=ignore
$PY pn_build.py data; $PY pn_build.py build 0; $PY pn_build.py build 1                       # ~2 GB of memory each: one at a time
export OMP_NUM_THREADS=1; J() { printf '%s\n' "$@" | xargs -P 4 -L 1 "$PY"; }
J "pn_build.py det 0 0 2" "pn_build.py det 0 1 2" "pn_build.py det 1 0 2" "pn_build.py det 1 1 2" "pn_order.py 0" "pn_order.py 1"
$PY pn_run.py design
J "pn_run.py sample 1 free 150" "pn_run.py sample 2 free 150" "pn_run.py sample 3 free 150" "pn_run.py sample 4 free 150"   # rough first chains
for i in 1 2 3; do                                                                          # refit the coordinates, run again
  mkdir -p it$i; mv pn_free_*.pkl it$i/; $PY pn_map.py it*/pn_*.pkl
  J "pn_run2.py sample 1 free 80" "pn_run2.py sample 2 free 80" "pn_run2.py sample 3 free 80" "pn_run2.py sample 4 free 80"
done
mkdir -p it4; mv pn_free_*.pkl it4/; $PY face_test.py; $PY pn_map.py it[2-4]/pn_*.pkl      # face_test: the face-on move against a direct integral
for a in "1 free 400" "2 free 400" "3 free 400" "4 free 400" "11 true 200" "12 true 200" "13 true 200" "14 true 200" "21 design 150" "22 design 150" "23 design 150" "24 design 150"; do echo "pn_run2.py sample $a"; done | xargs -P 6 -L 1 "$PY"      # ~1.1 GB of memory each
J "pn_run.py exact 0 4 24" "pn_run.py exact 1 4 24" "pn_run.py exact 2 4 24" "pn_run.py exact 3 4 24"
$PY pn_cmp.py; LISA_LIB="$OUT" $PY "$HERE/../lisa_noisefit.py"
for n in mbhb1 mbhb2 gb1.6 gb2.1 gb2.7 gb3.3 gb4.2 gb5.6 noise; do LISA_LIB="$OUT" $PY "$HERE/../lisa_corner.py" $n; done
