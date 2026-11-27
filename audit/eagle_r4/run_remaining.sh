set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
r=audit/eagle_r4
while [ ! -f "$r/first_seal.sha256" ]; do
    if grep -q 'Traceback' "$r/first.log"; then exit 1; fi
    sleep 3
done
python3 -B "$r/score.py" first
python3 -B "$r/predict.py" grid
python3 -B "$r/score.py" grid
python3 -B "$r/report.py"
