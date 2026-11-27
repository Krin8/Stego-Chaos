set -eu
p=audit/eagle_e1/preflight
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
while [ ! -f "$p/benchmarks.json" ] || ! grep -q '"E1c"' "$p/benchmarks.json"; do
 if grep -Eq 'Traceback' "$p/panel.log" || grep -q 'timing-failed' "$p/sequence.log"; then exit 1; fi
 sleep 5
done
python3 -B "$p/snapshot_cost.py" >"$p/cost.log" 2>&1 || echo cost-failed
python3 -B "$p/replay.py" >"$p/replay.log" 2>&1
