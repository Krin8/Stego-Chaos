set -eu
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
p=audit/eagle_e1/preflight
while [ ! -f "$p/e0_seal.sha256" ]; do
 if grep -q Traceback "$p/panel.log"; then exit 1; fi
 sleep 3
done
python3 -B "$p/score_e0.py" >"$p/score.log" 2>&1 || echo scoring-failed
python3 -B "$p/monitor.py" >"$p/monitor.log" 2>&1 || echo monitor-failed
python3 -B "$p/benchmark.py" >"$p/benchmark.log" 2>&1 || echo timing-failed
