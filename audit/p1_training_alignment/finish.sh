set -eu
cd "$(dirname "$0")"
for arm in control aligned; do
  while [ ! -s "$arm/complete.json" ]; do
    if grep -q '^Traceback' train.log; then tail -10 train.log; exit 1; fi
    sleep 10
  done
  python3 -Bu predict_arms.py "$arm" > "predict_$arm.log" 2>&1
done
test -s predict_frozen/seal.json
python3 -Bu score.py
