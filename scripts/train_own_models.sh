#!/usr/bin/env bash
# Train our own models in order. Each one writes oof/<name>_{oof,test}.npy with checks (see src/utils.py:save_oof).
# Times are from an Apple Silicon Mac (CPU, plus the MPS GPU for the neural nets): about 3.5 hours in total.
# A failed step is logged and does not stop the next one.
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
mkdir -p logs

steps=(
  "src/folds.py"
  "src/train_lgb_baseline.py"
  "src/train_lgb_fe.py"
  "src/train_glm.py"
  "src/train_lgb_suite.py"
  "src/train_xgb.py"
  "src/train_cat.py"
  "src/train_nn_plr.py"
  "src/train_pytabkit.py --model both"
)
for step in "${steps[@]}"; do
  name="$(basename "${step%% *}" .py)"
  echo "=== start $step $(date '+%H:%M:%S')"
  # shellcheck disable=SC2086
  $PY $step > "logs/$name.log" 2>&1 < /dev/null
  echo "=== end   $step exit=$? $(date '+%H:%M:%S')"
done
