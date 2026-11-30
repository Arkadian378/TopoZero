#!/usr/bin/env bash
# Lancia tutto: sanity check, baseline LightZero (layout x budget x seed), slow loop topologico.
# Uso:  bash run_all.sh            (CPU)
#       CUDA=1 STEPS=100000 bash run_all.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
STEPS="${STEPS:-100000}"
SEEDS="${SEEDS:-0 1 2}"
SIMS="${SIMS:-2 4 8 16}"
LAYOUTS="${LAYOUTS:-four_rooms two_rooms ring}"
CUDA_FLAG=""; [ "${CUDA:-0}" = "1" ] && CUDA_FLAG="--cuda"

cd "$ROOT"
python scripts/sanity_random_walk.py

cd "$ROOT/lightzero"
for L in $LAYOUTS; do for S in $SIMS; do for SEED in $SEEDS; do
  echo "=== $L sims=$S seed=$SEED ==="
  python -W ignore gridworld_gumbel_muzero_config.py --layout "$L" --sims "$S" --seed "$SEED" \
      --max_env_step "$STEPS" $CUDA_FLAG
  EXP="data_lz/${L}_gmz_ns${S}_ssl2.0_explore_seed${SEED}"
  (cd "$ROOT" && python -W ignore scripts/analyze_lightzero.py "lightzero/$EXP" --layout "$L" \
      --out "results/lz_${L}_ns${S}_seed${SEED}")
done; done; done

cd "$ROOT" && python scripts/summarize.py results/lz_* > results/summary.md
echo "Fatto: vedi results/summary.md e results/lz_*/gates_final.png"
