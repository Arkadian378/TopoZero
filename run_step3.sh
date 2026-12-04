#!/usr/bin/env bash
# Passo 3 (RQ1): la loss contrastiva di reachability evita il degrado del world model?
# Tre condizioni x SEEDS, four_rooms, 8 simulazioni, 100k step:
#   base    : --explore 1                      (run gia' fatto per il seed 0)
#   eps0.2  : --explore 1 --eps_end 0.2        (controllo: piu' esplorazione, nessuna loss)
#   reach   : --explore 1 --reach 1.0          (la loss del passo 3)
# Uso:  CUDA=1 SEEDS="0 1 2" bash run_step3.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
STEPS="${STEPS:-100000}"; SEEDS="${SEEDS:-0 1 2}"; LAYOUT="${LAYOUT:-four_rooms}"; SIMS="${SIMS:-8}"
REACH="${REACH:-1.0}"
CUDA_FLAG=""; [ "${CUDA:-0}" = "1" ] && CUDA_FLAG="--cuda"
declare -A ARGS=( [base]="" [eps0.2]="--eps_end 0.2" [reach]="--reach $REACH" )

for SEED in $SEEDS; do for C in base eps0.2 reach; do
  cd "$ROOT/lightzero"
  NAME=$(python gridworld_gumbel_muzero_config.py --layout "$LAYOUT" --sims "$SIMS" --seed "$SEED" ${ARGS[$C]} --print_exp_name)
  # salta il training se il run esiste gia' ed e' completo: ultimo checkpoint >= 90% delle
  # iterazioni attese (replay_ratio 0.25 -> STEPS/4). NB: se la cartella esiste, DI-engine
  # NON la riusa ma ne crea una nuova con suffisso _AAMMGG_HHMMSS: per rifare un run da zero
  # cancella prima la cartella vecchia.
  LAST=$(ls "data_lz/$NAME/ckpt/" 2>/dev/null | sed -n 's/^iteration_\([0-9]*\)\.pth\.tar$/\1/p' | sort -n | tail -1 || true)
  if [ -n "$LAST" ] && [ "$LAST" -ge $((STEPS * 9 / 40)) ]; then
    echo "=== $NAME gia' completo, salto il training ==="
  else
    echo "=== training $NAME ==="
    python -W ignore gridworld_gumbel_muzero_config.py --layout "$LAYOUT" --sims "$SIMS" --seed "$SEED" \
        --max_env_step "$STEPS" ${ARGS[$C]} $CUDA_FLAG
  fi
  cd "$ROOT"
  python -W ignore scripts/analyze_lightzero.py "lightzero/data_lz/$NAME" --layout "$LAYOUT" --out "results/lz_$NAME"
done; done

cd "$ROOT"
python scripts/compare_runs.py --runs lightzero/data_lz/${LAYOUT}_gmz_ns${SIMS}_ssl2.0_explore*_seed* --out results/step3
