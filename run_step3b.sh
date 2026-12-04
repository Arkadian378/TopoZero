#!/usr/bin/env bash
# Passo 3b: la consistenza del valore lungo l'unroll rende la search robusta a B alto?
# Diagnosi (README, "Diagnosi del calo"): con piu' simulazioni il successo crolla perche' la
# deriva del valore nel latente immaginato (0.04-0.10) e' grande quanto il gap fra azioni.
# Condizioni (four_rooms, 8 sim, 100k step), in aggiunta ai 9 run del passo 3:
#   vcons   : --explore 1 --vcons 1.0                 (solo consistenza del valore)
#   reachv  : --explore 1 --reach 1.0 --vcons 1.0     (stati + valore)
#   reachvu : --explore 1 --reach 1.0 --vcons 1.0 --unroll 10   (opzionale: unroll lungo, ~2x tempo)
# Uso:  CUDA=1 bash run_step3b.sh                    (vcons e reachv, seed 0 1 2)
#       CUDA=1 CONDS="reachv" SEEDS="0" bash run_step3b.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
STEPS="${STEPS:-100000}"; SEEDS="${SEEDS:-0 1 2}"; LAYOUT="${LAYOUT:-four_rooms}"; SIMS="${SIMS:-8}"
CONDS="${CONDS:-vcons reachv}"; VCONS="${VCONS:-1.0}"
CUDA_FLAG=""; [ "${CUDA:-0}" = "1" ] && CUDA_FLAG="--cuda"
# controlli: config e patch devono essere quelli del passo 3b (altrimenti --vcons verrebbe ignorato)
grep -q -- "--vcons" "$ROOT/lightzero/gridworld_gumbel_muzero_config.py" || {
  echo "ERRORE: lightzero/gridworld_gumbel_muzero_config.py e' vecchio (manca --vcons). Estrai lo zip nuovo."; exit 1; }
python -c "import inspect, lzero.policy.gumbel_muzero as m; assert 'TOPOZERO_VCONS' in inspect.getsource(m)" 2>/dev/null || {
  echo "ERRORE: patch parte 4 non applicata. Lancia: python patches/patch_lightzero.py ~/LightZero"; exit 1; }
declare -A ARGS=( [vcons]="--vcons $VCONS" [reachv]="--reach 1.0 --vcons $VCONS"
                  [reachvu]="--reach 1.0 --vcons $VCONS --unroll 10" )

for SEED in $SEEDS; do for C in $CONDS; do
  cd "$ROOT/lightzero"
  NAME=$(python gridworld_gumbel_muzero_config.py --layout "$LAYOUT" --sims "$SIMS" --seed "$SEED" ${ARGS[$C]} --print_exp_name)
  [[ "$NAME" == *vcons* ]] || { echo "ERRORE: nome run senza vcons ($NAME): config vecchio?"; exit 1; }
  # salta il training se il run e' gia' completo (vedi run_step3.sh)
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

# confronto con i run del passo 3 (base / eps0.2 / reach): curve, valutazione accurata, diagnosi
cd "$ROOT"
RUNS=$(ls -d lightzero/data_lz/${LAYOUT}_gmz_ns${SIMS}_ssl2.0_explore*_seed[0-9])
python scripts/compare_runs.py --runs $RUNS --out results/step3b
python -W ignore scripts/eval_final.py --runs $RUNS --sims 2 4 8 16 32 --out results/step3b/final_eval $CUDA_FLAG
python -W ignore scripts/diagnose_search.py --runs $RUNS --sims 4 8 16 32 --out results/step3b/diagnose $CUDA_FLAG
echo "Fatto: results/step3b/{step3_summary.md, final_eval/final_eval.md, diagnose/diagnose.md}"
