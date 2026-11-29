#!/usr/bin/env bash
# Installa dipendenze + LightZero (commit testato) con le patch necessarie.
# Uso:  bash setup_lightzero.sh [cartella_dove_clonare_LightZero]
set -euo pipefail
DEST="${1:-$HOME/LightZero}"
pip install -r "$(dirname "$0")/requirements.txt"
if [ ! -d "$DEST" ]; then
  git clone https://github.com/opendilab/LightZero.git "$DEST"
fi
cd "$DEST"
git checkout 003772d
pip install -e .          # compila anche i ctree C++ (serve un compilatore C++)
pip install -U yapf       # Python >= 3.12: yapf 0.29 (pin di DI-engine) usa lib2to3, rimosso
# Patch numpy 2.x: pred_values ha shape (B,1) e il ctree vuole scalari
sed -i.bak 's/list(pred_values)/list(np.asarray(pred_values).reshape(-1))/g' lzero/policy/gumbel_muzero.py
python -c "import lzero, ding; from lzero.mcts.ctree.ctree_gumbel_muzero import gmz_tree; print('LightZero OK')"
