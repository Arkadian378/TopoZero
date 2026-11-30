#!/usr/bin/env bash
# Installa dipendenze + LightZero (commit testato) con le patch necessarie.
# Uso:  bash setup_lightzero.sh [cartella_dove_clonare_LightZero]
set -euo pipefail
DEST="${1:-$HOME/LightZero}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pip install -r "$HERE/requirements.txt"
if [ ! -d "$DEST" ]; then
  git clone https://github.com/opendilab/LightZero.git "$DEST"
fi
cd "$DEST"
git checkout 003772d
pip install -e .          # compila anche i ctree C++ (serve un compilatore C++)
pip install -U yapf       # Python >= 3.12: yapf 0.29 (pin di DI-engine) usa lib2to3, rimosso
# Patch: numpy 2.x + esplorazione in collect della Gumbel MuZero (vedi patches/patch_lightzero.py)
python "$HERE/patches/patch_lightzero.py" "$DEST"
python -c "import lzero, ding; from lzero.mcts.ctree.ctree_gumbel_muzero import gmz_tree; print('LightZero OK')"
