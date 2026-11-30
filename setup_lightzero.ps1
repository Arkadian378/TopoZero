# Setup nativo Windows (PowerShell). Uso:  powershell -ExecutionPolicy Bypass -File setup_lightzero.ps1 [cartella_LightZero]
# Prerequisiti: Python 3.10-3.13 nel PATH, Git, e "Microsoft C++ Build Tools" (per compilare i ctree di LightZero):
#   https://visualstudio.microsoft.com/visual-cpp-build-tools/  -> workload "Sviluppo di applicazioni desktop con C++"
param([string]$Dest = "$HOME\LightZero")
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path

python -m pip install -r "$Here\requirements.txt"
if (-not (Test-Path $Dest)) { git clone https://github.com/opendilab/LightZero.git $Dest }
Push-Location $Dest
git checkout 003772d
python -m pip install -e .
python -m pip install -U yapf
python "$Here\patches\patch_lightzero.py" $Dest
python -c "import lzero, ding; from lzero.mcts.ctree.ctree_gumbel_muzero import gmz_tree; print('LightZero OK')"
Pop-Location
