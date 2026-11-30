# Lancia tutto da PowerShell. Esempi:
#   powershell -ExecutionPolicy Bypass -File run_all.ps1
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Cuda -Steps 100000 -Layouts four_rooms
param(
  [int]$Steps = 100000,
  [int[]]$Seeds = @(0, 1, 2),
  [int[]]$Sims = @(2, 4, 8, 16),
  [string[]]$Layouts = @("four_rooms", "two_rooms", "ring"),
  [switch]$Cuda
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$CudaFlag = @(); if ($Cuda) { $CudaFlag = @("--cuda") }

Set-Location $Root
python scripts/sanity_random_walk.py

foreach ($L in $Layouts) { foreach ($S in $Sims) { foreach ($Seed in $Seeds) {
  Write-Host "=== $L sims=$S seed=$Seed ==="
  Set-Location "$Root\lightzero"
  python -W ignore gridworld_gumbel_muzero_config.py --layout $L --sims $S --seed $Seed --max_env_step $Steps @CudaFlag
  if ($LASTEXITCODE -ne 0) { throw "training fallito: $L $S $Seed" }
  Set-Location $Root
  python -W ignore scripts/analyze_lightzero.py "lightzero/data_lz/${L}_gmz_ns${S}_ssl2.0_explore_seed${Seed}" --layout $L --out "results/lz_${L}_ns${S}_seed${Seed}"
}}}

Set-Location $Root
python scripts/summarize.py (Get-ChildItem -Directory results -Filter "lz_*" | ForEach-Object { $_.FullName }) | Out-File -Encoding utf8 results/summary.md
Write-Host "Fatto: vedi results/summary.md e results/lz_*/gates_final.png"
