# Plan 2026-11-16 Task 40e: the visible-only value head distilled from the oracle average, as one
# cpu-lane job: self-play positions + oracle labels (resumable chunks), the head's fit, the .mjnn
# export, then the Task 40b study's draws scored with the new head (`extend`) and the summary.
#   experiments\distill_value_job.ps1 -Freeze       # once: copy the package, drivers and networks
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-40e-distill `
#       -Script <checkout>\experiments\distill_value_job.ps1 -Dir <checkout>
# Runs from the frozen copy in <out>\pkg (python\mahjong with its built _core.pyd, the drivers and
# the hour-72 network, .mjnn and .pt). Outputs: <out>\data\chunk-*.npz, head.pt, train.json,
# value-distilled.mjnn, job.log; and runs\p13_drawluck\distilled.jsonl + summary.{json,md}.
param(
    [string]$Out = "runs\p13_distill",
    [string]$Study = "runs\p13_drawluck",
    [int]$Hands = 5000,
    [int]$Chunk = 100,
    [int]$K = 16,
    [int]$Hidden = 256,
    [int]$Epochs = 30,
    [switch]$Freeze
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$outDir = Join-Path $repo $Out
$studyDir = Join-Path $repo $Study
$pkg = Join-Path $outDir "pkg"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if ($Freeze) {
    if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
    foreach ($d in @("python", "experiments", "runs\luckless48")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg $d) | Out-Null
    }
    Copy-Item -Recurse (Join-Path $repo "python\mahjong") (Join-Path $pkg "python\mahjong")
    Get-ChildItem -Path $pkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    Copy-Item (Join-Path $repo "experiments\draw_luck_study.py") (Join-Path $pkg "experiments\draw_luck_study.py")
    Copy-Item (Join-Path $repo "runs\luckless48\final.mjnn") (Join-Path $pkg "runs\luckless48\final.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless48\final.pt") (Join-Path $pkg "runs\luckless48\final.pt")
    $head = (& git -C $repo rev-parse --short HEAD)
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value "frozen $(Get-Date -Format s) from $head" -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
if (-not (Test-Path (Join-Path $pkg "python\mahjong\rl\distill_value.py"))) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
$env:RAYON_NUM_THREADS = $threads
$env:OMP_NUM_THREADS = $threads
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $pkg "python"
Set-Location $pkg

$where = & $python -c "import mahjong, pathlib; print(pathlib.Path(mahjong.__file__).resolve())"
if (-not $where.StartsWith((Resolve-Path $pkg).Path)) {
    Write-Output "mahjong imports from $where, not from $pkg"
    exit 1
}
$log = Join-Path $outDir "job.log"
Write-Output "mahjong at $where; $threads threads; $Hands hands in chunks of $Chunk, k $K, hidden $Hidden, $Epochs epochs" | Tee-Object -FilePath $log -Append

# 1-3. Positions and labels, the fit, the export (the .mjnn lands in $outDir, where
# mahjong.drawluck.DISTILLED of the checkout expects it).
& $python -u -m mahjong.rl.distill_value all --out $outDir --hands $Hands --chunk $Chunk --k $K --hidden $Hidden --epochs $Epochs --threads $threads 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. The study's draws scored with the new head, and the three-value summary. The frozen
# drawluck.py decides METHODS at import from the checkout-relative path, which from the frozen
# package points inside pkg; pass the network explicitly instead.
$mjnn = Join-Path $outDir "value-distilled.mjnn"
& $python -u -c "import sys; sys.argv=['x']; from pathlib import Path; import importlib.util; spec=importlib.util.spec_from_file_location('dls', r'$pkg\experiments\draw_luck_study.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); m.extend(Path(r'$studyDir'), r'$mjnn'); m.summary(Path(r'$studyDir'))" 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
