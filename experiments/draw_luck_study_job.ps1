# Plan 2026-11-16 Task 40b: the draw-luck agreement study (about 200 draws) as one cpu-lane job.
#   experiments\draw_luck_study_job.ps1 -Freeze       # once: copy the package, driver and networks
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-40b-drawluck `
#       -Script <checkout>\experiments\draw_luck_study_job.ps1 -Dir <checkout>
# Runs from the frozen copy in <out>\pkg (python\mahjong with its built _core.pyd, the driver
# and the hour-72 network, .mjnn and .pt). Resumable: a draw already in draws.jsonl is skipped.
param(
    [string]$Out = "runs\p13_drawluck",
    [int]$Draws = 200,
    [int]$Playouts = 32,
    [int]$K = 16,
    [string]$Stage = "all",
    [switch]$Freeze
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$outDir = Join-Path $repo $Out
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
if (-not (Test-Path (Join-Path $pkg "experiments\draw_luck_study.py"))) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
# Rust play-outs run in parallel on rayon's pool; PyTorch's critic uses at most 8 threads.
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
Write-Output "mahjong at $where; $threads threads; stage $Stage; $Draws draws, $Playouts play-outs, k $K"

$log = Join-Path $outDir "draw_luck_study.log"
& $python -u (Join-Path $pkg "experiments\draw_luck_study.py") $Stage --out $outDir --draws $Draws --playouts $Playouts --k $K 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
