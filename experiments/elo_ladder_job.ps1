# Plan 2026-11-16 Task 40: the Elo ladder as one cpu-lane queue job.
#   experiments\elo_ladder_job.ps1 -Freeze       # once: copy the package, driver and models
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-40-elo-ladder `
#       -Script <checkout>\experiments\elo_ladder_job.ps1 -Dir <checkout>
# The job runs from the frozen copy in runs\p13_ladder\pkg\ (python\mahjong with its built
# _core.pyd, experiments\elo_ladder.py, models\belief.mjnn, the two networks), so later edits
# in the checkout do not change a running job. Resumable: every pairing is stored in blocks
# of 50 walls (runs\p13_ladder\pairs\), so a rerun of the same command continues where it
# stopped. Progress: runs\p13_ladder\progress.txt and runs\p13_ladder\elo_ladder.log; the
# result is runs\p13_ladder\ladder.json and ladder.md.
param(
    [string]$Stage = "all",
    [int]$Session = 265,
    [double]$ZeroRating = -750,
    [switch]$Quick,
    [switch]$Freeze
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$out = Join-Path $repo "runs\p13_ladder"
if ($Quick) { $out = Join-Path $repo "runs\p13_ladder_quick" }
$pkg = Join-Path $out "pkg"
New-Item -ItemType Directory -Force -Path $out | Out-Null

if ($Freeze) {
    if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
    foreach ($d in @("python", "experiments", "models", "runs\luckless48", "runs\luckless")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg $d) | Out-Null
    }
    Copy-Item -Recurse (Join-Path $repo "python\mahjong") (Join-Path $pkg "python\mahjong")
    Get-ChildItem -Path $pkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    Copy-Item (Join-Path $repo "experiments\elo_ladder.py") (Join-Path $pkg "experiments\elo_ladder.py")
    Copy-Item (Join-Path $repo "models\belief.mjnn") (Join-Path $pkg "models\belief.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless48\final.mjnn") (Join-Path $pkg "runs\luckless48\final.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless\final.mjnn") (Join-Path $pkg "runs\luckless\final.mjnn")
    $head = (& git -C $repo rev-parse --short HEAD)
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value "frozen $(Get-Date -Format s) from $head" -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
if (-not (Test-Path (Join-Path $pkg "experiments\elo_ladder.py"))) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
$env:RAYON_NUM_THREADS = $threads
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $pkg "python"
Set-Location $pkg

# The shared env must import the frozen copy (plan constraint); exit 1 if not.
$where = & $python -c "import mahjong, pathlib; print(pathlib.Path(mahjong.__file__).resolve())"
if (-not $where.StartsWith((Resolve-Path $pkg).Path)) {
    Write-Output "mahjong imports from $where, not from $pkg"
    exit 1
}
Write-Output "mahjong at $where; $threads threads; stage $Stage; session $Session; zero $ZeroRating"

$log = Join-Path $out "elo_ladder.log"
$args40 = @("-u", (Join-Path $pkg "experiments\elo_ladder.py"), $Stage, "--out", $out,
    "--session", "$Session", "--zero-rating", "$ZeroRating")
if ($Quick) { $args40 += "--quick" }
& $python @args40 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
