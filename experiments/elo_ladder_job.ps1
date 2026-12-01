# Plan 2026-11-16 Task 40: the Elo ladder as one cpu-lane queue job.
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-40-elo-ladder `
#       -Script <checkout>\experiments\elo_ladder_job.ps1 -Dir <checkout>
# Resumable: every pairing is stored in blocks of 50 walls (runs\p13_ladder\pairs\), so a rerun
# of the same command continues where it stopped. Progress: runs\p13_ladder\progress.txt and
# runs\p13_ladder\elo_ladder.log; the result is runs\p13_ladder\ladder.json and ladder.md.
param(
    [string]$Stage = "all",
    [int]$Session = 265,
    [double]$ZeroRating = -750,
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = "C:\Users\brian\miniconda3\envs\mahjong\python.exe"
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
$env:RAYON_NUM_THREADS = $threads
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $repo "python"
Set-Location $repo

# The shared env must import this checkout's package (plan constraint); exit 1 if not.
$where = & $python -c "import mahjong, pathlib; print(pathlib.Path(mahjong.__file__).resolve())"
if (-not $where.StartsWith((Resolve-Path $repo).Path)) {
    Write-Output "mahjong imports from $where, not from $repo"
    exit 1
}
Write-Output "mahjong at $where; $threads threads; stage $Stage; session $Session; zero $ZeroRating"

$out = Join-Path $repo "runs\p13_ladder"
if ($Quick) { $out = Join-Path $repo "runs\p13_ladder_quick" }
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = Join-Path $out "elo_ladder.log"
$args40 = @("-u", "experiments\elo_ladder.py", $Stage, "--session", "$Session", "--zero-rating", "$ZeroRating")
if ($Quick) { $args40 += "--quick" }
& $python @args40 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
