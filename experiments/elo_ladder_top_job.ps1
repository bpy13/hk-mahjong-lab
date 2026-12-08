# Plan 2026-11-16 Task 41: the expert rung and the app's five levels as one cpu-lane queue job.
#   experiments\elo_ladder_top_job.ps1 -Freeze     # once: copy the package, drivers and networks
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-41-top `
#       -Script <checkout>\experiments\elo_ladder_top_job.ps1 -Dir <checkout>
# Needs Task 43's hands and luck terms in <checkout>\runs\p13_grading (hands\, luck\; they are not
# in git: copy them from the checkout that ran job 859). Runs from the frozen copy in
# runs\p13_ladder\pkg. Resumable: a hand already in runs\p13_grading\hands is not replayed, a
# hand with a luck line is not valued again, and runs\p13_ladder\top.json keeps the probe rounds.
# Result: runs\p13_ladder\top_result.json, top.md and the `top` key of ladder.json.
# Task 48 (ten levels): the same job with -Stage ten (label hk-48-ten). It starts from top.json,
# keeps its rounds in runs\p13_ladder\ten.json and writes ten_result.json, ten.md and the `ten`
# key of ladder.json. Freeze again first, so the package has the `ten` stage.
param(
    [int]$Walls = 50,
    [ValidateSet("top", "ten")][string]$Stage = "top",
    [switch]$Freeze
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$out = Join-Path $repo "runs\p13_ladder"
$grading = Join-Path $repo "runs\p13_grading"
$pkg = Join-Path $out "pkg"
New-Item -ItemType Directory -Force -Path $out | Out-Null

if ($Freeze) {
    if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
    foreach ($d in @("python", "experiments", "models", "runs\luckless48", "runs\luckless", "runs\p13_distill")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg $d) | Out-Null
    }
    Copy-Item -Recurse (Join-Path $repo "python\mahjong") (Join-Path $pkg "python\mahjong")
    Get-ChildItem -Path $pkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    foreach ($f in @("experiments\elo_ladder.py", "experiments\grading_rating.py", "models\belief-order.mjnn",
            "runs\luckless48\final.mjnn", "runs\luckless\final.mjnn", "runs\p13_distill\value-distilled.mjnn")) {
        Copy-Item (Join-Path $repo $f) (Join-Path $pkg $f)
    }
    $head = (& git -C $repo rev-parse --short HEAD)
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value "frozen $(Get-Date -Format s) from $head" -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
if (-not (Test-Path (Join-Path $pkg "experiments\elo_ladder.py"))) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}
if (-not (Test-Path (Join-Path $grading "hands"))) {
    Write-Output "no Task 43 hands in $grading\hands"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
$env:RAYON_NUM_THREADS = "1"
$env:HKQ_THREADS = $threads
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $pkg "python"
Set-Location $pkg
$where = & $python -c "import mahjong, pathlib; print(pathlib.Path(mahjong.__file__).resolve())"
if (-not $where.StartsWith((Resolve-Path $pkg).Path)) {
    Write-Output "mahjong imports from $where, not from $pkg"
    exit 1
}
Write-Output "mahjong at $where; $threads workers; $Walls walls a pairing"
$log = Join-Path $out "elo_ladder_$Stage.log"
& $python -u (Join-Path $pkg "experiments\elo_ladder.py") $Stage --out $out --grading $grading --walls $Walls 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
