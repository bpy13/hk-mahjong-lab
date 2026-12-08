# Plan Tasks 44 and 44c: the puzzle solves as one cpu-lane queue job.
#   experiments\mistake_puzzles_job.ps1 -Freeze                 # once: copy the package, drivers, networks
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-44-puzzles `
#       -Script <checkout>\experiments\mistake_puzzles_job.ps1 -Dir <checkout> -ScriptArgs "-Stage both"
# then, from the checkout (cheap): python experiments\mistake_puzzles.py build
# Stages: deep (the bot-mistake candidates of runs\p13_puzzles_steady\cands.jsonl), pool (the 2,063 old puzzles),
# both, rungs (Task 44b: older rows onto the top-scale rungs, written to rungs.jsonl).
# Runs from the frozen copy in runs\p13_puzzles_steady\pkg (python\mahjong with its built _core.pyd and
# mahjong_app_api.pyd); reads and writes the checkout's runs\ through PUZZLES_DATA. Resumable: a
# candidate or puzzle already in deep.jsonl / pool.jsonl is not solved again.
param(
    [string]$Stage = "both",
    [int]$Limit = 0,
    [switch]$Freeze
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$outDir = Join-Path $repo "runs\p13_puzzles_steady"
$pkg = Join-Path $outDir "pkg"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if ($Freeze) {
    if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
    foreach ($d in @("python", "experiments", "models", "runs\luckless48", "runs\luckless", "runs\p13_distill")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg $d) | Out-Null
    }
    Copy-Item -Recurse (Join-Path $repo "python\mahjong") (Join-Path $pkg "python\mahjong")
    Get-ChildItem -Path $pkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    Copy-Item (Join-Path $repo "python\mahjong_app_api.pyd") (Join-Path $pkg "python\mahjong_app_api.pyd")
    foreach ($f in @("mine_mistakes.py", "mistake_puzzles.py", "elo_ladder.py", "grading_rating.py")) {
        Copy-Item (Join-Path $repo "experiments\$f") (Join-Path $pkg "experiments\$f")
    }
    foreach ($m in @("belief-order.mjnn", "belief.mjnn")) { Copy-Item (Join-Path $repo "models\$m") (Join-Path $pkg "models\$m") }
    Copy-Item (Join-Path $repo "runs\luckless48\final.mjnn") (Join-Path $pkg "runs\luckless48\final.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless\final.mjnn") (Join-Path $pkg "runs\luckless\final.mjnn")
    Copy-Item (Join-Path $repo "runs\p13_distill\value-distilled.mjnn") (Join-Path $pkg "runs\p13_distill\value-distilled.mjnn")
    $head = (& git -C $repo rev-parse --short HEAD)
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value "frozen $(Get-Date -Format s) from $head" -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
if (-not (Test-Path (Join-Path $pkg "experiments\mistake_puzzles.py"))) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}

# Leave the two fast cores free (CPUs 4-19), as every heavy job here.
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
$env:RAYON_NUM_THREADS = "1"
$env:HKQ_THREADS = $threads
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $pkg "python"
$env:PUZZLES_DATA = $repo
Set-Location $pkg

$where = & $python -c "import mahjong, pathlib; print(pathlib.Path(mahjong.__file__).resolve())"
if (-not $where.StartsWith((Resolve-Path $pkg).Path)) {
    Write-Output "mahjong imports from $where, not from $pkg"
    exit 1
}
Write-Output "mahjong at $where; $threads workers; stage $Stage"
$log = Join-Path $outDir "mistake_puzzles.log"
$stages = if ($Stage -eq "both") { @("deep", "pool") } else { @($Stage) }
foreach ($s in $stages) {
    & $python -u (Join-Path $pkg "experiments\mistake_puzzles.py") $s --limit $Limit 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
