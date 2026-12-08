# Plan 2026-11-16 Task 43: the luck-removed rating of the app's bots as one cpu-lane queue job.
#   experiments\grading_rating_job.ps1 -Freeze        # once: copy the package, driver and networks
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-43-rating `
#       -Script <checkout>\experiments\grading_rating_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Out runs\p13_grading -Walls 50 -Stage all"
#   then, from the checkout (cheap): python experiments\grading_rating.py report --out runs\p13_grading
# Runs from the frozen copy in <out>\pkg (python\mahjong with its built _core.pyd, the driver, the
# belief network, the hour-24 and hour-72 networks and the distilled value head). Resumable: a
# hand already in <out>\hands is not replayed, a hand with a luck line is not valued again.
param(
    [string]$Out = "runs\p13_grading",
    [int]$Walls = 50,
    [string]$Stage = "all",
    [string]$Bots = "",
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
    foreach ($d in @("python", "experiments", "models", "runs\luckless48", "runs\luckless", "runs\p13_distill")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg $d) | Out-Null
    }
    Copy-Item -Recurse (Join-Path $repo "python\mahjong") (Join-Path $pkg "python\mahjong")
    Get-ChildItem -Path $pkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    Copy-Item (Join-Path $repo "experiments\grading_rating.py") (Join-Path $pkg "experiments\grading_rating.py")
    Copy-Item (Join-Path $repo "models\belief-order.mjnn") (Join-Path $pkg "models\belief-order.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless48\final.mjnn") (Join-Path $pkg "runs\luckless48\final.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless\final.mjnn") (Join-Path $pkg "runs\luckless\final.mjnn")
    Copy-Item (Join-Path $repo "runs\p13_distill\value-distilled.mjnn") (Join-Path $pkg "runs\p13_distill\value-distilled.mjnn")
    $head = (& git -C $repo rev-parse --short HEAD)
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value "frozen $(Get-Date -Format s) from $head" -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
if (-not (Test-Path (Join-Path $pkg "experiments\grading_rating.py"))) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "8" }
$env:RAYON_NUM_THREADS = "1"
$env:HKQ_THREADS = $threads
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = Join-Path $pkg "python"
Set-Location $pkg

# The shared env must import the frozen copy; exit 1 if not.
$where = & $python -c "import mahjong, pathlib; print(pathlib.Path(mahjong.__file__).resolve())"
if (-not $where.StartsWith((Resolve-Path $pkg).Path)) {
    Write-Output "mahjong imports from $where, not from $pkg"
    exit 1
}
Write-Output "mahjong at $where; $threads workers; stage $Stage; $Walls walls a pairing; bots '$Bots'"

# The driver resolves --out against its own root (the frozen copy): pass the checkout's folder.
$log = Join-Path $outDir "grading_rating.log"
$extra = @()
if ($Bots) { $extra += @("--bots", $Bots) }
& $python -u (Join-Path $pkg "experiments\grading_rating.py") $Stage --out $outDir --walls $Walls @extra 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
