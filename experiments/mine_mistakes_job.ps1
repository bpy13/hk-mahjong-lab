# Plan 2026-11-16 Task 42a (and 42): mistake mining as one cpu-lane queue job.
#   experiments\mine_mistakes_job.ps1 -Freeze       # once: copy the package, driver and models
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-42a-mistakes-pilot `
#       -Script <checkout>\experiments\mine_mistakes_job.ps1 -Dir <checkout>
# Task 42 (after the owner's answer to the Task 39 question names the analysis setting):
#   experiments\mine_mistakes_job.ps1 -Out runs\p13_mistakes -Freeze
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-42-mistakes `
#       -Script <checkout>\experiments\mine_mistakes_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Out runs\p13_mistakes -Bands all -Reference k3-n128-fast-full -Hands 200 -Stage label"
#   then, from the checkout (cheap): python experiments\mine_mistakes.py report
#       --out runs\p13_mistakes --bands all --reference k3-n128-fast-full --img-dir docs\img\mistakes
# Task 42 relabel (the owner, 2026-12-03: the stronger bot decides, a stable reference gives the EVs):
#   experiments\mine_mistakes_job.ps1 -Out runs\p13_mistakes_stable -Freeze
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-42-stable `
#       -Script <checkout>\experiments\mine_mistakes_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Out runs\p13_mistakes_stable -Bands all -Stage stable -Src runs\p13_mistakes -Stable k3-n64-fast-d4"
#   (add -Net runs\p13_distill\value-distilled.mjnn for the distilled value head), then
#   python experiments\mine_mistakes.py stable-report --out runs\p13_mistakes_stable --bands all
#       --img-dir docs\img\mistakes
# Task 46e relabel with the app's one search `k2-n64-fast-full` (75 hands a band; the repeat
# relabels keep every move's EV so the app's top-2 grade can be re-derived):
#   experiments\mine_mistakes_job.ps1 -Out runs\p13_mistakes_k2 -Freeze
#   jobq.ps1 add -Lane cpu -Threads 8 -Label hk-46e-k2-relabel `
#       -Script <checkout>\experiments\mine_mistakes_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Out runs\p13_mistakes_k2 -Bands all -Stage stable -Src runs\p13_mistakes -Stable k2-n64-fast-full -Limit 75"
#   then python experiments\grading_lines_k2.py --src runs\p13_mistakes_k2 --out runs\p13_grading
# Runs from the frozen copy in <out>\pkg (python\mahjong with its built _core.pyd, the driver,
# the ladder file, belief-order and the hour-72 network). Resumable: a hand already in
# hands.jsonl is not replayed, so the same command continues where it stopped.
param(
    [string]$Out = "runs\p13_mistakes_pilot",
    [int]$Hands = 50,
    [int]$Count = 40,
    [string]$Stage = "all",
    [string]$Reference = "",
    [string]$Bands = "",
    [string]$Src = "",
    [string]$Stable = "",
    [string]$Net = "",
    [int]$Limit = 0,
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
    foreach ($d in @("python", "experiments", "models", "runs\luckless48", "runs\luckless", "runs\p13_ladder", "runs\p13_mistakes_pilot")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg $d) | Out-Null
    }
    Copy-Item -Recurse (Join-Path $repo "python\mahjong") (Join-Path $pkg "python\mahjong")
    Get-ChildItem -Path $pkg -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force
    Copy-Item (Join-Path $repo "experiments\mine_mistakes.py") (Join-Path $pkg "experiments\mine_mistakes.py")
    Copy-Item (Join-Path $repo "models\belief-order.mjnn") (Join-Path $pkg "models\belief-order.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless48\final.mjnn") (Join-Path $pkg "runs\luckless48\final.mjnn")
    # Task 42's bands include the old expert with belief and the hour-24 network.
    Copy-Item (Join-Path $repo "models\belief.mjnn") (Join-Path $pkg "models\belief.mjnn")
    Copy-Item (Join-Path $repo "runs\luckless\final.mjnn") (Join-Path $pkg "runs\luckless\final.mjnn")
    # Task 42's stable relabel may read the distilled value head (Task 40e).
    $distilled = Join-Path $repo "runs\p13_distill\value-distilled.mjnn"
    if (Test-Path $distilled) {
        New-Item -ItemType Directory -Force -Path (Join-Path $pkg "runs\p13_distill") | Out-Null
        Copy-Item $distilled (Join-Path $pkg "runs\p13_distill\value-distilled.mjnn")
    }
    $pilot = Join-Path $repo "runs\p13_mistakes_pilot\summary.json"
    if (Test-Path $pilot) { Copy-Item $pilot (Join-Path $pkg "runs\p13_mistakes_pilot\summary.json") }
    Copy-Item (Join-Path $repo "runs\p13_ladder\ladder.json") (Join-Path $pkg "runs\p13_ladder\ladder.json")
    $head = (& git -C $repo rev-parse --short HEAD)
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value "frozen $(Get-Date -Format s) from $head" -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
if (-not (Test-Path (Join-Path $pkg "experiments\mine_mistakes.py"))) {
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
Write-Output "mahjong at $where; $threads workers; stage $Stage; $Hands hands a band; reference '$Reference'; bands '$Bands'"

# The driver resolves --out against its own root (the frozen copy), so point it at the
# checkout's run folder by absolute path.
$log = Join-Path $outDir "mine_mistakes.log"
$extra = @()
if ($Reference) { $extra += @("--reference", $Reference) }
if ($Bands) { $extra += @("--bands", $Bands) }
if ($Src) { $extra += @("--src", (Join-Path $repo $Src)) }
if ($Stable) { $extra += @("--stable", $Stable) }
if ($Net) { $extra += @("--net", $Net) }
if ($Limit -gt 0) { $extra += @("--limit", "$Limit") }
& $python -u (Join-Path $pkg "experiments\mine_mistakes.py") $Stage --out $outDir --hands $Hands --count $Count @extra 2>&1 | Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
