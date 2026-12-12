# The range-EV check of the hint's EV as cpu-lane queue jobs
# (docs/study-results/2026-12-10-hint-ev-range-check.md, "How to reproduce").
#
# Build once, with the CPU's own vector instructions (same numbers, about 1.5x faster):
#   $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
#   $env:RUSTFLAGS = '-C target-cpu=native'; $env:CARGO_TARGET_DIR = 'target\native'
#   cargo build --release -p mahjong-evcheck
# Freeze once (copies the binary, the app's network and the app's belief model into
# runs\evcheck\pkg, so a later rebuild does not change a queued job):
#   experiments\ev_range_check_job.ps1 -Freeze
# Then queue (jobq = repo\.claude\job-queue\jobq.ps1; <c> = this checkout):
#   jobq.ps1 add -Lane cpu -Threads 2 -Label hk-evcheck-positions -Script <c>\experiments\ev_range_check_job.ps1 `
#       -Dir <c> -ScriptArgs "-Stage positions -Extra 'n=1000 seed=20261210 call=20'"
#   jobq.ps1 add -Lane cpu -Threads 2 -Label hk-evcheck-validate -Script <c>\experiments\ev_range_check_job.ps1 `
#       -Dir <c> -ScriptArgs "-Stage validate -Name validate -Extra 'samples=128 burn=3000 thin=100 to=60'"
#   jobq.ps1 add -Lane cpu -Threads 12 -Label hk-evcheck-main -Script <c>\experiments\ev_range_check_job.ps1 `
#       -Dir <c> -ScriptArgs "-Stage run -Name main -Extra 'layouts=128 halves=2 burn=3000 thin=100 seeds=8'"
# The EV accuracy study (docs/study-results/2026-12-12-ev-accuracy.md) prices the same positions
# with the app's other searches (positions 0-859: the big run's 60 and the main run's 800):
#   jobq.ps1 add -Lane cpu -Threads 12 -Label hk-evcheck-score -Script <c>\experiments\ev_range_check_job.ps1 `
#       -Dir <c> -ScriptArgs "-Stage score -Name score -Extra 'seeds=2 vsamples=32 to=860'"
# Resumable: one file a position in runs\evcheck\<Name>; positions already written are skipped,
# so the same command continues a stopped job. Memory: under 1 GB (the network once, one
# cache of at most 400,000 factors a thread).
# Then, from the checkout (cheap): python experiments\ev_range_check.py report ...
param(
    [string]$Stage = "run",
    [string]$Name = "main",
    [string]$Positions = "runs\evcheck\positions.jsonl",
    [string]$Extra = "",
    [switch]$Freeze
)

# The queue's start block, job-prelude.ps1 (an error ends the job non-zero): from HKQ_JOBQ,
# else the first .claude\job-queue folder above this checkout.
$prelude = if ($env:HKQ_JOBQ) { Join-Path $env:HKQ_JOBQ 'job-prelude.ps1' } else { $null }
$up = $PSScriptRoot
while ($up -and -not $prelude) {
    $candidate = Join-Path $up '.claude\job-queue\job-prelude.ps1'
    if (Test-Path $candidate) { $prelude = $candidate }
    $up = Split-Path -Parent $up
}
if ($prelude -and (Test-Path $prelude)) { . $prelude } else { $ErrorActionPreference = "Stop" }
$repo = Split-Path -Parent $PSScriptRoot
$root = Join-Path $repo "runs\evcheck"
$pkg = Join-Path $root "pkg"
New-Item -ItemType Directory -Force -Path $root | Out-Null

if ($Freeze) {
    if (Test-Path $pkg) { Remove-Item -Recurse -Force $pkg }
    New-Item -ItemType Directory -Force -Path $pkg | Out-Null
    Copy-Item (Join-Path $repo "target\native\release\evcheck.exe") (Join-Path $pkg "evcheck.exe")
    Copy-Item (Join-Path $repo "runs\p13_distill\value-distilled.mjnn") (Join-Path $pkg "value-distilled.mjnn")
    Copy-Item (Join-Path $repo "models\belief.mjnn") (Join-Path $pkg "belief.mjnn")
    # The hour-72 network's own value head (before the distillation), for `score`.
    Copy-Item (Join-Path $repo "runs\luckless48\final.mjnn") (Join-Path $pkg "old.mjnn")
    $head = (& git -C $repo rev-parse --short HEAD)
    $hashes = Get-ChildItem $pkg -File | ForEach-Object { "$($_.Name) $((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower())" }
    Set-Content -Path (Join-Path $pkg "FROZEN.txt") -Value (@("frozen $(Get-Date -Format s) from $head") + $hashes) -Encoding utf8
    Write-Output "frozen into $pkg (from $head)"
    exit 0
}
$exe = Join-Path $pkg "evcheck.exe"
if (-not (Test-Path $exe)) {
    Write-Output "no frozen package in $pkg; run with -Freeze first"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "2" }
$net = Join-Path $pkg "value-distilled.mjnn"
$belief = Join-Path $pkg "belief.mjnn"
$pos = Join-Path $repo $Positions
$more = @($Extra -split '\s+' | Where-Object { $_ })
$log = Join-Path $root "$Stage-$Name.log"
Write-Output "evcheck $Stage '$Name' on $threads threads; extra '$Extra'"

# The program reports progress on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
switch ($Stage) {
    "positions" { & $exe positions "net=$net" "out=$pos" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 } }
    "run" { & $exe run "net=$net" "belief=$belief" "positions=$pos" "out=$(Join-Path $root $Name)" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 } }
    "score" { & $exe score "net=$net" "old=$(Join-Path $pkg 'old.mjnn')" "belief=$belief" "positions=$pos" "out=$(Join-Path $root $Name)" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 } }
    "validate" { & $exe validate "net=$net" "positions=$pos" "out=$(Join-Path $root $Name)" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 } }
    default { Write-Output "unknown stage $Stage"; exit 2 }
}
exit $LASTEXITCODE
