# The app engine's review reference (crates/evcheck/src/bin/evreview.rs, plan 2026-11-16
# Task 51) on benchmark positions, every legal move scored, as a cpu-lane queue job. The rows
# feed the study's scorer (review_measure.py mahjong ... --extra name=<rows.jsonl>).
#
# Build (from the checkout; rustup's MSVC cargo first on PATH, see CLAUDE.md):
#   $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
#   $env:RUSTFLAGS = '-C target-cpu=native'; $env:CARGO_TARGET_DIR = 'target\native'
#   cargo build --release -p mahjong-evcheck --bin evreview
# Freeze the binary, so a later rebuild does not change a queued job:
#   Copy-Item target\native\release\evreview.exe runs\evgap\evreview.exe
# Queue (jobq = repo\.claude\job-queue\jobq.ps1; <c> = this checkout):
#   jobq.ps1 add -Lane cpu -Threads 8 -Label mj-evreview -Script <c>\experiments\evreview_job.ps1 `
#       -Dir <c> -ScriptArgs "-Exe runs\evgap\evreview.exe -Net runs\evcheck\pkg\value-distilled.mjnn -Belief runs\evcheck\pkg\belief.mjnn -Positions runs\evcheck\positions.jsonl -Out runs\evgap\review.jsonl"
# Task 51 ran: review.jsonl (the 856 positions, -Extra '') and review-no-value.jsonl
# (-Extra 'review=review-no-value').
# Relative paths are taken from the checkout. Resumable: rows already in -Out are kept and their
# positions skipped. The log is written beside -Out (<Out>.log).
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Net,
    [Parameter(Mandatory = $true)][string]$Belief,
    [Parameter(Mandatory = $true)][string]$Positions,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Extra = ""
)
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0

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

function Resolve-RepoPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $repo $p }
}
$exePath = Resolve-RepoPath $Exe
$outPath = Resolve-RepoPath $Out
if (-not (Test-Path $exePath)) {
    Write-Output "no binary at $exePath; build and freeze it first (see the header)"
    exit 1
}

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "4" }
$more = @($Extra -split '\s+' | Where-Object { $_ })
$log = "$outPath.log"
Write-Output "evreview into $outPath on $threads threads; extra '$Extra'"

# The program reports progress on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
& $exePath "net=$(Resolve-RepoPath $Net)" "belief=$(Resolve-RepoPath $Belief)" "positions=$(Resolve-RepoPath $Positions)" `
    "out=$outPath" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
