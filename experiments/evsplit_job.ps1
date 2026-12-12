# The split of the hint's EV gap (crates/evcheck/src/bin/evsplit.rs) as a cpu-lane queue job:
# the steady search's worlds against the benchmark's posterior walls, each valued four ways.
#
# Build (from the checkout; rustup's MSVC cargo first on PATH, see CLAUDE.md), tuned to the PC:
#   $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
#   $env:RUSTFLAGS = '-C target-cpu=native'; $env:CARGO_TARGET_DIR = 'target\native'
#   cargo build --release -p mahjong-evcheck --bin evsplit
# Freeze the binary, so a later rebuild does not change a queued job:
#   Copy-Item target\native\release\evsplit.exe runs\evgap\evsplit2.exe
# Queue (jobq = repo\.claude\job-queue\jobq.ps1; <c> = this checkout; positions 60-859 are the
# main benchmark run's):
#   jobq.ps1 add -Lane cpu -Threads 2 -Label mj-evgap-split-0 -Script <c>\experiments\evsplit_job.ps1 `
#       -Dir <c> -ScriptArgs "-Exe runs\evgap\evsplit2.exe -Net runs\evcheck\pkg\value-distilled.mjnn -Belief runs\evcheck\pkg\belief.mjnn -Positions runs\evcheck\positions.jsonl -Out runs\evgap\split-0 -Extra 'layouts=64 burn=3000 thin=100 from=60 to=860 only=other step=4 offset=0'"
# The study (docs/study-results/2026-12-12-ev-gap-split.md) ran four parts, offset=0..3 into
# runs\evgap\split-0..3 (only=other: the turn decisions), and the decisions inside a claim
# window apart (only=window, no step, into runs\evgap\split-w).
# Relative paths are taken from the checkout (the folder above this script's). Resumable: one
# file a position in -Out; positions already written are skipped, so the same command continues
# a stopped job. The log is written beside -Out (<Out>.log).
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
New-Item -ItemType Directory -Force -Path $outPath | Out-Null

$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "4" }
$more = @($Extra -split '\s+' | Where-Object { $_ })
$log = "$outPath.log"
Write-Output "evsplit into $outPath on $threads threads; extra '$Extra'"

# The program reports progress on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
& $exePath "net=$(Resolve-RepoPath $Net)" "belief=$(Resolve-RepoPath $Belief)" "positions=$(Resolve-RepoPath $Positions)" `
    "out=$outPath" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
