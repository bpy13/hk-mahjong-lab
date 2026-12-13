# Every legal move valued at several look-ahead depths on one set of play-outs
# (crates/evcheck/src/bin/evgrid.rs) as a cpu-lane queue job: the app's worlds and walks over the
# benchmark's range, the fast bots and the network, read at depths 4, 8, 12 and at the hand's end.
#
# Build (from the checkout; rustup's MSVC cargo first on PATH, see CLAUDE.md), tuned to the PC:
#   $env:PATH = "$env:USERPROFILE\.cargo\bin;" + $env:PATH
#   $env:RUSTFLAGS = '-C target-cpu=native'; $env:CARGO_TARGET_DIR = 'target\native'
#   cargo build --release -p mahjong-evcheck --bin evgrid
# Freeze the binary, so a later rebuild does not change a queued job:
#   Copy-Item target\native\release\evgrid.exe runs\evgap\evgrid.exe
# Queue (jobq = repo\.claude\job-queue\jobq.ps1; <c> = this checkout; positions 0-859 are the
# benchmark's, 0-59 its `big` run and 60-859 its main run):
#   jobq.ps1 add -Lane cpu -Threads 4 -Label mj-evgrid-0 -Script <c>\experiments\evgrid_job.ps1 `
#       -Dir <c> -ScriptArgs "-Exe runs\evgap\evgrid.exe -Net runs\evcheck\pkg\value-distilled.mjnn -Belief runs\evcheck\pkg\belief.mjnn -Positions runs\evcheck\positions.jsonl -Out runs\evgap\grid-0 -Extra 'step=4 offset=0'"
# The study (docs/study-results/2026-12-13-review-ev.md) ran five jobs with this script:
#   grid-0, grid-1  every benchmark position in two halves: -Extra 'to=860 step=2 offset=0'
#                   and 'to=860 step=2 offset=1'
#   late            -Positions runs\evgap\late-positions.jsonl (the rows of positions.jsonl
#                   with 48 discards or more) -Extra 'from=0 to=173 depths=4,8,12 layouts=64
#                   net_layouts=0 walks=post:0:3000:100:64,c3000:2000:3000:100:64,
#                   c1000:2000:1000:30:64,c300:2000:300:10:64,c100:2000:100:3:64,c0:2000:0:1:64'
#   full1024        -Extra 'to=860 depths=4 layouts=1024 net_layouts=0 walks=none'
#   late-long       every third late position: -Extra 'from=0 to=173 step=3 depths=4,8,12
#                   layouts=64 net_layouts=0 walks=p20k:0:20000:200:64,c20k:2000:20000:200:64,
#                   c10k:2000:10000:100:64'
# (the walks list is one argument, written here on two lines). A walk is
# name:cold:burn:thin:layouts: `cold` steps with the weight off (0 starts at the real wall),
# `burn` steps with the weight on, then one layout every `thin` steps.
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
Write-Output "evgrid into $outPath on $threads threads; extra '$Extra'"

# The program reports progress on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
& $exePath "net=$(Resolve-RepoPath $Net)" "belief=$(Resolve-RepoPath $Belief)" "positions=$(Resolve-RepoPath $Positions)" `
    "out=$outPath" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
