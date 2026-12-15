# Decisions of self-play hands to fit on, several a hand (crates/evcheck/src/bin/evpos.rs), as a
# cpu-lane queue job. Study: docs/study-results/2026-12-15-review-late.md.
#
# Build and freeze as experiments\evgrid_job.ps1 says (cargo build --release -p mahjong-evcheck
# --bin evpos; copy the binary into runs\evgap under a name of its own). Queue:
#   jobq.ps1 add -Lane cpu -Threads 4 -Label mj-evpos-0 -Script <c>\experiments\evpos_job.ps1 `
#       -Dir <c> -ScriptArgs "-Exe runs\evgap\evpos-1.exe -Net runs\p13_distill\pkg\runs\luckless48\final.mjnn -Out runs\evgap\move-real\pos-0.jsonl -Extra 'hands=4000 first=0'"
# -Net is the network that plays: the frozen package's, the benchmark's own (the checkout's
# runs\luckless48\final.mjnn is a later network and plays other hands).
# -Extra holds the program's other arguments (hands=, first=, seed=, keep=). The labels of the
# decisions it writes come from experiments\evgrid_job.ps1 with -Extra 'depths=4 walks=none
# labels=4 pack=1000' on the same file. Relative paths are taken from the checkout (the folder
# above this script's). The file is written whole at the end: a stopped job starts again.
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Net,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Extra = ""
)
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0

# The queue's start block, job-prelude.ps1 (as experiments\evgrid_job.ps1 finds it).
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
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
if (Test-Path $outPath) {
    Write-Output "$outPath is already written"
    exit 0
}
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "4" }
$more = @($Extra -split '\s+' | Where-Object { $_ })
Write-Output "evpos into $outPath on $threads threads; extra '$Extra'"

# The program reports on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
& $exePath "net=$(Resolve-RepoPath $Net)" "out=$outPath" "threads=$threads" @more 2>&1 | ForEach-Object { "$_"; Add-Content -Path "$outPath.log" -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
