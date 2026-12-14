# Branch pairs for the value-head study (experiments\value_real.py, study
# docs\study-results\2026-12-15-review-late.md) as one cpu-lane queue job: the pairs
# (resumable chunks, one process a thread) and, with -Heads, each head's score on them.
#   jobq.ps1 add -Lane cpu -Threads 7 -Label mj-branch `
#       -Script <checkout>\experiments\value_branch_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Pkg <Task 40e's frozen package> -Out <folder> -Hands 4000"
# Each hand is played once by the network; at -Branches of its decisions another legal move
# is drawn evenly and played to the end too. -Heads is value_real.py's --heads: entries
# name=<head.pt> or a folder of head-*.pt, comma separated. -CurveData names a folder of
# positions (value_real.py generate) whose held-out hands fit each head's curve. -Tune fits
# heads on the pairs of <Out> before the scores: entries tag|<head.pt to start from>|rate, or
# tag|<head.pt>|rate|last to move the last layer alone, separated by ";"; -Export lists the
# tags to write as .mjnn. Chunks and heads already in <Out> are kept, so the job can be
# queued again for more. Outputs in <Out>: data\chunk-*.npz, head-<tag>.pt, train-<tag>.json,
# value-real-<tag>.mjnn, pairs.json, job.log.
param(
    [Parameter(Mandatory = $true)][string]$Pkg,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$Hands = 4000,
    [int]$Chunk = 100,
    [int]$Seed0 = 1200000,
    [int]$Branches = 8,
    [string]$Heads = '',
    [string]$CurveData = '',
    [string]$Tune = '',
    [int]$TuneEpochs = 20,
    [string]$Export = ''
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
if ($prelude -and (Test-Path $prelude)) { . $prelude }
# Python writes warnings to stderr: let them pass as text; exit codes are checked below.
$ErrorActionPreference = "Continue"
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$script = Join-Path $PSScriptRoot 'value_real.py'
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { '6' }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$log = Join-Path $Out 'job.log'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $Pkg 'python'
Set-Location $Pkg

function Invoke-Stage([string[]]$StageArgs) {
    & $python -u $script @StageArgs 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

# One process a thread while the hands are played and labelled; all threads for the scores.
$env:RAYON_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Invoke-Stage @('generate', '--out', $Out, '--hands', "$Hands", '--chunk', "$Chunk", '--seed0', "$Seed0", '--branches', "$Branches", '--procs', $threads)
$env:RAYON_NUM_THREADS = $threads
$env:OMP_NUM_THREADS = $threads
foreach ($entry in ($Tune -split ';')) {
    if (-not $entry.Trim()) { continue }
    $tag, $start, $rate, $last = $entry.Trim() -split '\|'
    if (-not (Test-Path (Join-Path $Out "head-$tag.pt"))) {
        $fit = @('pairtune', '--out', $Out, '--tag', $tag, '--start', $start, '--rate', $rate, '--epochs', "$TuneEpochs", '--threads', $threads)
        if ($last -eq 'last') { $fit += '--last-only' }
        Invoke-Stage $fit
    }
}
foreach ($tag in ($Export -split ',')) {
    if ($tag.Trim()) { Invoke-Stage @('export', '--out', $Out, '--tag', $tag.Trim()) }
}
if ($Heads) {
    $score = @('pairs', '--out', $Out, '--heads', $Heads, '--threads', $threads)
    if ($CurveData) { $score += @('--curve-data', $CurveData) }
    Invoke-Stage $score
}
exit 0
