# Value heads fitted to what really lay hidden (experiments\value_real.py, study
# docs\study-results\2026-12-15-review-late.md) as one cpu-lane queue job: the labels
# (resumable chunks, one process a thread), each head's fit and .mjnn, and the scores against
# the hands' real results.
#   jobq.ps1 add -Lane cpu -Threads 7 -Label mj-value-real `
#       -Script <checkout>\experiments\value_real_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Pkg <Task 40e's frozen package> -Old <Task 40e's output> -Out <folder>"
# Runs with Task 40e's frozen package (<Pkg>\python\mahjong with its built _core.pyd and the
# network it distilled from in <Pkg>\runs\luckless48), so the hands and positions are Task
# 40e's own and its labels can be carried along. -Seed0 and -Every make a set of other hands
# (first seed; one decision in -Every kept, so many hands fit in memory); use a folder of its
# own for them. -Heads lists the heads, comma separated, as tag:label:loss, or as
# tag:label:loss:init:rate[:last] for a fit that starts from the head <init> at that learning
# rate (":last" moves the last layer alone). A head already in <Out> is not fitted again, so
# the job can be queued again with more heads. Outputs in <Out>: data\chunk-*.npz,
# head-<tag>.pt, train-<tag>.json,
# value-real-<tag>.mjnn, measure.json, job.log.
param(
    [Parameter(Mandatory = $true)][string]$Pkg,
    [Parameter(Mandatory = $true)][string]$Old,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$Hands = 5000,
    [int]$Chunk = 100,
    [int]$Seed0 = 1000000,
    [int]$Every = 1,
    [int]$Epochs = 30,
    [string]$Heads = 'critic:critic:points,result:result:points'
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

# One process a thread while the hands are played and labelled; all threads for the fits.
$env:RAYON_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Invoke-Stage @('generate', '--out', $Out, '--old', (Join-Path $Old 'data'), '--hands', "$Hands", '--chunk', "$Chunk", '--seed0', "$Seed0", '--every', "$Every", '--procs', $threads)
$env:RAYON_NUM_THREADS = $threads
$env:OMP_NUM_THREADS = $threads
foreach ($head in ($Heads -split ',')) {
    $tag, $label, $loss, $init, $rate, $last = $head.Trim() -split ':'
    if (-not (Test-Path (Join-Path $Out "head-$tag.pt"))) {
        $fit = @('train', '--out', $Out, '--tag', $tag, '--label', $label, '--loss', $loss, '--epochs', "$Epochs", '--threads', $threads)
        if ($init) { $fit += @('--init', $init) }
        if ($rate) { $fit += @('--rate', $rate) }
        if ($last -eq 'last') { $fit += '--last-only' }
        Invoke-Stage $fit
    }
    Invoke-Stage @('export', '--out', $Out, '--tag', $tag)
}
Invoke-Stage @('measure', '--out', $Out, '--old-head', (Join-Path $Old 'head.pt'))
exit 0
