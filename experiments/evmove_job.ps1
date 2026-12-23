# A per-move EV reading taught on the network's own practice hands (experiments\evmove_gen.py
# plays the hands, experiments\evmove.py makes the rows, fits and reads, experiments\
# evmove_play.py plays the match test; study docs\study-results\2026-12-23-move-ev.md) as a
# queue job: one stage a job.
#   jobq.ps1 add -Lane gpu -Threads 2 -MemGB 4 -Label mj-evmove-gen `
#       -Script <checkout>\experiments\evmove_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Pkg <frozen package> -Out <folder> -Stage generate -Extra '--hands 480000'"
# Runs with a frozen package (<Pkg>\python\mahjong with its built _core.pyd and the network
# in <Pkg>\runs\luckless48), so the play is the benchmark's. -Stage `generate` runs
# evmove_gen.py (hands played on the graphics card in lockstep, chunks resumable: queue the
# job again to go on); -Stage `play` runs evmove_play.py (the match test, rounds resumable
# the same way); -Stage `engine-parity`, `engine-match`, `engine-time` or `engine-report`
# runs that stage of evmove_engine.py (the rule in the engine, plan 2026-11-16 Task 61; its
# chunks, blocks and runs are resumable the same way); every other stage is a stage of
# evmove.py (started through evmove_run.py). -Extra holds the stage's other arguments as
# one string; -Log the log's name (default job-<Stage>.log, in <Out>).
param(
    [Parameter(Mandatory = $true)][string]$Pkg,
    [Parameter(Mandatory = $true)][string]$Out,
    [Parameter(Mandatory = $true)][string]$Stage,
    [string]$Extra = '',
    [string]$Log = ''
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
# Python writes warnings to stderr: let them pass as text; the exit code is checked below.
$ErrorActionPreference = "Continue"
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { '2' }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$logName = if ($Log) { $Log } else { "job-$Stage.log" }
$log = Join-Path $Out $logName
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $Pkg 'python'
$env:RAYON_NUM_THREADS = $threads
$env:OMP_NUM_THREADS = $threads
Set-Location $Pkg

if ($Stage -eq 'generate') {
    $script = Join-Path $PSScriptRoot 'evmove_gen.py'
    $stageArgs = @('--out', $Out, '--threads', $threads)
} elseif ($Stage -eq 'play') {
    $script = Join-Path $PSScriptRoot 'evmove_play.py'
    $stageArgs = @('--out', $Out, '--threads', $threads)
} elseif ($Stage -like 'engine-*') {
    $script = Join-Path $PSScriptRoot 'evmove_engine.py'
    $stageArgs = @($Stage.Substring(7), '--out', $Out, '--threads', $threads)
} else {
    # evmove.py through its starter: the processes that make rows then load no PyTorch.
    $script = Join-Path $PSScriptRoot 'evmove_run.py'
    $stageArgs = @($Stage, '--out', $Out, '--threads', $threads)
}
if ($Extra) { $stageArgs += ($Extra -split '\s+' | Where-Object { $_ }) }
& $python -u $script @stageArgs 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
