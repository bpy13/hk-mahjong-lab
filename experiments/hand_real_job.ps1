# The other players' hands learned from the network's own play (experiments\hand_real.py
# makes the data, experiments\hand_model.py fits and draws; study
# docs\study-results\2026-12-15-review-late.md) as a cpu-lane queue job: one stage a job.
#   jobq.ps1 add -Lane cpu -Threads 7 -MemGB 5 -Label mj-hand-real-gen `
#       -Script <checkout>\experiments\hand_real_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Pkg <frozen package> -Out <folder> -Stage generate -Extra '--hands 100000'"
# Runs with a frozen package (<Pkg>\python\mahjong with its built _core.pyd and the network
# in <Pkg>\runs\luckless48), so the play is the benchmark's. -Stage is `generate`
# (hand_real.py) or `train`, `check`, `sample` (hand_model.py); -Extra the stage's other
# arguments as one string; -Log the log's name (default job-<Stage>.log, in <Out>).
# `generate` runs one process a thread (chunks are resumable: queue the job again to go on);
# the other stages use all the job's threads in one process. Output in <Out>.
# -Stage `generate-gpu` makes the same rows with hand_real_gpu.py: the hands played on the
# graphics card in lockstep (a gpu-lane job; -Extra '--hands N --first <chunk>').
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
$file = switch ($Stage) {
    'generate' { 'hand_real.py' }
    'generate-gpu' { 'hand_real_gpu.py' }
    default { 'hand_model.py' }
}
$script = Join-Path $PSScriptRoot $file
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { '6' }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$logName = if ($Log) { $Log } else { "job-$Stage.log" }
$log = Join-Path $Out $logName
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $Pkg 'python'
Set-Location $Pkg

$stageArgs = if ($Stage -eq 'generate-gpu') { @('--out', $Out) } else { @($Stage, '--out', $Out) }
if ($Stage -eq 'generate') {
    # One process a thread while the hands are played.
    $env:RAYON_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $stageArgs += @('--procs', $threads)
} else {
    $env:RAYON_NUM_THREADS = $threads
    $env:OMP_NUM_THREADS = $threads
    $stageArgs += @('--threads', $threads)
}
if ($Extra) { $stageArgs += ($Extra -split '\s+' | Where-Object { $_ }) }
& $python -u $script @stageArgs 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
