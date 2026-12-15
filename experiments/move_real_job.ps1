# The move reader fitted on readings made with the real hands (experiments\move_real.py;
# study docs\study-results\2026-12-15-review-late.md) as a cpu-lane queue job: one stage a job.
#   jobq.ps1 add -Lane cpu -Threads 2 -MemGB 2 -Label mj-move-rows-0 `
#       -Script <checkout>\experiments\move_real_job.ps1 -Dir <checkout> `
#       -ScriptArgs "-Pkg <frozen package> -Out <folder> -Stage rows -Extra '--positions <pos.jsonl> --labels <label folder> --name p0'"
# The positions come from experiments\evpos_job.ps1 and their labels from
# experiments\evgrid_job.ps1 with -Extra 'depths=4 walks=none labels=4 pack=1000'.
# Runs with a frozen package (<Pkg>\python\mahjong with its built _core.pyd and the network
# in <Pkg>\runs\luckless48), so the trunk output is the benchmark network's. -Stage is
# `rows`, `train` or `read`; -Extra the stage's other arguments as one string; -Log the
# log's name (default job-<Stage>.log, in <Out>). Output in <Out>.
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
$script = Join-Path $PSScriptRoot 'move_real.py'
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { '4' }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$logName = if ($Log) { $Log } else { "job-$Stage.log" }
$log = Join-Path $Out $logName
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $Pkg 'python'
$env:RAYON_NUM_THREADS = $threads
$env:OMP_NUM_THREADS = $threads
Set-Location $Pkg

$stageArgs = @($Stage, '--out', $Out, '--threads', $threads)
if ($Extra) { $stageArgs += ($Extra -split '\s+' | Where-Object { $_ }) }
& $python -u $script @stageArgs 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
