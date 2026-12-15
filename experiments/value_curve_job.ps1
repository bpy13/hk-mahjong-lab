# Learning curve of the result head (value_curve.py beside this file) as one cpu-lane queue job.
param(
    [Parameter(Mandatory = $true)][string]$Pkg,
    [Parameter(Mandatory = $true)][string]$Run,
    [Parameter(Mandatory = $true)][string]$Code,
    [Parameter(Mandatory = $true)][string]$OldHead,
    [Parameter(Mandatory = $true)][string]$Out
)
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0
$prelude = if ($env:HKQ_JOBQ) { Join-Path $env:HKQ_JOBQ 'job-prelude.ps1' } else { $null }
$up = $PSScriptRoot
while ($up -and -not $prelude) {
    $candidate = Join-Path $up '.claude\job-queue\job-prelude.ps1'
    if (Test-Path $candidate) { $prelude = $candidate }
    $up = Split-Path -Parent $up
}
if ($prelude -and (Test-Path $prelude)) { . $prelude }
$ErrorActionPreference = "Continue"
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { '4' }
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $Pkg 'python'
$env:RAYON_NUM_THREADS = $threads
$env:OMP_NUM_THREADS = $threads
Set-Location $Pkg
$log = [System.IO.Path]::ChangeExtension($Out, '.log')
& $python -u (Join-Path $PSScriptRoot 'value_curve.py') $Run $Code $OldHead $Out $threads 2>&1 | ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
