# Task 36d (plan 2026-11-16): run one training step and restart it from its newest checkpoint
# when the process dies before it is done (a CUDA error that kills the context, or the PC out of
# memory, cannot be recovered inside the process: job 717, 3 Dec 2026).
#
# Runs `-Exe @ArgList`, its output appended to -Log. Exit code 0: done. Otherwise wait -Wait
# seconds and run it again (the trainer's --resume goes on from state.json's newest checkpoint),
# at most -MaxRestarts restarts in all, and at most -SameIter restarts while state.json's
# `iteration` has not moved since the last failure (a step that dies at the same place again is
# a fault, not bad luck). Every restart is a line in the log: "retry_step: restart N ...".
# The last exit code is this script's.
param([Parameter(Mandatory)][string]$Exe, [string[]]$ArgList = @(), [Parameter(Mandatory)][string]$Log,
      [string]$State = '', [int]$Wait = 120, [int]$MaxRestarts = 5, [int]$SameIter = 2)

function Get-Iteration {
    if (-not $State -or -not (Test-Path $State)) { return -1 }
    try { return [int]((Get-Content -Raw $State | ConvertFrom-Json).iteration) } catch { return -1 }
}

$restarts = 0
$same = 0
$lastFail = $null
while ($true) {
    $before = Get-Iteration
    & $Exe @ArgList 2>&1 | ForEach-Object { "$_" } | Out-File -Append -Encoding utf8 $Log
    $code = $LASTEXITCODE
    if ($code -eq 0) { exit 0 }
    $iter = Get-Iteration
    if ($null -ne $lastFail -and $iter -eq $lastFail) { $same++ } else { $same = 0 }
    $lastFail = $iter
    $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    if ($restarts -ge $MaxRestarts) {
        Add-Content -Encoding utf8 -Path $Log -Value "retry_step: $stamp exit $code, $restarts restarts used: giving up"
        exit $code
    }
    if ($same -ge $SameIter) {
        Add-Content -Encoding utf8 -Path $Log -Value "retry_step: $stamp exit $code at iteration $iter again after $same restarts there: giving up"
        exit $code
    }
    $restarts++
    Add-Content -Encoding utf8 -Path $Log -Value "retry_step: $stamp exit $code at checkpoint iteration $iter, restart $restarts of $MaxRestarts in $Wait s"
    Start-Sleep -Seconds $Wait
}
