# Queue job for plan 2026-11-16 Task 42c: steady search vs stronger search as players.
#   Stage play (cpu lane, long): steady vs three raw networks (2,500 walls), head to head (1,600 walls)
#   Stage time (quiet lane): native ms a decision of both, pinned to CPU 4
#   Stage report: writes runs\p13_budget\players.json
# Add: jobq.ps1 add -Lane cpu -Threads 8 -Label hk-42c-players -Script <this file> -ScriptArgs "-Stage play"
# Resumable (100-wall blocks cached). Needs target\release\examples\budget_match.exe and budget_time.exe.
param([ValidateSet('play', 'time', 'report')][string]$Stage = 'play', [int]$Walls = 2500, [int]$H2hWalls = 1600)
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
& $py "$repo\experiments\search_players.py" $Stage --walls $Walls --h2h-walls $H2hWalls
exit $LASTEXITCODE
