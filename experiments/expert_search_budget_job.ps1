# Queue job for plan 2026-11-16 Task 39 (the expert's search budget study): one stage per job.
#   -Stage timing-native [-Settings a,b|all|fast] (quiet lane): native one-thread ms a decision on
#                                  300 fixed positions, pinned to CPU 4, every setting (or the named)
#   -Stage screen [-Settings ...]  (cpu lane): each setting in one seat against three raw networks
#                                  plus the all-network twin, 1,000 walls x 4 rotations (-Walls)
#   -Stage finalists               (cpu lane, minutes): picks the finalists (screen + native timing)
#   -Stage confirm                 (cpu lane): the finalists at 5,000 walls against the raw network
#                                  (-Walls) and 1,000 walls (-LevelWalls) against the app's `hard`
#                                  and the old expert `pimc:samples=96,candidates=4`
#   -Stage timing-node             (quiet lane): the finalists in Node WebAssembly (builds
#                                  crates/search-wasm into runs\p13_budget\pkg once)
#   -Stage report                  : table, knee, curve (runs\p13_budget\report.md, curve.svg/png)
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane <lane> -Label <label> -Script <this file> -ScriptArgs "-Stage <stage>" [-After '<ids>']
# Every stage resumes when added again (matches are cached in 100-wall blocks; timed settings are
# kept). Needs this checkout's target\release\examples\budget_match.exe and budget_time.exe
# (cargo build --release -p mahjong-search --example budget_match --example budget_time); the
# driver itself needs only numpy from the mahjong env (no mahjong._core).
param(
    [Parameter(Mandatory = $true)][ValidateSet('timing-native', 'screen', 'finalists', 'confirm', 'timing-node', 'report')][string]$Stage,
    [string[]]$Settings = @('all'),
    [int]$Walls = 0,
    [int]$LevelWalls = 0,
    [int]$Threads = 0
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
if ($Threads -gt 0) { $env:HKQ_THREADS = "$Threads" }
$env:Path = "$env:USERPROFILE\.cargo\bin;$env:USERPROFILE\miniconda3\envs\mahjong;$env:USERPROFILE\miniconda3\envs\mahjong\Scripts;$env:USERPROFILE\miniconda3\envs\mahjong\Library\bin;" + $env:Path
$py = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$script = "$repo\experiments\expert_search_budget.py"
$wallsArg = @(); if ($Walls -gt 0) { $wallsArg = @('--walls', "$Walls") }
$levelArg = @(); if ($LevelWalls -gt 0) { $levelArg = @('--level-walls', "$LevelWalls") }
switch ($Stage) {
    'timing-native' { & $py $script timing --where native --settings ($Settings -join ',') }
    'screen' { & $py $script screen --settings ($Settings -join ',') @wallsArg }
    'finalists' { & $py $script finalists }
    'confirm' { & $py $script finalists; if ($LASTEXITCODE -eq 0) { & $py $script confirm @wallsArg @levelArg } }
    'timing-node' { & $py $script timing --where node --settings finalists }
    'report' { & $py $script report }
}
exit $LASTEXITCODE
