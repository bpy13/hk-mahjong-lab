# The review timed as a phone would run it (plan 2026-11-16 Task 53), as a cpu-lane queue job:
# experiments/review_phone_timing.mjs on each frozen package (plain, SIMD) and each review
# setting, one after another, so the runs never share the cores.
#
# Build and freeze the packages first (rustup's MSVC cargo first on PATH, see CLAUDE.md):
#   wasm-pack build crates/search-wasm --target nodejs --release --out-dir runs\review-timing\pkg-plain
#   $env:RUSTFLAGS = '-C target-feature=+simd128'; $env:CARGO_TARGET_DIR = <its own folder>
#   wasm-pack build crates/search-wasm --target nodejs --release --out-dir runs\review-timing\pkg-simd
# Queue (jobq = repo\.claude\job-queue\jobq.ps1; <c> = this checkout):
#   jobq.ps1 add -Lane cpu -Threads 7 -Label mj-t53-timing -Script <c>\experiments\review_phone_timing_job.ps1 `
#       -Dir <c> -ScriptArgs "-Net <value .mjnn> -Belief <belief .mjnn> -Positions <positions.jsonl>"
# Results: runs\review-timing\<pkg>-<review>.json and the log beside them.
param(
    [Parameter(Mandatory = $true)][string]$Net,
    [Parameter(Mandatory = $true)][string]$Belief,
    [Parameter(Mandatory = $true)][string]$Positions,
    [string]$Out = "runs\review-timing",
    [string]$Packages = "pkg-plain,pkg-simd",
    [string]$Reviews = "review,review-no-value",
    [string]$Threads = "1,4,6",
    [int]$Hands = 3,
    # 1: each decision also gets the review's second pass (Task 58); results get "-second".
    [string]$Second = "0",
    # A hand model (.mjhm, Task 59): decisions from the 48th discard get the late reading;
    # results get "-late".
    [string]$Hand = ""
)
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0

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
$outDir = Resolve-RepoPath $Out
$log = Join-Path $outDir "timing.log"
$script = Join-Path $repo "experiments\review_phone_timing.mjs"

# Node reports progress on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
$failed = 0
foreach ($pkg in $Packages -split ',') {
    $label = $pkg -replace '^pkg-', ''
    foreach ($review in $Reviews -split ',') {
        $suffix = if ($Second -eq "1") { "-second" } else { "" }
        if ($Hand) { $suffix += "-late" }
        # @(...) outside the if: an if unrolls a one-item array to a string, and splatting a
        # string passes its characters one by one (job 2196 ran without the late reading).
        $handArg = @(if ($Hand) { "hand=$(Resolve-RepoPath $Hand)" })
        $json = Join-Path $outDir "$label-$review$suffix.json"
        Write-Output "== $label $review into $json"
        & node $script "pkg=$(Join-Path $outDir $pkg)" "label=$label" "review=$review" `
            "net=$(Resolve-RepoPath $Net)" "belief=$(Resolve-RepoPath $Belief)" `
            "positions=$(Resolve-RepoPath $Positions)" "out=$json" "threads=$Threads" "hands=$Hands" "second=$Second" @handArg 2>&1 |
            ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
        if ($LASTEXITCODE -ne 0) { $failed++ }
    }
}
exit $failed
