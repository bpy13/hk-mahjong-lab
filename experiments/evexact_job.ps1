# A review test set that needs no walk over the hidden tiles, as a cpu-lane queue job
# (study docs/study-results/2026-12-14-review-exact.md).
#
# For every position the real deal is one fair draw of the true range of hidden tiles. So the
# benchmark's own play-out (the network at temperature 1 in every seat, to the end of the hand)
# started from the REAL hands, with the undrawn wall reshuffled, is an unbiased reading of every
# move's true EV. A review that does not see the hands can be scored against it: differences in
# squared error between two reviews, the points a named best move gives up, and least-squares
# weights are all unbiased, late positions included. With the readings below it costs about
# 29 s a position on a PC thread (the study's runs: 2,000 positions in two hours on eight
# threads); it needs no walk over the hidden tiles.
#
# The job (1) draws new positions from self-play when -New is above 0 and the file is missing
# (`evcheck positions`, the benchmark's own generator), and (2) runs `evgrid` on them:
#   * the review's readings in the app's own guess of the tiles: the fast bots read 4 discards
#     ahead on the first -Read layouts (`read_layouts`) and played to the end on -Layouts;
#   * the exact target: source `r16`, the real hands with the wall reshuffled -Real times, played
#     to the end by the network (`net_full=1`; `net_belief=0` keeps the network out of the
#     belief source).
#
# Build and freeze (from the checkout; rustup's MSVC cargo first on PATH):
#   $env:RUSTFLAGS = '-C target-cpu=native'; $env:CARGO_TARGET_DIR = 'target\native'
#   cargo build --release -p mahjong-evcheck --bin evgrid --bin evcheck
#   Copy-Item target\native\release\evgrid.exe runs\evgap\evgrid-x4.exe
# Queue (jobq = repo\.claude\job-queue\jobq.ps1; <c> = the checkout that holds `runs`):
#   jobq.ps1 add -Lane cpu -Threads 8 -Label mj-exact-fresh -Script <c>\experiments\evexact_job.ps1 `
#       -Dir <c> -ScriptArgs "-Root <c> -Positions runs\evcheck\positions-fresh.jsonl -Read 256 -Out runs\evgap\x4-fresh"
#   jobq.ps1 add ... -ScriptArgs "-Root <c> -Positions runs\evgap\x4-positions.jsonl -New 2000 -Seed 20261214 -Read 256 -Out runs\evgap\x4-new"
# The study's three runs (x4-fresh, x4-new, x4-bench) read 4 discards ahead on the first 256
# layouts (-Read 256); the review itself uses the first 64 of them.
# Resumable: one file a position in -Out; positions already written are skipped.
param(
    [Parameter(Mandatory = $true)][string]$Root,
    [Parameter(Mandatory = $true)][string]$Positions,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Exe = "runs\evgap\evgrid-x4.exe",
    [string]$Gen = "runs\evcheck\pkg\evcheck.exe",
    [string]$Net = "runs\evcheck\pkg\value-distilled.mjnn",
    [string]$Belief = "runs\evcheck\pkg\belief.mjnn",
    [int]$New = 0,
    [long]$Seed = 20261214,
    [int]$Layouts = 1024,
    [int]$Read = 64,
    [int]$Real = 16,
    [string]$Extra = ""
)
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0

# The queue's start block, job-prelude.ps1 (an error ends the job non-zero): from HKQ_JOBQ,
# else the first .claude\job-queue folder above this script.
$prelude = if ($env:HKQ_JOBQ) { Join-Path $env:HKQ_JOBQ 'job-prelude.ps1' } else { $null }
$up = $PSScriptRoot
while ($up -and -not $prelude) {
    $candidate = Join-Path $up '.claude\job-queue\job-prelude.ps1'
    if (Test-Path $candidate) { $prelude = $candidate }
    $up = Split-Path -Parent $up
}
if ($prelude -and (Test-Path $prelude)) { . $prelude } else { $ErrorActionPreference = "Stop" }

function Resolve-RootPath([string]$p) {
    if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $Root $p }
}
$exePath = Resolve-RootPath $Exe
$posPath = Resolve-RootPath $Positions
$outPath = Resolve-RootPath $Out
$netPath = Resolve-RootPath $Net
foreach ($f in @($exePath, $netPath, (Resolve-RootPath $Belief))) {
    if (-not (Test-Path $f)) { Write-Output "missing $f"; exit 1 }
}
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { "4" }
$log = "$outPath.log"
New-Item -ItemType Directory -Force -Path $outPath | Out-Null

# The program reports progress on stderr: let it pass as text, not as an error.
$ErrorActionPreference = "Continue"
if (-not (Test-Path $posPath)) {
    if ($New -le 0) { Write-Output "no positions at $posPath (give -New to draw them)"; exit 1 }
    $genPath = Resolve-RootPath $Gen
    if (-not (Test-Path $genPath)) { Write-Output "missing $genPath"; exit 1 }
    Write-Output "drawing $New positions (seed $Seed) into $posPath"
    & $genPath positions "net=$netPath" "out=$posPath" "n=$New" "seed=$Seed" "threads=$threads" 2>&1 |
        ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$more = @($Extra -split '\s+' | Where-Object { $_ })
Write-Output "evgrid into $outPath on $threads threads: $Layouts layouts to the end ($Read read 4 discards ahead), the real hands x $Real; extra '$Extra'"
& $exePath "net=$netPath" "belief=$(Resolve-RootPath $Belief)" "positions=$posPath" "out=$outPath" `
    "threads=$threads" "depths=4" "layouts=$Layouts" "read_layouts=$Read" "net_layouts=$Real" "net_full=1" `
    "net_belief=0" "walks=r${Real}:0:0:0:$Real" @more 2>&1 |
    ForEach-Object { "$_"; Add-Content -Path $log -Value "$_" -Encoding utf8 }
exit $LASTEXITCODE
