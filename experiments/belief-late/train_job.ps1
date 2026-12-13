# Plan 2026-11-16 Task 52b: a hand reading trained again with more weight on late rows, for the
# app's late guess of the hidden tiles. Fit E's settings (`runs\belief-order\order-suits.pt`:
# order + suit summary + Task 19 heads, hidden 512 384, 6 epochs on the 40,000-hand `stage` log)
# with the counts loss of rows from the 48th discard on weighted -LateWeight times. Then the
# held-out losses on all and on late rows beside the app's reading and fit E (late_nll.py).
# Writes runs\belief-late\late<W>.pt / .mjnn, train log and eval.txt. GPU lane, about 10-50 min
# (an epoch is 60 s with the log in the page cache, about 500 s read from disk).
# Queue: jobq.ps1 add -Lane gpu -Threads 8 -Label mj-t52b-late4 -Script <this file> -Dir <checkout> -ScriptArgs "-LateWeight 4"
# Check: Get-Content <checkout>\runs\belief-late\late4-eval.txt
param([double]$LateWeight = 4)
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
# Python writes progress to stderr: let it pass as text; exit codes are checked below.
$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = "$env:USERPROFILE\miniconda3\envs\mahjong\python.exe"
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONPATH = Join-Path $repo 'python'
Set-Location $repo
$threads = if ($env:HKQ_THREADS) { $env:HKQ_THREADS } else { '8' }
$name = "late$LateWeight"
$out = Join-Path $repo 'runs\belief-late'
$ckpt = Join-Path $out "ckpt-$name"
New-Item -ItemType Directory -Force $ckpt | Out-Null
$resume = if (Get-ChildItem $ckpt -Filter 'ckpt-*.pt' -ErrorAction SilentlyContinue) { @('--resume') } else { @() }

& $python -m mahjong.belief.train --logs runs/belief-order/train --holdout runs/belief-order/holdout `
    --order --suits --task19 --hidden 512 384 --epochs 6 --late-weight $LateWeight `
    --out "runs/belief-late/$name.pt" --ckpt-dir $ckpt --log "runs/belief-late/$name-train.log" --threads $threads @resume
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $python experiments/belief-late/late_nll.py runs/belief-order/holdout models/belief.pt `
    runs/belief-order/order-suits.pt "runs/belief-late/$name.pt" --chunks 4 2>&1 |
    Out-File -Encoding utf8 (Join-Path $out "$name-eval.txt")
exit $LASTEXITCODE
