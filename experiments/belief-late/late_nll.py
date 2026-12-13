"""late_nll.py <hold-out log dir> <model .pt> [<model .pt> ...] [--chunks N]

Plan 2026-11-16 Task 52b: each hand reading's held-out `counts` and `tenpai` losses (nats), on
every row and on the rows from the 48th discard of the hand on (the stage where the app's guess of
the hidden tiles is far from the real hands). The app samples its hidden hands from `counts`."""

import argparse
from pathlib import Path

import torch
from mahjong.belief.logs import LogDir
from mahjong.belief.model import LATE_FROM, BeliefNet, batch_from_rows, hand_discards, losses

p = argparse.ArgumentParser()
p.add_argument("holdout")
p.add_argument("models", nargs="+")
p.add_argument("--chunks", type=int, default=2)
args = p.parse_args()
log = LogDir(args.holdout)
batches = [batch_from_rows(log.chunk(c)) for c in range(min(args.chunks, len(log)))]
late_rows = sum(int((hand_discards(b.order) >= LATE_FROM).sum()) for b in batches)
rows = sum(len(b) for b in batches)
print(f"{rows} rows, {late_rows} from the {LATE_FROM}th discard on")
print("model | counts all, late | tenpai all, late")
for path in args.models:
    net = BeliefNet.load(Path(path)).eval()
    sums = {"ce": 0.0, "cl": 0.0, "te": 0.0, "tl": 0.0}
    with torch.no_grad():
        for b in batches:
            is_late = hand_discards(b.order) >= LATE_FROM
            early = torch.nonzero(~is_late).flatten()
            late = torch.nonzero(is_late).flatten()
            # Early and late rows apart: within each, a late-weighted counts loss is the plain mean.
            for part, key in ((b.index(early), "e"), (b.index(late), "l")):
                if len(part) == 0:
                    continue
                out = losses(net, net(net.inputs_of(part)), part)
                sums["c" + key] += float(out["counts"]) * len(part)
                sums["t" + key] += float(out["tenpai"]) * len(part)
    c_all = (sums["ce"] + sums["cl"]) / rows
    t_all = (sums["te"] + sums["tl"]) / rows
    print(
        f"{Path(path).name} | {c_all:.4f}, {sums['cl'] / late_rows:.4f} | "
        f"{t_all:.4f}, {sums['tl'] / late_rows:.4f}"
    )
