"""Plan 2026-11-16 Task 37: the expert network in Rust against PyTorch.

Collects 1,000 live decisions from fixed seeds (hands played by the ``stage`` bot in
the vector environment, min_faan 3 as in training, a fixed number of decisions taken
from each hand), runs the checkpoint in PyTorch and its ``.mjnn`` in Rust
(``net_forward``) on the same input rows, and prints:

* the share of positions where the top legal move is equal,
* the RMS and largest difference of the 4-wide value output,
* the largest difference of the policy logits.

    python experiments/expert_net_check.py --pt runs/luckless48/final.pt \
        --mjnn runs/luckless48/final.mjnn [--n 1000] [--seed 37]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from mahjong._core import HkVecEnv, net_forward
from mahjong.rl.cnn import NUM_ACTIONS as POLICY_LEN
from mahjong.rl.cnn import OUTPUT_LEN, SuitCNN, outputs
from mahjong.rl.ppo_cnn import observe


def collect(net: SuitCNN, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``n`` decision rows (network input) and their legal masks, spread over hands."""
    env = HkVecEnv(64, seed, min_faan=3)
    xs: list[np.ndarray] = []
    ms: list[np.ndarray] = []
    rng = np.random.default_rng(seed)
    got = 0
    while got < n:
        f, _o, m, _ids, _seats = observe(env, net.cfg.passed, net.cfg.history)
        if len(f) == 0:
            break
        take = rng.random(len(f)) < 0.1  # thin out so rows come from many hands and turns
        xs.append(f[take])
        ms.append(m[take])
        got += int(take.sum())
        env.step(env.agent_actions("stage", seed=int(rng.integers(1 << 30))))
        env.finished()
    return np.concatenate(xs)[:n], np.concatenate(ms)[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pt", required=True)
    ap.add_argument("--mjnn", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=37)
    a = ap.parse_args()
    net = SuitCNN.load(a.pt)
    net.eval()
    x, mask = collect(net, a.n, a.seed)
    want = outputs(net, torch.from_numpy(x)).numpy()
    out, (inp, n_out) = net_forward(a.mjnn, x.astype("<f4").tobytes())
    assert (inp, n_out) == (x.shape[1], OUTPUT_LEN), (inp, n_out)
    got = np.frombuffer(out, dtype="<f4").reshape(len(x), n_out)
    legal = mask.astype(bool)
    neg = -1e9
    top_t = np.where(legal, want[:, :POLICY_LEN], neg).argmax(1)
    top_r = np.where(legal, got[:, :POLICY_LEN], neg).argmax(1)
    value_d = got[:, -4:] - want[:, -4:]
    multi = legal.sum(1) > 1
    res = {
        "positions": len(x),
        "with_choice": int(multi.sum()),
        "top_move_equal": float((top_t == top_r).mean()),
        "top_move_equal_with_choice": float((top_t == top_r)[multi].mean()),
        "value_rms_diff": float(np.sqrt((value_d**2).mean())),
        "value_max_diff": float(np.abs(value_d).max()),
        "value_rms_scale": float(np.sqrt((want[:, -4:] ** 2).mean())),
        "policy_max_diff_legal": float(
            np.abs(np.where(legal, (got - want)[:, :POLICY_LEN], 0)).max()
        ),
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
