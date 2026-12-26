"""A weighing network in two parts: its fit, and its file for the lab's Rust code (plan
2026-11-16 Tasks 80, 82 and 83; study `docs/study-results/2026-12-23-move-ev.md`).

The answer key prices each seen choice of another seat under every guessed hand with a network
that reads a full input row. A phone cannot pay that. Here the work is split in two:

* a public tower reads everything that does not depend on the seat's concealed tiles. It runs
  once for a seen choice, whatever the guessed hand, so its size costs a phone almost nothing;
* a hand tower reads only what depends on the concealed tiles. It runs for every guessed hand,
  so it must be tiny. The public tower hands it a scale and a shift for each of its layers and
  the weights of its output layer, and adds a term of its own to every choice's score.

The fit reads the key network's move odds on the stored practice decisions (the data of
`sampler_student.py`: the mover's own input rows, the other seats' drawn-tile marks zeroed) and
states the pair's distance on the held-out hands. `swap_fit.py` runs the same fit on those rows
and on rows of swapped hands. No judged position is read.

    python experiments/two_tower.py --out <student dir> --tag tt8all --hand-channels 8
        --hand-hidden 16 --features all|plain|raw [--hand-blocks 1] [--pub-channels 96]
        [--pub-blocks 4] [--pub-hidden 256] [--epochs 12] [--batch 1024] [--lr 1e-3] [--seed 1]
        [--split none|suit|static] [--enc-channels 64] [--mix 1]
    python experiments/two_tower.py --out <student dir> --tag tt32w --export <pair.mjnn>
    python experiments/two_tower.py --fixture crates/search/tests/data
    python experiments/two_tower.py --selftest

`--export` writes a fitted pair as MJNN version 3 with the architecture name `suitcnn-1+pair`
(`crates/search/src/pair.rs` documents the file and reads it) and compares the file in Rust with
PyTorch on stored practice rows. The file goes under the ignored `runs/`: nothing here publishes
it. `--fixture` writes what `crates/search/tests/pair.rs` reads: three small pairs with random
weights (one of them split by suit) and made-up input rows with PyTorch's scores. `--selftest`
checks the split between the two towers on random rows, with no data read.

Hand-side inputs (`crates/search/src/features.rs`): planes 0-3 the own hand, 16 the unseen copies
as the seat counts them, 18 the tile just drawn, 20 the danger table's reading (it counts unseen
copies), 21-25 the shanten, acceptance and target faan after each discard; scalars 43-45 the own
shanten, the faan-aware shanten and the target faan; passed plane 13, the seat's own passed-win
lock. The public tower never reads any of them. `--features` picks what the hand tower reads:
`all` of them; `plain` without the faan-aware ones (planes 22, 24, 25, scalars 44, 45); `raw`
only planes 0-3, 16 and 18.

`--split` says whether the hand tower's work on one suit can be kept from one guessed hand to
the next (plan 2026-11-16 Task 84; with `--features raw` only). `none`: it cannot, every block
reads all three suits. `suit`: a block reads its own suit only, so a suit's work depends on the
seen choice and that suit's inputs. `static`: an encoder of `--enc-channels` channels reads only
the suit's own tiles and the drawn tile, so its work depends on nothing else; the public scale
and shift follow it. `--mix 1` adds a layer for each tile after the suits are joined. The lab's
Rust code reads the unsplit form and the `suit` form.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sampler_student as ss  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from mahjong.rl import cnn  # noqa: E402
from mahjong.rl.cnn import (  # noqa: E402
    HONOURS,
    PLANES,
    STATE_LEN,
    SUIT_LEN,
    CnnConfig,
    SuitCNN,
    _pool,
    split_planes,
)
from torch import nn  # noqa: E402

#: Architecture name in the file (`crates/search/src/pair.rs`, `ARCH`).
ARCH = "suitcnn-1+pair"
#: The feature scalars after the planes (`features::SCALARS`).
SCALARS = STATE_LEN - PLANES * 34

HAND_PLANES = {
    "all": [0, 1, 2, 3, 16, 18, 20, 21, 22, 23, 24, 25],
    "plain": [0, 1, 2, 3, 16, 18, 20, 21, 23],
    "raw": [0, 1, 2, 3, 16, 18],
}
HAND_SCALARS = {"all": [43, 44, 45], "plain": [43], "raw": []}
LOCK_PLANE = 13  # of the passed block
GLOBALS = 5  # self-drawn win, pass, win, pung, kong


def hidden_inputs() -> np.ndarray:
    """Every flat input that depends on the seat's concealed tiles (the widest hand side)."""
    out: list[int] = []
    for p in HAND_PLANES["all"]:
        out += range(34 * p, 34 * (p + 1))
    out += [PLANES * 34 + s for s in HAND_SCALARS["all"]]
    out += range(STATE_LEN + 34 * LOCK_PLANE, STATE_LEN + 34 * (LOCK_PLANE + 1))
    return np.asarray(sorted(out), dtype=np.int64)


class HandBlock(nn.Module):
    """The lab's residual block (`cnn.Block`) with a public scale and shift after each layer."""

    def __init__(self, c: int, ctx_in: int, k: int = 3) -> None:
        super().__init__()
        self.ctx = nn.Linear(ctx_in, c)
        self.conv1 = nn.Conv1d(c, c, k, padding=k // 2)
        self.conv2 = nn.Conv1d(c, c, k, padding=k // 2)
        nn.init.normal_(self.conv2.weight, std=1e-3)
        assert self.conv2.bias is not None
        nn.init.zeros_(self.conv2.bias)

    def forward(
        self, y: torch.Tensor, ctx_in: torch.Tensor, g: torch.Tensor | None = None
    ) -> torch.Tensor:
        # y: (B*3, C, 9); ctx_in: (B, 2C + H), or (B*3, 2C) for a suit's own context;
        # g: (B*3, 2 layers, scale and shift, C, 9), or None for a block with no public input.
        ctx = self.ctx(ctx_in)
        if ctx.shape[0] != y.shape[0]:
            ctx = ctx.repeat_interleave(3, dim=0)
        ctx = ctx[:, :, None]
        if g is None:
            return F.relu(y + self.conv2(F.relu(self.conv1(F.relu(y + ctx)))))
        t = F.relu(self.conv1(F.relu(y + ctx)) * (1 + g[:, 0, 0]) + g[:, 0, 1])
        return F.relu((y + self.conv2(t)) * (1 + g[:, 1, 0]) + g[:, 1, 1])


def _own_pool(y: torch.Tensor) -> torch.Tensor:
    """A suit's own mean and largest value over its nine tiles ``(B*3, 2C)``."""
    return torch.cat([y.mean(-1), y.amax(-1)], 1)


class TwoTower(nn.Module):
    def __init__(self, a: argparse.Namespace) -> None:
        super().__init__()
        cfg = CnnConfig(
            channels=a.pub_channels,
            blocks=a.pub_blocks,
            honour_hidden=a.pub_hidden,
            merge=a.pub_hidden,
            value_hidden=16,
            passed=True,
            history=True,
        )
        self.pub = SuitCNN(cfg)
        c, m, ch, hh, nb = (
            a.pub_channels,
            a.pub_hidden,
            a.hand_channels,
            a.hand_hidden,
            a.hand_blocks,
        )
        self.ch, self.hh, self.nb = ch, hh, nb
        self.split = getattr(a, "split", "none")
        self.ec = getattr(a, "enc_channels", 0) or ch
        if self.split != "none" and a.features != "raw":
            raise ValueError("a split hand tower reads the raw inputs only")
        self.hp = HAND_PLANES[a.features]
        self.hs = HAND_SCALARS[a.features]
        self.lock = a.features != "raw"
        self.n_p = len(self.hp) + int(self.lock)
        # What a static encoder reads of a suit: the own tiles and the drawn tile. The unseen
        # copies also depend on what the table has shown, so they are no part of it.
        self.own = [i for i, p in enumerate(self.hp) if p != 16]
        self.register_buffer("hidden", torch.from_numpy(hidden_inputs()))
        stem_in, width, ctx_in = self.n_p, ch, 2 * ch + hh
        if self.split == "suit":
            ctx_in = 2 * ch
        if self.split == "static":
            stem_in, width, ctx_in = len(self.own), self.ec, 2 * self.ec
        self.stem = nn.Conv1d(stem_in, width, 3, padding=1)
        self.rest1 = nn.Linear(self.n_p * HONOURS + len(self.hs), hh)
        self.blocks = nn.ModuleList([HandBlock(width, ctx_in) for _ in range(nb)])
        self.merge = nn.Linear(2 * ch + hh, hh)
        self.zproj = nn.Linear(hh, ch)
        self.suit_policy = nn.Conv1d(ch, 4, 1)
        self.honour_policy = nn.Linear(hh, 3 * HONOURS + GLOBALS)
        self.enc_out = nn.Conv1d(width, ch, 1) if self.split == "static" else None
        self.mix = nn.Conv1d(ch, ch, 1) if getattr(a, "mix", 0) else None
        # What the public tower hands over, once for a seen choice: a scale and a shift for the
        # stem and for each block's two layers, the change of the output layer's weights, and for
        # the honour side the same (first layer, merge, output weights); then its own term for
        # each choice.
        self.n_mod = 1 if self.split == "static" else 1 + 2 * nb
        self.n_out = 3 * HONOURS + GLOBALS
        self.to_y = nn.Conv1d(c, 2 * ch * self.n_mod + 4 * ch, 1)
        self.to_g = nn.Linear(m, 4 * hh + self.n_out * hh)
        self.pub_suit = nn.Conv1d(c, 4, 1)
        self.pub_honour = nn.Linear(m, self.n_out)
        for lin in (self.to_y, self.to_g):
            nn.init.normal_(lin.weight, std=1e-2)
            nn.init.zeros_(lin.bias)

    def public(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The public tower on the row with the hand side zeroed: per tile and merged."""
        b = x.shape[0]
        xp = x.clone()
        xp[:, self.hidden] = 0.0
        net = self.pub
        suits, rest = split_planes(xp, True, True)
        h = F.relu(net.honour2(F.relu(net.honour1(rest))))
        y = F.relu(net.stem(suits.reshape(b * 3, net.in_planes, SUIT_LEN)))
        for blk in net.blocks:
            _, ctx_in = _pool(y, h)
            y = blk(y, ctx_in)
        _, merge_in = _pool(y, h)
        return y, F.relu(net.merge(merge_in))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.price(x, *self.public(x))

    def hand_inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The hand tower's inputs of ``x``: each suit's planes ``(B*3, P, 9)``, then the
        honours' columns and the scalars ``(B, R)``."""
        b, n_p = x.shape[0], self.n_p
        st = x[:, :STATE_LEN]
        planes = st[:, : PLANES * 34].reshape(b, PLANES, 34)[:, self.hp]
        if self.lock:
            at = STATE_LEN + 34 * LOCK_PLANE
            planes = torch.cat([planes, x[:, at : at + 34].reshape(b, 1, 34)], 1)
        suits = planes[:, :, : 3 * SUIT_LEN].reshape(b, n_p, 3, SUIT_LEN).permute(0, 2, 1, 3)
        suits = suits.reshape(b * 3, n_p, SUIT_LEN)
        rest = torch.cat(
            [
                planes[:, :, 3 * SUIT_LEN :].reshape(b, n_p * HONOURS),
                st[:, PLANES * 34 :][:, self.hs],
            ],
            1,
        )
        return suits, rest

    def suit_work(self, suits: torch.Tensor, h: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """The hand tower's work on each suit before the suits are joined. Unsplit, it reads all
        of the hand. With `--split suit` a suit's work depends on that suit's inputs and the
        public scales. With `--split static` it depends on the suit's own tiles and the drawn
        tile alone, so it can be kept for every seen choice."""
        if self.enc_out is not None:
            y = F.relu(self.stem(suits[:, self.own]))
            for blk in self.blocks:
                y = blk(y, _own_pool(y))
            return self.enc_out(y)
        y = F.relu(self.stem(suits) * (1 + g[:, 0, 0]) + g[:, 0, 1])
        for i, blk in enumerate(self.blocks):
            ctx_in = _pool(y, h)[1] if self.split == "none" else _own_pool(y)
            y = blk(y, ctx_in, g[:, 1 + 2 * i : 3 + 2 * i])
        return y

    def price(self, x: torch.Tensor, yp: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
        """The hand tower on the hand side of ``x`` with what the public tower handed over."""
        b, ch, hh, n_mod = x.shape[0], self.ch, self.hh, self.n_mod
        suits, rest = self.hand_inputs(x)
        ty = self.to_y(yp)
        g = ty[:, : 2 * ch * n_mod].reshape(b * 3, n_mod, 2, ch, SUIT_LEN)
        dw = ty[:, 2 * ch * n_mod :].reshape(b * 3, 4, ch, SUIT_LEN)
        tg = self.to_g(zp)
        gh = tg[:, : 2 * hh].reshape(b, 2, hh)
        gz = tg[:, 2 * hh : 4 * hh].reshape(b, 2, hh)
        dv = tg[:, 4 * hh :].reshape(b, self.n_out, hh)
        h = F.relu(self.rest1(rest) * (1 + gh[:, 0]) + gh[:, 1])
        y = self.suit_work(suits, h, g)
        if self.enc_out is not None:
            y = F.relu(y * (1 + g[:, 0, 0]) + g[:, 0, 1])
        _, merge_in = _pool(y, h)
        z = F.relu(self.merge(merge_in) * (1 + gz[:, 0]) + gz[:, 1])
        f = F.relu(y + self.zproj(z).repeat_interleave(3, dim=0)[:, :, None])
        if self.mix is not None:
            f = F.relu(self.mix(f))
        suited = self.suit_policy(f) + torch.einsum("bocp,bcp->bop", dw, f) + self.pub_suit(yp)
        hp = self.honour_policy(z) + torch.einsum("bkh,bh->bk", dv, z) + self.pub_honour(zp)
        return self.slots(suited, hp, b)

    @staticmethod
    def slots(suited: torch.Tensor, hp: torch.Tensor, b: int) -> torch.Tensor:
        """The lab's 134 score slots from the per-suit head ``(B*3, 4, 9)`` and the honour head
        ``(B, 26)``."""
        suited = suited.reshape(b, 3, 4, SUIT_LEN).permute(0, 2, 1, 3).reshape(b, 4, 3 * SUIT_LEN)
        return torch.cat(
            [
                suited[:, 0],
                hp[:, 0:HONOURS],
                hp[:, 3 * HONOURS : 3 * HONOURS + 1],
                suited[:, 1],
                hp[:, HONOURS : 2 * HONOURS],
                suited[:, 2],
                hp[:, 2 * HONOURS : 3 * HONOURS],
                hp[:, 3 * HONOURS + 1 :],
                suited[:, 3],
            ],
            1,
        )

    def hand_side(self) -> dict[str, int]:
        """Parameters and multiply-adds of the part that runs for every guessed hand.

        The output layer's weights are the hand tower's own plus the public tower's change, summed
        once for a seen choice, so a guessed hand pays one output layer. The scales count too.
        """
        ch, hh, nb, n_p = self.ch, self.hh, self.nb, self.n_p
        rest = self.n_p * HONOURS + len(self.hs)
        mods: list[nn.Module] = [
            self.stem,
            self.rest1,
            self.blocks,
            self.merge,
            self.zproj,
            self.suit_policy,
            self.honour_policy,
        ]
        mods += [mod for mod in (self.enc_out, self.mix) if mod is not None]
        params = sum(p.numel() for mod in mods for p in mod.parameters())
        join = rest * hh + (2 * ch + hh) * hh + hh * ch + ch * 4 * 27 + hh * self.n_out + 2 * hh
        if self.mix is not None:
            join += ch * ch * 27
        if self.split == "none":
            macs = n_p * ch * 3 * 27 + nb * (2 * ch * ch * 3 * 27 + (2 * ch + hh) * ch)
            return {"macs": macs + join + self.n_mod * ch * 27, "params": params}
        # A split tower: `suit` is one suit's work, which can be kept; `join` runs for every hand.
        if self.split == "suit":
            suit = n_p * ch * 3 * 9 + nb * (2 * ch * ch * 3 * 9 + 2 * ch * ch)
            suit += self.n_mod * ch * 9
        else:
            ec = self.ec
            suit = len(self.own) * ec * 3 * 9 + nb * (2 * ec * ec * 3 * 9 + 2 * ec * ec)
            suit += ec * ch * 9
            join += ch * 27
        return {"macs": 3 * suit + join, "suit": suit, "join": join, "params": params}


def evaluate(model: TwoTower, rows: ss.Rows, ix: torch.Tensor) -> dict[str, Any]:
    model.eval()
    kls, sames, phases = [], [], []
    with torch.no_grad():
        for lo in range(0, len(ix), 4096):
            j = ix[lo : lo + 4096]
            kl, same = ss.kl_terms(model(rows.x(j)), rows.logits[j], rows.legal[j])
            kls.append(kl)
            sames.append(same)
            phases.append(rows.phase[j])
    model.train()
    kl, same, ph = torch.cat(kls), torch.cat(sames), torch.cat(phases)
    by_phase = {
        name: round(float(kl[ph == code].mean()), 4)
        for name, code in ss.PHASES.items()
        if bool((ph == code).any())
    }
    return {
        "kl": round(float(kl.mean()), 4),
        "kl_p90": round(float(kl.quantile(0.9)), 4),
        "top1": round(float(same.float().mean()), 4),
        "kl_by_phase": by_phase,
        "rows": len(ix),
    }


def train(a: argparse.Namespace) -> None:
    out = Path(a.out)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    d = ss.load_data(out)
    rows = ss.Rows(d, dev)
    held = torch.from_numpy(np.nonzero(d["meta"][:, 0] % ss.HOLD == 0)[0]).to(dev)
    fit = torch.from_numpy(np.nonzero(d["meta"][:, 0] % ss.HOLD != 0)[0]).to(dev)
    if a.rows:
        fit = fit[: a.rows]
    del d
    model = TwoTower(a).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = len(fit) // a.batch
    total = steps_per_epoch * a.epochs
    warm = min(300, total // 10)

    def lr_at(step: int) -> float:
        if step < warm:
            return a.lr * (step + 1) / warm
        return a.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    log: list[dict[str, Any]] = []
    step = 0
    t0 = time.perf_counter()
    for epoch in range(a.epochs):
        gen = torch.Generator(device=dev).manual_seed(a.seed * 1000 + epoch)
        order = fit[torch.randperm(len(fit), generator=gen, device=dev)]
        run_kl = 0.0
        for b in range(steps_per_epoch):
            j = order[b * a.batch : (b + 1) * a.batch]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            kl, _ = ss.kl_terms(model(rows.x(j)), rows.logits[j], rows.legal[j])
            loss = kl.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_kl += float(kl.detach().mean())
            step += 1
        res = evaluate(model, rows, held)
        res.update(epoch=epoch + 1, train_kl=round(run_kl / max(1, steps_per_epoch), 4))
        res["minutes"] = round((time.perf_counter() - t0) / 60, 1)
        log.append(res)
        print(json.dumps(res), flush=True)
    result = {
        "tag": a.tag,
        "config": {k: v for k, v in vars(a).items() if k != "out"},
        "hand_side": model.hand_side(),
        "rows": {"fit": len(fit), "held": len(held)},
        "held": evaluate(model, rows, held),
        "epochs": log,
    }
    (out / f"{a.tag}-result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    torch.save(model.state_dict(), out / f"{a.tag}.pt")
    print(json.dumps({k: result[k] for k in ("tag", "hand_side", "held")}))


def selftest() -> None:
    """On random rows, with no data read: the public tower never reads the hand side, the hand tower
    reads nothing but its own inputs, and the scores keep the lab's 134 slots."""
    torch.manual_seed(7)
    n = 4881  # 933 features, 488 passed inputs, 3,460 history inputs
    hid = hidden_inputs()
    forms = [
        ("all", 8, 16, 1),
        ("plain", 8, 16, 1),
        ("raw", 8, 16, 1),
        ("all", 16, 32, 1),
        ("plain", 16, 32, 1),
        ("raw", 16, 32, 1),
        ("all", 32, 64, 1),
        ("all", 8, 16, 2),
    ]
    for feats, ch, hh, nb in forms:
        a = argparse.Namespace(
            features=feats,
            hand_channels=ch,
            hand_hidden=hh,
            hand_blocks=nb,
            pub_channels=96,
            pub_blocks=4,
            pub_hidden=256,
        )
        model = TwoTower(a).eval()
        for prm in (model.to_y, model.to_g):  # larger than the start values, so a leak would show
            nn.init.normal_(prm.weight, std=0.3)
        x = torch.rand(6, n)
        x2 = x.clone()
        x2[:, hid] = torch.rand(6, len(hid))
        with torch.no_grad():
            yp, zp = model.public(x)
            yp2, zp2 = model.public(x2)
            out, out2 = model(x), model(x2)
            # The hand tower's own inputs: everything else may change and its scores must stay.
            own = [34 * p + t for p in model.hp for t in range(34)] + [
                PLANES * 34 + s for s in model.hs
            ]
            if model.lock:
                own += range(STATE_LEN + 34 * LOCK_PLANE, STATE_LEN + 34 * (LOCK_PLANE + 1))
            x3 = torch.rand(6, n)
            x3[:, own] = x[:, own]
            kept = model.price(x3, yp, zp)
        assert out.shape == (6, 134), out.shape
        assert torch.equal(yp, yp2) and torch.equal(zp, zp2), "the public tower reads the hand side"
        assert not torch.allclose(out, out2), "the scores ignore the hand"
        assert torch.equal(kept, out), "the hand tower reads an input outside its own"
        assert set(own) <= set(hid.tolist()), "a hand-tower input is not on the hidden list"
        side = model.hand_side()
        print(
            json.dumps(
                {
                    "features": feats,
                    "channels": ch,
                    "hidden": hh,
                    "blocks": nb,
                    "inputs": n,
                    "hidden_inputs": len(hid),
                    "own_inputs": len(own),
                    **side,
                    "split": "ok",
                }
            )
        )
    # The scores sit in the lab's network's slots: a hand-free pair equals its public terms.
    a = argparse.Namespace(
        features="all",
        hand_channels=8,
        hand_hidden=16,
        hand_blocks=1,
        pub_channels=96,
        pub_blocks=4,
        pub_hidden=256,
    )
    model = TwoTower(a).eval()
    net = model.pub
    with torch.no_grad():
        x = torch.rand(3, n)
        want = net(x)[0]
        b = x.shape[0]
        suits, rest = split_planes(x, True, True)
        h = F.relu(net.honour2(F.relu(net.honour1(rest))))
        y = F.relu(net.stem(suits.reshape(b * 3, net.in_planes, SUIT_LEN)))
        for blk in net.blocks:
            _, ctx_in = _pool(y, h)
            y = blk(y, ctx_in)
        _, merge_in = _pool(y, h)
        z = F.relu(net.merge(merge_in))
        # Feed the lab network's own head outputs through this script's slot layout.
        suited = net.suit_policy(F.relu(y + net.zproj(z).repeat_interleave(3, dim=0)[:, :, None]))
        got = TwoTower.slots(suited, net.honour_policy(z), b)
    assert torch.allclose(got, want, atol=1e-5), "the 134 slots differ from the lab network's"
    print(json.dumps({"slots": "ok"}))
    for split, mix in (("suit", 0), ("static", 0), ("static", 1)):
        print(json.dumps(split_check(split, mix)))


def split_check(split: str, mix: int, seed: int = 7) -> dict[str, Any]:
    """On random rows: a split hand tower's work on one suit ignores the other suits and the
    honours; a static one's also ignores every public input. Returns the tower's sizes."""
    torch.manual_seed(seed)
    n = 4881
    a = argparse.Namespace(
        features="raw",
        hand_channels=16,
        hand_hidden=32,
        hand_blocks=2,
        pub_channels=96,
        pub_blocks=4,
        pub_hidden=256,
        split=split,
        enc_channels=24,
        mix=mix,
    )
    model = TwoTower(a).eval()
    with torch.no_grad():
        for prm in (model.to_y, model.to_g):
            nn.init.normal_(prm.weight, std=0.3)
        for blk in model.blocks:
            nn.init.normal_(blk.conv2.weight, std=0.3)
    b, ch = 5, model.ch
    x = torch.rand(b, n)
    # A second set of rows that keeps only the middle suit's inputs: for a static tower the
    # suit's own tiles and the drawn tile, for the other its unseen copies too.
    planes = [model.hp[i] for i in model.own] if split == "static" else model.hp
    same = [34 * p + t for p in planes for t in range(9, 18)]
    x2 = torch.rand(b, n)
    x2[:, same] = x[:, same]
    with torch.no_grad():
        yp, _ = model.public(x)
        yp2 = model.public(x2)[0] if split == "static" else yp
        work = []
        for rows, pub in ((x, yp), (x2, yp2)):
            g = model.to_y(pub)[:, : 2 * ch * model.n_mod]
            g = g.reshape(b * 3, model.n_mod, 2, ch, SUIT_LEN)
            suits, _ = model.hand_inputs(rows)
            work.append(model.suit_work(suits, torch.zeros(b, model.hh), g))
        out, out2 = model(x), model(x2)
    mid = torch.arange(b * 3) % 3 == 1
    assert torch.equal(work[0][mid], work[1][mid]), "a suit's work reads past its own inputs"
    assert not torch.allclose(work[0][~mid], work[1][~mid]), "the suits' work ignores the hand"
    assert out.shape == (b, 134) and not torch.allclose(out, out2)
    return {"split": split, "mix": mix, **model.hand_side(), "apart": "ok"}


# ---------------------------------------------------------------------------
# The pair as a file for the lab's Rust code


def own_inputs(model: TwoTower) -> list[int]:
    """The flat inputs the hand tower reads, in rising order."""
    own = [34 * p + t for p in model.hp for t in range(34)] + [PLANES * 34 + s for s in model.hs]
    if model.lock:
        own += range(STATE_LEN + 34 * LOCK_PLANE, STATE_LEN + 34 * (LOCK_PLANE + 1))
    return sorted(own)


def tensors(model: TwoTower) -> list[tuple[str, torch.Tensor]]:
    """The file's tensors in order: the public tower's (no oracle critic), the two masks, then
    the hand tower's and what the public tower hands over, under `pair.`.

    `pair.keep` is 1 for an input the public tower reads: every input but the widest hand side
    and the other seats' drawn-tile marks (the fit's rows have those zeroed). `pair.reads` is 1
    for each feature plane and feature scalar the hand tower reads, then 1 for the lock."""
    state = model.state_dict()
    body = [
        (n[4:], p)
        for n, p in state.items()
        if n.startswith("pub.") and not n.startswith("pub.oracle")
    ]
    keep = torch.ones(ss.INPUT_LEN)
    keep[torch.from_numpy(hidden_inputs())] = 0.0
    keep[torch.from_numpy(ss.MARKS)] = 0.0
    reads = torch.zeros(PLANES + SCALARS + 1)
    for p in model.hp:
        reads[p] = 1.0
    for s in model.hs:
        reads[PLANES + s] = 1.0
    reads[-1] = float(model.lock)
    pair = [
        (f"pair.{n}", p) for n, p in state.items() if not n.startswith("pub.") and n != "hidden"
    ]
    return [*body, ("pair.keep", keep), ("pair.reads", reads), *pair]


def export(model: TwoTower, path: str | Path) -> int:
    """Writes the pair `model` to `path`; returns the file's size in bytes."""
    if model.split == "static" or model.mix is not None:
        raise ValueError("the lab's Rust code reads the unsplit pair and the one split by suit")
    cfg = model.pub.cfg
    hp = {
        "channels": cfg.channels,
        "blocks": cfg.blocks,
        "kernel": cfg.kernel,
        "honour_hidden": cfg.honour_hidden,
        "merge": cfg.merge,
        "value_hidden": cfg.value_hidden,
        "passed": 1,
        "history": 1,
        "hand_channels": model.ch,
        "hand_hidden": model.hh,
        "hand_blocks": model.nb,
    }
    if model.split == "suit":
        hp["hand_split"] = 1
    inputs = [
        ("features", 0, STATE_LEN),
        ("passed", STATE_LEN, cnn.PASSED_LEN),
        ("history", cnn.input_len(True), cnn.HISTORY_LEN),
    ]
    out = bytearray(b"MJNN" + struct.pack("<I", 3))
    out += cnn._slices(inputs)
    out += cnn._slices([("policy", 0, cnn.NUM_ACTIONS)])
    out += cnn._name(ARCH)
    out += struct.pack("<I", len(hp))
    for k, v in hp.items():
        out += cnn._name(k) + struct.pack("<I", v)
    parts = tensors(model)
    out += struct.pack("<I", len(parts))
    for n, t in parts:
        out += cnn._tensor(n, t, False)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return len(out)


def load(out: Path, tag: str) -> TwoTower:
    """A fitted pair: `<tag>-result.json` names its sizes, `<tag>.pt` holds its weights."""
    cfg = json.loads((out / f"{tag}-result.json").read_text(encoding="utf-8"))["config"]
    model = TwoTower(argparse.Namespace(**cfg))
    model.load_state_dict(torch.load(out / f"{tag}.pt", map_location="cpu", weights_only=True))
    return model.eval()


def blind(x: torch.Tensor) -> torch.Tensor:
    """`x` with the other seats' drawn-tile marks zeroed, as the fit reads its rows."""
    out = x.clone()
    out[:, torch.from_numpy(ss.MARKS)] = 0.0
    return out


def rust_scores(path: str | Path, x: torch.Tensor) -> torch.Tensor:
    """The file's scores in Rust (`mahjong._core.pair_forward`) for the input rows `x`."""
    from mahjong._core import pair_forward

    raw, (_, width) = pair_forward(str(path), x.numpy().astype("<f4").tobytes())
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(len(x), width).copy())


def rust_check(path: str | Path, model: TwoTower, x: torch.Tensor) -> dict[str, Any]:
    """The file in Rust against PyTorch on the rows `x`, marks as stored: the largest gap of a
    score, and whether the file gives the same bits with the marks zeroed (it reads none)."""
    with torch.no_grad():
        want = model(blind(x))
    got = rust_scores(path, x)
    return {
        "rows": len(x),
        "max_gap": float((got - want).abs().max()),
        "spread": float(want.std()),
        "marks_change_nothing": bool(torch.equal(got, rust_scores(path, blind(x)))),
    }


def export_fit(out: Path, tag: str, path: Path, rows: int = 2000) -> None:
    """Writes the fitted pair `tag` to `path` and checks the file on stored practice rows; what
    the check found goes beside the file (`<name>-check.json`)."""
    model = load(out, tag)
    size = export(model, path)
    first = sorted((out / "data").glob("chunk-*.npz"))[0]
    with np.load(first) as z:
        data = ss.Rows({k: z[k] for k in z.files}, torch.device("cpu"))
    ix = torch.arange(min(rows, data.n))
    x = data.x(ix, blind=False)
    res = rust_check(path, model, x)
    with torch.no_grad():
        kl, _ = ss.kl_terms(model(blind(x)), data.logits[ix], data.legal[ix])
    kl_rust, _ = ss.kl_terms(rust_scores(path, x), data.logits[ix], data.legal[ix])
    res.update(
        tag=tag,
        file=path.name,
        bytes=size,
        hand_side=model.hand_side(),
        kl_torch=round(float(kl.mean()), 5),
        kl_rust=round(float(kl_rust.mean()), 5),
    )
    print(json.dumps(res))
    if res["max_gap"] > 1e-3 or not res["marks_change_nothing"]:
        raise SystemExit("the file's scores in Rust are not PyTorch's")
    check = path.with_name(f"{path.stem}-check.json")
    check.write_text(json.dumps(res, indent=1), encoding="utf-8")


def tiny(features: str = "all", seed: int = 0, split: str = "none") -> TwoTower:
    """A small pair with random weights, for tests."""
    torch.manual_seed(seed)
    raw = features == "raw"
    a = argparse.Namespace(
        features=features,
        hand_channels=4 if raw else 5,
        hand_hidden=6 if raw else 7,
        hand_blocks=1 if raw and split == "none" else 2,
        pub_channels=6,
        pub_blocks=1 if raw else 2,
        pub_hidden=8,
        split=split,
    )
    model = TwoTower(a).eval()
    with torch.no_grad():
        # Larger than the start values, so that a wrong wire shows in the scores.
        for lin in (model.to_y, model.to_g):
            nn.init.normal_(lin.weight, std=0.3)
        for blk in model.blocks:
            nn.init.normal_(blk.conv2.weight, std=0.3)
    return model


def made_up_rows(n: int, own: list[int], rng: np.random.Generator) -> np.ndarray:
    """`n` sparse input rows: inputs anywhere, some marks and some of the hand tower's own."""
    x = np.zeros((n, ss.INPUT_LEN), dtype=np.float32)
    for r in range(n):
        idx = np.unique(
            np.concatenate(
                [
                    rng.choice(ss.INPUT_LEN, size=240, replace=False),
                    rng.choice(ss.MARKS, size=24),
                    rng.choice(np.array(own), size=60),
                ]
            )
        )
        x[r, idx] = np.where(rng.random(len(idx)) < 0.8, 1.0, rng.random(len(idx)))
    return x


def fixture(out: Path, rows: int = 4, seed: int = 0) -> None:
    """Three small pairs with random weights (`all` and `raw` hand inputs, and a `raw` one split
    by suit) and PyTorch's scores for `rows` made-up input rows each."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pairs = {}
    for kind in ("all", "raw", "suit"):
        model = tiny("raw", seed, split="suit") if kind == "suit" else tiny(kind, seed)
        name = f"pair-tiny-{kind}.mjnn"
        export(model, out / name)
        own = own_inputs(model)
        x = made_up_rows(rows, own, rng)
        with torch.no_grad():
            scores = model(blind(torch.from_numpy(x)))
        recs = []
        for r in range(rows):
            idx = np.nonzero(x[r])[0]
            recs.append(
                {
                    "idx": idx.tolist(),
                    "val": [float(v) for v in x[r, idx]],
                    "scores": [float(v) for v in scores[r]],
                }
            )
        side = model.hand_side()
        pairs[kind] = {
            "file": name,
            "hand": own,
            "work": side["macs"],
            "rows": recs,
        }
        if kind == "suit":
            # What one suit's work costs, and what every guessed hand pays after it.
            pairs[kind].update(suit=side["suit"], join=side["join"])
    data = {"marks": ss.MARKS.tolist(), "hidden": hidden_inputs().tolist(), "pairs": pairs}
    (out / "pair-tiny.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"written {out}: three pair-tiny-<kind>.mjnn files and pair-tiny.json")


def main() -> None:
    if "--selftest" in sys.argv:
        selftest()
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fixture", type=Path, help="write the Rust tests' data to this folder")
    ap.add_argument("--export", type=Path, help="write the fitted pair --tag to this file")
    ap.add_argument("--out")
    ap.add_argument("--tag")
    ap.add_argument("--features", choices=sorted(HAND_PLANES), default="all")
    ap.add_argument("--hand-channels", type=int, default=8)
    ap.add_argument("--hand-hidden", type=int, default=16)
    ap.add_argument("--hand-blocks", type=int, default=1)
    ap.add_argument("--split", choices=["none", "suit", "static"], default="none")
    ap.add_argument("--enc-channels", type=int, default=0, help="--split static: the encoder")
    ap.add_argument("--mix", type=int, default=0, help="1: a layer for each tile after the join")
    ap.add_argument("--pub-channels", type=int, default=96)
    ap.add_argument("--pub-blocks", type=int, default=4)
    ap.add_argument("--pub-hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rows", type=int, default=0, help="fit on the first rows only (a smoke test)")
    a = ap.parse_args()
    if a.fixture:
        fixture(a.fixture)
        return
    if not a.out or not a.tag:
        ap.error("--out and --tag are needed")
    if a.export:
        export_fit(Path(a.out), a.tag, a.export)
        return
    del a.fixture, a.export
    train(a)


if __name__ == "__main__":
    main()
