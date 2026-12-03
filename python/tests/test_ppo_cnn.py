"""Task 17: the paired environment and a short PPO run of the CNN on the CPU."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mahjong._core import HkVecEnv
from mahjong.rl.cnn import ORACLE_LEN, STATE_LEN, CnnConfig, SuitCNN
from mahjong.rl.ppo_cnn import force_wins, load_init, main, set_priority, squash, stage_of

# PyTorch's OpenMP threads and the environments' rayon threads slow each other
# down badly on a shared CPU (see ppo_cnn.Trainer).
torch.set_num_threads(1)


def _arrays(env: HkVecEnv) -> tuple[np.ndarray, np.ndarray]:
    fb, _ob, mb, ids, _seats = env.observe()
    f = np.frombuffer(fb, dtype=np.float32).reshape(len(ids), STATE_LEN)
    m = np.frombuffer(mb, dtype=np.uint8).reshape(len(ids), 134)
    return f, m


Chooser = Callable[[HkVecEnv, np.ndarray, np.ndarray], Any]


def _play(env: HkVecEnv, choose: Chooser, hands: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    while len(out) < hands:
        f, m = _arrays(env)
        actions = choose(env, f, m)
        env.step([int(a) for a in actions])
        out.extend(env.finished(detail=True))
    return out


def test_paired_reward_is_zero_when_learner_and_baseline_agree() -> None:
    # The same network (greedy) plays the learner, the baseline and the other seats.
    torch.manual_seed(0)
    net = SuitCNN(CnnConfig(channels=16, blocks=1, honour_hidden=32, merge=32, value_hidden=16))

    def greedy(_env: HkVecEnv, f: np.ndarray, m: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            pi, _, _ = net(torch.from_numpy(f.copy()))
        a = pi.masked_fill(torch.from_numpy(m.copy()) == 0, -1e9).argmax(1).numpy()
        return force_wins(a, m)[0]

    res = _play(HkVecEnv(8, 5, paired=True, min_faan=0), greedy, 24)
    assert len(res) >= 24
    assert all(r["paired"] == 0 for r in res)
    assert all(r["deltas"] == r["baseline_deltas"] for r in res)

    # The other seats sample at random: while the two copies agree, each of their
    # moves is drawn once and played in both copies (common random numbers), so
    # the difference is still exactly zero.
    rng = np.random.default_rng(3)

    def mixed(env: HkVecEnv, f: np.ndarray, m: np.ndarray) -> np.ndarray:
        roles = np.frombuffer(env.observed_roles()[1], dtype=np.uint8)
        a = greedy(env, f, m)
        for k in np.flatnonzero(roles == 2):
            a[k] = rng.choice(np.flatnonzero(m[k]))
        return force_wins(a, m)[0]

    res = _play(HkVecEnv(8, 7, paired=True, min_faan=0), mixed, 24)
    assert all(r["paired"] == 0 for r in res)
    assert all(r["deltas"] == r["baseline_deltas"] for r in res)
    assert all(r["learner"] == r["env"] % 4 for r in res)

    # The same with Rust agents: `value` as the baseline and the opponents, and the
    # learner's moves taken from `value` too.
    env = HkVecEnv(8, 6, opponents="value", paired=True, baseline="value", min_faan=0)
    res = _play(env, lambda e, f, m: e.agent_actions("value"), 16)
    assert all(r["paired"] == 0 for r in res)

    # A random learner is not the baseline: the paired difference moves.
    rng = np.random.default_rng(0)
    env = HkVecEnv(8, 6, opponents="value", paired=True, baseline="value", min_faan=0)
    res = _play(env, lambda e, f, m: [rng.choice(np.flatnonzero(r)) for r in m], 16)
    assert any(r["paired"] != 0 for r in res)
    for r in res:
        seat = r["learner"]
        assert r["paired"] == r["deltas"][seat] - r["baseline_deltas"][seat]
        for _seat, cls, faan, _bits in r["wins"] + r["baseline_wins"]:
            assert 0 <= cls < 45 and faan >= 0


def test_unpaired_env_keeps_its_old_interface() -> None:
    env = HkVecEnv(4, 1)
    assert not env.paired and env.min_faan == 3
    env.set_min_faan(0)
    assert env.min_faan == 0
    f, m = _arrays(env)
    sides, roles = env.observed_roles()
    assert list(sides) == list(roles) == [0] * len(f)
    env.step([int(np.flatnonzero(r)[0]) for r in m])
    assert isinstance(env.finished(), list)


def test_critic_is_zero_sum_and_the_actor_ignores_the_oracle() -> None:
    torch.manual_seed(1)
    net = load_init(None)
    x = torch.rand(6, STATE_LEN)
    o1, o2 = torch.rand(6, ORACLE_LEN), torch.rand(6, ORACLE_LEN)
    with torch.no_grad():
        p1, t1, v1 = net(x, o1)
        p2, t2, v2 = net(x, o2)
    assert torch.allclose(v1.sum(1), torch.zeros(6), atol=1e-5)
    assert v1.shape == (6, 4)
    assert torch.equal(p1, p2) and torch.equal(t1, t2)
    assert not torch.allclose(v1, v2)


def test_helpers() -> None:
    assert squash([0.0])[0] == 0
    assert np.isclose(squash([8.0])[0], np.log(2)) and np.isclose(squash([-8.0])[0], -np.log(2))
    assert stage_of(0.1, True) == (0, 0)
    assert stage_of(0.3, True) == (1, 1)
    assert stage_of(0.5, True) == (2, 3)
    assert stage_of(0.1, False) == (2, 3)


def test_set_priority() -> None:
    import sys

    on_windows = sys.platform == "win32"
    try:
        assert set_priority("above_normal") is on_windows
    finally:
        assert set_priority("normal") is on_windows


def test_smoke_run_checkpoints_and_resume(tmp_path: Path) -> None:
    init = tmp_path / "init.pt"
    torch.manual_seed(2)
    SuitCNN().save(init)
    out = tmp_path / "run"
    common = ["--out", str(out), "--envs", "16", "--device", "cpu", "--hands-per-iter", "16"]
    # A 40-second run: passes all three curriculum stages, evaluates, checkpoints.
    main(
        ["--init", str(init), "--minutes", "0.67", *common]
        + ["--eval-minutes", "0.3", "--eval-walls", "1", "--ckpt-minutes", "0.25"]
    )
    state = json.loads((out / "state.json").read_text())
    log = json.loads((out / "log.json").read_text())
    n = state["iteration"]
    assert n >= 2 and len(log) == n
    assert (out / state["checkpoint"]).exists()
    assert state["stage"] == 2 and state["min_faan"] == 3
    assert {e["min_faan"] for e in log} >= {0, 3}
    assert any("eval" in e and "mean" in e["eval"]["vs_teacher"] for e in log)
    assert all(np.isfinite(e["policy_loss"]) and np.isfinite(e["value_loss"]) for e in log)
    assert (out / "final.mjnn").exists() and (out / "teacher.pt").exists()
    assert f"iteration {n}," in (out / "progress.txt").read_text()

    # A log ahead of the checkpoint (a crash after the last checkpoint) is cut back.
    (out / "log.json").write_text(json.dumps([*log, {**log[-1], "iter": n + 7}]))

    # --resume continues the iteration count from the newest checkpoint.
    main(
        ["--init", str(init), "--minutes", "5", "--resume", "--max-iterations", str(n + 1)] + common
    )
    state2 = json.loads((out / "state.json").read_text())
    log2 = json.loads((out / "log.json").read_text())
    assert state2["iteration"] == n + 1
    assert state2["hands"] > state["hands"]
    assert [e["iter"] for e in log2] == list(range(1, n + 2))


def test_unpaired_run_with_random_init(tmp_path: Path) -> None:
    out = tmp_path / "unpaired"
    main(
        ["--init", "none", "--minutes", "5", "--out", str(out), "--envs", "16"]
        + ["--device", "cpu", "--hands-per-iter", "4", "--no-paired-reward"]
        + ["--no-target-head", "--max-iterations", "2"]
    )
    state = json.loads((out / "state.json").read_text())
    assert state["iteration"] == 2 and state["anchor_weight"] == 0.0


def test_frozen_opponents_run(tmp_path: Path) -> None:
    """An exploiter run: the three other seats are a frozen Rust agent."""
    out = tmp_path / "exploiter"
    main(
        ["--init", "none", "--minutes", "5", "--out", str(out), "--envs", "16"]
        + ["--device", "cpu", "--hands-per-iter", "8", "--opponents", "value"]
        + ["--max-iterations", "2"]
    )
    log = json.loads((out / "log.json").read_text())
    assert len(log) == 2 and all(np.isfinite(e["policy_loss"]) for e in log)


def test_buffer_take_splits_finished_rows_and_keeps_the_rest() -> None:
    """Task 34m: the memory-lean take gives the rows a concatenate-then-mask take would."""
    from mahjong.rl.ppo_cnn import Buffer, Outcome

    buf = Buffer(3)
    rng = np.random.default_rng(0)
    all_x: list[np.ndarray] = []
    all_uid: list[np.ndarray] = []
    all_seat: list[np.ndarray] = []
    for _ in range(4):
        ids = np.array([0, 2, 1, 2], dtype=np.int64)
        x = rng.random((4, 5)).astype(np.float16)
        seat = rng.integers(0, 4, 4).astype(np.int64)
        all_x.append(x)
        all_seat.append(seat)
        all_uid.append(buf.uid[ids].copy())
        buf.add({"x": x.copy(), "seat": seat.copy()}, ids)
        if len(all_x) == 2:  # hand of env 2 ends half way: later rows get a new uid
            buf.finish(2, Outcome(np.array([5, -5, 0, 0]), 0.5, np.full(4, -1)))
    uid, x, seat = np.concatenate(all_uid), np.concatenate(all_x), np.concatenate(all_seat)
    done = np.isin(uid, list(buf.outcomes))
    out = buf.take(paired=True)
    assert out is not None
    assert np.array_equal(out["uid"], uid[done])
    assert np.array_equal(out["x"], x[done])
    assert np.array_equal(out["seat"], seat[done])
    assert out["reward"].shape == (int(done.sum()),)
    (rest,) = buf.chunks
    assert np.array_equal(rest["uid"], uid[~done])
    assert np.array_equal(rest["x"], x[~done])


def test_update_retries_after_out_of_memory_with_the_same_result(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Task 36c: one forced out-of-memory in the middle of an update; the retry (batch
    streamed from host memory) gives the losses and weights of the unfailed update."""
    import copy

    from mahjong.rl import ppo_cnn
    from mahjong.rl.ppo_cnn import PpoCnnConfig, Trainer

    init = tmp_path / "init.pt"
    torch.manual_seed(3)
    SuitCNN().save(init)
    cfg = PpoCnnConfig(
        out=tmp_path / "run", init=init, envs=8, device="cpu", hands_per_iter=8, batch=64, epochs=2
    )
    tr = Trainer(cfg)
    batch, _info = tr.collect()
    monkeypatch.setattr(ppo_cnn, "OOM_WAIT", 0.0)
    state = (
        copy.deepcopy(tr.net.state_dict()),
        copy.deepcopy(tr.opt.state_dict()),
        copy.deepcopy(tr.rng.bit_generator.state),
    )
    stats = copy.deepcopy(tr.stats)

    clean = tr.update(batch)
    clean_w = copy.deepcopy(tr.net.state_dict())

    tr.net.load_state_dict(state[0])
    tr.opt.load_state_dict(state[1])
    tr.rng.bit_generator.state = state[2]
    tr.stats = stats
    calls = {"n": 0}
    real = tr.net.forward_all

    def flaky(*a: Any, **k: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 3:  # the third minibatch of the first attempt
            raise RuntimeError("CUDA error: out of memory")
        return real(*a, **k)

    monkeypatch.setattr(tr.net, "forward_all", flaky)
    retried = tr.update(batch)
    assert calls["n"] > 3  # it failed once, then ran again from the start
    for k in ("policy_loss", "value_loss", "entropy", "distance"):
        assert retried[k] == clean[k], k
    for k, v in clean_w.items():
        assert torch.equal(tr.net.state_dict()[k], v), k

    # Other errors are not swallowed.
    def broken(*a: Any, **k: Any) -> Any:
        raise RuntimeError("something else")

    monkeypatch.setattr(tr.net, "forward_all", broken)
    try:
        tr.update(batch)
    except RuntimeError as err:
        assert "something else" in str(err)
    else:
        raise AssertionError("the error was swallowed")
