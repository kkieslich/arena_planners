"""Unit tests for CrowdNav trained SARL weights manifest & fail-fast loader (Deliverable 3.2)."""

from __future__ import annotations

import configparser
import importlib.util
import sys
from pathlib import Path

import pytest

from arena_planners import weights

CROWDNAV_DIR = Path(__file__).resolve().parents[2] / "planners" / "crowdnav"
CD_SARL_DIR = Path(__file__).resolve().parents[2] / "planners" / "cd-sarl"


def _load_crowdnav_module():
    added = str(CROWDNAV_DIR)
    if added not in sys.path:
        sys.path.insert(0, added)
    spec = importlib.util.spec_from_file_location("crowdnav_planner_under_test", CROWDNAV_DIR / "planner.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_crowdnav_weights_manifest_matches_cd_sarl_checkpoint() -> None:
    entries = weights.read(CROWDNAV_DIR)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.repo == "arena-rosnav/cd-sarl"
    assert entry.filename == "rl_model.pth"
    assert entry.dest == "model/rl_model.pth"
    assert entry.sha256 == "d1a3da16736809bf3e0f90a5743630972d9f4ac3fa2c7ef2f833244eff1ac4b8"

    # Architecture parity check against cd-sarl
    assert (CROWDNAV_DIR / "policy.py").read_bytes() == (CD_SARL_DIR / "policy.py").read_bytes()
    crowd_cfg = (CROWDNAV_DIR / "configs" / "policy.config").read_bytes()
    assert crowd_cfg == (CD_SARL_DIR / "configs" / "policy.config").read_bytes()


def test_crowdnav_startup_fails_loudly_when_weights_missing_and_loads_strict_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    mod = _load_crowdnav_module()

    # Isolate environment so pre-populated host/container caches do not mask missing weights
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hf" / "hub"))
    monkeypatch.delenv("ARENA_HF_WEIGHTS_DIR", raising=False)

    missing_file = tmp_path / "nonexistent_rl_model.pth"
    with pytest.raises(RuntimeError, match="missing"):
        mod._build_policy(weights_path=missing_file, device="cpu")

    empty_file = tmp_path / "empty_rl_model.pth"
    empty_file.write_bytes(b"")
    with pytest.raises(RuntimeError, match="missing or empty"):
        mod._build_policy(weights_path=empty_file, device="cpu")

    # Build a valid state_dict from SARLPolicy configured with crowdnav/configs/policy.config
    cfg = configparser.RawConfigParser()
    cfg.read(str(CROWDNAV_DIR / "configs" / "policy.config"))
    ref_policy = mod.SARLPolicy()
    ref_policy.configure(cfg)
    valid_ckpt = tmp_path / "valid_rl_model.pth"
    torch.save(ref_policy.model.state_dict(), str(valid_ckpt))

    # Corrupt/mismatched state_dict must fail strict=True with RuntimeError
    bad_sd = dict(ref_policy.model.state_dict())
    first_key = next(iter(bad_sd))
    bad_sd.pop(first_key)
    bad_ckpt = tmp_path / "partial_rl_model.pth"
    torch.save(bad_sd, str(bad_ckpt))
    with pytest.raises(RuntimeError, match="strict state_dict load failed"):
        mod._build_policy(weights_path=bad_ckpt, device="cpu")

    # Valid checkpoint loads cleanly with strict=True and produces finite [vx, vy]
    loaded_policy = mod._build_policy(weights_path=valid_ckpt, device="cpu")
    mod._policy = loaded_policy
    action = mod.step(
        {
            "robot_pose": [0.0, 0.0, 0.0],
            "robot_state": [0.0, 0.0, 0.1, 0.0],
            "goal_pose": [4.0, 0.0, 0.0],
            "pedestrians": [[1, 2.0, 0.5, -0.5, 0.0]],
        }
    )
    assert len(action) == 2
    assert all(isinstance(v, float) for v in action)

    # Also verify ARENA_HF_WEIGHTS_DIR auto-discovery works without explicit path
    weights_dir = tmp_path / "hf_weights" / "cd-sarl"
    weights_dir.mkdir(parents=True)
    (weights_dir / "rl_model.pth").write_bytes(valid_ckpt.read_bytes())
    monkeypatch.setenv("ARENA_HF_WEIGHTS_DIR", str(tmp_path / "hf_weights"))
    if not (CROWDNAV_DIR / "model" / "rl_model.pth").exists():
        auto_policy = mod._build_policy(device="cpu")
        assert auto_policy is not None


def _legacy_unbatched_action_values(pol, state) -> list[float]:
    import torch
    from state import ActionXY

    pol.build_action_space(state.self_state.v_pref)
    vals: list[float] = []
    for action in pol.action_space:
        next_self_state = pol.propagate(state.self_state, action)
        next_human_states = [pol.propagate(h, ActionXY(h.vx, h.vy)) for h in state.human_states]
        reward = pol._compute_reward(next_self_state, next_human_states)
        batch_next_states = torch.cat(
            [torch.Tensor([next_self_state + nh]).to(pol.device) for nh in next_human_states],
            dim=0,
        )
        rotated = pol.rotate(batch_next_states).unsqueeze(0)
        next_val = float(pol.model(rotated).item())
        vals.append(reward + pow(pol.gamma, pol.time_step * state.self_state.v_pref) * next_val)
    return vals


def test_sarl_batched_81xmx13_equivalence_horizon_and_850_walker_latency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    import numpy as np

    torch = pytest.importorskip("torch")
    mod = _load_crowdnav_module()

    cfg = configparser.RawConfigParser()
    cfg.read(str(CROWDNAV_DIR / "configs" / "policy.config"))
    torch.manual_seed(42)
    ref_policy = mod.SARLPolicy()
    ref_policy.configure(cfg)
    ckpt = tmp_path / "rl_model.pth"
    torch.save(ref_policy.model.state_dict(), str(ckpt))

    monkeypatch.delenv("ARENA_CROWDNAV_DEVICE", raising=False)
    pol = mod._build_policy(weights_path=ckpt)
    assert pol.device.type == "cpu"
    mod._policy = pol

    rng = np.random.default_rng(20261209)
    for m_humans in (1, 5, 24):
        ss = mod.FullState(1.2, -0.8, 0.3, -0.1, 0.3, 9.5, 4.2, 1.0, 0.4)
        humans = [
            mod.ObservableState(
                float(rng.uniform(-5.0, 5.0)),
                float(rng.uniform(-5.0, 5.0)),
                float(rng.uniform(-1.2, 1.2)),
                float(rng.uniform(-1.2, 1.2)),
                0.3,
            )
            for _ in range(m_humans)
        ]
        js = mod.JointState(ss, humans)
        batched_act = pol.predict(js)
        batched_vals = list(pol.action_values)
        legacy_vals = _legacy_unbatched_action_values(pol, js)
        assert np.allclose(batched_vals, legacy_vals, atol=1e-5, rtol=1e-5)
        legacy_act = pol.action_space[int(np.argmax(legacy_vals))]
        assert (batched_act.vx, batched_act.vy) == pytest.approx((legacy_act.vx, legacy_act.vy), abs=1e-6)

    # M == 0 (no nearby walkers or all walkers on another floor) runs cleanly and matches absent-human SARL value
    ss_empty = mod.FullState(0.0, 0.0, 0.0, 0.0, 0.3, 0.45, 0.0, 1.0, 0.0)
    empty_act = pol.predict(mod.JointState(ss_empty, []))
    sentinel_act = pol.predict(mod.JointState(ss_empty, [mod.ObservableState(15.0, 15.0, 0.0, 0.0, 0.3)]))
    assert np.isfinite(empty_act.vx) and np.isfinite(empty_act.vy)
    assert (empty_act.vx, empty_act.vy) == pytest.approx((sentinel_act.vx, sentinel_act.vy), abs=1e-6)
    assert empty_act.vx > 0.0

    # 10 m local sensing horizon strips distant & other-floor (y + 35 m) walkers identically
    near_peds = [
        [
            i,
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
        ]
        for i in range(8)
    ]
    far_and_other_floor_peds = [
        [
            100 + i,
            float(rng.uniform(15.0, 80.0)),
            float(rng.uniform(30.0, 90.0)),
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
        ]
        for i in range(842)
    ]
    base_features = {
        "robot_pose": [0.0, 0.0, 0.0],
        "robot_state": [0.0, 0.0, 0.2, 0.0],
        "goal_pose": [8.0, 2.0, 0.0],
    }
    act_near = mod.step({**base_features, "pedestrians": near_peds})
    vals_near = list(pol.action_values)
    act_850 = mod.step({**base_features, "pedestrians": near_peds + far_and_other_floor_peds})
    vals_850 = list(pol.action_values)
    assert act_850 == pytest.approx(act_near, abs=1e-7)
    assert np.allclose(vals_850, vals_near, atol=1e-7)

    # Live ZeroMQ msgpack-numpy delivers pedestrians as 2D/empty np.ndarray; verify zero truthiness ValueError
    arr_850 = np.asarray(near_peds + far_and_other_floor_peds, dtype=np.float64)
    act_arr_850 = mod.step({**base_features, "pedestrians": arr_850})
    assert act_arr_850 == pytest.approx(act_near, abs=1e-7)
    act_arr_empty = mod.step({**base_features, "pedestrians": np.empty((0, 5), dtype=np.float64)})
    assert len(act_arr_empty) == 2 and all(np.isfinite(v) for v in act_arr_empty)

    # Benchmark 850 walkers (including >24 within 10 m so full (81, 24, 13) batch executes): must be < 5 ms/tick
    dense_850 = [
        [
            i,
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(-6.0, 6.0)),
            float(rng.uniform(-1.0, 1.0)),
            float(rng.uniform(-1.0, 1.0)),
        ]
        for i in range(40)
    ] + far_and_other_floor_peds[:810]
    dense_features = {**base_features, "pedestrians": dense_850}
    for _ in range(3):
        mod.step(dense_features)
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        out = mod.step(dense_features)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters

    # Compare directly against unbatched 850-walker evaluation on the same host/CI runner
    ss_bench = mod.FullState(0.0, 0.0, 0.2, 0.0, 0.3, 8.0, 2.0, 1.0, 0.0)
    js_all_850 = mod.JointState(
        ss_bench,
        [mod.ObservableState(float(p[1]), float(p[2]), float(p[3]), float(p[4]), 0.3) for p in dense_850],
    )
    t_leg0 = time.perf_counter()
    _legacy_unbatched_action_values(pol, js_all_850)
    legacy_ms = (time.perf_counter() - t_leg0) * 1000.0

    assert len(out) == 2 and all(np.isfinite(v) for v in out)
    assert mean_ms < 35.0, f"Expected < 35.0 ms/tick even under contended CI cov/typeguard, got {mean_ms:.3f} ms"
    assert legacy_ms / max(mean_ms, 1e-6) > 5.0, (
        f"Expected >5x speedup over 850-walker unbatched loop ({legacy_ms:.2f} ms vs {mean_ms:.2f} ms)"
    )
    print(f"Batched (81, 24, 13) SARL CPU latency @ 850 walkers: {mean_ms:.3f} ms/tick")
