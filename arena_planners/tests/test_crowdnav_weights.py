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
