"""Card-critic warm-ups side by side (``train/warmup_arms.py``)."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from .. import cluster
from ..train.loop import train
from ..train.warmup_arms import DEFAULT_ARMS, compare, consistency, parse_arm, parse_blend
from .test_critic_warmup import CARDS, FLAT, _cfg


def _checkpoint(tmp: str, model) -> dict:
    ck = Path(tmp) / "run" / "checkpoints"
    train(_cfg(ck, model))
    return torch.load(ck / "final.pt", map_location="cpu", weights_only=False)


def test_arms_parse_with_the_runs_settings_by_default() -> None:
    a = parse_arm("cards")
    assert (a.kind, a.lr, a.lam, a.wd) == ("cards", 3e-4, 0.95, 0.0)
    assert parse_arm("v5").lr == 0.0  # the trained critic is frozen unless told otherwise
    b = parse_arm("cards/lr=1e-4/lam=1/wd=0.01")
    assert (b.lr, b.lam, b.wd) == (1e-4, 1.0, 0.01)
    for bad in ("critic", "cards/lr", "cards/beta=2", "cards/lam=1.5"):
        with pytest.raises(ValueError):
            parse_arm(bad)
    for spec in DEFAULT_ARMS:
        parse_arm(spec)


def test_arms_see_the_same_rounds_and_a_frozen_arm_does_not_move() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        blob = _checkpoint(tmp, FLAT)
        torch.manual_seed(0)
        out = compare(blob, torch.device("cpu"), arms=("v5", "cards", "cards/lam=1", "v5/lr=1e-3"),
                      rounds=2, hands=2, minibatch=32, workers=1, forwards="eager",
                      out=str(Path(tmp) / "o.json"), log=lambda s: None)
        rounds = out["per_round"]
        assert all(len(r["ev_mc"]) == 2 and len(r["ev_own"]) == 2 for r in rounds.values())
        # A frozen critic's first scores are a trained copy's: they start equal.
        assert rounds["v5"]["ev_mc"][0] == rounds["v5/lr=1e-3"]["ev_mc"][0]
        # A lambda-1 target is the Monte-Carlo return itself.
        assert rounds["cards/lam=1"]["ev_mc"] == rounds["cards/lam=1"]["ev_own"]
        assert np.isnan(rounds["v5"]["loss"]).all() and np.isfinite(rounds["cards"]["loss"]).all()
        assert set(out["summary"]) == set(rounds) and Path(tmp, "o.json").exists()


def test_teacher_replay_and_blend() -> None:
    assert parse_arm("cards/lr=1e-4/teach=40").teach == 40
    with pytest.raises(ValueError):
        parse_arm("v5/teach=3")  # v5 is the teacher
    with pytest.raises(ValueError):
        parse_blend("v5+nope", ["v5", "cards"])
    with tempfile.TemporaryDirectory() as tmp:
        blob = _checkpoint(tmp, FLAT)
        torch.manual_seed(0)
        out = compare(blob, torch.device("cpu"), arms=("v5", "cards", "cards/teach=2"),
                      blends=("v5+cards",), replay=2, rounds=3, hands=2, minibatch=32,
                      workers=1, forwards="eager", log=lambda s: None)
        rounds = out["per_round"]
        assert out["arms"] == ["v5", "cards", "cards/teach=2", "v5+cards"]
        assert all(len(r["ev_mc"]) == 3 for r in rounds.values())
        # Fresh arms start from the same weights: their first scores agree.
        assert rounds["cards"]["ev_mc"][0] == rounds["cards/teach=2"]["ev_mc"][0]
        assert np.isfinite(rounds["cards/teach=2"]["loss"]).all()
        assert np.isnan(rounds["v5+cards"]["loss"]).all()


def test_rollout_values_match_the_fitting_path_in_eager_mode() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        blob = _checkpoint(tmp, CARDS)
        got = consistency(blob, torch.device("cpu"), hands=2, workers=1, forwards="eager",
                          log=lambda s: None)
        assert got["rows"] > 0 and got["max_abs_diff"] < 1e-4


def test_warmup_arms_flags() -> None:
    ap = argparse.ArgumentParser()
    cluster._warmup_arms_parser(ap.add_subparsers(dest="cmd"))
    a = ap.parse_args(["warmup-arms", "--checkpoint", "c.pt", "--out", "o.json"])
    assert a.arms == list(DEFAULT_ARMS) and a.rounds == 160 and a.forwards == "compiled"
    assert a.consistency_checkpoint == ""
    b = ap.parse_args(["warmup-arms", "--checkpoint", "c.pt", "--out", "o.json",
                       "--arms", "v5", "cards/lr=1e-4"])
    assert b.arms == ["v5", "cards/lr=1e-4"]
