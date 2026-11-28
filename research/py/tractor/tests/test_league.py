"""Past checkpoints across the table (``train/league.py``)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from ..train.league import League
from ..train.loop import train
from .test_critic_warmup import FLAT, _cfg


def test_the_seating_puts_past_checkpoints_on_alternate_teams() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "past" / "checkpoints"
        train(_cfg(ck, FLAT))
        league = League([str(ck / "final.pt")] * 2, 0.5, "cpu")
        table = league.seating(8)
        # Half the hands, the first ones; then the learner alone.
        assert (table[4:] == 0).all()
        # Each checkpoint takes two hands in turn, once on each team.
        assert table[0].tolist() == [0, 1, 0, 1] and table[1].tolist() == [1, 0, 1, 0]
        assert table[2].tolist() == [0, 2, 0, 2] and table[3].tolist() == [2, 0, 2, 0]
        # Frozen: nothing of a past checkpoint can be trained.
        assert not any(p.requires_grad for n in league.nets for p in n.parameters())
        with pytest.raises(ValueError):
            League([], 0.5, "cpu")
        with pytest.raises(ValueError):
            League([str(ck / "final.pt")], 0.0, "cpu")


def test_a_league_run_trains_on_the_learners_rows_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "past" / "checkpoints"
        train(_cfg(ck, FLAT))
        past = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)
        ck2 = Path(tmp) / "league" / "checkpoints"
        summary = train(_cfg(ck2, FLAT, total_steps=3, hands_per_step=4, buffer_capacity=1024,
                             league={"paths": [str(ck / "final.pt")], "frac": 0.5}),
                        resume=ck / "final.pt")
        row = summary["final"]
        # Two of four hands have a past team across: the learner holds 2 of
        # their 4 seats, all 4 of the others' -- about 3/4 of the rows.
        assert 0.6 < row["ppo/league/learner_rows_frac"] < 0.9
        assert np.isfinite(row["ppo/league/reward_vs_past"])
        # The past checkpoint itself never moved.
        again = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)
        for k, v in past["model"].items():
            assert torch.equal(v, again["model"][k])
