"""The flat and card critics valued as their mean (``nn.model.BlendCritic``)."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from ..nn.arch import ARCHES
from ..nn.features import PLANE_TRICK
from ..nn.model import (
    NUM_REL_SEATS,
    ActorCritic,
    BlendCritic,
    ModelConfig,
    analytic_flops,
    blend_card_config,
    dummy_batch,
)
from ..train.critic_warmup import add_card_critic, saved_critic_kind
from ..train.loop import train
from ..train.ppo import PPOConfig, PPOLearner, set_lrs
from .test_critic_warmup import FLAT, _cfg

BLEND = replace(FLAT, critic_kind="blend")


def test_the_blend_is_the_mean_of_its_two_critics() -> None:
    torch.manual_seed(0)
    net = ActorCritic(BLEND).eval()
    assert isinstance(net.critic, BlendCritic)
    assert net.critic.cards.cfg.critic_d == 128 and net.critic.flat.cfg.critic_d == FLAT.critic_d
    obs, priv = dummy_batch(BLEND, batch=5, history_len=12, seed=3)
    with torch.no_grad():
        _out, value = net(obs, priv)
        _out, both = net(obs, priv, parts=True)
    assert value.shape == (5,) and both.shape == (5, 2)
    assert torch.allclose(value, both.mean(dim=1))
    # Card mode's rollout forward and search's direct call read the mean too.
    with torch.no_grad():
        enc = net.actor(obs).history_enc
        direct = net.critic(enc, obs.history_len, priv, context=obs.context, cards=obs.cards,
                            trick=obs.planes[:, PLANE_TRICK: PLANE_TRICK + NUM_REL_SEATS])
    assert torch.allclose(direct, value, atol=1e-6)
    # The flat half is the legacy GELU design.
    with pytest.raises(ValueError):
        replace(BLEND, ffn="swiglu")


def test_the_v5_blend_preset_and_its_flops() -> None:
    model = ModelConfig(**ARCHES["v5-blend"]["model"])
    v5 = ModelConfig(**ARCHES["v5"]["model"])
    assert model.critic_kind == "blend"
    a, b = ActorCritic(model), ActorCritic(v5)
    # v5's actor and flat critic to the parameter, the card critic beside.
    assert [p.shape for p in a.actor.parameters()] == [p.shape for p in b.actor.parameters()]
    assert [p.shape for p in a.critic.flat.parameters()] == [p.shape for p in b.critic.parameters()]
    blend = analytic_flops(model, 8, 12, 40)["critic"]
    flat = analytic_flops(v5, 8, 12, 40)["critic"]
    cards = analytic_flops(blend_card_config(v5), 8, 12, 40)["critic"]
    assert blend == flat + cards


def test_the_card_critic_takes_its_own_learning_rate() -> None:
    net = ActorCritic(BLEND)
    learner = PPOLearner(net, PPOConfig(lr=1e-4, critic2_lr=3e-5, bf16=False), "cpu")
    first, second = learner.opt.param_groups
    assert second["critic2"] and second["lr"] == 3e-5 and first["lr"] == 1e-4
    assert {id(p) for p in second["params"]} == {id(p) for p in net.critic.cards.parameters()}
    for g in learner.opt.param_groups:
        g["lr"] = 1.0
    set_lrs(learner.opt, learner.cfg)
    assert [g["lr"] for g in learner.opt.param_groups] == [1e-4, 3e-5]
    # Unset, one group at the run's rate, as before.
    assert len(PPOLearner(net, PPOConfig(bf16=False), "cpu").opt.param_groups) == 1


def test_each_critic_is_fitted_to_the_target_on_its_own() -> None:
    torch.manual_seed(1)
    net = ActorCritic(BLEND)
    learner = PPOLearner(net, PPOConfig(bf16=False, check_actions=False), "cpu")
    obs, priv = dummy_batch(BLEND, batch=6, history_len=10, seed=4)
    n = 6
    batch = {
        "action": torch.zeros(n, dtype=torch.int64),
        "logp": torch.full((n,), -1.0),
        "advantage": torch.randn(n),
        "ret": torch.randn(n),
        "reward_level": torch.zeros(n),
        "done": torch.zeros(n, dtype=torch.bool),
    }
    _loss, parts = learner.losses(obs, priv, batch, check=False)
    with torch.no_grad():
        _out, both = net(obs, priv, parts=True)
    expected = 0.5 * (F.mse_loss(both[:, 0], batch["ret"]) + F.mse_loss(both[:, 1], batch["ret"]))
    assert torch.allclose(parts["value_loss"].detach(), expected, atol=1e-5)
    # Not the mean's error: the two would differ unless the critics agreed.
    assert not torch.allclose(expected, F.mse_loss(both.mean(1), batch["ret"]))


def test_a_flat_checkpoint_loads_whole_into_a_blend() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "flat" / "checkpoints"
        train(_cfg(ck, FLAT))
        blob = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)
        torch.manual_seed(5)
        net = ActorCritic(BLEND)
        cards_init = {k: v.clone() for k, v in net.critic.cards.state_dict().items()}
        learner = PPOLearner(net, PPOConfig(lr=1e-4, critic2_lr=3e-5, bf16=False), "cpu")
        assert add_card_critic(blob, net, learner) == 2
        saved = blob["model"]
        for k, v in net.actor.state_dict().items():
            assert torch.equal(v, saved["actor." + k])
        for k, v in net.critic.flat.state_dict().items():
            assert torch.equal(v, saved["critic." + k])
        for k, v in net.critic.cards.state_dict().items():
            assert torch.equal(v, cards_init[k])
        # The actor's and flat critic's Adam moments came with them, in order.
        old = blob["optimizer"]["state"]
        lead = [p for p in net.parameters() if p.requires_grad][: len(blob["optimizer"]["param_groups"][0]["params"])]
        for i, p in enumerate(lead):
            if i in old:
                assert torch.equal(learner.opt.state[p]["exp_avg"], old[i]["exp_avg"])
        assert all(p not in learner.opt.state for p in net.critic.cards.parameters())
        assert [g["lr"] for g in learner.opt.param_groups] == [1e-4, 3e-5]


def test_a_blend_resume_warms_up_the_card_critic_alone_then_trains() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "flat" / "checkpoints"
        train(_cfg(ck, FLAT))
        before = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)

        # Warm-up only (no learner step): the flat critic must not move.
        ck_w = Path(tmp) / "warm" / "checkpoints"
        train(_cfg(ck_w, BLEND, total_steps=2,
                   ppo={"epochs": 1, "minibatch": 32, "bf16": False, "critic2_lr": 3e-5},
                   critic_warmup={"rounds": 2, "minibatch": 64, "lr": 3e-5}),
              resume=ck / "final.pt")
        warm = torch.load(ck_w / "final.pt", map_location="cpu", weights_only=False)
        assert saved_critic_kind(warm) == "blend"
        for k, v in before["model"].items():
            key = "critic.flat." + k[len("critic."):] if k.startswith("critic.") else k
            assert torch.equal(v, warm["model"][key]), key

        ck2 = Path(tmp) / "blend" / "checkpoints"
        summary = train(_cfg(ck2, BLEND, total_steps=3,
                             ppo={"epochs": 1, "minibatch": 32, "bf16": False, "critic2_lr": 3e-5},
                             critic_warmup={"rounds": 2, "minibatch": 64, "lr": 3e-5}),
                        resume=ck / "final.pt")
        assert summary["steps"] == 1 and summary["final"]["warmup/rounds"] == 2.0
        after = torch.load(ck2 / "final.pt", map_location="cpu", weights_only=False)
        assert after["step"] == 3 and len(after["optimizer"]["param_groups"]) == 2

        # Resuming the blend is an ordinary resume: no swap, no warm-up.
        summary = train(_cfg(Path(tmp) / "again" / "checkpoints", BLEND, total_steps=4,
                             ppo={"epochs": 1, "minibatch": 32, "bf16": False, "critic2_lr": 3e-5},
                             critic_warmup={"rounds": 2, "minibatch": 64}),
                        resume=ck2 / "final.pt")
        assert summary["steps"] == 1 and "warmup/rounds" not in summary["final"]
