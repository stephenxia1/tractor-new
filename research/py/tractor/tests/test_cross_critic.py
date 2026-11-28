"""The flat critic with a card cross-attention branch (``nn.model.CrossCritic``)."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from ..nn.arch import ARCHES
from ..nn.features import PLANE_TRICK
from ..nn.model import (
    NUM_REL_SEATS,
    ActorCritic,
    CrossCritic,
    ModelConfig,
    analytic_flops,
    card_branch,
    dummy_batch,
)
from ..train.critic_warmup import add_card_critic, saved_critic_kind
from ..train.loop import train
from ..train.ppo import PPOConfig, PPOLearner
from .test_critic_warmup import FLAT, _cfg

XATTN = replace(FLAT, critic_kind="xattn")


def _value(net: ActorCritic, obs, priv, trick: bool = True) -> torch.Tensor:
    with torch.no_grad():
        enc = net.actor(obs).history_enc
        return net.critic(
            enc, obs.history_len, priv, context=obs.context, cards=obs.cards,
            trick=obs.planes[:, PLANE_TRICK: PLANE_TRICK + NUM_REL_SEATS] if trick else None)


def test_at_initialisation_it_is_the_flat_critic_exactly() -> None:
    torch.manual_seed(0)
    flat = ActorCritic(FLAT).eval()
    net = ActorCritic(XATTN).eval()
    assert isinstance(net.critic, CrossCritic) and card_branch(net.critic) is net.critic.cards
    # The flat critic's weights load as they are; only the branch is new.
    result = net.load_state_dict(flat.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert result.missing_keys and all(k.startswith("critic.cards.") for k in result.missing_keys)
    for history_len in (0, 12):
        obs, priv = dummy_batch(XATTN, batch=5, history_len=history_len, seed=3)
        for trick in (True, False):
            assert torch.equal(_value(net, obs, priv, trick), _value(flat, obs, priv, trick))
    # The forward through ActorCritic reads the same critic.
    obs, priv = dummy_batch(XATTN, batch=5, history_len=12, seed=3)
    with torch.no_grad():
        _out, value = net(obs, priv)
    assert torch.allclose(value, _value(flat, obs, priv), atol=1e-6)


def test_the_branch_reads_the_cards_once_its_projection_moves() -> None:
    torch.manual_seed(1)
    net = ActorCritic(XATTN).eval()
    obs, priv = dummy_batch(XATTN, batch=4, history_len=8, seed=5)
    before = _value(net, obs, priv)
    with torch.no_grad():
        net.critic.cards.out.weight.normal_(0, 0.5)
    after = _value(net, obs, priv)
    assert not torch.allclose(before, after)
    # The trick in progress is a card feature: changing it changes the value.
    with torch.no_grad():
        enc = net.actor(obs).history_enc
        none = net.critic(enc, obs.history_len, priv, context=obs.context, cards=obs.cards)
    assert not torch.allclose(none, after) or not bool(
        obs.planes[:, PLANE_TRICK: PLANE_TRICK + NUM_REL_SEATS].any())
    # One critic, one head: the value's gradient reaches the flat part and
    # the branch alike.
    net.train()
    out, value = net(obs, priv)
    value.sum().backward()
    assert net.critic.head[0].weight.grad.abs().sum() > 0
    assert net.critic.cards.card_in.weight.grad.abs().sum() > 0
    # Cards are required.
    with pytest.raises(ValueError):
        net.critic(out.history_enc, obs.history_len, priv, context=obs.context)


def test_the_branch_comes_last_and_takes_its_own_learning_rate() -> None:
    net = ActorCritic(XATTN)
    params = [p for p in net.parameters() if p.requires_grad]
    branch = list(net.critic.cards.parameters())
    assert params[-len(branch):] == branch
    names = [n for n, _ in net.named_parameters()]
    assert all(n.startswith("critic.cards.") for n in names[-len(branch):])
    learner = PPOLearner(net, PPOConfig(lr=1e-4, critic2_lr=3e-5, bf16=False), "cpu")
    first, second = learner.opt.param_groups
    assert second["critic2"] and second["lr"] == 3e-5 and first["lr"] == 1e-4
    assert {id(p) for p in second["params"]} == {id(p) for p in branch}


def test_the_presets_and_their_flops() -> None:
    two = ModelConfig(**ARCHES["v5-xattn"]["model"])
    one = ModelConfig(**ARCHES["v5-xattn1"]["model"])
    v5 = ModelConfig(**ARCHES["v5"]["model"])
    assert two.critic_kind == one.critic_kind == "xattn"
    assert (two.critic_cross_layers, one.critic_cross_layers) == (2, 1)
    a, b = ActorCritic(two), ActorCritic(v5)
    assert [p.shape for p in a.actor.parameters()] == [p.shape for p in b.actor.parameters()]
    # v5's flat critic to the parameter, the branch after it.
    flat_shapes = [p.shape for p in b.critic.parameters()]
    assert [p.shape for p in a.critic.parameters()][: len(flat_shapes)] == flat_shapes
    f2, f1, f0 = (analytic_flops(c, 8, 12, 40)["critic"] for c in (two, one, v5))
    assert f0 < f1 < f2
    # Each layer costs the same, and the branch is a small share of the critic.
    assert (f2 - f1) * 2 > f1 - f0 > f2 - f1
    with pytest.raises(ValueError):
        replace(two, ffn="swiglu")
    with pytest.raises(ValueError):
        replace(two, critic_cross_layers=0)


def test_a_flat_checkpoint_loads_whole_into_a_cross_critic() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "flat" / "checkpoints"
        train(_cfg(ck, FLAT))
        blob = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)
        torch.manual_seed(5)
        net = ActorCritic(XATTN)
        branch_init = {k: v.clone() for k, v in net.critic.cards.state_dict().items()}
        learner = PPOLearner(net, PPOConfig(lr=1e-4, critic2_lr=3e-5, bf16=False), "cpu")
        assert add_card_critic(blob, net, learner) == 2
        saved = blob["model"]
        for k, v in net.state_dict().items():
            if k.startswith("critic.cards."):
                assert torch.equal(v, branch_init[k[len("critic.cards."):]])
            else:
                assert torch.equal(v, saved[k]), k
        old = blob["optimizer"]["state"]
        lead = [p for p in net.parameters() if p.requires_grad][
            : len(blob["optimizer"]["param_groups"][0]["params"])]
        for i, p in enumerate(lead):
            if i in old:
                assert torch.equal(learner.opt.state[p]["exp_avg"], old[i]["exp_avg"])
        assert all(p not in learner.opt.state for p in net.critic.cards.parameters())
        assert [g["lr"] for g in learner.opt.param_groups] == [1e-4, 3e-5]
        # It values every position as the checkpoint's critic did.
        flat = ActorCritic(FLAT).eval()
        flat.load_state_dict(saved)
        net.eval()
        obs, priv = dummy_batch(XATTN, batch=4, history_len=6, seed=7)
        assert torch.allclose(_value(net, obs, priv), _value(flat, obs, priv), atol=1e-6)


def test_a_cross_resume_warms_up_the_branch_alone_then_trains() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "flat" / "checkpoints"
        train(_cfg(ck, FLAT))
        before = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)

        # Warm-up only (no learner step): nothing the checkpoint held moves.
        ck_w = Path(tmp) / "warm" / "checkpoints"
        ppo = {"epochs": 1, "minibatch": 32, "bf16": False, "critic2_lr": 3e-5}
        train(_cfg(ck_w, XATTN, total_steps=2, ppo=ppo,
                   critic_warmup={"rounds": 2, "minibatch": 64, "lr": 3e-5}),
              resume=ck / "final.pt")
        warm = torch.load(ck_w / "final.pt", map_location="cpu", weights_only=False)
        assert saved_critic_kind(warm) == "xattn"
        for k, v in before["model"].items():
            assert torch.equal(v, warm["model"][k]), k
        # ... and the branch did: its zero projection has been fitted.
        assert warm["model"]["critic.cards.out.weight"].abs().sum() > 0

        ck2 = Path(tmp) / "xattn" / "checkpoints"
        summary = train(_cfg(ck2, XATTN, total_steps=3, ppo=ppo,
                             critic_warmup={"rounds": 2, "minibatch": 64, "lr": 3e-5}),
                        resume=ck / "final.pt")
        assert summary["steps"] == 1 and summary["final"]["warmup/rounds"] == 2.0
        after = torch.load(ck2 / "final.pt", map_location="cpu", weights_only=False)
        assert after["step"] == 3 and len(after["optimizer"]["param_groups"]) == 2

        # Resuming the cross critic is an ordinary resume: no swap, no warm-up.
        summary = train(_cfg(Path(tmp) / "again" / "checkpoints", XATTN, total_steps=4, ppo=ppo,
                             critic_warmup={"rounds": 2, "minibatch": 64}),
                        resume=ck2 / "final.pt")
        assert summary["steps"] == 1 and "warmup/rounds" not in summary["final"]
