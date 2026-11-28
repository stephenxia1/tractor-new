"""A trained policy under a new critic (``train/critic_warmup.py``)."""

from __future__ import annotations

import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import torch

from ..nn.arch import ARCHES
from ..nn.model import ActorCritic, ModelConfig
from ..train.critic_warmup import saved_critic_kind, swap_critic
from ..train.loop import TrainConfig, train
from ..train.ppo import PPOConfig, PPOLearner

FLAT = ModelConfig(d_model=48, n_layers_history=1, n_layers_query=1, n_heads=4, d_ff=96,
                   critic_d=32, critic_layers=1, max_candidates=16)
CARDS = replace(FLAT, critic_kind="cards", critic_d=32, critic_layers=1, critic_heads=2,
                critic_d_ff=64)


def _cfg(ckpt: Path, model: ModelConfig, **kw) -> TrainConfig:
    base = dict(
        total_steps=2, hands_per_step=2, buffer_capacity=512, checkpoint_every=1,
        checkpoint_dir=str(ckpt), model=asdict(model),
        ppo={"epochs": 1, "minibatch": 32, "bf16": False},
        warmup_steps=1, play_phase_steps=1, declare_phase_steps=1, bury_policy=True,
        declare={"hands_per_step": 4, "epochs": 1, "minibatch": 16},
    )
    base.update(kw)
    return TrainConfig(**base)


def _actor_state(net: ActorCritic) -> dict:
    return {k: v.clone() for k, v in net.actor.state_dict().items()}


def test_the_v5_cards_preset_is_v5_with_a_gelu_card_critic() -> None:
    model = ModelConfig(**ARCHES["v5-cards"]["model"])
    assert model.critic_kind == "cards" and model.ffn == "gelu"
    v5 = ModelConfig(**ARCHES["v5"]["model"])
    # The actor is v5's to the parameter.
    a, b = ActorCritic(model), ActorCritic(v5)
    assert [p.shape for p in a.actor.parameters()] == [p.shape for p in b.actor.parameters()]
    assert type(a.critic).__name__ == "CardCritic"


def test_swap_keeps_the_actor_and_its_optimiser_state_and_starts_the_critic_fresh() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "flat" / "checkpoints"
        train(_cfg(ck, FLAT))
        blob = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)
        assert saved_critic_kind(blob) == "flat"

        torch.manual_seed(7)
        net = ActorCritic(CARDS)
        critic_init = {k: v.clone() for k, v in net.critic.state_dict().items()}
        learner = PPOLearner(net, PPOConfig(epochs=1, minibatch=32, bf16=False), "cpu")
        step = swap_critic(blob, net, learner)
        assert step == 2

        saved_actor = {k[len("actor."):]: v for k, v in blob["model"].items()
                       if k.startswith("actor.")}
        assert all(torch.equal(v, saved_actor[k]) for k, v in net.actor.state_dict().items())
        assert all(torch.equal(v, critic_init[k]) for k, v in net.critic.state_dict().items())
        # The actor's Adam moments came with it; the critic has none yet.
        actor_params = [p for p in net.actor.parameters() if p.requires_grad]
        old = blob["optimizer"]["state"]
        for i, p in enumerate(actor_params):
            if i in old:
                assert torch.equal(learner.opt.state[p]["exp_avg"], old[i]["exp_avg"])
        assert all(p not in learner.opt.state for p in net.critic.parameters())


def test_a_resume_under_the_card_critic_warms_it_up_then_trains() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "flat" / "checkpoints"
        train(_cfg(ck, FLAT))
        before = torch.load(ck / "final.pt", map_location="cpu", weights_only=False)

        ck2 = Path(tmp) / "cards" / "checkpoints"
        summary = train(_cfg(ck2, CARDS, total_steps=3,
                             critic_warmup={"rounds": 2, "minibatch": 64}),
                        resume=ck / "final.pt")
        # One learner step past the checkpoint's two: the warm-up took none.
        assert summary["steps"] == 1
        first = summary["final"]
        assert first["warmup/rounds"] == 2.0 and "warmup/ev_last10" in first
        after = torch.load(ck2 / "final.pt", map_location="cpu", weights_only=False)
        assert saved_critic_kind(after) == "cards" and after["step"] == 3
        # The declaration and burial networks came through unchanged in kind.
        assert after["declare"]["config"] == before["declare"]["config"]

        # Resuming the card-critic run is an ordinary resume: no swap, no warm-up.
        summary = train(_cfg(Path(tmp) / "again" / "checkpoints", CARDS, total_steps=4,
                             critic_warmup={"rounds": 2, "minibatch": 64}),
                        resume=ck2 / "final.pt")
        assert summary["steps"] == 1 and "warmup/rounds" not in summary["final"]
