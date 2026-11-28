"""A trained policy with a new critic (2026-11-25).

The critic bake-off on ``zero2-c1e4`` step 5000's own play
(``train/critic_bakeoff.py``, README "The critic, again") found the card
critic generalising far better than the flat one from the same data: a
fresh card critic fitted on 15 rounds explained 0.46 of held-out returns,
where a fresh flat critic reached 0.30 and the flat critic trained over the
whole 5,000-step run 0.47. This module lets a run test that in play: resume
a checkpoint's policy under a critic of a different kind, fit the new
critic alone first, then train both as usual.

* ``swap_critic`` -- load a checkpoint's actor, and its optimiser state for
  the actor's parameters, into a network whose critic differs from the
  checkpoint's. The new critic starts from its initialisation.
* ``add_card_critic`` -- load a flat-critic checkpoint whole into a blend
  (``nn.model.BlendCritic``) or a cross critic (``nn.model.CrossCritic``):
  actor and flat critic as trained, their optimiser state with them; the
  card critic, or the card branch, starts from its initialisation and is
  what the warm-up then fits.
* ``warm_up_critic`` -- ``rounds`` rounds of play by the frozen policy, the
  critic fitted alone on each (its own AdamW, the actor untouched: the
  critic reads the history encoding detached, so its loss never reaches the
  actor). Each round is scored before it is fitted, so the explained
  variance it logs is on hands the critic has not seen. The optimiser's
  moments are then handed to the run's PPO optimiser, so the critic does not
  restart its Adam statistics when PPO takes over.

The warm-up advances no learner step and changes no policy weight, so a
run warmed up from step 5000 reaches step 6000 after the same 1,000 policy
updates as a control resumed from the same checkpoint.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..nn.features import PLANE_TRICK
from ..nn.model import NUM_REL_SEATS, ActorCritic, BlendCritic, card_branch, load_model
from .gae import num_rows
from .ppo import PPOLearner, explained_variance, set_lrs

__all__ = ["add_card_critic", "saved_critic_kind", "swap_critic", "warm_up_critic"]


def saved_critic_kind(blob: dict) -> str:
    """The critic a checkpoint was written with (every one before the card
    critic was ``flat``)."""
    return str((blob.get("model_config") or {}).get("critic_kind", "flat"))


def _trainable(module: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [p for p in module.parameters() if p.requires_grad]


def swap_critic(blob: dict, net: ActorCritic, learner: PPOLearner) -> int:
    """Load ``blob``'s actor and its optimiser state into ``net`` / ``learner``,
    leaving ``net``'s critic as built. -> the checkpoint's step.

    The optimiser's parameters are the network's in ``parameters()`` order,
    the actor's first (``ActorCritic`` registers it first), so the saved
    state's leading entries are the actor's: they are kept, checked shape
    for shape, and the old critic's are dropped.
    """
    actor_state = {k[len("actor."):]: v for k, v in blob["model"].items()
                   if k.startswith("actor.")}
    if not actor_state:
        raise ValueError("the checkpoint holds no actor weights")
    if len(learner.opt.param_groups) != 1:
        raise ValueError("a swapped critic takes one parameter group; a blend "
                         "resumes from a flat-critic checkpoint (add_card_critic)")
    load_model(net.actor, actor_state)

    actor_params = _trainable(net.actor)
    everything = _trainable(net)
    if everything[: len(actor_params)] != actor_params:
        raise RuntimeError("the actor's parameters do not lead the network's")
    saved = blob.get("optimizer")
    if saved is not None:
        old = saved["state"]
        group = dict(saved["param_groups"][0])
        for i, p in enumerate(actor_params):
            st = old.get(i)
            if st is not None and tuple(st["exp_avg"].shape) != tuple(p.shape):
                raise RuntimeError(
                    f"optimiser slot {i} is {tuple(st['exp_avg'].shape)}, "
                    f"the actor's parameter is {tuple(p.shape)}"
                )
        group["params"] = list(range(len(everything)))
        state = {i: old[i] for i in range(len(actor_params)) if i in old}
        learner.opt.load_state_dict({"state": state, "param_groups": [group]})
        set_lrs(learner.opt, learner.cfg)
    return int(blob.get("step", 0))


def add_card_critic(blob: dict, net: ActorCritic, learner: PPOLearner) -> int:
    """Load a flat-critic checkpoint into a blend or a cross critic, the
    card part (``model.card_branch``) left as built. -> the checkpoint's
    step.

    In a blend the flat critic's weights move from ``critic.*`` to
    ``critic.flat.*``; a cross critic *is* the flat critic, so they stay
    where they are. Either way the card part's parameters come after the
    flat critic's, so the network's parameters are the checkpoint's in the
    same order with the card part's after them: the saved optimiser state
    fills the leading slots as is, and the card part's -- in the same
    group, or a second one at ``critic2_lr`` -- start empty (AdamW fills
    its moments lazily).
    """
    branch = card_branch(net.critic)
    if branch is None:
        raise ValueError("add_card_critic loads into a blend or a cross critic")
    if saved_critic_kind(blob) != "flat":
        raise ValueError(f"a two-part critic resumes from a flat critic, "
                         f"not a {saved_critic_kind(blob)} one")
    blend = isinstance(net.critic, BlendCritic)
    state = {("critic.flat." + k[len("critic."):] if blend and k.startswith("critic.") else k): v
             for k, v in blob["model"].items()}
    result = net.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("critic.cards.")]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint does not fit the critic: missing {missing}, "
                           f"unexpected {list(result.unexpected_keys)}")
    saved = blob.get("optimizer")
    if saved is not None:
        everything = _trainable(net)
        cards = _trainable(branch)
        lead = len(everything) - len(cards)
        if everything[lead:] != cards:
            raise RuntimeError("the card part's parameters do not come last")
        if len(saved["param_groups"]) != 1:
            raise ValueError("the checkpoint's optimiser has more than one group")
        old = saved["state"]
        for i, p in enumerate(everything[:lead]):
            st = old.get(i)
            if st is not None and tuple(st["exp_avg"].shape) != tuple(p.shape):
                raise RuntimeError(f"optimiser slot {i} is {tuple(st['exp_avg'].shape)}, "
                                   f"the parameter is {tuple(p.shape)}")
        if len(saved["param_groups"][0]["params"]) != lead:
            raise RuntimeError(f"the checkpoint's optimiser holds "
                               f"{len(saved['param_groups'][0]['params'])} parameters, "
                               f"its actor and critic {lead}")
        ours = learner.opt.state_dict()["param_groups"]
        groups = []
        for g in ours:
            g = dict(g)
            if not g.get("critic2"):
                # The first group: the saved one's settings, with any card
                # critic slots it now also holds after the saved ones.
                g = {**dict(saved["param_groups"][0]), "params": g["params"]}
            groups.append(g)
        learner.opt.load_state_dict({"state": {i: old[i] for i in range(lead) if i in old},
                                     "param_groups": groups})
        set_lrs(learner.opt, learner.cfg)
    return int(blob.get("step", 0))


def _optimiser(params: list, lr: float, cfg: Any) -> torch.optim.Optimizer:
    """AdamW as ``ppo._make_optimiser`` builds it (fused when it can be), so
    its state drops into the PPO optimiser's slots as is."""
    kwargs = {"lr": lr, "betas": tuple(cfg.betas), "eps": cfg.adam_eps,
              "weight_decay": cfg.weight_decay}
    try:
        return torch.optim.AdamW(params, fused=True, **kwargs)
    except (RuntimeError, ValueError, TypeError):
        return torch.optim.AdamW(params, **kwargs)


def _critic_value(net: ActorCritic, obs: Any, privileged: torch.Tensor) -> torch.Tensor:
    """The critic's value, as ``ActorCritic.forward`` computes it, without
    the actor's heads: the history encoding is read without a gradient.
    For a blend, its card critic's alone -- the part the warm-up fits. A
    cross critic's card branch acts only through the whole critic, so its
    value is the whole critic's."""
    with torch.no_grad():
        enc, _keep = net.actor.history(obs.history, obs.history_len)
    critic = net.critic.cards if isinstance(net.critic, BlendCritic) else net.critic
    return critic(
        enc, obs.history_len, privileged, detach=True, context=obs.context,
        cards=obs.cards, trick=obs.planes[:, PLANE_TRICK: PLANE_TRICK + NUM_REL_SEATS],
    )


def warm_up_critic(
    net: ActorCritic,
    learner: PPOLearner,
    rounds: int,
    play_round: Callable[[], Any],
    device: torch.device,
    lr: float = 3e-4,
    minibatch: int = 256,
    passes: int = 1,
    log: Callable[[str], None] = print,
) -> dict[str, float]:
    """Fit ``net``'s critic alone on ``rounds`` rounds from ``play_round``
    (which plays one round with the current, frozen policy and returns the
    buffer with returns computed). -> summary metrics under ``warmup/``.

    A blend's or a cross critic's flat critic is already trained: only the
    card part (``model.card_branch``) is fitted, and the explained variance
    logged is the whole critic's."""
    branch = card_branch(net.critic)
    fitted = net.critic if branch is None else branch
    params = _trainable(fitted)
    opt = _optimiser(params, lr, learner.cfg)
    amp = device.type == "cuda"
    actor_before = [p.detach().clone() for p in _trainable(net.actor)[:4]]
    started = time.perf_counter()
    evs: list[float] = []
    losses: list[float] = []
    for r in range(int(rounds)):
        t0 = time.perf_counter()
        buffer = play_round()
        n = num_rows(buffer)
        # The values the rollout recorded are this critic's before it saw
        # the round: held out by construction.
        ev = explained_variance(np.asarray(buffer.value)[:n], np.asarray(buffer.ret)[:n])
        evs.append(ev)
        net.critic.train()
        total = 0.0
        steps = 0
        for _ in range(int(passes)):
            order = np.random.permutation(n)
            for s in range(0, n, minibatch):
                rows = order[s: s + minibatch]
                obs, privileged, sc = buffer.as_torch(rows, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    value = _critic_value(net, obs, privileged)
                loss = F.mse_loss(value.float(), sc["ret"].float())
                if not bool(torch.isfinite(loss)):
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, learner.cfg.max_grad_norm)
                opt.step()
                total += float(loss.detach())
                steps += 1
        net.critic.eval()
        losses.append(total / max(steps, 1))
        log(f"  [critic warm-up {r + 1}/{rounds}] {time.perf_counter() - t0:5.1f}s  "
            f"rows {n:,}  ev before fit {ev:+.3f}  loss {losses[-1]:.5f}")
    # The policy must not have moved.
    for a, b in zip(actor_before, _trainable(net.actor)[:4]):
        if not torch.equal(a, b.detach()):
            raise RuntimeError("the critic warm-up changed the actor")
    # Hand the critic's Adam moments to the run's optimiser.
    for p in params:
        if p in opt.state:
            learner.opt.state[p] = opt.state[p]
    tail = evs[-10:]
    return {
        "warmup/rounds": float(rounds),
        "warmup/seconds": time.perf_counter() - started,
        "warmup/ev_first": float(evs[0]) if evs else float("nan"),
        "warmup/ev_last10": float(np.mean(tail)) if tail else float("nan"),
        "warmup/loss_last": float(losses[-1]) if losses else float("nan"),
    }
