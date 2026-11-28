"""Why the card critic's warm-up got worse with more rounds (2026-11-25).

``zero2-c1e4-cards`` warmed a fresh card critic on step 5000's frozen
policy for 200 rounds (``critic_warmup.py``). Explained variance before
each round's fit rose to ~0.53 by round 40, then fell to ~0.40 by round
200, though the fitting loss kept falling. In PPO the critic sat at
0.36-0.44, against the flat critic's ~0.57 in the control. Two checks:

* ``consistency`` -- the values a rollout records (the compiled forwards
  the run used) against the values the warm-up fits (``_critic_value``),
  on the same rows, from a card-critic checkpoint. If the two differ, the
  critic is fitted through one path and scored through another, and the
  falling loss with falling explained variance is that mismatch.
* ``compare`` -- several warm-ups side by side on the same rounds of the
  frozen policy's play, the same minibatches in the same order, each
  scored on every round before fitting it. The scores are against the
  Monte-Carlo return (gamma 1, lambda 1), which no critic's predictions
  shape, and also against the arm's own training target, the score
  ``critic_warmup`` logs. With the run's lambda of 0.95, a critic's
  target is built partly from its own values, so a critic can come to
  agree with its own target while it gets worse at the outcome.

Arms are written ``kind[/setting=value...]``: ``cards`` is a fresh GELU
card critic at v5-cards' shape; ``flat`` is a fresh flat critic; ``v5``
is the checkpoint's own trained critic, frozen unless an ``lr`` is given.
Settings: ``lr``, ``lam`` (the target's lambda), ``wd`` (AdamW weight
decay) and ``teach`` (rounds fitted to the checkpoint's trained critic's
values before the arm's own target: a low-noise teacher, distilled).
Unset, they are the run's: lr 3e-4 (0 for ``v5``), lambda 0.95, no
weight decay, no teacher.

Two more ways to spend the same play (2026-11-25): ``replay`` fits every
arm on a window of the last rounds rather than the newest alone, and a
``blend`` ``A+B`` scores the mean of arms A's and B's values, unfitted.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..nn.arch import bury_net_from, declare_net_from
from ..nn.model import ActorCritic, CardCritic, Critic, ModelConfig, load_model
from .buffer import RolloutBuffer
from .gae import compute_gae, num_rows
from .ppo import PPOConfig, explained_variance
from .rollout import collect
from .starts import PrePlayConfig, make_starts

__all__ = ["Arm", "DEFAULT_ARMS", "compare", "consistency", "parse_arm"]

DEFAULT_ARMS = ("v5", "v5/lr=1e-4", "cards", "cards/lr=1e-4", "cards/lr=3e-5",
                "cards/lam=1", "cards/lr=1e-4/lam=1")
_TRICK = slice(5, 9)  # the trick-in-progress planes, one per relative seat
_RUN_LR, _RUN_LAM = 3e-4, 0.95


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str  # "v5", "cards" or "flat"
    lr: float
    lam: float = _RUN_LAM
    wd: float = 0.0
    teach: int = 0


def parse_arm(spec: str) -> Arm:
    kind, *settings = spec.split("/")
    if kind not in ("v5", "cards", "flat"):
        raise ValueError(f"arm {spec!r}: the kind is v5, cards or flat")
    kw: dict[str, float] = {}
    for item in settings:
        key, sep, value = item.partition("=")
        if not sep or key not in ("lr", "lam", "wd", "teach"):
            raise ValueError(f"arm {spec!r}: settings are lr=, lam=, wd= and teach=, not {item!r}")
        kw[key] = int(value) if key == "teach" else float(value)
    kw.setdefault("lr", 0.0 if kind == "v5" else _RUN_LR)
    if kw.get("teach", 0) and kind == "v5":
        raise ValueError(f"arm {spec!r}: v5 is the teacher")
    if not 0.0 <= kw.get("lam", _RUN_LAM) <= 1.0:
        raise ValueError(f"arm {spec!r}: lam is in [0, 1]")
    return Arm(name=spec, kind=kind, **kw)


def parse_blend(spec: str, arms: list[str]) -> tuple[str, str]:
    a, sep, b = spec.partition("+")
    if not sep or a not in arms or b not in arms or a == b:
        raise ValueError(f"blend {spec!r}: two different arms of the run, joined by +")
    return a, b


def _cat(parts: list[dict]) -> dict:
    if len(parts) == 1:
        return parts[0]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def _round_on_device(buffer: RolloutBuffer, n: int, device: torch.device) -> dict:
    """What a critic reads, for the round's ``n`` rows, on the device once."""
    take = {"history": buffer.history, "context": buffer.context, "cards": buffer.cards,
            "privileged": buffer.privileged}
    out = {k: torch.from_numpy(np.ascontiguousarray(v[:n])).to(device) for k, v in take.items()}
    out["trick"] = torch.from_numpy(np.ascontiguousarray(buffer.planes[:n, _TRICK])).to(device)
    out["history_len"] = torch.from_numpy(np.asarray(buffer.history_len[:n])).to(device)
    return out


def _encode(actor: Any, gpu: dict, i: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        enc, _keep = actor.history(gpu["history"][i].float(), gpu["history_len"][i])
    return enc


def _value(critic: Any, enc: torch.Tensor, gpu: dict, i: torch.Tensor) -> torch.Tensor:
    """As ``critic_warmup._critic_value`` and ``ActorCritic.forward`` call it."""
    return critic(enc, gpu["history_len"][i], gpu["privileged"][i].float(), detach=True,
                  context=gpu["context"][i].float(), cards=gpu["cards"][i].float(),
                  trick=gpu["trick"][i].float())


def _score(critics: list, actor: Any, gpu: dict, n: int, device: torch.device,
           batch: int = 1024) -> list[np.ndarray]:
    """Every critic's value on every row, the history encoded once per batch."""
    out = [np.empty(n, dtype=np.float64) for _ in critics]
    for c in critics:
        c.eval()
    amp = device.type == "cuda"
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                         enabled=amp):
        for s in range(0, n, batch):
            i = torch.arange(s, min(s + batch, n), device=device)
            enc = _encode(actor, gpu, i)
            for k, c in enumerate(critics):
                out[k][s: s + len(i)] = _value(c, enc, gpu, i).float().cpu().numpy()
    return out


def _play(net: Any, blob: dict, rng: np.random.Generator, buffer: RolloutBuffer, hands: int,
          device: torch.device, rollout: Any, nets: dict, forwards: str) -> int:
    """One round of the checkpoint's play, as a play step collects it."""
    net.eval()
    starts, _rows, _st = make_starts(rng, hands, net, nets["declare"], device,
                                     pre=nets["pre"], bury_net=nets["bury"])
    buffer.reset()
    if rollout is not None:
        rollout.collect(net, rng, buffer, n_hands=hands, device=device, pool=nets["pool"],
                        amp=device.type == "cuda", starts=starts, level_weight=0.0,
                        forwards=forwards)
    else:
        collect(net, rng, buffer, n_hands=hands, device=device, cfg=net.cfg,
                pool=nets["pool"], amp=device.type == "cuda", starts=starts,
                level_weight=0.0, forwards=forwards)
    return num_rows(buffer)


def _pre_nets(blob: dict, device: torch.device, pool: int) -> dict:
    declare = declare_net_from(blob["declare"]).to(device).eval()
    bury = bury_net_from(blob["bury"]).to(device).eval() if blob.get("bury") else None
    pre = PrePlayConfig(random_burial_frac=0.2, burial="policy" if bury is not None else "climb")
    return {"declare": declare, "bury": bury, "pre": pre, "pool": pool}


def _rollout_pool(cfg: ModelConfig, workers: int, hands: int) -> Any:
    if workers <= 1:
        return None
    from .parallel import RolloutPool
    return RolloutPool(cfg=cfg, workers=workers, hands_per_round=hands)


def consistency(blob: dict, device: torch.device, hands: int = 1024, seed: int = 20261125,
                workers: int = 16, pool: int = 512, forwards: str = "compiled",
                log: Any = print) -> dict[str, float]:
    """A card-critic checkpoint's values as its rollout records them, against
    the same rows through the warm-up's fitting path."""
    cfg = ModelConfig(**blob["model_config"])
    net = ActorCritic(cfg)
    load_model(net, blob["model"])
    net = net.to(device).eval()
    nets = _pre_nets(blob, device, pool)
    rng = np.random.default_rng(seed)
    buffer = RolloutBuffer(hands * 100, cfg)
    rollout = _rollout_pool(cfg, workers, hands)
    try:
        rounds = []
        # The first round compiles; the second is the one to read.
        for _ in range(2):
            n = _play(net, blob, rng, buffer, hands, device, rollout, nets, forwards)
            recorded = np.asarray(buffer.value[:n], dtype=np.float64)
            compute_gae(buffer, gamma=1.0, lam=_RUN_LAM)
            target = np.asarray(buffer.ret[:n], dtype=np.float64)
            compute_gae(buffer, gamma=1.0, lam=1.0)
            mc = np.asarray(buffer.ret[:n], dtype=np.float64)
            gpu = _round_on_device(buffer, n, device)
            (fitted,) = _score([net.critic], net.actor, gpu, n, device)
            diff = recorded - fitted
            rounds.append({
                "rows": n,
                "mean_abs_diff": float(np.abs(diff).mean()),
                "max_abs_diff": float(np.abs(diff).max()),
                "value_sd": float(fitted.std()),
                "corr": float(np.corrcoef(recorded, fitted)[0, 1]),
                "ev_recorded_target": explained_variance(recorded, target),
                "ev_fitted_target": explained_variance(fitted, target),
                "ev_recorded_mc": explained_variance(recorded, mc),
                "ev_fitted_mc": explained_variance(fitted, mc),
            })
            log("consistency: " + "  ".join(
                f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                for k, v in rounds[-1].items()))
    finally:
        if rollout is not None:
            rollout.close()
    return rounds[-1]


def _build(arm: Arm, base: ActorCritic, actor_cfg: ModelConfig, seed: int,
           device: torch.device) -> tuple[Any, Any]:
    if arm.kind == "v5":
        critic = copy.deepcopy(base.critic)
    else:
        torch.manual_seed(seed)  # every fresh arm of a kind starts from the same weights
        if arm.kind == "cards":
            # v5-cards' critic (nn/arch.py): 128 wide, 4 layers, GELU.
            cfg = replace(actor_cfg, critic_kind="cards", ffn="gelu", critic_d=128,
                          critic_layers=4, critic_heads=2, critic_d_ff=512)
            critic = CardCritic(cfg)
        else:
            critic = Critic(replace(actor_cfg, critic_kind="flat", ffn="gelu"))
    critic = critic.to(device)
    opt = None
    if arm.lr > 0:
        ppo = PPOConfig()
        opt = torch.optim.AdamW(critic.parameters(), lr=arm.lr, betas=tuple(ppo.betas),
                                eps=ppo.adam_eps, weight_decay=arm.wd)
    return critic, opt


def _summary(per_round: dict, names: list[str], window: int) -> dict:
    """Each arm's mean score per window of rounds, and its difference from
    the first arm's on the same rounds (rounds are independent draws of
    hands, so the spread across rounds gives the interval)."""
    out: dict[str, Any] = {}
    ref = names[0]
    rounds = len(per_round[ref]["ev_mc"])
    for name in names:
        rows = []
        for lo in range(0, rounds, window):
            hi = min(lo + window, rounds)
            ev = np.asarray(per_round[name]["ev_mc"][lo:hi])
            d = ev - np.asarray(per_round[ref]["ev_mc"][lo:hi])
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
            rows.append({"rounds": [lo + 1, hi], "ev_mc": float(ev.mean()),
                         "ev_own": float(np.mean(per_round[name]["ev_own"][lo:hi])),
                         "vs_ref": float(d.mean()), "vs_ref_se": se})
        out[name] = rows
    return out


def compare(blob: dict, device: torch.device, arms: tuple[str, ...] = DEFAULT_ARMS,
            rounds: int = 160, hands: int = 1024, minibatch: int = 256,
            seed: int = 20261125, workers: int = 16, pool: int = 512,
            forwards: str = "compiled", window: int = 20, out: str | None = None,
            replay: int = 1, blends: tuple[str, ...] = (),
            log: Any = print) -> dict[str, Any]:
    """The warm-ups side by side. -> per-round scores and windowed summaries.

    ``blob`` is the policy's checkpoint (a flat-critic one for ``v5`` arms
    and teachers). ``replay`` rounds are fitted each round, the newest and
    those before it; ``blends`` are scored as further arms.
    """
    parsed = [parse_arm(a) for a in arms]
    arm_names = [a.name for a in parsed]
    if len(set(arm_names)) != len(arm_names):
        raise ValueError("arm names repeat")
    blend_pairs = [parse_blend(b, arm_names) for b in blends]
    names = arm_names + list(blends)
    if replay < 1:
        raise ValueError("replay is at least 1 round")
    actor_cfg = ModelConfig(**blob["model_config"])
    base = ActorCritic(actor_cfg)
    load_model(base, blob["model"])
    base = base.to(device).eval()
    teaching = any(a.teach > 0 for a in parsed)
    if (teaching or any(a.kind == "v5" for a in parsed)) and base.critic is None:
        raise ValueError("the checkpoint has no critic of its own for a v5 arm or a teacher")
    built = [_build(a, base, actor_cfg, seed, device) for a in parsed]
    nets = _pre_nets(blob, device, pool)
    rng = np.random.default_rng(seed)
    order_rng = np.random.default_rng(seed + 2)
    buffer = RolloutBuffer(hands * 100, actor_cfg)
    amp = device.type == "cuda"
    per_round = {n: {"ev_mc": [], "ev_own": [], "loss": []} for n in names}
    result: dict[str, Any] = {"arms": names, "hands": hands, "minibatch": minibatch,
                              "seed": seed, "replay": replay, "per_round": per_round}
    history: list[tuple[dict, list[torch.Tensor]]] = []  # the replay window
    rollout = _rollout_pool(actor_cfg, workers, hands)
    started = time.perf_counter()
    try:
        for r in range(rounds):
            t0 = time.perf_counter()
            n = _play(base, blob, rng, buffer, hands, device, rollout, nets, forwards)
            compute_gae(buffer, gamma=1.0, lam=1.0)
            mc = np.asarray(buffer.ret[:n], dtype=np.float64).copy()
            gpu = _round_on_device(buffer, n, device)
            # Scored before the round is fitted: held out by construction.
            scored = [c for c, _ in built] + ([base.critic] if teaching else [])
            values = _score(scored, base.actor, gpu, n, device)
            teacher = values[len(built)] if teaching else None

            def own_target(v: np.ndarray, lam: float) -> np.ndarray:
                if lam == 1.0:
                    return mc
                buffer.value[:n] = v.astype(np.float32)
                compute_gae(buffer, gamma=1.0, lam=lam)
                return np.asarray(buffer.ret[:n], dtype=np.float64).copy()

            targets = []
            for arm, v in zip(parsed, values):
                tgt = own_target(v, arm.lam)
                fit_to = teacher if r < arm.teach else tgt
                targets.append(torch.from_numpy(fit_to.astype(np.float32)).to(device))
                per_round[arm.name]["ev_mc"].append(explained_variance(v, mc))
                per_round[arm.name]["ev_own"].append(explained_variance(v, tgt))
            for spec, (a, b) in zip(blends, blend_pairs):
                v = 0.5 * (values[arm_names.index(a)] + values[arm_names.index(b)])
                per_round[spec]["ev_mc"].append(explained_variance(v, mc))
                per_round[spec]["ev_own"].append(explained_variance(v, own_target(v, _RUN_LAM)))
                per_round[spec]["loss"].append(float("nan"))
            history.append((gpu, targets))
            del history[:-replay]
            fit_gpu = _cat([h[0] for h in history])
            fit_targets = [torch.cat([h[1][k] for h in history]) for k in range(len(parsed))]
            n_fit = int(fit_targets[0].shape[0]) if fit_targets else n
            # One pass, the same minibatches for every arm.
            losses = [0.0] * len(parsed)
            steps = 0
            for c, opt in built:
                if opt is not None:
                    c.train()
            order = order_rng.permutation(n_fit)
            for s in range(0, n_fit, minibatch):
                i = torch.from_numpy(order[s: s + minibatch]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    enc = _encode(base.actor, fit_gpu, i)
                for k, (c, opt) in enumerate(built):
                    if opt is None:
                        continue
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=amp):
                        v = _value(c, enc, fit_gpu, i)
                    loss = F.mse_loss(v.float(), fit_targets[k][i])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(c.parameters(), PPOConfig().max_grad_norm)
                    opt.step()
                    losses[k] += float(loss.detach())
                steps += 1
            for arm, (c, opt), total in zip(parsed, built, losses):
                per_round[arm.name]["loss"].append(total / steps if opt is not None else float("nan"))
            del fit_gpu
            log(f"[round {r + 1}/{rounds}] {time.perf_counter() - t0:5.1f}s rows {n:,}  " + "  ".join(
                f"{a} {per_round[a]['ev_mc'][-1]:+.3f}/{per_round[a]['ev_own'][-1]:+.3f}"
                for a in names))
            if out and ((r + 1) % 10 == 0 or r + 1 == rounds):
                result["rounds_done"] = r + 1
                result["seconds"] = time.perf_counter() - started
                result["summary"] = _summary(per_round, names, window)
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                Path(out).write_text(json.dumps(result))
    finally:
        if rollout is not None:
            rollout.close()
    result["rounds_done"] = rounds
    result["seconds"] = time.perf_counter() - started
    result["summary"] = _summary(per_round, names, window)
    return result
