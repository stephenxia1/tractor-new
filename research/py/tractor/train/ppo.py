"""PPO over a padded, masked candidate distribution with a privileged critic.

Three things in this file are specific to Tractor rather than to PPO,
and each is a place where the textbook version would be quietly wrong.

*The action space is a padded list of legal moves.* A decision offers
between 1 and 128 candidate multisets, the tensor is always 128 wide,
and the network overwrites the logits of the unused slots with
``MASK_LOGIT``. The chosen action is a slot index, so the policy ratio
is a plain gather -- but the *entropy* is not. Entropy summed over 128
slots is entropy over a distribution that includes padding, and since
14.8% of decisions have exactly one legal move, an entropy bonus that
counts padding pays the network to keep probability mass on slots that
do not exist. ``masked_entropy`` renormalises over the legal slots
before it measures anything, so the bonus is the entropy of the
distribution the sampler actually draws from and nothing else.

*The critic is privileged.* It reads the four hands and the kitty, which
no seat can see, so it is only usable as a baseline -- and it is a
separate tower whose gradient reaches the actor only when asked. The
update calls the net with ``detach_critic=cfg.detach_critic``, which
defaults to False: during learning the critic loss shapes the shared
history encoder, which is the reason the two towers share one. That
argument holds while the critic generalises and stops holding when it
memorises, so the path is a flag rather than a constant. Collection
always uses the detached path.

*There are three auxiliary heads to feed.* They hang off the actor's
own summary vector, they cost one small matmul each, and a head that
appears in no loss is 150,000 parameters of pure waste: computed on
every forward, discarded on every forward, and never trained.

The *belief* head predicts, per card type, a distribution over the five
places a copy the acting seat cannot see might be: the three other
seats, the kitty, the table. Four of those come free from the
privileged tensor and the fifth from the observation's own played
planes, so cross-attention aside the auxiliary signal costs nothing to
produce. ``belief_target`` is the part worth reading twice -- in
particular why the acting seat's own hand is excluded and why the
played slice spans eight planes rather than four.

The *own-value* head is the seat's own estimate of the position, and it
regresses on the same returns the privileged critic does. It is never
used as a baseline -- the critic is -- so it is purely a demand on the
representation: the summary has to carry enough of the position to say
how the hand is going from a view that cannot see three of the hands.

The *outcome* head classifies the level swing the hand ends on, and it
is the one with a label problem. See ``losses`` for why it trains on
``done`` rows only and why that is better than the alternative.

On numerics. The forward runs under ``torch.autocast`` in bfloat16 when
the device supports it, and every loss is reduced in float32 outside the
autocast region: a mean over a few hundred bf16 terms has about three
decimal digits, which is not enough to tell a converged policy loss from
a diverging one. ``MASK_LOGIT`` (-1e9) does not fit in bf16 either, but
the model already promotes to float32 before it masks, so the log-probs
arriving here are float32 whatever the autocast state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from ..nn.features import PLANE_KITTY, PLANE_PLAYED
from ..nn.model import (
    NUM_OUTCOMES,
    NUM_PRIVILEGED_ROWS,
    ActorCritic,
    BlendCritic,
    ObsBatch,
    card_branch,
    history_bucket,
    static_shapes,
    pick_actions,
    pick_entropy,
    play_log_prob,
)
from .gae import num_rows
from .graphs import StepGraphs
from .rollout import MAX_LEVEL_GAIN

__all__ = [
    "PPOBuffer",
    "PPOConfig",
    "PPOLearner",
    "belief_target",
    "explained_variance",
    "masked_entropy",
    "outcome_class",
    "set_lrs",
]

# Smallest divisor allowed when renormalising a probability vector. The
# candidate distribution is float32 and already normalised, so this only
# ever fires on a degenerate row (no legal slot at all), where it turns a
# NaN into a zero-entropy row.
_EPS = 1e-12

# Bound on the log policy ratio before it is exponentiated. float32
# ``exp`` overflows to +inf at 88.7, and a single infinite ratio makes
# the surrogate mean infinite, the gradient non-finite and the whole
# step a loss. 20 is far outside anything PPO can legitimately produce:
# the clip range is 1 +- 0.2, a log-ratio of +-0.182, so by e^20 the
# ``min`` has long since selected the clipped branch for a positive
# advantage and the pessimistic branch for a negative one. Clamping
# there takes nothing from a legitimate row and turns a run-ending
# infinity into a row that is merely bounded.
_MAX_LOG_RATIO = 20.0

# ``sim.state.hand_result`` returns at most a three-level swing either
# way, and ``rollout`` divides by that to reach [-1, 1], so the seven
# outcome classes are exactly the seven values of the signed swing.
if NUM_OUTCOMES != 2 * int(MAX_LEVEL_GAIN) + 1:
    raise RuntimeError(
        f"NUM_OUTCOMES is {NUM_OUTCOMES} but a level swing of at most "
        f"{MAX_LEVEL_GAIN} has {2 * int(MAX_LEVEL_GAIN) + 1} values; the "
        "outcome head and its label no longer describe the same thing"
    )


class PPOBuffer(Protocol):
    """The slice of the rollout-buffer contract the learner touches."""

    value: np.ndarray  # f32[C], the behaviour critic's estimate
    ret: np.ndarray  # f32[C], filled by ``compute_gae``

    def as_torch(
        self, idx: np.ndarray, device: torch.device | str
    ) -> tuple[ObsBatch, Tensor, dict[str, Tensor]]:
        """Rows ``idx`` as (observations, privileged[B,5,54], scalars).

        The learner reads six of the scalars: ``action`` and ``logp``
        for the ratio, ``advantage`` and ``ret`` for the two objectives,
        and ``reward_level`` with ``done`` for the outcome head's label.
        A stand-in that omits any of them raises ``KeyError`` in
        ``losses`` rather than quietly dropping a term.
        """
        ...


@dataclass
class PPOConfig:
    """Hyperparameters. Defaults are the ones the loop runs with.

    ``target_kl`` is off by default. When set, a minibatch whose approx
    KL exceeds it is *discarded* -- no backward, no step -- and the
    update stops there, so the policy returned has never knowingly left
    the trust region. Stopping after taking the offending step, which is
    the other common implementation, leaves the thing it was meant to
    prevent in the weights. On the device path the same minibatch and
    every one after it are refused there (``_update_on_device``), so the
    weights are the host path's; the metrics add ``kl_at_stop``, the
    refused minibatch's KL, since the update's own ``approx_kl`` then
    averages only the minibatches under the threshold.

    ``weight_decay`` is 0, not AdamW's 0.01. A decay the caller did not
    ask for is a regulariser on a policy network that is already
    constrained by the clip, and it is the sort of default that shows up
    months later as an unexplained entropy collapse.

    ``check_actions`` verifies that every stored action indexes a legal
    candidate slot. An illegal index gathers ``MASK_LOGIT``, which makes
    the ratio underflow to zero and the update a silent no-op for that
    row; catching it costs one boolean reduction (and, on CUDA, one
    device sync) per minibatch.

    ``own_value_coef`` matches ``vf_coef``: the actor's own value head
    is regressing the same returns against the same squared error, so
    weighting the two differently would only say that one of the two
    value estimates matters less, which is not a claim anyone here is
    making. ``outcome_coef`` matches ``belief_coef`` at 0.1 -- both are
    representation-shaping auxiliaries rather than objectives, and the
    outcome head sees a fraction of the rows the others do (see
    ``losses``), so a larger weight would let a handful of terminal rows
    per minibatch shout over the policy gradient.

    Setting either coefficient to 0 leaves its head computed and
    untrained, which is the state this class was in before the two
    terms existed; it is a legitimate ablation and nothing else.
    """

    clip: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    belief_coef: float = 0.1
    own_value_coef: float = 0.5
    outcome_coef: float = 0.1
    max_grad_norm: float = 0.5
    lr: float = 3e-4
    epochs: int = 4
    minibatch: int = 256
    normalise_adv: bool = True
    target_kl: float | None = None
    bf16: bool = True

    # Whether the critic's gradient stops at the shared history encoder.
    # False -- the default and what every run so far used -- lets the
    # value loss shape the encoder the actor also reads, which is the
    # reason the two towers share one. That is a benefit only while the
    # critic is learning something transferable: a critic fitting the
    # identity of the hands in its own buffer shapes the trunk towards
    # encoding hand identity, and the actor reads the result. Setting
    # this True severs the path, leaving the critic a pure baseline.
    # Which is better is a measurement, not a position; see
    # ``critic_diag.generalisation_gap``.
    detach_critic: bool = False

    # A blend's card critic (``BlendCritic``), or a cross critic's card
    # branch (``CrossCritic``), in its own parameter group at this learning
    # rate; 0 leaves it in the one group at ``lr``. A fresh
    # card critic fitted at 3e-4 collapsed and at 1e-4 lagged one fitted
    # at 3e-5 (``train/warmup_arms.py``, README "The card critic, again").
    critic2_lr: float = 0.0

    weight_decay: float = 0.0
    # Minibatches drawn within history-length buckets. The history
    # encoder runs only to a batch's longest history, so a minibatch of
    # rows from one stage of the hand costs what that stage's history
    # does, where a uniformly shuffled one costs the longest in it --
    # nearly the whole hand, every time. Each epoch the rows are split
    # into this many length quantiles, each bucket is shuffled and cut
    # into minibatches, and the minibatches are shuffled together; 0
    # draws them uniformly, as before. The price is minibatches drawn
    # from one stage of the hand rather than all of them, which only a
    # measured run can say is free.
    length_buckets: int = 0
    adam_eps: float = 1e-8
    betas: tuple[float, float] = (0.9, 0.999)
    check_actions: bool = True

    # ``compile`` runs ``losses`` -- forward and loss; autograd compiles
    # the backward -- through ``torch.compile(dynamic=False)`` on fixed
    # shapes (``fixed_shapes``, which it implies).
    #
    # The first attempt (the v2-era net) lost 9.6x in the loop, 17.9 s
    # to 171.0 s an update: minibatches of a new size (each epoch's
    # ragged last) and of a new history width (the encoder trimmed to
    # each batch's longest, read on the host -- a graph break too) kept
    # it recompiling. Fixed shapes remove both: every minibatch is
    # exactly ``minibatch`` rows -- the ragged tails are skipped, 0.014%
    # of rows at 256 -- and its history is trimmed to a multiple of 16,
    # so there are at most eight widths, each compiled once and shared
    # by every learner of the same architecture (a population's agents
    # reuse one another's graphs). The legal-action check runs eagerly,
    # beside the compiled function, since it reads back to the host.
    #
    # Measured 2026-09-28 on an L40S (v6, actor only, 4096-hand round):
    # 135 -> 95 us a row, a third off, loss within bf16 rounding of
    # eager; about four minutes of compiling the first time each width
    # is seen. The "reduce-overhead" mode (CUDA graphs) was 5-13x slower
    # and is not offered.
    compile: bool = False
    # Minibatches of exactly ``minibatch`` rows and history trimmed to
    # ``model.history_bucket`` widths, run in ``model.static_shapes``.
    # What ``compile`` needs; on its own it saves ~4% eager.
    fixed_shapes: bool = False
    # Each training step captured as a CUDA graph, one per history width
    # (``train.graphs``), on the round kept on the device -- ``update``
    # with ``device_rows``, which a population passes. Replaying a step
    # removes the host's launching of its ~1000 kernels: measured on an
    # H100, v6, 16.4 -> 9.4 ms a minibatch, weights bit-identical. CUDA
    # only; ignored elsewhere.
    cuda_graphs: bool = False


# --- loss pieces ----------------------------------------------------------


def masked_entropy(log_probs: Tensor, mask: Tensor) -> Tensor:
    """Entropy [B] of the candidate distribution over legal slots only.

    ``log_probs`` is [B, N] and ``mask`` is bool[B, N], True where the
    slot holds a real candidate. The distribution is renormalised over
    the legal slots before the entropy is taken, so the answer is the
    entropy of a genuine probability distribution even if the caller
    hands over log-probs that put mass on padding. For the network's own
    output the renormalisation is a no-op -- invalid slots hold
    ``MASK_LOGIT`` and come out at probability exactly zero -- and the
    point of doing it anyway is that the function then cannot be made
    wrong by a change elsewhere that stops the masking being exact.

    Everything is written with ``torch.where`` rather than a
    multiply-by-mask so that no padded term is ever formed: ``0 * -1e9``
    is a harmless -0.0, but ``0 * -inf`` is a NaN, and the difference
    between those two is one refactor of ``MASK_LOGIT``.
    """
    zero = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)
    probs = torch.where(mask, log_probs.exp(), zero)
    total = probs.sum(dim=-1, keepdim=True).clamp_min(_EPS)
    probs = probs / total
    # log(p / Z) = log p - log Z, on the legal slots; zero elsewhere.
    renormalised = torch.where(mask, log_probs - total.log(), zero)
    return -(probs * renormalised).sum(dim=-1)


def belief_target(obs: ObsBatch, privileged: Tensor) -> tuple[Tensor, Tensor]:
    """Where the cards the acting seat cannot see actually are.

    The head's five slots are named in ``model.py``: ``BELIEF_SEAT_1/2/3``
    are the three other seats in relative order, ``BELIEF_KITTY`` is the
    burial and ``BELIEF_PLAYED`` is the table. Built from two tensors,
    because no single one carries all five::

        slot 0 SEAT_1  = privileged[:, 1]          the seat after me
        slot 1 SEAT_2  = privileged[:, 2]          my partner
        slot 2 SEAT_3  = privileged[:, 3]          the seat before me
        slot 3 KITTY   = privileged[:, 4]
        slot 4 PLAYED  = obs.planes[:, PLANE_PLAYED:PLANE_KITTY].sum(1)

    then normalised per card type::

        total[b, c]     = sum_l counts[b, c, l]
        target[b, c, l] = counts[b, c, l] / total[b, c]  if total > 0
                          0                              if total = 0
        weight[b, c]    = 1.0 if total > 0 else 0.0

    Privileged row 0 -- the acting seat's own hand -- is *dropped*. It is
    known, not believed: it sits in the observation as
    ``planes[PLANE_HAND]``, so including it would give the head a free
    answer for the card types it can already read off its own input, and
    a card type the seat holds every copy of now scores weight 0 and
    leaves the loss entirely, which is correct.

    The counts are clamped at 1.0 rather than at an epsilon because they
    are integers: a nonzero total is at least 1, so the clamp is exact
    where it matters and only guards a division whose result is
    discarded.

    **The played slice spans planes 1..8, not 1..4.** ``PLANE_PLAYED``
    covers *completed* tricks only; the trick in progress lives in the
    four ``PLANE_TRICK`` planes. The two regions are contiguous, so
    ``PLANE_PLAYED:PLANE_KITTY`` is both of them, and it is the same
    span ``features._planes_from_plays`` writes them into.

    Taking only the completed four does not merely lose mass, it
    mislabels, because the loss renormalises whatever is left. A card
    type with one copy in the open trick and one in the partner's hand
    would come out as "certainly with the partner" when the truth is an
    even split. The error is invisible where a type's every unseen copy
    is already PLAYED -- dropping one and renormalising puts it back --
    and bites exactly where a type straddles the table and a hand.

    Measured over 524 real decisions from ``gen.episode.generate``:
    75% of decisions have a non-empty open trick, the completed-only
    variant violates the partition invariant on 56% of them, and about
    one card type per decision is handed an actively wrong distribution,
    with a slot off by as much as a full 2 copies. With the open trick
    included the five slots partition the unseen cards exactly on every
    decision, which is what
    ``test_belief_target_partitions_the_unseen_cards`` asserts::

        sum_l counts[b, c, l] == num_decks - own_hand[b, c]
    """
    played = obs.planes[:, PLANE_PLAYED:PLANE_KITTY].sum(dim=1, keepdim=True)
    hidden = privileged[:, 1:NUM_PRIVILEGED_ROWS]  # seats 1..3 then the kitty
    counts = torch.cat((hidden, played.to(hidden.dtype)), dim=1)  # [B, 5, 54]
    counts = counts.transpose(1, 2)  # [B, 54, 5]

    total = counts.sum(dim=-1, keepdim=True)  # [B, 54, 1]
    known = total > 0
    target = torch.where(known, counts / total.clamp_min(1.0), torch.zeros_like(counts))
    return target, known.squeeze(-1).to(counts.dtype)


def belief_cross_entropy(
    belief_log_probs: Tensor, target: Tensor, weight: Tensor
) -> Tensor:
    """Weighted mean cross-entropy over [B, 54] card types.

    Averaged over the card types that carry weight, not over all 54, so
    the loss does not shrink simply because a late-hand position has
    fewer cards left to place.
    """
    per_card = -(target * belief_log_probs).sum(dim=-1)  # [B, 54]
    return (per_card * weight).sum() / weight.sum().clamp_min(1.0)


def outcome_class(reward_level: Tensor) -> Tensor:
    """Team-signed level reward -> an outcome class index in [0, 7).

    ``rollout`` stores the hand's result as
    ``(attacker_gain - defender_gain) / 3``, signed for the acting
    seat's team, so the signed level swing is the stored value times
    three and lands on an integer in [-3, +3]. Shifting by three gives
    the seven classes ``NUM_OUTCOMES`` names::

        reward_level  -1.0  -2/3  -1/3   0.0  +1/3  +2/3  +1.0
        swing           -3    -2    -1     0    +1    +2    +3
        class            0     1     2     3     4     5     6

    Seat-relative, not attacker-relative: class 6 means *my team* went
    up three, which is the bucket ``hand_result`` calls (0, 3) for an
    attacking seat and the bucket it calls (3, 0) for a defending one.
    That is the right frame for a head reading a seat's own summary,
    which is written from that seat's point of view throughout.

    Rounded rather than truncated because the stored value is a float32
    third, and clamped because a caller is free to hand this function a
    row whose label is absent -- ``losses`` weights those out, but it
    still has to pass a legal class index to ``cross_entropy``.
    """
    swing = torch.round(reward_level.float() * MAX_LEVEL_GAIN)
    shifted = swing + MAX_LEVEL_GAIN
    return shifted.to(torch.int64).clamp_(0, NUM_OUTCOMES - 1)


def explained_variance(predicted: np.ndarray, actual: np.ndarray) -> float:
    """1 - Var(actual - predicted) / Var(actual); NaN when actual is flat.

    The usual critic diagnostic. 0 means the value head is no better than
    predicting the mean return, 1 means it is exact, and negative means
    it is worse than the mean -- which is the number that says a run has
    a credit-assignment bug rather than a slow critic.
    """
    y = np.asarray(actual, dtype=np.float64).reshape(-1)
    p = np.asarray(predicted, dtype=np.float64).reshape(-1)
    if y.size == 0:
        return float("nan")
    var_y = float(y.var())
    if var_y <= 0.0:
        return float("nan")
    return float(1.0 - ((y - p).var() / var_y))


# --- the learner ----------------------------------------------------------


def _bf16_supported(device: torch.device) -> bool:
    """Whether bf16 autocast is worth enabling on this device."""
    if device.type == "cuda":
        try:
            return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        except Exception:
            return False
    # The CPU autocast path builds bf16 everywhere torch does, and is
    # correct if not fast; leaving it on keeps the CPU smoke test
    # exercising the same code path the GPU run takes.
    return device.type == "cpu"


def _minibatches(
    order: np.ndarray, buffer: Any, size: int, buckets: int
) -> list[np.ndarray]:
    """Minibatch row indices for one epoch; see ``length_buckets``."""
    if buckets <= 1:
        return [order[s : s + size] for s in range(0, len(order), size)]
    lengths = np.asarray(buffer.history_len)[order]
    # A stable sort of an already shuffled order keeps rows of equal
    # length in random order, then the sorted run is cut into buckets.
    ranked = order[np.argsort(lengths, kind="stable")]
    out: list[np.ndarray] = []
    for part in np.array_split(ranked, buckets):
        part = part[torch.randperm(len(part)).numpy()] if len(part) else part
        out.extend(part[s : s + size] for s in range(0, len(part), size))
    perm = torch.randperm(len(out)).numpy()
    return [out[i] for i in perm]


def _check_picks(obs: ObsBatch) -> None:
    """Card mode's ``check_actions``: every step's recovered action legal."""
    actions = pick_actions(obs.candidates, obs.candidate_mask)
    legal = obs.candidate_mask.gather(2, actions.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    if not bool(legal[actions >= 0].all()):
        raise ValueError(
            "a stored pick sequence takes an illegal action; the rollout and the "
            "learner disagree about the pick masks"
        )


def _check_legal(obs: ObsBatch, batch: dict[str, Tensor]) -> None:
    """``PPOConfig.check_actions``, run eagerly beside a compiled loss."""
    if obs.candidate_mask.dim() == 3:
        _check_picks(obs)
        return
    action = batch["action"].to(obs.candidate_mask.device, torch.int64).reshape(-1, 1)
    legal = obs.candidate_mask.gather(1, action)
    if not bool(legal.all()):
        raise ValueError(
            f"{int((~legal).sum())} stored action(s) index an illegal candidate slot; "
            "the rollout and the learner disagree about the move list"
        )


def _make_optimiser(
    net: torch.nn.Module, cfg: PPOConfig, device: torch.device
) -> torch.optim.Optimizer:
    """AdamW, fused when this build and device will take it.

    Probed rather than predicted: whether ``fused`` is accepted depends
    on the torch version, the device type and the parameter dtypes, and
    every one of those has moved between releases.
    """
    params = [p for p in net.parameters() if p.requires_grad]
    kwargs: dict[str, Any] = {
        "lr": cfg.lr,
        "betas": tuple(cfg.betas),
        "eps": cfg.adam_eps,
        "weight_decay": cfg.weight_decay,
    }
    groups: Any = params
    branch = card_branch(getattr(net, "critic", None))
    if branch is not None and cfg.critic2_lr > 0:
        # A blend's card critic, or a cross critic's card branch: its
        # parameters come last in ``parameters()``, so the second group's
        # slots follow the first's in the saved state as they would in one
        # group.
        mine = {id(p) for p in branch.parameters()}
        groups = [
            {"params": [p for p in params if id(p) not in mine]},
            {"params": [p for p in params if id(p) in mine],
             "lr": cfg.critic2_lr, "critic2": True},
        ]
    try:
        return torch.optim.AdamW(groups, fused=True, **kwargs)
    except (RuntimeError, ValueError, TypeError):
        return torch.optim.AdamW(groups, **kwargs)


def set_lrs(opt: torch.optim.Optimizer, cfg: PPOConfig) -> None:
    """Each group's learning rate from ``cfg``: ``critic2_lr`` for a card
    branch's group (``model.card_branch``), ``lr`` for the rest. Called after loading a saved
    state, which brings back the rates it was saved with."""
    for group in opt.param_groups:
        group["lr"] = cfg.critic2_lr if group.get("critic2") else cfg.lr


_LOSS_KEYS = (
    "policy_loss",
    "value_loss",
    "entropy",
    "belief_loss",
    "own_value_loss",
    "outcome_loss_done",
    "total_loss",
    "approx_kl",
    "clip_fraction",
)


class PPOLearner:
    """Runs ``cfg.epochs`` passes of clipped PPO over a filled buffer.

    ::

        learner = PPOLearner(net, PPOConfig(), device, run=run)
        compute_gae(buffer, gamma=1.0, lam=0.95)
        metrics = learner.update(buffer)

    The optimiser is exposed as ``opt`` because the checkpointer saves
    and restores it by that name.
    """

    def __init__(
        self,
        net: ActorCritic,
        cfg: PPOConfig,
        device: torch.device | str,
        run: Any = None,
    ) -> None:
        self.net = net
        self.cfg = cfg
        self.device = torch.device(device)
        self.run = run
        self.opt = _make_optimiser(net, cfg, self.device)
        self.amp = bool(cfg.bf16) and _bf16_supported(self.device)
        self.graph = net
        # See ``PPOConfig.compile``. ``self.net`` stays the eager module,
        # so parameters, state_dict and the rollout address one object.
        self._losses = self.losses
        self.fixed = bool(cfg.compile or cfg.fixed_shapes)
        if cfg.compile:
            import torch._dynamo as dynamo

            # Eight widths per compiled function; room to spare.
            dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, 64)
            self._losses = torch.compile(self.losses, dynamic=False)
        # Optimiser steps taken, across every call to ``update``. Used as
        # the x-axis for the telemetry rows this learner logs.
        self.steps = 0
        self.updates = 0
        self._graphs = (
            StepGraphs(self.opt, int(cfg.minibatch), self.device)
            if cfg.cuda_graphs and self.device.type == "cuda" else None
        )
        # The device path's metric sums, kept across updates: a captured
        # step adds into them at a fixed address.
        self._acc: tuple[Tensor, Tensor, Tensor, Tensor] | None = None

    # -- one minibatch -----------------------------------------------------

    def losses(
        self, obs: ObsBatch, privileged: Tensor, batch: dict[str, Tensor],
        check: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Total loss and its parts for one minibatch.

        Returned with the autograd graph intact, so a test can take the
        gradient of a single component; ``update`` detaches when it reads
        the numbers out.

        Six terms: the clipped surrogate and the entropy bonus for the
        policy, the privileged critic's squared error for the baseline,
        and three auxiliaries on the actor's own summary -- belief,
        own value, outcome. Every parameter of ``ActorCritic`` is
        downstream of at least one of them, which is a property
        ``test_every_parameter_gets_a_gradient`` asserts rather than a
        property anyone should trust by inspection.

        **The outcome head is trained on ``done`` rows only**, which is
        why its metric is ``outcome_loss_done`` and not
        ``outcome_loss``. The label is the hand's level swing and
        ``reward_level`` carries it on the row flagged ``done`` and
        nowhere else; every other row of the trajectory holds 0.0, which
        is not a missing value but a real class -- the one meaning "the
        hand ended level". Feeding those rows in would teach the head
        that nineteen decisions in twenty end in a draw, which is false
        and is a worse error than not training on them at all.

        Broadcasting a hand's outcome back over every row of its own
        ``(episode, seat)`` group is the target one would rather have.
        It is not available here: a minibatch is a shuffled sample of
        rows and holds none of the rest of any group, so producing it
        would mean a grouping pass over the whole buffer before each
        update and four more fields (``episode``, ``seat``, ``done``,
        ``reward_level`` in full) on the ``PPOBuffer`` contract. What
        the restriction costs is the rows where the prediction is
        hardest -- mid-hand, where the head would shape the encoder
        most -- and what it buys is that the head is never trained
        against a label that is wrong. That is the right way round, and
        the broadcast is the obvious thing to do if this head is ever
        promoted from auxiliary to objective.
        """
        cfg = self.cfg
        action = batch["action"].to(self.device, torch.int64).reshape(-1, 1)
        old_logp = batch["logp"].to(self.device, torch.float32).reshape(-1)
        advantage = batch["advantage"].to(self.device, torch.float32).reshape(-1)
        returns = batch["ret"].to(self.device, torch.float32).reshape(-1)
        level = batch["reward_level"].to(self.device, torch.float32).reshape(-1)
        done = batch["done"].to(self.device, torch.bool).reshape(-1)

        # ``check`` is False where the caller has checked every row already
        # (``_update_on_device``): the check reads back to the host.
        cards = obs.candidate_mask.dim() == 3
        if cards:
            # Card-by-card play (E7): the action at each step is recovered
            # from the stored prefixes; a play's log-probability is the sum
            # of its steps'.
            actions = pick_actions(obs.candidates, obs.candidate_mask)
        if check and cfg.check_actions and not torch.compiler.is_compiling() and cards:
            _check_picks(obs)
        elif check and cfg.check_actions and not torch.compiler.is_compiling():
            legal = obs.candidate_mask.gather(1, action)
            if not bool(legal.all()):
                bad = int((~legal).sum())
                raise ValueError(
                    f"{bad} stored action(s) index an illegal candidate slot; "
                    "the rollout and the learner disagree about the move list"
                )

        # A blend's two critics are each fitted to the target (their mean is
        # the baseline the advantages were built with).
        blend = isinstance(getattr(self.net, "critic", None), BlendCritic)
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp
        ):
            out, value = self.graph(
                obs, privileged, detach_critic=cfg.detach_critic,
                **({"parts": True} if blend else {}),
            )

        # Out of autocast from here down: the reductions are float32.
        log_probs = out.log_probs.float()
        # ``None`` for an actor whose critic is a population's shared one,
        # trained apart (``train.critic_learner``): no value term here.
        value = None if value is None else value.float()

        if cards:
            new_logp = play_log_prob(log_probs, actions)
        else:
            new_logp = log_probs.gather(1, action).squeeze(1)
        log_ratio = new_logp - old_logp
        # Bounded before the exp; see ``_MAX_LOG_RATIO`` for why the
        # bound cannot touch a legitimate row. The count is reported so
        # that a run where it stops being zero says so on the dashboard
        # instead of only in the gradient norm.
        ratio_clamped = (log_ratio.abs() > _MAX_LOG_RATIO).sum()
        log_ratio = log_ratio.clamp(-_MAX_LOG_RATIO, _MAX_LOG_RATIO)
        ratio = log_ratio.exp()

        if cfg.normalise_adv and advantage.numel() > 1:
            # Per minibatch, which is what makes the scale of the policy
            # gradient independent of how large the returns happen to be
            # this round. Skipped for a single row, where the unbiased
            # standard deviation is NaN rather than small.
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        surrogate = torch.min(
            ratio * advantage,
            ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * advantage,
        )
        policy_loss = -surrogate.mean()
        if value is None:
            value_loss = returns.new_zeros(())
        elif value.dim() == 2:
            # A blend: the mean of its critics' squared errors, each its own.
            value_loss = (value - returns.unsqueeze(1)).square().mean()
        else:
            value_loss = F.mse_loss(value, returns)
        entropy = (
            pick_entropy(log_probs, obs.candidate_mask) if cards
            else masked_entropy(log_probs, obs.candidate_mask)
        ).mean()

        target, weight = belief_target(obs, privileged.float())
        belief_loss = belief_cross_entropy(out.belief_log_probs.float(), target, weight)

        # The actor's own value head, on the critic's target. A separate
        # term rather than a second call to ``value_loss`` because the
        # two predictions come from different information sets and only
        # one of them is the baseline the advantages were built with.
        own_value_loss = F.mse_loss(out.value.float(), returns)

        # Unlabelled rows are weighted out rather than indexed out: an
        # empty index would make the mean NaN, while a zero weight
        # leaves the term at exactly 0.0 and -- the part that matters --
        # leaves the head's parameters in the graph, so a minibatch that
        # happens to hold no terminal row still yields a gradient of
        # zeros rather than no gradient at all.
        outcome_weight = done.to(torch.float32)
        outcome_rows = outcome_weight.sum()
        per_row = F.cross_entropy(
            out.outcome_logits.float(), outcome_class(level), reduction="none"
        )
        outcome_loss = (per_row * outcome_weight).sum() / outcome_rows.clamp_min(1.0)

        total = (
            policy_loss
            + cfg.vf_coef * value_loss
            - cfg.ent_coef * entropy
            + cfg.belief_coef * belief_loss
            + cfg.own_value_coef * own_value_loss
            + cfg.outcome_coef * outcome_loss
        )

        with torch.no_grad():
            # Schulman's k3 estimator: unbiased, non-negative, and far
            # less noisy than the mean log-ratio, which is what makes it
            # usable as an early-stopping threshold.
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > cfg.clip).float().mean()

        parts = {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "belief_loss": belief_loss,
            "own_value_loss": own_value_loss,
            "outcome_loss_done": outcome_loss,
            "total_loss": total,
            "approx_kl": approx_kl,
            "clip_fraction": clip_fraction,
            "ratio": ratio,
            "outcome_rows": outcome_rows,
            "ratio_clamped": ratio_clamped,
        }
        return total, parts

    # -- one update --------------------------------------------------------

    def update(
        self, buffer: PPOBuffer, rows: np.ndarray | None = None,
        device_rows: Any = None,
    ) -> dict[str, float]:
        """``cfg.epochs`` shuffled passes over the buffer. -> metrics.

        Minibatch means are weighted by minibatch size, so a short tail
        batch does not count as much as a full one.

        ``rows`` restricts the update to a subset of the filled rows;
        ``None`` means all of them, which is what the loop passes. The
        subset exists so a caller can keep some hands out of the fit and
        then ask what the critic does on hands it never saw -- a
        question that cannot be asked once every row has been trained
        on. Which rows belong together is the caller's business: this
        method shuffles whatever it is given and makes no attempt to
        keep a hand or a seat intact.

        ``device_rows``, the buffer's rows already on the device
        (``buffer.DeviceRows``), moves the update there: see
        ``_update_on_device``. It is taken when the shapes are fixed and
        the optimiser is fused, and ignored otherwise.
        """
        cfg = self.cfg
        n = num_rows(buffer)
        if n == 0:
            raise ValueError("update() called on a buffer with no rows")
        if rows is None:
            selected = np.arange(n, dtype=np.int64)
        else:
            selected = np.asarray(rows).astype(np.int64, copy=False).reshape(-1)
            if selected.size == 0:
                raise ValueError("update() called with an empty row selection")
            if int(selected.min()) < 0 or int(selected.max()) >= n:
                raise IndexError(
                    f"rows {int(selected.min())}..{int(selected.max())} fall "
                    f"outside the buffer's {n} filled rows"
                )
        m = int(selected.size)

        # Against the *behaviour* critic's predictions, which is the
        # question worth asking: how well did the value function the
        # rollout ran with explain the returns it went on to earn.
        ev = explained_variance(
            np.asarray(buffer.value)[selected], np.asarray(buffer.ret)[selected]
        )
        if device_rows is not None and self.on_device_ok:
            return self._update_on_device(buffer, selected, ev, device_rows)

        size = max(1, int(cfg.minibatch))
        totals = {key: 0.0 for key in _LOSS_KEYS}
        totals["grad_norm"] = 0.0
        rows_seen = 0
        nonfinite = 0
        n_minibatches = 0
        epochs_run = 0
        early_stop = False
        kl_at_stop = 0.0
        # Row counts rather than row means, and only over the minibatches
        # that actually stepped. Both answer "how many", so averaging
        # them per row would say nothing.
        outcome_rows = 0
        ratio_clamped = 0

        self.net.train()
        skipped_ragged = 0
        for epoch in range(max(0, int(cfg.epochs))):
            order = selected[torch.randperm(m).numpy()]
            for idx in _minibatches(order, buffer, size, int(cfg.length_buckets)):
                if self.fixed and len(idx) != size and m >= size:
                    # A new size is a new graph; the ragged tails are a
                    # sliver of the rows (see ``PPOConfig.compile``).
                    skipped_ragged += len(idx)
                    continue
                obs, privileged, batch = buffer.as_torch(idx, self.device)
                if self.fixed:
                    width = history_bucket(int(np.asarray(buffer.history_len)[idx].max()))
                    obs = obs._replace(history=obs.history[:, :width].contiguous())
                    if cfg.check_actions and cfg.compile:
                        _check_legal(obs, batch)
                    with static_shapes():
                        loss, parts = self._losses(obs, privileged, batch)
                else:
                    loss, parts = self._losses(obs, privileged, batch)

                if cfg.target_kl is not None:
                    if float(parts["approx_kl"]) > float(cfg.target_kl):
                        # Discarded entirely: this minibatch contributes
                        # neither a step nor a metric.
                        early_stop = True
                        kl_at_stop = float(parts["approx_kl"])
                        break

                # A non-finite loss is refused before it can reach
                # the weights. `clip_grad_norm_` is not a guard:
                # with a NaN total norm the clip coefficient is
                # NaN, every gradient is multiplied by it, and
                # `step` writes NaN into the whole network. One bad
                # minibatch would end a run silently, hours before
                # anyone read the metrics.
                if not bool(torch.isfinite(loss)):
                    nonfinite += 1
                    continue

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.net.parameters(), cfg.max_grad_norm
                )
                if not bool(torch.isfinite(grad_norm)):
                    # The loss was finite and the gradient is not,
                    # which an overflow in the backward can do.
                    self.opt.zero_grad(set_to_none=True)
                    nonfinite += 1
                    continue

                self.opt.step()
                self.steps += 1

                k = int(idx.shape[0])
                rows_seen += k
                n_minibatches += 1
                for key in _LOSS_KEYS:
                    totals[key] += float(parts[key].detach()) * k
                totals["grad_norm"] += float(grad_norm) * k
                outcome_rows += int(parts["outcome_rows"])
                ratio_clamped += int(parts["ratio_clamped"])

            epochs_run = epoch + 1
            if early_stop:
                break

        metrics = self._finish(
            totals, rows_seen, ev, n_minibatches, epochs_run, early_stop, m,
            skipped_ragged, nonfinite, outcome_rows, ratio_clamped, kl_at_stop,
        )
        if self.run is not None:
            self.run.log({f"ppo/{k}": v for k, v in metrics.items()}, step=self.steps)
        return metrics

    def _finish(
        self, totals: dict[str, float], rows_seen: int, ev: float,
        n_minibatches: int, epochs_run: int, early_stop: bool, m: int,
        skipped_ragged: int, nonfinite: int, outcome_rows: int, ratio_clamped: int,
        kl_at_stop: float = 0.0,
    ) -> dict[str, float]:
        """The metrics of one update from its row-weighted sums."""
        self.updates += 1
        denominator = float(max(rows_seen, 1))
        metrics = {key: totals[key] / denominator for key in _LOSS_KEYS}
        metrics["grad_norm"] = totals["grad_norm"] / denominator
        metrics["explained_variance"] = ev
        metrics["lr"] = float(self.opt.param_groups[0]["lr"])
        metrics["n_minibatches"] = float(n_minibatches)
        metrics["epochs_run"] = float(epochs_run)
        metrics["early_stop"] = 1.0 if early_stop else 0.0
        # 0.0 when nothing was refused for its KL: a stop is always
        # above a positive threshold, so the zero cannot be mistaken.
        metrics["kl_at_stop"] = float(kl_at_stop)
        metrics["rows"] = float(m)
        metrics["skipped_ragged_rows"] = float(skipped_ragged)
        metrics["nonfinite_minibatches"] = float(nonfinite)
        # Counts, so they stay counts: zero clamped rows and zero
        # terminal rows are both true statements about an update that
        # took no step, where a zero *loss* would not be.
        # ``outcome_rows`` is what tells ``outcome_loss_done == 0.0``
        # apart from a head that saw no label and one that got the
        # answer right.
        metrics["outcome_rows"] = float(outcome_rows)
        metrics["ratio_clamped"] = float(ratio_clamped)
        # An update that took no step reports its losses as NaN
        # rather than as zero. Zero is a value the losses can
        # legitimately take, and an entropy of exactly 0.0 on a
        # dashboard reads as collapse rather than as 'not
        # measured'. ``approx_kl`` is the sharpest case: the one
        # thing an update stopped by ``target_kl`` certainly was is
        # *above* the threshold, so reporting 0.0 would invert it.
        if rows_seen == 0:
            for key in _LOSS_KEYS:
                metrics[key] = float("nan")
            metrics["grad_norm"] = float("nan")

        return metrics

    @property
    def on_device_ok(self) -> bool:
        """Whether ``update`` can run on ``DeviceRows`` without a read a
        minibatch: fixed shapes (the model then reads no length back) and
        a fused optimiser, which can skip a step on the device -- for a
        non-finite loss, and past ``target_kl``."""
        fused = bool(self.opt.param_groups[0].get("fused"))
        return self.fixed and fused

    def _update_on_device(
        self, buffer: PPOBuffer, selected: np.ndarray, ev: float, rows: Any
    ) -> dict[str, float]:
        """``update`` with every minibatch drawn on the device and nothing
        read back until the end.

        The host path reads about fifteen numbers a minibatch -- the two
        finiteness checks, the legal-action check, the losses for the
        metrics -- and each read waits for the device to drain. Here:

        * the legal-action check runs once, over every selected row;
        * a non-finite loss or gradient still refuses the step, on the
          device: the fused optimiser's ``found_inf`` skips it whole --
          weights, moments and step count untouched -- as the host path
          does by not calling ``step``;
        * past ``target_kl`` the same refusal stops the update: a flag on
          the device, set by the first minibatch over it, refuses that
          one and every one after, where the host path breaks out. The
          rest of that epoch is still computed, for nothing; the flag is
          read once an epoch, and a stopped update runs no further one;
        * the metrics are summed on the device, over the minibatches
          that stepped, and read once.

        Measured on an L40S (v6, one agent's 45k rows, compiled): 30.5 ms
        a minibatch on the host path, 20.9 ms here, which the kernel
        profile shows is the device's own time.
        """
        cfg = self.cfg
        dev = self.device
        size = max(1, int(cfg.minibatch))
        m = int(selected.size)
        lengths = np.asarray(buffer.history_len)
        if cfg.check_actions and rows.t["candidate_mask"].dim() == 3:
            sel = torch.from_numpy(selected).to(dev)
            prefix, mask = rows.t["candidates"][sel], rows.t["candidate_mask"][sel]
            actions = pick_actions(prefix, mask)
            legal = mask.gather(2, actions.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            if not bool(legal[actions >= 0].all()):
                raise ValueError(
                    "a stored pick sequence takes an illegal action; the rollout "
                    "and the learner disagree about the pick masks"
                )
        elif cfg.check_actions:
            sel = torch.from_numpy(selected).to(dev)
            legal = rows.t["candidate_mask"][sel, rows.t["action"][sel]]
            if not bool(legal.all()):
                raise ValueError(
                    f"{int((~legal).sum())} stored action(s) index an illegal candidate "
                    "slot; the rollout and the learner disagree about the move list"
                )

        keys = _LOSS_KEYS + ("grad_norm",)
        if self._acc is None:
            # Row-weighted sums; then rows stepped, minibatches stepped,
            # refused, outcome rows, clamped ratios; then whether the KL
            # has stopped the update, and the KL that did.
            self._acc = (torch.zeros(len(keys), device=dev),
                         torch.zeros(5, device=dev), torch.zeros((), device=dev),
                         torch.zeros(2, device=dev))
        sums, counts, zero, halt = self._acc
        sums.zero_()
        counts.zero_()
        halt.zero_()
        skipped_ragged = 0
        epochs_run = 0

        def body(pos: Tensor, width: int, k: int = size) -> None:
            """One step on rows ``pos``, nothing read back: what
            ``StepGraphs`` captures, and run as it is otherwise."""
            obs, privileged, batch = rows.rows(pos, width)
            with static_shapes():
                loss, parts = self._losses(obs, privileged, batch, check=False)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.net.parameters(), cfg.max_grad_norm
            )
            finite = torch.isfinite(loss) & torch.isfinite(grad_norm)
            ok = finite
            if cfg.target_kl is not None:
                # The host path's order: the KL first (a NaN one is not
                # over it), and after a stop nothing counts at all.
                kl = parts["approx_kl"].detach().float()
                was = halt[0] > 0
                stopped = was | (kl > float(cfg.target_kl))
                halt.copy_(torch.stack((
                    stopped.to(torch.float32),
                    torch.where(stopped & ~was, kl, halt[1]),
                )))
                ok = finite & ~stopped
                finite = finite | stopped  # not counted as refused
            self.opt.found_inf = (~ok).to(torch.float32)
            self.opt.step()
            values = torch.stack(
                [parts[key].detach().float() for key in _LOSS_KEYS]
                + [grad_norm.detach().float()]
            )
            sums.add_(torch.where(ok, values * k, zero))
            okf = ok.to(torch.float32)
            counts.add_(torch.stack((
                okf * k, okf, 1.0 - finite.to(torch.float32),
                torch.where(ok, parts["outcome_rows"].float(), zero),
                torch.where(ok, parts["ratio_clamped"].float(), zero),
            )))

        self.net.train()
        try:
            for epoch in range(max(0, int(cfg.epochs))):
                order = selected[torch.randperm(m).numpy()]
                batches = []
                for idx in _minibatches(order, buffer, size, int(cfg.length_buckets)):
                    if len(idx) != size and m >= size:
                        skipped_ragged += len(idx)
                        continue
                    batches.append(idx)
                epochs_run = epoch + 1
                if not batches:
                    continue
                # One upload of the epoch's indices; each minibatch is a view.
                flat = torch.from_numpy(np.concatenate(batches)).to(dev)
                lo = 0
                for idx in batches:
                    k = len(idx)
                    pos = flat[lo : lo + k]
                    lo += k
                    width = history_bucket(int(lengths[idx].max()))
                    if self._graphs is not None and k == self._graphs.size:
                        self._graphs.step(body, pos, width, rows)
                    else:
                        self.opt.zero_grad(set_to_none=True)
                        body(pos, width, k)
                if cfg.target_kl is not None and bool(halt[0] > 0):
                    break
        finally:
            # A later host-path step must not inherit the last verdict.
            if hasattr(self.opt, "found_inf"):
                del self.opt.found_inf

        got = torch.cat((sums, counts, halt)).tolist()
        totals = dict(zip(keys, got[: len(keys)]))
        rows_seen, n_steps, refused, outcome_rows, ratio_clamped = (
            int(round(x)) for x in got[len(keys): len(keys) + 5]
        )
        stopped = got[-2] > 0
        self.steps += n_steps
        metrics = self._finish(
            totals, rows_seen, ev, n_steps, epochs_run, stopped, m,
            skipped_ragged, refused, outcome_rows, ratio_clamped,
            got[-1] if stopped else 0.0,
        )
        if self.run is not None:
            self.run.log({f"ppo/{k}": v for k, v in metrics.items()}, step=self.steps)
        return metrics

