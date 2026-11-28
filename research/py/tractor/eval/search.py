"""Determinized search at inference time, around the trained policy.

The strongest fair bots (``smart-v18`` and its descendants) do one thing
the network does not: before they move, they sample deals consistent
with what their seat can see, try their candidate moves in each, and
keep the one that does best on average. The network moves in a single
forward pass. This wraps it in the same loop, with every hand-tuned
piece replaced by a learned one:

1. **Worlds.** ``sample_world`` deals the cards this seat has not seen
   to the other three hands (and to the kitty, unless this seat is the
   landlord and buried it), respecting the two things public play
   reveals: how many cards each seat still holds, and which suits a seat
   has shown itself out of.

2. **Candidates.** The policy's own top ``top_k`` moves by prior. A
   decision with one legal move, or where the policy already puts
   ``confident`` of its mass on one move, is not searched.

3. **Simulation.** In each world, each candidate is played and the
   policy then plays every seat -- each from its own view of that world
   -- until ``extra_tricks`` more tricks have closed after the current
   one.

4. **Leaf value.** The points those tricks settled, signed for the
   searching team, plus the privileged critic's estimate of the points
   still to come *in that world* -- the one place a value network that
   reads all four hands is exactly what is wanted. A hand that ends
   inside the simulation is scored on what it actually settled,
   including the kitty bonus, which the points-only reward never sees.

Every candidate is scored against the same worlds, so the comparison
between candidates carries no sampling noise from the deal.

The search itself (``search_plays``) does not know how the network
chooses a play. It asks a *policy* for two things -- the greedy play of
the seat to act in each of a batch of states, and the critic's value
there -- and is handed the root's candidate plays and their prior. The
candidate-list network is ``CandidatePolicy``; a card-by-card network
(research/E7.md) supplies its own, with the root's plays from a beam over
picks. ``search_move`` is the candidate-list entry point.

Nothing here reads a hidden card. The sampler takes the searching
seat's hand, the public record and the hand *sizes* from the state; the
other seats' actual holdings are overwritten before the simulation
starts. ``tests/test_search.py`` holds that to account by re-dealing the
hidden cards and demanding identical worlds and an identical choice.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

import numpy as np
import torch

from ..nn.features import POINTS_PER_DECK, Cache
from ..nn.model import BELIEF_KITTY, ModelConfig
from ..rules.cards import NUM_SUITS, NUM_TYPES
from ..rules.combos import play_suit
from ..sim.actions import MoveSet
from ..sim.state import NUM_SEATS, PlayState, team_of
from ..train.buffer import obs_batch_from_arrays
from ..train.rollout import _evaluate, _InFlight, _pack

__all__ = [
    "SearchConfig", "known_voids", "sample_world", "search_move", "search_plays",
    "CandidatePolicy", "SearchPolicy", "WORLD_PRIORS", "belief_tilt",
]

# The critic is trained on per-seat trick credit of +/- p / (2 * deck
# points), so its value times this is the future point margin of the
# seat's team. See the reward section of train/rollout.py.
def _value_to_points(num_decks: int) -> float:
    return 2.0 * POINTS_PER_DECK * num_decks

# Retries before a sampler that keeps painting itself into a corner
# gives up on the void constraints. A dead end needs a seat's capacity
# to be exhausted by the cards only it may hold, which the most-
# constrained-first order makes rare.
MAX_SAMPLE_ATTEMPTS = 32

# Effective suits: the four plain suits, then trump.
NUM_EFF_SUITS = NUM_SUITS + 1


@dataclass(frozen=True)
class SearchConfig:
    """How much search to spend per decision."""

    worlds: int = 8
    top_k: int = 3
    # Tricks simulated past the current one before the critic judges
    # the position. 0 stops when the current trick closes.
    extra_tricks: int = 0
    # Skip the search when the policy's top move already has this much
    # probability. 1.0 or more searches every decision with a choice.
    confident: float = 0.9
    # Adaptive budget (2026-11-25): while the best and second-best tried
    # moves are within ``resolve_z`` standard errors of each other (paired
    # over the worlds), draw ``worlds`` more, up to ``max_worlds`` in all.
    # 0 keeps the budget fixed at ``worlds``, as every search before.
    max_worlds: int = 0
    resolve_z: float = 2.0
    # Where the worlds come from (2026-11-25). "uniform": every deal the
    # public record allows, weighted only by the room left in each hand,
    # as every search before. "belief": tilted toward the searching
    # seat's belief head -- the policy's own forecast of where each card
    # it cannot see is, read from that seat's observation alone
    # (``SearchPolicy.belief``, ``sample_world``'s ``belief``).
    world_prior: str = "uniform"

    def __post_init__(self) -> None:
        if self.world_prior not in WORLD_PRIORS:
            raise ValueError(f"world_prior must be one of {WORLD_PRIORS}, not {self.world_prior!r}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


WORLD_PRIORS = ("uniform", "belief")

# A belief-tilted world mixes this much of the room share back into the
# belief head's forecast, so a card the head is sure of but wrong about
# can still be dealt where it is. Chosen on the offline check
# (scripts/belief_check.py).
BELIEF_FLOOR = 0.1


@dataclass
class World:
    hands: np.ndarray  # int8[4, 54]; the searching seat's row is its real hand
    kitty: np.ndarray  # int8[54]
    relaxed: bool  # a void constraint had to be broken to place every card


def known_voids(state: PlayState) -> np.ndarray:
    """bool[4, 5]: seats that have shown themselves out of a suit.

    A follower that answered a lead of ``n`` cards in suit ``s`` with
    fewer than ``n`` cards of ``s`` played every ``s`` it held (the
    follow rules require it), so it holds none from then on. Read from
    the public record only: the closed tricks and the one in progress.
    """
    voids = np.zeros((NUM_SEATS, NUM_EFF_SUITS), dtype=bool)
    tricks = [(t.leader, t.plays) for t in state.tricks]
    if state.trick_plays:
        tricks.append((state.trick_leader, state.trick_plays))
    for leader, plays in tricks:
        if not plays:
            continue
        lead = plays[0]
        suit = play_suit(lead, state.ctx)
        if suit is None:
            continue
        need = int(lead.sum())
        mask = state.ctx.suit_mask[suit]
        for i in range(1, len(plays)):
            if int((plays[i] * mask).sum()) < need:
                voids[(leader + i) % NUM_SEATS, suit] = True
    return voids


def belief_tilt(belief: np.ndarray, seat: int, others: Sequence[int], knows_kitty: bool,
                sizes: Sequence[int], floor: float = BELIEF_FLOOR) -> np.ndarray:
    """float64[54, L]: how much more likely the belief head finds each
    card type in each of ``sample_world``'s locations than the room
    share alone does.

    ``belief`` is the head's probabilities, [54, 5] in its relative
    slots (``nn.model.BELIEF_*``: the next seat, the partner, the seat
    before, the kitty, the table). The table is public and dropped, as
    is the kitty for the landlord; what is left is renormalised per
    card, mixed with the room share at ``floor``, and divided by that
    share. A belief that only repeats the room share is a tilt of 1
    everywhere, and the tilted sampler is then the uniform one."""
    slots = [(s - seat) % NUM_SEATS - 1 for s in others]
    if not knows_kitty:
        slots.append(BELIEF_KITTY)
    p = np.asarray(belief, dtype=np.float64)[:, slots]
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    share = np.asarray(sizes, dtype=np.float64)
    share = share / max(float(share.sum()), 1.0)
    p = (1.0 - floor) * p + floor * share
    return np.where(share > 0, p / np.where(share > 0, share, 1.0), 0.0)


def sample_world(state: PlayState, seat: int, rng: np.random.Generator,
                 belief: np.ndarray | None = None) -> World:
    """Deal every card ``seat`` has not seen, consistently with public play.

    Locations are the three other hands, sized as they stand, and the
    kitty unless ``seat`` is the landlord (who buried it and so knows
    it). Cards are placed most-constrained first, each into an allowed
    location with probability proportional to the room left there --
    times, given ``belief`` (the seat's belief head, [54, 5]; see
    ``belief_tilt``), how much likelier the head finds the card there.
    The constraints are the same either way.
    """
    unseen = state.unseen_from(seat).astype(np.int64)
    others = [s for s in range(NUM_SEATS) if s != seat]
    sizes = [int(state.hands[s].sum()) for s in others]
    knows_kitty = seat == state.landlord
    if not knows_kitty:
        sizes.append(int(state.kitty.sum()))
    if int(unseen.sum()) != sum(sizes):
        raise RuntimeError(
            f"seat {seat} has {int(unseen.sum())} unseen cards for "
            f"{sum(sizes)} hidden places"
        )

    voids = known_voids(state)
    eff = state.ctx.eff
    cards = np.repeat(np.arange(NUM_TYPES), unseen)
    # allowed[i, loc]: may card i go to location loc.
    allowed = np.ones((cards.size, len(sizes)), dtype=bool)
    for j, s in enumerate(others):
        allowed[:, j] = ~voids[s, eff[cards]]
    tilt = (None if belief is None
            else belief_tilt(belief, seat, others, knows_kitty, sizes)[cards])

    relaxed = False
    for attempt in range(MAX_SAMPLE_ATTEMPTS + 1):
        if attempt == MAX_SAMPLE_ATTEMPTS:
            allowed[:] = True
            relaxed = True
        room = np.array(sizes, dtype=np.int64)
        # Most constrained first; random within a tie, so no card type
        # is systematically placed before another.
        order = np.lexsort((rng.random(cards.size), allowed.sum(axis=1)))
        where = np.empty(cards.size, dtype=np.int64)
        ok = True
        for i in order:
            weight = room * allowed[i]
            if tilt is None:
                total = int(weight.sum())
                if total == 0:
                    ok = False
                    break
                loc = int(np.searchsorted(np.cumsum(weight), rng.random() * total, side="right"))
            else:
                cum = np.cumsum(weight * tilt[i])
                if not cum[-1] > 0:
                    ok = False
                    break
                # side="right" never lands on a zero-weight location.
                loc = int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))
            where[i] = loc
            room[loc] -= 1
        if ok:
            break

    hands = state.hands.copy()
    for j, s in enumerate(others):
        hands[s] = np.bincount(cards[where == j], minlength=NUM_TYPES).astype(np.int8)
    if knows_kitty:
        kitty = state.kitty.copy()
    else:
        kitty = np.bincount(cards[where == len(others)], minlength=NUM_TYPES).astype(np.int8)
    return World(hands=hands, kitty=kitty, relaxed=relaxed)


def _in_world(state: PlayState, world: World) -> PlayState:
    sim = state.clone()
    sim.hands = world.hands.copy()
    sim.kitty = world.kitty.copy()
    return sim


class SearchPolicy(Protocol):
    """What ``search_plays`` needs from a network."""

    def play(self, states: Sequence[PlayState]) -> list[np.ndarray]:
        """The greedy play (int8[54]) of the seat to act in each state."""
        ...

    def value(self, states: Sequence[PlayState]) -> np.ndarray:
        """float64[n]: the critic's value for the seat to act in each state,
        in its training units (per-seat trick credit)."""
        ...

    # Read only by a search with ``world_prior="belief"``:
    # belief(state) -> float64[54, 5], the belief head's probabilities for
    # the seat to act, from that seat's own observation.


def _batch(sims: Sequence[PlayState], cache: Cache, cfg: ModelConfig, device: Any,
           moves: Sequence[Any] | None = None):
    """``moves`` are the candidate lists already built (``None``: build
    them; an empty ``MoveSet`` per state for a value-only batch)."""
    if moves is None:
        packed = [_pack(_InFlight(state=s, episode=0), cache, cfg) for s in sims]
    else:
        packed = [_pack(_InFlight(state=s, episode=0), cache, cfg, moves=m)
                  for s, m in zip(sims, moves)]
    obs = obs_batch_from_arrays(
        np.stack([p.history for p in packed]),
        np.array([p.history_len for p in packed], dtype=np.int64),
        np.stack([p.context for p in packed]),
        np.stack([p.unseen for p in packed]),
        np.stack([p.planes for p in packed]),
        np.stack([p.cards for p in packed]),
        np.stack([p.candidates for p in packed]),
        np.stack([p.candidate_mask for p in packed]),
        device=device,
    )
    privileged = torch.from_numpy(
        np.stack([p.privileged for p in packed]).astype(np.float32)
    ).to(device)
    return packed, obs, privileged


_NO_MOVES = MoveSet(moves=[np.zeros(NUM_TYPES, dtype=np.int8)])


class CandidatePolicy:
    """The candidate-list network as search uses it: greedy over the
    simulator's candidate list (``legal_moves``, the rollout's cap), as
    the evaluation plays, and the privileged critic at the leaves.

    ``fast`` runs ``eval.fastnet.SearchNet`` -- the same function without
    the work search does not read -- and ``False`` the training forward.
    ``bf16`` runs the forwards under bfloat16 autocast (CPU or GPU).
    """

    def __init__(self, net: Any, cache: Cache, cfg: ModelConfig, device: Any,
                 fast: bool = True, bf16: bool = False) -> None:
        if getattr(net, "actor", None) is not None and net.critic is None:
            raise ValueError(
                "search scores leaves with the critic, and this network has none "
                "(a population agent's critic is the population's shared one)"
            )
        self.net = net
        self.cache = cache
        self.cfg = cfg
        self.device = torch.device(device)
        self.bf16 = bool(bf16)
        self.fast = None
        if fast and getattr(net, "actor", None) is not None:
            from .fastnet import SearchNet

            self.fast = SearchNet(net)

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16)

    def play(self, states: Sequence[PlayState]) -> list[np.ndarray]:
        out: list[np.ndarray | None] = [None] * len(states)
        choose: list[int] = []
        moves: list[Any] = []
        for i, s in enumerate(states):
            options = s.legal_moves(cap=self.cfg.max_candidates)
            if len(options.moves) == 1:
                out[i] = options.moves[0]
            else:
                choose.append(i)
                moves.append(options)
        if choose:
            packed, obs, privileged = _batch(
                [states[i] for i in choose], self.cache, self.cfg, self.device, moves
            )
            with torch.no_grad(), self._autocast():
                if self.fast is not None:
                    logits = self.fast.logits(obs)
                else:
                    logits = _evaluate(self.net, obs, privileged)[0].logits
            # Greedy, as the evaluation plays; padded slots sit at
            # MASK_LOGIT and cannot win the argmax.
            slots = logits.float().argmax(dim=1).cpu().numpy()
            for i, p, slot in zip(choose, packed, slots):
                out[i] = p.moves.moves[int(slot)]
        return out  # type: ignore[return-value]

    def value(self, states: Sequence[PlayState]) -> np.ndarray:
        if not states:
            return np.zeros(0, dtype=np.float64)
        # The critic reads no candidates: a placeholder stands in for the
        # list rather than enumerating one per leaf.
        empty = None if self.fast is None else [_NO_MOVES] * len(states)
        _packed, obs, privileged = _batch(states, self.cache, self.cfg, self.device, empty)
        with torch.no_grad(), self._autocast():
            if self.fast is not None:
                value = self.fast.value(obs, privileged)
            else:
                value = _evaluate(self.net, obs, privileged)[1]
        if value is None:
            raise ValueError("search scores leaves with the critic, and this network has none")
        return value.float().cpu().numpy().astype(np.float64)

    def belief(self, state: PlayState) -> np.ndarray:
        """float64[54, 5]: the belief head's location probabilities for
        the seat to act. The actor tower alone, which reads the seat's
        observation and nothing privileged."""
        _packed, obs, _privileged = _batch([state], self.cache, self.cfg, self.device)
        with torch.no_grad(), self._autocast():
            out = getattr(self.net, "actor", self.net)(obs)
        return out.belief_log_probs[0].float().exp().cpu().numpy().astype(np.float64)


def search_move(
    net: Any,
    state: PlayState,
    moves: list[np.ndarray],
    log_prior: np.ndarray,
    search: SearchConfig,
    rng: np.random.Generator,
    cache: Cache,
    cfg: ModelConfig,
    device: Any,
    worlds: list[World] | None = None,
    details: dict | None = None,
    policy: SearchPolicy | None = None,
) -> tuple[int, bool]:
    """``(index into moves, searched)`` for the seat to act in ``state``:
    ``search_plays`` with the candidate-list network (``CandidatePolicy``)
    unless ``policy`` is given.

    ``worlds`` replaces the sampled worlds, and ``details`` (a dict) is
    filled with the candidates searched, the per-world scores and their
    means: both for checking another implementation against this one
    (research/py/test_zero_search_parity.py). Neither changes a search
    that does not pass them.
    """
    if policy is None:
        policy = CandidatePolicy(net, cache, cfg, device)
    return search_plays(policy, state, moves, log_prior, search, rng,
                        worlds=worlds, details=details)


def search_plays(
    policy: SearchPolicy,
    state: PlayState,
    plays: Sequence[np.ndarray],
    log_prior: np.ndarray,
    search: SearchConfig,
    rng: np.random.Generator,
    worlds: list[World] | None = None,
    details: dict | None = None,
) -> tuple[int, bool]:
    """``(index into plays, searched)`` for the seat to act in ``state``.

    ``plays`` are the root's candidate plays (int8[54] each) and
    ``log_prior`` the policy's log-probability of each: a candidate list
    and its log-softmax, or a beam's top plays and their summed pick
    log-probabilities. Nothing else here depends on how the policy
    chooses.
    """
    order = np.argsort(-log_prior, kind="stable")
    best = int(order[0])
    if len(plays) <= 1 or float(np.exp(log_prior[best])) >= search.confident:
        return best, False
    top = [int(i) for i in order[: search.top_k]]
    if len(top) == 1:
        return best, False

    seat = int(state.to_act)
    team = team_of(seat)
    start = len(state.tricks)
    stop = start + 1 + search.extra_tricks

    given = worlds is not None
    belief = None
    if not given and search.world_prior == "belief":
        belief = policy.belief(state)  # type: ignore[attr-defined]
    if worlds is None:
        worlds = [sample_world(state, seat, rng, belief) for _ in range(search.worlds)]
    scores = _score_worlds(policy, state, plays, top, worlds, team, start, stop)  # [W, K]
    # More worlds while the top two are not yet told apart. Never for
    # worlds handed in: those are a fixed comparison.
    while not given and len(scores) < search.max_worlds and not _resolved(scores, search.resolve_z):
        extra = [sample_world(state, seat, rng, belief)
                 for _ in range(min(search.worlds, search.max_worlds - len(scores)))]
        scores = np.concatenate(
            [scores, _score_worlds(policy, state, plays, top, extra, team, start, stop)])

    mean = scores.mean(axis=0)
    if details is not None:
        details.update(top=top, scores=scores.reshape(-1).copy(), mean=mean.copy(),
                       worlds=int(len(scores)))
    # Ties go to the policy's preference, which is `top`'s order.
    return top[int(np.argmax(mean))], True


def _resolved(scores: np.ndarray, z: float) -> bool:
    """Is the best tried move ahead of the second by ``z`` standard errors
    of their paired per-world difference? ``scores`` is [worlds, moves]."""
    if scores.shape[1] < 2 or scores.shape[0] < 2:
        return True
    order = np.argsort(-scores.mean(axis=0), kind="stable")
    d = scores[:, order[0]] - scores[:, order[1]]
    se = d.std(ddof=1) / np.sqrt(len(d))
    return bool(d.mean() >= z * se)


def _score_worlds(policy: SearchPolicy, state: PlayState, plays: Sequence[np.ndarray],
                  top: list[int], worlds: list[World], team: int, start: int,
                  stop: int) -> np.ndarray:
    """Every tried move's score in every world, for the searching team:
    points settled from ``start`` on, plus the critic's future margin
    where the simulation stops short of the end. -> float64[W, K]."""
    sims: list[PlayState] = []
    for world in worlds:
        for i in top:
            sim = _in_world(state, world)
            sim.step(plays[i])
            sims.append(sim)

    # Play every simulation forward in lockstep: one batched forward per
    # ply over the simulations that still have a real choice to make.
    while True:
        live = [s for s in sims if not s.done and len(s.tricks) < stop]
        if not live:
            break
        for s, play in zip(live, policy.play(live)):
            s.step(play)

    # Leaf values: the critic's future margin for the seat to act, signed
    # for the searching team. Finished hands have nothing to come.
    future = np.zeros(len(sims), dtype=np.float64)
    open_rows = [k for k, s in enumerate(sims) if not s.done]
    if open_rows:
        value = policy.value([sims[k] for k in open_rows])
        for k, v in zip(open_rows, value):
            sign = 1.0 if team_of(int(sims[k].to_act)) == team else -1.0
            future[k] = sign * float(v) * _value_to_points(state.num_decks)

    scores = np.zeros(len(sims), dtype=np.float64)
    for k, s in enumerate(sims):
        settled = 0.0
        for t in s.tricks[start:]:
            settled += t.points if team_of(t.winner) == team else -t.points
        if s.done:
            bonus = s.attacker_points - s.trick_points_attacker
            attackers = team != s.defenders
            settled += bonus if attackers else -bonus
        scores[k] = settled + future[k]
    return scores.reshape(len(worlds), len(top))
