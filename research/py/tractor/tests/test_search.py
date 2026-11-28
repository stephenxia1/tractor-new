"""Inference-time search: fair worlds, and no reading of hidden cards."""

from __future__ import annotations

import numpy as np
import torch

import pytest

from ..eval.search import (
    CandidatePolicy, SearchConfig, belief_tilt, known_voids, sample_world, search_move,
)
from ..gen.episode import generate
from ..nn.features import Cache
from ..nn.model import ActorCritic, ModelConfig
from ..rules.cards import full_deck
from ..sim.state import NUM_SEATS, PlayState


def _midhand(seed: int, plies: int) -> PlayState:
    """A position reached by random legal play, so voids have had a chance."""
    rng = np.random.default_rng(seed)
    state, _ = generate(rng)
    for _ in range(plies):
        moves = state.legal_moves(cap=128).moves
        state.step(moves[int(rng.integers(len(moves)))])
    return state


def _redeal_hidden(state: PlayState, seat: int, seed: int) -> PlayState:
    """The same position with every card ``seat`` cannot see moved around.

    Sizes are kept and nothing else is: the new holdings may even break
    the voids public play implies, which is the point -- a search that
    only reads what the seat can see cannot tell the difference.
    """
    rng = np.random.default_rng(seed)
    out = state.clone()
    others = [s for s in range(NUM_SEATS) if s != seat]
    places = list(others)
    pool = sum((state.hands[s].astype(np.int64) for s in others), np.zeros(54, np.int64))
    if seat != state.landlord:
        pool = pool + state.kitty
        places.append(-1)
    cards = np.repeat(np.arange(54), pool)
    rng.shuffle(cards)
    at = 0
    for s in places:
        size = int(state.kitty.sum()) if s == -1 else int(state.hands[s].sum())
        counts = np.bincount(cards[at : at + size], minlength=54).astype(np.int8)
        at += size
        if s == -1:
            out.kitty = counts
        else:
            out.hands[s] = counts
    return out


def test_voids_are_true_of_the_real_hands() -> None:
    """Every void inferred from public play holds in the actual deal."""
    for seed in range(20):
        state = _midhand(seed, plies=60)
        voids = known_voids(state)
        for s in range(NUM_SEATS):
            for suit in np.nonzero(voids[s])[0]:
                held = int((state.hands[s] * state.ctx.suit_mask[suit]).sum())
                assert held == 0, (seed, s, suit)


def test_a_world_conserves_the_deck_and_the_constraints() -> None:
    for seed in range(20):
        state = _midhand(seed, plies=int(np.random.default_rng(seed).integers(1, 80)))
        seat = int(state.to_act)
        world = sample_world(state, seat, np.random.default_rng(seed))
        # The seat's own hand is untouched, and every other hand is the
        # size it really is.
        assert np.array_equal(world.hands[seat], state.hands[seat])
        for s in range(NUM_SEATS):
            assert int(world.hands[s].sum()) == int(state.hands[s].sum())
        assert int(world.kitty.sum()) == int(state.kitty.sum())
        if seat == state.landlord:
            assert np.array_equal(world.kitty, state.kitty)
        # Hands, kitty and the table add up to the whole deck.
        total = world.hands.sum(axis=0).astype(np.int64) + world.kitty + state.played_total
        assert np.array_equal(total, full_deck(state.num_decks))
        # Nobody is dealt a suit they have shown themselves out of.
        if not world.relaxed:
            voids = known_voids(state)
            for s in range(NUM_SEATS):
                for suit in np.nonzero(voids[s])[0]:
                    assert int((world.hands[s] * state.ctx.suit_mask[suit]).sum()) == 0


def test_worlds_do_not_depend_on_the_hidden_cards() -> None:
    """Re-dealing what the seat cannot see changes nothing it samples."""
    for seed in range(20):
        state = _midhand(seed, plies=40)
        seat = int(state.to_act)
        other = _redeal_hidden(state, seat, seed + 1000)
        a = sample_world(state, seat, np.random.default_rng(7))
        b = sample_world(other, seat, np.random.default_rng(7))
        assert np.array_equal(a.hands, b.hands)
        assert np.array_equal(a.kitty, b.kitty)


def test_the_search_does_not_read_the_hidden_cards() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    net = ActorCritic(cfg).eval()
    search = SearchConfig(worlds=3, top_k=3, confident=1.1)
    chosen = 0
    for seed in range(6):
        state = _midhand(seed, plies=30)
        moves = list(state.legal_moves(cap=cfg.max_candidates).moves)
        if len(moves) < 2:
            continue
        # A prior that is flat, so the search -- not the prior -- decides.
        prior = np.full(len(moves), -np.log(len(moves)))
        seat = int(state.to_act)
        other = _redeal_hidden(state, seat, seed + 99)
        picks = [
            search_move(net, s, moves, prior, search, np.random.default_rng(3),
                        Cache(), cfg, "cpu")
            for s in (state, other)
        ]
        assert picks[0] == picks[1], seed
        assert picks[0][1] is True
        assert 0 <= picks[0][0] < len(moves)
        chosen += 1
    assert chosen >= 3


def test_the_search_leaves_easy_decisions_to_the_policy() -> None:
    cfg = ModelConfig()
    net = ActorCritic(cfg).eval()
    state = _midhand(0, plies=30)
    moves = list(state.legal_moves(cap=cfg.max_candidates).moves)
    rng = np.random.default_rng(0)
    # One legal move: nothing to search.
    assert search_move(net, state, moves[:1], np.zeros(1), SearchConfig(),
                       rng, Cache(), cfg, "cpu") == (0, False)
    # A confident prior: its choice stands.
    if len(moves) >= 2:
        prior = np.full(len(moves), np.log(0.01 / (len(moves) - 1)))
        prior[1] = np.log(0.99)
        assert search_move(net, state, moves, prior, SearchConfig(confident=0.9),
                           rng, Cache(), cfg, "cpu") == (1, False)


def _random_belief(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.full(5, 0.5), size=54)


def test_a_belief_world_keeps_every_constraint() -> None:
    """The belief prior moves cards between allowed places, never out of them."""
    for seed in range(20):
        state = _midhand(seed, plies=int(np.random.default_rng(seed).integers(1, 80)))
        seat = int(state.to_act)
        world = sample_world(state, seat, np.random.default_rng(seed), _random_belief(seed))
        assert np.array_equal(world.hands[seat], state.hands[seat])
        for s in range(NUM_SEATS):
            assert int(world.hands[s].sum()) == int(state.hands[s].sum())
        assert int(world.kitty.sum()) == int(state.kitty.sum())
        if seat == state.landlord:
            assert np.array_equal(world.kitty, state.kitty)
        total = world.hands.sum(axis=0).astype(np.int64) + world.kitty + state.played_total
        assert np.array_equal(total, full_deck(state.num_decks))
        if not world.relaxed:
            voids = known_voids(state)
            for s in range(NUM_SEATS):
                for suit in np.nonzero(voids[s])[0]:
                    assert int((world.hands[s] * state.ctx.suit_mask[suit]).sum()) == 0


def test_a_belief_that_repeats_the_room_share_is_no_tilt() -> None:
    sizes = [10, 12, 0, 8]
    share = np.array(sizes, dtype=np.float64) / sum(sizes)
    belief = np.zeros((54, 5))
    # Seat 1 searching: others 0, 2, 3 are relative slots 2, 0, 1; then the kitty.
    belief[:, [2, 0, 1, 3]] = share
    belief[:, 4] = 0.3  # the table: dropped
    tilt = belief_tilt(belief, 1, [0, 2, 3], False, sizes)
    np.testing.assert_allclose(tilt[:, share > 0], 1.0)
    assert np.all(tilt[:, share == 0] == 0.0)


def test_a_belief_pulls_a_card_toward_where_it_puts_it() -> None:
    """At the start of play (no voids yet), a head sure that one seat
    holds a card type gets that type dealt there far more often than the
    room share does."""
    state = _midhand(3, plies=0)
    seat = int(state.to_act)
    target = [s for s in range(NUM_SEATS) if s != seat][0]
    slot = (target - seat) % NUM_SEATS - 1
    unseen = state.unseen_from(seat)
    c = int(np.argmax(unseen))
    lean = np.full((54, 5), 0.2)
    lean[c] = 0.01
    lean[c, slot] = 0.96

    def share(belief):
        dealt = [sample_world(state, seat, np.random.default_rng(k), belief).hands[target][c]
                 for k in range(300)]
        return float(np.mean(dealt)) / int(unseen[c])

    assert share(lean) > share(None) + 0.3


def test_belief_worlds_do_not_depend_on_the_hidden_cards() -> None:
    """The belief is read from the seat's own view: re-dealing what it
    cannot see changes neither the belief nor the worlds it tilts."""
    torch.manual_seed(0)
    cfg = ModelConfig()
    net = ActorCritic(cfg).eval()
    policy = CandidatePolicy(net, Cache(), cfg, "cpu")
    for seed in range(6):
        state = _midhand(seed, plies=40)
        seat = int(state.to_act)
        other = _redeal_hidden(state, seat, seed + 1000)
        ba, bb = policy.belief(state), policy.belief(other)
        np.testing.assert_allclose(ba, bb)
        a = sample_world(state, seat, np.random.default_rng(7), ba)
        b = sample_world(other, seat, np.random.default_rng(7), bb)
        assert np.array_equal(a.hands, b.hands)
        assert np.array_equal(a.kitty, b.kitty)


def test_the_belief_search_does_not_read_the_hidden_cards() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig()
    net = ActorCritic(cfg).eval()
    search = SearchConfig(worlds=3, top_k=3, confident=1.1, world_prior="belief")
    chosen = 0
    for seed in range(6):
        state = _midhand(seed, plies=30)
        moves = list(state.legal_moves(cap=cfg.max_candidates).moves)
        if len(moves) < 2:
            continue
        prior = np.full(len(moves), -np.log(len(moves)))
        other = _redeal_hidden(state, int(state.to_act), seed + 99)
        picks = [search_move(net, s, moves, prior, search, np.random.default_rng(3),
                             Cache(), cfg, "cpu") for s in (state, other)]
        assert picks[0] == picks[1], seed
        assert picks[0][1] is True
        chosen += 1
    assert chosen >= 3


def test_an_unknown_world_prior_is_refused() -> None:
    with pytest.raises(ValueError):
        SearchConfig(world_prior="oracle")
    assert SearchConfig().world_prior == "uniform"


def test_an_adaptive_search_adds_worlds_only_while_the_top_two_are_close() -> None:
    from ..eval.search import _resolved

    # Resolved: the best is well clear of the second in every world.
    clear = np.array([[5.0, 0.0], [6.0, 1.0], [5.5, 0.5]])
    assert _resolved(clear, 2.0)
    # Not resolved: the difference flips sign across worlds.
    close = np.array([[5.0, 0.0], [0.0, 5.0], [3.0, 2.0]])
    assert not _resolved(close, 2.0)

    from ..eval.search import search_plays

    class _Noisy:
        """Plays the first legal move; values every leaf at random, so the
        gap between two moves never settles."""

        def __init__(self):
            self.rng = np.random.default_rng(7)

        def play(self, states):
            return [s.legal_moves(cap=128).moves[0] for s in states]

        def value(self, states):
            return self.rng.normal(size=len(states))

    grew = 0
    for seed in range(4):
        state = _midhand(seed, plies=30)
        moves = list(state.legal_moves(cap=128).moves)
        if len(moves) < 2:
            continue
        prior = np.full(len(moves), -np.log(len(moves)))
        fixed, adaptive = {}, {}
        search_plays(_Noisy(), state, moves, prior, SearchConfig(worlds=2, top_k=3, confident=1.1),
                     np.random.default_rng(1), details=fixed)
        search_plays(_Noisy(), state, moves, prior,
                     SearchConfig(worlds=2, top_k=3, confident=1.1, max_worlds=6, resolve_z=50.0),
                     np.random.default_rng(1), details=adaptive)
        assert fixed["worlds"] == 2 and len(fixed["scores"]) == 2 * len(fixed["top"])
        # A z no noisy gap can reach: the budget runs out, in steps of worlds.
        assert adaptive["worlds"] == 6
        assert len(adaptive["scores"]) == 6 * len(adaptive["top"])
        # The first worlds are the fixed search's own.
        np.testing.assert_allclose(adaptive["scores"][: len(fixed["scores"])], fixed["scores"])
        # Handed-in worlds are a fixed comparison: never extended.
        grew += 1
    assert grew >= 2
