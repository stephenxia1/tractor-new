"""Suit relabelling of encoded rows (``nn/suitperm.py``).

The one that matters is ``test_encoding_a_renamed_position_is_the_renamed_encoding``.
Each simulated hand is played alongside a copy whose suits are renamed --
hands, kitty and trump suit relabelled, every move relabelled as it is
played -- and at every decision the copy's observation, packed rollout row
and critic view must equal ``permute_rows`` applied to the original's,
exactly, and the two legal-move sets must map one to one. Anything in the
encoder or the rules that depends on which suit is which, beyond what the
renaming carries, breaks it. The one known exception is a tie-break in the
rules, not the encoder: a blocked throw cut down to one of two equal
off-suit level cards keeps the lower natural type, so the twin may keep the
other one; the test checks the two are equal in suit and strength and stops
that hand there.
"""

from __future__ import annotations

import numpy as np
import torch

from tractor.gen.episode import generate
from tractor.nn import features as F
from tractor.nn import suitperm as P
from tractor.nn.model import ActorCritic, ModelConfig, privileged_view
from tractor.rules.cards import BIG_JOKER, NO_TRUMP, NUM_RANKS, NUM_TYPES, SMALL_JOKER, Ctx
from tractor.sim.state import PlayState
from tractor.train.rollout import _InFlight, _pack

HANDS = 48
CAP = 4096  # far above any real move list, so truncation never differs between copies

CFG = ModelConfig(d_model=32, n_layers_history=1, n_layers_query=1, n_heads=2, d_ff=64,
                  critic_d=16, critic_layers=1, critic_heads=2, critic_d_ff=32,
                  max_candidates=128)


def _renamed(state: PlayState, p: int) -> PlayState:
    sigma = P.PERMS[p]
    ts = state.ctx.trump_suit
    ctx = Ctx(state.ctx.level_rank, int(sigma[ts]) if ts != NO_TRUMP else NO_TRUMP)
    return PlayState.new(ctx, P.permute_counts(state.hands, p), P.permute_counts(state.kitty, p),
                         state.landlord, state.num_decks)


def _rows(obs) -> dict[str, np.ndarray]:
    return {"planes": obs.planes[None], "unseen": obs.unseen[None], "cards": obs.cards[None],
            "context": obs.context[None], "history": obs.history[None]}


def _assert_same(got: dict, want: dict, where: str) -> None:
    for name, w in want.items():
        g = got[name]
        assert g.dtype == w.dtype, f"{name} dtype {g.dtype} != {w.dtype} ({where})"
        if not np.array_equal(g, w):
            at = np.transpose(np.nonzero(g != w))[:4]
            raise AssertionError(f"{name} differs at {[tuple(map(int, a)) for a in at]} ({where})")


def test_the_table_of_renamings() -> None:
    assert P.PERMS.shape == (24, 4) and np.array_equal(P.PERMS[0], [0, 1, 2, 3])
    assert len({tuple(s) for s in P.PERMS}) == 24
    for p, sigma in enumerate(P.PERMS):
        pi = P.type_perm(sigma)
        assert sorted(pi.tolist()) == list(range(NUM_TYPES))
        assert pi[SMALL_JOKER] == SMALL_JOKER and pi[BIG_JOKER] == BIG_JOKER
        # Rank is kept, suit renamed.
        std = np.arange(52)
        assert np.array_equal(pi[std] % NUM_RANKS, std % NUM_RANKS)
        assert np.array_equal(pi[std] // NUM_RANKS, sigma[std // NUM_RANKS])
    for ts in range(4):
        ok = P.allowed_perms(ts, "offsuit")
        assert len(ok) == 6 and all(P.PERMS[p][ts] == ts for p in ok)
    assert len(P.allowed_perms(NO_TRUMP, "offsuit")) == 24
    assert len(P.allowed_perms(0, "full")) == 24
    assert np.array_equal(P.allowed_perms(2, "none"), [0])


def test_sampling_stays_inside_the_allowed_set_and_covers_it() -> None:
    rng = np.random.default_rng(0)
    ctx = np.zeros((5000, F.CONTEXT_DIM), dtype=np.float16)
    trump = rng.integers(0, 5, size=len(ctx))
    ctx[np.arange(len(ctx)), F.CTX_TRUMP + trump] = 1
    assert np.array_equal(P.trump_of(ctx), trump)
    off = P.sample_perms(rng, ctx, "offsuit")
    for ts in range(5):
        got = set(off[trump == ts].tolist())
        assert got == set(P.allowed_perms(ts, "offsuit").tolist()), ts
    assert set(P.sample_perms(rng, ctx, "full").tolist()) == set(range(24))
    assert not P.sample_perms(rng, ctx, "none").any()


def test_encoding_a_renamed_position_is_the_renamed_encoding() -> None:
    rng = np.random.default_rng(20261127)
    cache = F.Cache()
    decisions = compared_moves = no_trump = led = 0
    trump_moved = tie_breaks = 0
    for h in range(HANDS):
        state, _info = generate(rng, 2)
        if h % 4 == 3:  # no-trump hands are rare in generate; force a quarter of them
            state = PlayState.new(Ctx(state.ctx.level_rank, NO_TRUMP), state.hands, state.kitty,
                                  state.landlord, state.num_decks)
        no_trump += state.ctx.trump_suit == NO_TRUMP
        p = h % 24
        twin = _renamed(state, p)
        trump_moved += twin.ctx.trump_suit != state.ctx.trump_suit
        perm = np.array([p])
        while not state.done:
            seat = state.to_act
            assert twin.to_act == seat
            where = f"hand {h}, perm {P.PERMS[p].tolist()}, decision {decisions}"
            obs = F.encode(state, seat, cache)
            obs2 = F.encode(twin, seat, cache)
            _assert_same(P.permute_rows(perm, **_rows(obs)), _rows(obs2), where)
            assert obs.history_len == obs2.history_len
            led += bool(obs.context[F.CTX_LEAD_SIZE] > 0)
            pv = privileged_view(state.hands, state.kitty, seat)[None]
            _assert_same(P.permute_rows(perm, privileged=pv),
                         {"privileged": privileged_view(twin.hands, twin.kitty, seat)[None]}, where)

            moves = state.legal_moves(cap=CAP)
            moves2 = twin.legal_moves(cap=CAP)
            assert len(moves) == len(moves2), where
            if not (moves.truncated or moves2.truncated or moves.unenumerated
                    or moves2.unenumerated):
                mine = sorted(P.permute_counts(np.asarray(m), p).tobytes() for m in moves.moves)
                theirs = sorted(np.asarray(m).tobytes() for m in moves2.moves)
                assert mine == theirs, f"legal moves do not map ({where})"
                assert len(set(theirs)) == len(theirs)
                compared_moves += 1

            # The packed rollout row (float16, candidates in enumeration
            # order): renamed rows equal the twin's, the candidates as a set.
            if len(moves) <= CFG.max_candidates:
                d1 = _pack(_InFlight(state=state, episode=0), cache, CFG, moves=moves)
                d2 = _pack(_InFlight(state=twin, episode=0), cache, CFG, moves=moves2)
                got = P.permute_rows(perm, planes=d1.planes[None], unseen=d1.unseen[None],
                                     cards=d1.cards[None], context=d1.context[None],
                                     history=d1.history[None], candidates=d1.candidates[None])
                cands = got.pop("candidates")[0]
                _assert_same(got, {"planes": d2.planes[None], "unseen": d2.unseen[None],
                                   "cards": d2.cards[None], "context": d2.context[None],
                                   "history": d2.history[None]}, where)
                n = int(d1.candidate_mask.sum())
                assert sorted(c.tobytes() for c in cands[:n]) == \
                    sorted(c.tobytes() for c in d2.candidates[:n])
                assert not cands[n:].any()

            move = np.asarray(moves.moves[int(rng.integers(len(moves)))])
            played = state.step(move)
            played2 = twin.step(P.permute_counts(move, p))
            decisions += 1
            mine = P.permute_counts(np.asarray(played), p)
            if not np.array_equal(mine, played2):
                # The one place the rules see suit order: a blocked throw cut
                # down to one of several equal cards (two off-suit level
                # cards, one rung) keeps the lowest natural type. Same size,
                # suit and strengths; the hands then differ, so stop here.
                assert not np.array_equal(np.asarray(played), move), where
                ids_a = np.repeat(np.arange(NUM_TYPES), mine.astype(np.int64))
                ids_b = np.repeat(np.arange(NUM_TYPES), np.asarray(played2).astype(np.int64))
                c = twin.ctx
                assert len(ids_a) == len(ids_b), where
                assert sorted(c.eff[ids_a]) == sorted(c.eff[ids_b]), where
                assert sorted(c.strength[ids_a]) == sorted(c.strength[ids_b]), where
                tie_breaks += 1
                break
        else:
            assert twin.done and twin.attacker_points == state.attacker_points
    assert decisions > 40 * HANDS and compared_moves > decisions // 2
    assert no_trump >= HANDS // 4 and trump_moved > HANDS // 3 and led > decisions // 3
    assert tie_breaks <= HANDS // 8, tie_breaks
    print(f"    {decisions} decisions over {HANDS} hands ({no_trump} no-trump), move sets compared "
          f"at {compared_moves}, {tie_breaks} hands stopped at a throw tie-break")


def test_renaming_is_a_group_action_and_round_trips() -> None:
    rng = np.random.default_rng(3)
    r = 64
    rows = {"planes": rng.integers(0, 3, (r, F.NUM_PLANES, NUM_TYPES)).astype(np.float16),
            "unseen": rng.integers(0, 3, (r, NUM_TYPES)).astype(np.float16),
            "cards": rng.random((r, NUM_TYPES, F.D_CARD)).astype(np.float16),
            "context": rng.random((r, F.CONTEXT_DIM)).astype(np.float16),
            "history": rng.random((r, F.MAX_HISTORY, F.HISTORY_DIM)).astype(np.float16),
            "candidates": rng.integers(0, 3, (r, 16, NUM_TYPES)).astype(np.float16)}
    p = rng.integers(0, 24, size=r)
    q = rng.integers(0, 24, size=r)
    inv = np.array([next(j for j, t in enumerate(P.PERMS) if np.array_equal(t[s], range(4)))
                    for s in P.PERMS[p]])
    back = P.permute_rows(inv, **P.permute_rows(p, **rows))
    _assert_same(back, rows, "p then p^-1")
    # q after p is the renaming s -> sigma_q(sigma_p(s)).
    comp = np.array([next(j for j, t in enumerate(P.PERMS)
                          if np.array_equal(t, P.PERMS[b][P.PERMS[a]])) for a, b in zip(p, q)])
    _assert_same(P.permute_rows(q, **P.permute_rows(p, **rows)), P.permute_rows(comp, **rows),
                 "composition")
    _assert_same(P.permute_rows(np.zeros(r, dtype=np.int64), **rows), rows, "identity")


def test_distiller_trains_on_renamed_rows() -> None:
    from tractor.eval.search import SearchConfig
    from tractor.tests.test_distill import SMALL, _starts
    from tractor.train.distill import Distiller, generate as label

    torch.manual_seed(0)
    net = ActorCritic(SMALL).eval()
    rows, _ = label(net, _starts(2, 3), SearchConfig(worlds=2, top_k=2, confident=0.999),
                    np.random.default_rng(4), "cpu", SMALL)
    for mode in ("offsuit", "full"):
        torch.manual_seed(0)
        fresh = ActorCritic(SMALL).eval()
        fresh.load_state_dict(net.state_dict())
        d = Distiller(fresh, rows, "cpu", lr=3e-3, minibatch=64, target="soft", tau=1.0,
                      augment=mode)
        first = d.step(1, np.random.default_rng(5))
        for _ in range(20):
            last = d.step(1, np.random.default_rng(6))
        assert np.isfinite(last["distill/kl"]) and last["distill/kl"] < first["distill/kl"], mode
    try:
        Distiller(net, rows, "cpu", augment="sideways")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown augment mode was accepted")
