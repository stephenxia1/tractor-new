"""Suit relabelling of encoded positions: the play phase does not care
what the suits are called.

Renaming the four suits by a permutation ``sigma`` -- every card of suit
``s`` becomes the same rank of ``sigma(s)``, the jokers stay, and the trump
suit ``t`` becomes ``sigma(t)`` -- maps a play-phase position to one that
plays identically: effective suits follow the renaming, strengths and point
values depend only on rank and trump-ness, and the off-suit level cards
(trumps of one shared rung) are carried among themselves. No-trump stays
no-trump.

The network does not know this. It learns one embedding per natural card
type (``nn/model.py``'s ``card_embed``) and the features name suits by their
natural index, so what it learns about spades it has to learn again for
hearts. ``permute_rows`` applies a renaming to rows already encoded and
packed (``nn/features.py``'s blocks as the rollout and the label shards
store them), so a distillation step can train on relabelled copies of its
labels:

* ``planes``, ``unseen``, ``candidates``, ``privileged``: the 54-type axis
  is permuted;
* ``cards``: its rows are permuted, and the effective-suit one-hot (natural
  suits 0..3, trump 4) is renamed;
* ``context``: the trump one-hot and the led-suit one-hot are renamed;
* ``history``: each token's summary of effective-suit counts is renamed.

Everything else -- strengths, point values, flags, seats, counts,
``history_len``, ``candidate_mask`` -- is unchanged, and so is the order of
the candidates, so a row's targets (indexed by candidate) carry over as
they are. ``tests/test_suitperm.py`` checks the defining property on
simulated hands: encoding a renamed position gives exactly the renamed
encoding, and the legal moves map one to one. The rules break exact
symmetry in one corner: a blocked throw cut down to one of two equal cards
(off-suit level cards share a rung) keeps the lower natural type.

Two families (``allowed_perms``): ``full``, all 24 renamings for every row,
which also ties a hand with spades as trump to the same hand with hearts as
trump; and ``offsuit``, the renamings that keep the trump suit (6 with a
trump suit, all 24 at no-trump). Enumerated candidates only: card-by-card
pick mode (``cfg.cards_mode``) has a per-type action mask this does not
rename.
"""

from __future__ import annotations

import itertools

import numpy as np

from ..rules.cards import NUM_RANKS, NUM_SUITS, NUM_TYPES
from . import features as F

__all__ = ["PERMS", "MODES", "type_perm", "allowed_perms", "trump_of", "sample_perms",
           "permute_rows", "permute_counts"]

MODES = ("none", "offsuit", "full")

# [24, 4]: sigma per renaming, the identity first.
PERMS = np.array(list(itertools.permutations(range(NUM_SUITS))), dtype=np.int64)
N_PERMS = len(PERMS)


def type_perm(sigma: np.ndarray) -> np.ndarray:
    """int64[54]: where each card type goes under ``sigma``."""
    pi = np.arange(NUM_TYPES, dtype=np.int64)
    std = np.arange(NUM_SUITS * NUM_RANKS)
    pi[std] = NUM_RANKS * np.asarray(sigma, dtype=np.int64)[std // NUM_RANKS] + std % NUM_RANKS
    return pi


def _suit5(sigma: np.ndarray) -> np.ndarray:
    """int64[5]: ``sigma`` on effective suits, trump (4) fixed."""
    return np.concatenate([np.asarray(sigma, dtype=np.int64), [NUM_SUITS]])


# Gather indices: new[..., j] = old[..., INV[p, j]].
_TYPE_INV = np.stack([np.argsort(type_perm(s)) for s in PERMS])  # [24, 54]
_SUIT5_INV = np.stack([np.argsort(_suit5(s)) for s in PERMS])  # [24, 5]

# [5, 24]: for each trump suit (4 = no-trump), the renamings ``offsuit``
# allows, repeated to 24 columns so a uniform column draw is a uniform draw
# from the allowed set.
_OFFSUIT = np.zeros((NUM_SUITS + 1, N_PERMS), dtype=np.int64)
for _ts in range(NUM_SUITS + 1):
    _ok = np.array([p for p, s in enumerate(PERMS) if _ts == NUM_SUITS or s[_ts] == _ts])
    _OFFSUIT[_ts] = np.resize(_ok, N_PERMS)


def allowed_perms(trump_suit: int, mode: str) -> np.ndarray:
    """Indices into ``PERMS`` that ``mode`` allows for a row with this trump suit."""
    if mode == "full":
        return np.arange(N_PERMS)
    if mode == "offsuit":
        return np.unique(_OFFSUIT[int(trump_suit)])
    if mode == "none":
        return np.zeros(1, dtype=np.int64)
    raise ValueError(f"mode must be one of {MODES}, not {mode!r}")


def trump_of(context: np.ndarray) -> np.ndarray:
    """int64[R]: each row's trump suit (4 = no-trump), from its context block."""
    block = np.asarray(context)[..., F.CTX_TRUMP: F.CTX_TRUMP + F.NUM_EFF_SUITS]
    return block.argmax(axis=-1).astype(np.int64)


def sample_perms(rng: np.random.Generator, context: np.ndarray, mode: str) -> np.ndarray:
    """int64[R]: one renaming per row, uniform over what ``mode`` allows."""
    n = len(context)
    if mode == "none":
        return np.zeros(n, dtype=np.int64)
    col = rng.integers(0, N_PERMS, size=n)
    if mode == "full":
        return col.astype(np.int64)
    if mode == "offsuit":
        return _OFFSUIT[trump_of(context), col]
    raise ValueError(f"mode must be one of {MODES}, not {mode!r}")


def _types_last(x: np.ndarray, inv: np.ndarray) -> np.ndarray:
    """Permute the trailing 54-type axis of ``x`` [R, ..., 54] row by row."""
    idx = inv.reshape(inv.shape[0], *([1] * (x.ndim - 2)), NUM_TYPES)
    return np.take_along_axis(x, idx, axis=-1)


def _rename_block(x: np.ndarray, start: int, inv5: np.ndarray) -> None:
    """In place: rename the 5-wide effective-suit block at ``start`` of the
    last axis of ``x`` [R, ..., D]."""
    block = x[..., start: start + F.NUM_EFF_SUITS]
    idx = inv5.reshape(inv5.shape[0], *([1] * (x.ndim - 2)), F.NUM_EFF_SUITS)
    x[..., start: start + F.NUM_EFF_SUITS] = np.take_along_axis(block, idx, axis=-1)


def permute_counts(counts: np.ndarray, perm: int) -> np.ndarray:
    """A count vector (or [..., 54] stack) under one renaming."""
    return np.take(counts, _TYPE_INV[int(perm)], axis=-1)


def permute_rows(perm: np.ndarray, *, planes: np.ndarray | None = None,
                 unseen: np.ndarray | None = None, cards: np.ndarray | None = None,
                 context: np.ndarray | None = None, history: np.ndarray | None = None,
                 candidates: np.ndarray | None = None,
                 privileged: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Rows renamed by ``perm`` (int[R], indices into ``PERMS``), as new
    arrays of the same dtypes; only the fields given are returned.

    Shapes as the rollout packs them: ``planes`` [R, 10, 54], ``unseen``
    [R, 54], ``cards`` [R, 54, D_CARD], ``context`` [R, CONTEXT_DIM],
    ``history`` [R, MAX_HISTORY, HISTORY_DIM], ``candidates`` [R, C, 54],
    ``privileged`` [R, 5, 54].
    """
    perm = np.asarray(perm, dtype=np.int64)
    inv = _TYPE_INV[perm]  # [R, 54]
    inv5 = _SUIT5_INV[perm]  # [R, 5]
    out: dict[str, np.ndarray] = {}
    for name, x in (("planes", planes), ("unseen", unseen), ("candidates", candidates),
                    ("privileged", privileged)):
        if x is not None:
            out[name] = _types_last(np.asarray(x), inv)
    if cards is not None:
        c = np.take_along_axis(np.asarray(cards), inv[:, :, None], axis=1)
        _rename_block(c, F.STATIC_SUIT, inv5)
        out["cards"] = c
    if context is not None:
        c = np.array(context, copy=True)
        _rename_block(c, F.CTX_TRUMP, inv5)
        _rename_block(c, F.CTX_LED_SUIT, inv5)
        out["context"] = c
    if history is not None:
        h = np.array(history, copy=True)
        _rename_block(h, F.HIST_SUMMARY + F.STATIC_SUIT, inv5)
        out["history"] = h
    return out
