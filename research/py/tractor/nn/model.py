"""The policy-value network: one forward pass per decision.

The shape of this file follows the shape of the game. A hand is a
sequence of plays that every seat watches, so the history is encoded
once, causally, and is the only part of the network whose cost grows
with how far the hand has run. A *decision* is a small, fixed bundle of
things -- the scalar context, what is unseen, what each seat has put
down, what I hold -- so the query block is a short token sequence that
reads the history by cross-attention and collapses to a single summary
vector ``h``. Everything else hangs off ``h``.

Three properties are load-bearing and are enforced by
``tests/test_model.py`` rather than left to good intentions.

*Static shapes.* History is always ``cfg.max_history`` tokens and
candidates are always ``cfg.max_candidates`` slots, padded and masked. A
265,032-decision audit put the observed maximum history at 99 tokens and
the candidate count at mean 12.1, p99 105, p99.9 375; 128 slots covers
the p99 and matches the enumerator's own cap. Inputs and outputs keep
these shapes. One thing inside does not: the history encoder runs only
to the batch's longest real history (a host read of ``history_len``)
and pads its output back, which is exact because the padding is a
suffix and attention is causal. That costs ``torch.compile`` a single
static graph, but the model runs eager -- compiling the update was
measured at 9.6x slower (``train/ppo.py``).

*Masking is arithmetic, not etiquette.* Padded history positions are
zeroed after every block and excluded as attention keys; because the
history attention is causal and the padding is a suffix, a real position
can never read one. Invalid candidate slots have their logits
*overwritten* with ``MASK_LOGIT``, so their contents cannot reach any
output even in the low bits. 14.8% of decisions have exactly one legal
move, and that case has to come out as probability exactly 1.0.

*The critic is a separate object.* It reads the actor's encoded history
and the privileged hands, and takes a ``detach`` flag. With ``detach``
set there is no gradient path from a critic loss to an actor parameter,
which is what lets the two be trained with different losses.

Conventions
-----------
Seats are relative throughout, matching ``features.py``: index 0 is me,
1 the seat after me, 2 my partner, 3 the seat before me.

FLOPs are counted as 2 per multiply-accumulate, the usual ML
convention. ``analytic_flops`` derives the count from the configuration
so a benchmark has something to divide measured time by.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, replace
from typing import Iterator, NamedTuple, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..rules.cards import NUM_TYPES, TRUMP
from .features import (
    CONTEXT_DIM,
    D_CARD,
    D_STATIC,
    HISTORY_DIM,
    MAX_HISTORY,
    NUM_PLANES,
    NUM_STRENGTH,
    Observation,
    PLANE_HAND,
    PLANE_KITTY,
    PLANE_PLAYED,
    PLANE_TRICK,
    STATIC_POINTS,
    STATIC_STRENGTH,
    STATIC_SUIT,
)

# --- fixed sizes ----------------------------------------------------------

NUM_REL_SEATS = 4

# Query tokens: context, unseen, the seat's own buried kitty, one per
# relative seat, one per card type. Fixed, so the sequence length never
# moves. The kitty token is zero for every seat but the landlord, and
# carries the only view of those eight cards the observation holds.
NUM_QUERY_TOKENS = 3 + NUM_REL_SEATS + NUM_TYPES  # 61
QUERY_CONTEXT = 0
QUERY_UNSEEN = 1
QUERY_KITTY = 2
QUERY_SEAT = 3
QUERY_HAND = QUERY_SEAT + NUM_REL_SEATS

# ``sim.state.hand_result`` partitions attacker points into seven
# buckets -- 0, <40, <80, <120, <160, <200, 200+ -- and those are the
# outcome classes.
NUM_OUTCOMES = 7

# Where a card the acting seat cannot account for might be: the three
# other seats in relative order, the kitty, or already played.
NUM_BELIEF_LOCATIONS = 5
BELIEF_SEAT_1 = 0
BELIEF_SEAT_2 = 1
BELIEF_SEAT_3 = 2
BELIEF_KITTY = 3
BELIEF_PLAYED = 4

# Privileged rows for the critic: the four hands in relative order, then
# the kitty.
NUM_PRIVILEGED_ROWS = NUM_REL_SEATS + 1

# Scalars derived per candidate; see ``CandidateScorer.forward``.
NUM_CAND_SCALARS = 6

# Card-by-card play (E7, ``ModelConfig.action_space = "cards"``): a play
# is an ascending sequence of card-type picks ended by SUBMIT, at most 25
# cards and the SUBMIT. ``sim/picks.py`` owns the legality; these are the
# extents the model and the buffer share.
PICK_SUBMIT = NUM_TYPES  # 54
NUM_PICK_ACTIONS = NUM_TYPES + 1  # 55
MAX_PICKS = 26
# Scalars pulled out of each card's static block: point value, is-trump,
# strength.
NUM_CARD_SCALARS = 3

# Large and finite. ``-inf`` would make ``log_softmax`` hand back
# ``-inf`` for invalid slots, and a later ``0 * -inf`` inside a masked
# loss is NaN. ``exp(-1e9 - m)`` is exactly 0.0 in float32, so an
# invalid slot has probability exactly zero while every tensor stays
# finite.
MASK_LOGIT = -1e9

# Per-element costs for the non-matmul work, so ``analytic_flops`` can
# be audited rather than believed. They are small next to the matmuls.
FLOPS_PER_SOFTMAX_ELEM = 5  # max, subtract, exp, accumulate, divide
FLOPS_PER_GELU = 8  # erf approximation, conservatively
FLOPS_PER_SILU = 4  # exp, add, divide, multiply
FLOPS_PER_LAYERNORM_ELEM = 7  # mean, two for variance, rsqrt, sub, mul, add


# --- configuration --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Widths and depths. Frozen so a config can key a benchmark table.

    The defaults put the head dimension at 64 in both towers, the size
    the fused attention kernels are tuned for.
    """

    d_model: int = 384
    n_layers_history: int = 3
    n_layers_query: int = 3
    n_heads: int = 6  # 384 / 6 = 64
    d_ff: int = 1024
    critic_d: int = 128
    critic_layers: int = 2
    max_history: int = MAX_HISTORY
    max_candidates: int = 128

    # Derived widths. In the config so a sweep can move them, but they
    # are consequences of the choices above rather than choices.
    critic_heads: int = 2  # 128 / 2 = 64
    critic_d_ff: int = 256
    belief_d: int = 192
    scalar_d: int = 64
    head_d: int = 192

    # Both default to what every run through v5 trained, so a checkpoint's
    # saved config that predates them builds the network it was saved from.
    #
    # ``ffn``: "gelu" is Linear -> GELU -> Linear everywhere. "swiglu"
    # replaces every such pair, in the transformer blocks and in the small
    # heads alike, with down(SiLU(gate(x)) * up(x)) at the same hidden
    # width, so each holds half as many parameters again.
    ffn: str = "gelu"
    # ``critic_kind``: "flat" is ``Critic`` -- a transformer over the
    # history plus an MLP over the raw privileged counts, which is all it
    # reads at play start. "cards" is ``CardCritic`` -- one transformer
    # over a context token, a token per card type and the history. "none"
    # is an actor alone, for a population whose agents share one critic
    # (``CardCritic`` with ``agents`` set, held outside the agents).
    # "blend" is ``BlendCritic``: a flat critic at these widths and a card
    # critic at v5-cards', valued as their mean. "xattn" is ``CrossCritic``:
    # the flat critic with a card branch its hidden vector cross-attends
    # to, added back through a projection that starts at zero.
    critic_kind: str = "flat"
    # ``CrossCritic``'s cross-attention layers over the card tokens.
    critic_cross_layers: int = 2
    # A population's shared critic reads the raw history (it can read no
    # one agent's encoding). With ``critic_history_layers`` > 0 it first
    # runs it through a causal ``HistoryEncoder`` of its own, this wide
    # and this deep, trained with it (``CardCritic``). 0 reads it raw.
    critic_history_d: int = 0
    critic_history_layers: int = 0
    # ``action_space``: "candidates" scores an enumerated list of whole
    # moves (every run through v6); "cards" picks a play one card at a
    # time, then SUBMIT (E7, research/E7.md). In "cards" an ObsBatch's
    # ``candidates`` holds the cards picked before each step,
    # [B, MAX_PICKS, 54], and ``candidate_mask`` each step's legal
    # actions, bool[B, MAX_PICKS, 55], all False past the last step.
    action_space: str = "candidates"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads:
            raise ValueError("d_model must divide by n_heads")
        if self.critic_d % self.critic_heads:
            raise ValueError("critic_d must divide by critic_heads")
        if self.max_history < 1 or self.max_candidates < 1:
            raise ValueError("padded extents must be positive")
        if self.ffn not in ("gelu", "swiglu"):
            raise ValueError(f"ffn must be 'gelu' or 'swiglu', not {self.ffn!r}")
        if self.critic_kind not in ("flat", "cards", "none", "blend", "xattn"):
            raise ValueError(
                "critic_kind must be 'flat', 'cards', 'none', 'blend' or 'xattn', "
                f"not {self.critic_kind!r}"
            )
        if self.critic_kind == "xattn" and self.critic_cross_layers < 1:
            raise ValueError("the cross-attention critic needs at least one layer")
        if self.critic_history_layers < 0 or (
            self.critic_history_layers and self.critic_history_d < 1
        ):
            raise ValueError("the critic's history encoder needs a width and a depth")
        if self.critic_kind in ("flat", "blend", "xattn") and self.ffn != "gelu":
            # The flat critic's privileged MLP adds the context into its
            # first layer by index; it is the legacy design and stays GELU.
            raise ValueError("the flat critic is GELU only; SwiGLU runs use critic_kind='cards'")
        if self.action_space not in ("candidates", "cards"):
            raise ValueError(
                f"action_space must be 'candidates' or 'cards', not {self.action_space!r}"
            )

    @property
    def cards_mode(self) -> bool:
        return self.action_space == "cards"

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def critic_head_dim(self) -> int:
        return self.critic_d // self.critic_heads


# --- batched inputs -------------------------------------------------------


class ObsBatch(NamedTuple):
    """A batch of observations, padded to the configured extents.

    A ``NamedTuple`` rather than a dataclass so that it is a pytree node:
    ``torch.compile`` flattens it without a custom registration and
    ``.to(device)`` stays a one-liner.

    ``history``        float32[B, max_history, HISTORY_DIM]
    ``history_len``    int64[B], tokens actually written
    ``context``        float32[B, CONTEXT_DIM]
    ``unseen``         float32[B, 54], raw counts
    ``planes``         float32[B, NUM_PLANES, 54], raw counts
    ``cards``          float32[B, 54, D_CARD]
    ``candidates``     float32[B, max_candidates, 54], raw counts
    ``candidate_mask`` bool[B, max_candidates], True where legal
    """

    history: Tensor
    history_len: Tensor
    context: Tensor
    unseen: Tensor
    planes: Tensor
    cards: Tensor
    candidates: Tensor
    candidate_mask: Tensor

    def to(self, device: torch.device | str) -> "ObsBatch":
        return ObsBatch(*(t.to(device) for t in self))

    @property
    def batch(self) -> int:
        return int(self.history.shape[0])


class ActorOutput(NamedTuple):
    """Everything the actor produces. Every tensor is float32.

    ``logits``           [B, N], invalid slots hold exactly MASK_LOGIT
    ``log_probs``        [B, N], log-softmax over slots, finite
    ``value``            [B], imperfect-information value of the position
    ``outcome_logits``   [B, NUM_OUTCOMES]
    ``belief_logits``    [B, 54, NUM_BELIEF_LOCATIONS]
    ``belief_log_probs`` [B, 54, NUM_BELIEF_LOCATIONS]
    ``summary``          [B, d_model], the state summary h
    ``history_enc``      [B, max_history, d_model], cacheable; padded
                         positions are exactly zero
    """

    logits: Tensor
    log_probs: Tensor
    value: Tensor
    outcome_logits: Tensor
    belief_logits: Tensor
    belief_log_probs: Tensor
    summary: Tensor
    history_enc: Tensor


# --- shared pieces --------------------------------------------------------


# Position indices for the length masks, one per (size, device). Held
# rather than rebuilt because ``torch.arange`` inside a traced forward is
# what stops the inference graph compiling: under ``no_grad`` the
# backend propagates a symbolic extent into the arange's index
# arithmetic and fails converting it to a number. A tensor closed over
# is a constant, and there is no arange left to lower.
_MASK_INDEX: dict[tuple[int, str, int], Tensor] = {}


# Static shapes: see ``static_shapes``.
_STATIC = False


@contextlib.contextmanager
def static_shapes() -> Iterator[None]:
    """Run the model on the history width it is handed.

    By default the history encoder and the critics read the batch's
    longest history back to the host and trim to it -- one sync per call,
    and a new width almost every call. That is right for an eager model
    and wrong for a compiled or ``vmap``-ped one: a host read is a graph
    break (and impossible under ``vmap``), and a new width is a new graph.
    Inside this context, and whenever ``torch.compile`` is tracing, the
    caller trims the history to a width of its choosing -- a bucket, so
    that there are few -- and the model computes on exactly that width.
    Positions past a row's length are masked either way, so the values
    are those of the eager path up to float rounding.
    """
    global _STATIC
    before = _STATIC
    _STATIC = True
    try:
        yield
    finally:
        _STATIC = before


def _static() -> bool:
    return _STATIC or torch.compiler.is_compiling()


HISTORY_BUCKET = 16


def history_bucket(width: int, cap: int = MAX_HISTORY) -> int:
    """The static width a batch whose longest history is ``width`` runs at:
    up to a multiple of 16, so a compiled model sees at most eight."""
    return min(cap, max(HISTORY_BUCKET, -(-int(width) // HISTORY_BUCKET) * HISTORY_BUCKET))


def _length_mask(lengths: Tensor, size: int) -> Tensor:
    """bool[B, size]: True for the first ``lengths[b]`` positions."""
    if _static():
        # No cache: a module-level dict is a side effect a trace cannot
        # keep. And no ``torch.arange``: inductor (torch 2.6) fails to
        # lower it here -- "Expected a number but got Identity", the error
        # the first compile attempt hit, reproduced in the shared critic
        # on 2026-09-28 -- while a cumulative sum of ones compiles.
        idx = torch.ones(size, dtype=torch.int64, device=lengths.device).cumsum(0) - 1
        return idx.unsqueeze(0) < lengths.unsqueeze(1).to(idx.dtype)
    device = lengths.device
    key = (size, device.type, -1 if device.index is None else device.index)
    idx = _MASK_INDEX.get(key)
    if idx is None:
        idx = torch.arange(size, device=device)
        _MASK_INDEX[key] = idx
    return idx.unsqueeze(0) < lengths.unsqueeze(1).to(idx.dtype)


def _sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    n_heads: int,
    attn_mask: Tensor | None = None,
    is_causal: bool = False,
) -> Tensor:
    """Multi-head attention through ``scaled_dot_product_attention``.

    ``nn.MultiheadAttention`` is deliberately avoided: it hides the mask
    semantics, will not take ``is_causal`` and a key mask apart, and its
    fast path drops out under ``torch.compile``. Splitting heads by hand
    costs two transposes and keeps the kernel choice visible.

    ``attn_mask`` is boolean, broadcastable to [B, heads, Lq, Lk], True
    meaning *attend*. PyTorch forbids passing it together with
    ``is_causal``; see ``HistoryEncoder`` for why causality alone is
    enough there.
    """
    b, lq, d = q.shape
    lk = k.shape[1]
    dh = d // n_heads
    q = q.view(b, lq, n_heads, dh).transpose(1, 2)
    k = k.view(b, lk, n_heads, dh).transpose(1, 2)
    v = v.view(b, lk, n_heads, dh).transpose(1, 2)
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, is_causal=is_causal
    )
    return out.transpose(1, 2).reshape(b, lq, d)


class _SelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return self.proj(_sdpa(q, k, v, self.n_heads, attn_mask, is_causal))

    def forward_cached(
        self, x: Tensor, k_cache: Tensor, v_cache: Tensor, start: int
    ) -> Tensor:
        """Attend `x` against every key written so far, then extend.

        `x` holds the tokens at absolute positions `start ..
        start + x.shape[1] - 1`. Their keys and values are written into
        the caches in place, and the queries attend over positions
        ``0 .. start + i`` for the i-th new token, which is exactly the
        causal mask the batched path applies.
        """
        n_new = x.shape[1]
        end = start + n_new
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        k_cache[:, start:end] = k
        v_cache[:, start:end] = v
        keys = k_cache[:, :end]
        vals = v_cache[:, :end]
        rows = torch.arange(start, end, device=x.device).unsqueeze(1)
        cols = torch.arange(end, device=x.device).unsqueeze(0)
        mask = (cols <= rows).view(1, 1, n_new, end)
        return self.proj(_sdpa(q, keys, vals, self.n_heads, mask))


class _CrossAttention(nn.Module):
    """Queries from the decision tokens, keys and values from history.

    The key/value projection is per layer, and it is the expensive half
    of the query block. It is also the half that depends only on the
    history, so a later caching phase can hoist ``kv(memory)`` out of
    the per-decision path and share it across the four seats of a trick.
    """

    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: Tensor, mem: Tensor, attn_mask: Tensor) -> Tensor:
        k, v = self.kv(mem).chunk(2, dim=-1)
        return self.proj(_sdpa(self.q(x), k, v, self.n_heads, attn_mask))


class _FeedForward(nn.Module):
    """``fc2(GELU(fc1(x)))``, or with ``ffn="swiglu"``
    ``fc2(SiLU(gate(x)) * fc1(x))`` at the same hidden width.

    The GELU form keeps the parameter names every checkpoint through v5
    was saved under; SwiGLU adds ``gate`` beside them.
    """

    def __init__(self, d: int, d_ff: int, ffn: str = "gelu") -> None:
        super().__init__()
        self.swiglu = ffn == "swiglu"
        if self.swiglu:
            self.gate = nn.Linear(d, d_ff)
        self.fc1 = nn.Linear(d, d_ff)
        if not self.swiglu:
            self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x: Tensor) -> Tensor:
        if self.swiglu:
            return self.fc2(F.silu(self.gate(x)) * self.fc1(x))
        return self.fc2(self.act(self.fc1(x)))


class _GatedMLP(nn.Module):
    """``down(SiLU(gate(x)) * up(x))``: the SwiGLU form of a small head."""

    def __init__(self, d_in: int, hidden: int, d_out: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_in, hidden)
        self.up = nn.Linear(d_in, hidden)
        self.down = nn.Linear(hidden, d_out)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _GLU(nn.Module):
    """``SiLU(gate(x)) * up(x)``: a SwiGLU hidden layer, for stacking."""

    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_in, d_out)
        self.up = nn.Linear(d_in, d_out)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.gate(x)) * self.up(x)


class ResidualMLP(nn.Module):
    """``in -> depth x (x + FF(LayerNorm(x))) -> LayerNorm -> out``.

    The pre-play networks' trunk when they are widened: each block is the
    transformer's feed-forward, hidden width ``width``, in ``ffn`` form.
    """

    def __init__(self, d_in: int, width: int, depth: int, d_out: int, ffn: str) -> None:
        super().__init__()
        self.inp = nn.Linear(d_in, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
        self.ffs = nn.ModuleList(_FeedForward(width, width, ffn) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, d_out)

    def forward(self, x: Tensor) -> Tensor:
        x = self.inp(x)
        for norm, ff in zip(self.norms, self.ffs):
            x = x + ff(norm(x))
        return self.out(self.norm(x))


def _head(d_in: int, hidden: int, d_out: int, ffn: str) -> nn.Module:
    """A one-hidden-layer MLP. The GELU form is the ``Sequential`` every
    checkpoint through v5 holds, so its parameter names are unchanged."""
    if ffn == "swiglu":
        return _GatedMLP(d_in, hidden, d_out)
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_out))


class _CausalBlock(nn.Module):
    """Pre-LayerNorm block with causal self-attention."""

    def __init__(self, d: int, n_heads: int, d_ff: int, ffn: str = "gelu") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = _SelfAttention(d, n_heads)
        self.norm2 = nn.LayerNorm(d)
        self.ff = _FeedForward(d, d_ff, ffn)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), is_causal=True)
        return x + self.ff(self.norm2(x))

    def forward_cached(
        self, x: Tensor, k_cache: Tensor, v_cache: Tensor, start: int
    ) -> Tensor:
        x = x + self.attn.forward_cached(self.norm1(x), k_cache, v_cache, start)
        return x + self.ff(self.norm2(x))


class _MaskedBlock(nn.Module):
    """Pre-LayerNorm block with key-masked, non-causal self-attention."""

    def __init__(self, d: int, n_heads: int, d_ff: int, ffn: str = "gelu") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = _SelfAttention(d, n_heads)
        self.norm2 = nn.LayerNorm(d)
        self.ff = _FeedForward(d, d_ff, ffn)

    def forward(self, x: Tensor, key_mask: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=key_mask)
        return x + self.ff(self.norm2(x))


class _QueryBlock(nn.Module):
    """Self-attention over the decision tokens, then cross to history."""

    def __init__(self, d: int, n_heads: int, d_ff: int, ffn: str = "gelu") -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(d)
        self.sa = _SelfAttention(d, n_heads)
        self.norm_ca = nn.LayerNorm(d)
        self.ca = _CrossAttention(d, n_heads)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = _FeedForward(d, d_ff, ffn)

    def forward(
        self, x: Tensor, token_mask: Tensor, mem: Tensor, mem_mask: Tensor
    ) -> Tensor:
        x = x + self.sa(self.norm_sa(x), attn_mask=token_mask)
        x = x + self.ca(self.norm_ca(x), mem, attn_mask=mem_mask)
        return x + self.ff(self.norm_ff(x))


def _init_module(module: nn.Module) -> None:
    """Small-variance init. Residual output projections are scaled down
    by the caller so the residual stream does not grow with depth."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def _scale_residual_outputs(blocks: nn.ModuleList) -> None:
    """Divide every residual-branch output projection by sqrt(2L)."""
    n = max(len(blocks), 1)
    scale = 1.0 / math.sqrt(2.0 * n)
    for block in blocks:
        for name, mod in block.named_modules():
            if isinstance(mod, nn.Linear) and (
                name.endswith("proj") or name.endswith("fc2")
            ):
                with torch.no_grad():
                    mod.weight.mul_(scale)


# --- 1. history encoder ---------------------------------------------------


@dataclass
class HistoryCache:
    """Per-layer keys and values for one hand's plays, plus the output.

    One cache serves every seat at a table: the play stream is shared,
    and relative seat identity enters through the history token's own
    features rather than through the encoder's parameters.
    """

    keys: Tensor  # [layers, B, max_history, d_model]
    values: Tensor
    encoded: Tensor  # [B, max_history, d_model]
    tokens: Tensor  # [B, max_history, HISTORY_DIM] as last encoded
    length: int

    def reset(self) -> None:
        """Clear the cache for a new hand.

        The buffers are zeroed rather than only the length, so that a
        reused cache cannot serve a previous hand's activations through
        a slot that is later read before being written.
        """
        self.keys.zero_()
        self.values.zero_()
        self.encoded.zero_()
        self.tokens.zero_()
        self.length = 0


class HistoryEncoder(nn.Module):
    """Causal transformer over the plays of the hand.

    Returns the whole ``[B, max_history, d_model]`` sequence rather than
    a pooled vector. Two reasons: the query block cross-attends to all
    of it, and it is the exact thing a later phase caches -- within one
    hand the token at position t never changes once written, so
    encoding a new decision is an append, not a recompute.

    On masking. ``scaled_dot_product_attention`` will not take an
    explicit ``attn_mask`` together with ``is_causal=True``, and the
    brief calls for ``is_causal=True``. That is not a compromise here,
    because padding is a *suffix*: position t attends only to positions
    <= t, and every position <= t is real whenever t itself is. So no
    real position can read a padded one. What the per-row length mask
    still has to do is stop padded positions leaking *out*, and that is
    done twice over -- their outputs are zeroed after every block, and
    the query block excludes them as cross-attention keys.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(HISTORY_DIM, cfg.d_model)
        self.pos = nn.Parameter(torch.zeros(cfg.max_history, cfg.d_model))
        self.blocks = nn.ModuleList(
            _CausalBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.ffn)
            for _ in range(cfg.n_layers_history)
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.apply(_init_module)
        nn.init.normal_(self.pos, std=0.02)
        _scale_residual_outputs(self.blocks)

    def forward(self, history: Tensor, history_len: Tensor) -> tuple[Tensor, Tensor]:
        """[B, L, HISTORY_DIM] -> ([B, L, d_model], bool[B, L] keep mask).

        Only the prefix up to the batch's longest history is encoded.
        Padding is a suffix and attention is causal, so no real position
        can read past it, and past it every output is zero anyway: the
        prefix is the whole computation, and the rest is padded back on.
        Encoding all ``max_history`` positions whatever the real lengths
        was most of the rollout's forward (HANDOFF §6.2); a burial or a
        search batch, whose rows all sit at one point of the hand, now
        costs what its history does. One host sync per call reads the
        length; the model is run eager, so a varying width costs no
        recompilation.
        """
        if _static():
            # The width the caller chose, and nothing read back.
            width = history.shape[1]
            keep = _length_mask(history_len, width)
            gate = keep.unsqueeze(-1).to(history.dtype)
            x = (self.in_proj(history) + self.pos[:width]) * gate
            for block in self.blocks:
                x = block(x) * gate
            return self.norm(x) * gate, keep
        size = self.cfg.max_history
        keep = _length_mask(history_len, size)
        # At least one position, so an all-empty batch still runs the
        # same code and comes back zero in the same dtype.
        n = max(int(history_len.max()), 1) if history_len.numel() else 1
        n = min(n, size)
        k = keep[:, :n]
        gate = k.unsqueeze(-1).to(history.dtype)
        x = (self.in_proj(history[:, :n]) + self.pos[:n]) * gate
        for block in self.blocks:
            x = block(x) * gate
        out = self.norm(x) * gate
        if n < size:
            out = F.pad(out, (0, 0, 0, size - n))
        return out, keep

    # -- incremental path --------------------------------------------------

    def new_cache(
        self,
        batch: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "HistoryCache":
        d = self.cfg.d_model
        n = self.cfg.max_history
        layers = len(self.blocks)
        zeros = lambda: torch.zeros(layers, batch, n, d, device=device, dtype=dtype)
        return HistoryCache(
            keys=zeros(),
            values=zeros(),
            encoded=torch.zeros(batch, n, d, device=device, dtype=dtype),
            tokens=torch.zeros(batch, n, HISTORY_DIM, device=device, dtype=dtype),
            length=0,
        )

    @torch.no_grad()
    def advance(
        self,
        cache: "HistoryCache",
        history: Tensor,
        length: int,
        recompute_from: int | None = None,
    ) -> Tensor:
        """Bring the cache up to `length` plays of `history` and return it.

        `history` is the whole [B, max_history, HISTORY_DIM] block as
        the feature encoder produced it, not only the new rows. The
        cached prefix is compared against it and re-encoding starts at
        the first position that differs.

        The comparison is not defensive bookkeeping. A history token is
        not final when it is first written: the flag recording whether
        a play took its trick is zero while that trick is open and one
        once it closes, so a token written mid-trick changes. Encoding
        positions in the order they first appear, without the check,
        leaves the cache holding stale keys and the error does not decay
        -- on a real hand it reaches 1.9 against activations of scale
        3.7, and it never recovers.

        Everything after the first differing position is discarded and
        recomputed, which for the common case of a trick closing is
        three tokens.

        Finding that position costs a device synchronisation: the index
        has to reach Python before it can slice, and `nonzero` plus the
        scalar read drain the queue. A caller that already knows how far
        back the tokens can have moved -- a self-play loop knows, since
        only the open trick's tokens are provisional -- passes
        `recompute_from` and skips both the comparison and the sync.
        The caller then owns correctness: naming a position later than
        the first genuine change leaves stale keys in the cache, which
        is the failure this method exists to prevent.
        """
        if length > self.cfg.max_history:
            raise ValueError(
                f"history of {length} exceeds the {self.cfg.max_history}-slot cache"
            )
        if history.shape[0] != cache.encoded.shape[0]:
            raise ValueError(
                f"cache holds batch {cache.encoded.shape[0]}, got {history.shape[0]}"
            )

        if recompute_from is not None:
            start = min(max(int(recompute_from), 0), length)
        else:
            start = min(cache.length, length)
            if start > 0:
                same = (history[:, :start] == cache.tokens[:, :start]).all(
                    dim=-1
                )
                fresh = same.all(dim=0)
                moved = (~fresh).nonzero()
                if moved.numel():
                    start = int(moved[0])
        if start >= length:
            cache.length = length
            return cache.encoded[:, :length]

        x = self.in_proj(history[:, start:length])
        x = x + self.pos[start:length].unsqueeze(0)
        for i, block in enumerate(self.blocks):
            x = block.forward_cached(x, cache.keys[i], cache.values[i], start)
        cache.encoded[:, start:length] = self.norm(x)
        cache.tokens[:, start:length] = history[:, start:length]
        cache.length = length
        return cache.encoded[:, :length]

    @torch.no_grad()
    def append(self, cache: "HistoryCache", tokens: Tensor) -> Tensor:
        """Encode `tokens` as the next plays, assuming the prefix is final.

        Correct only where the caller guarantees that no already-cached
        token can still change. `advance` carries no such precondition
        and is what a training or evaluation loop should call.
        """
        start = cache.length
        end = start + tokens.shape[1]
        if end > self.cfg.max_history:
            raise ValueError(
                f"history of {end} exceeds the {self.cfg.max_history}-slot cache"
            )
        x = self.in_proj(tokens) + self.pos[start:end].unsqueeze(0)
        for i, block in enumerate(self.blocks):
            x = block.forward_cached(x, cache.keys[i], cache.values[i], start)
        cache.encoded[:, start:end] = self.norm(x)
        cache.tokens[:, start:end] = tokens
        cache.length = end
        return cache.encoded[:, :end]


# --- 2. query block -------------------------------------------------------


class QueryEncoder(nn.Module):
    """Builds the decision tokens and collapses them to a summary.

    Sixty tokens, all present in every row so the shape is static:

    * 0  the context vector,
    * 1  the unseen-count vector,
    * 2..5  one per relative seat, from that seat's completed-trick
      plane concatenated with its current-trick plane,
    * 6..59 one per card type, from the card-feature row, masked to the
      cards actually held.

    Token 0 is read out as the state summary. It is the token with no
    masking of its own and the one every block's self-attention can
    reach, which makes it the natural aggregator.

    A learned sink token is prepended to the cross-attention memory. On
    the opening lead the history is empty, and without a sink every key
    would be masked, giving softmax a row of ``-inf`` and a NaN. The
    sink costs one token and lets "attend to nothing" be expressible.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.ctx_proj = nn.Linear(CONTEXT_DIM, d)
        self.unseen_proj = nn.Linear(NUM_TYPES, d)
        # Shared across seats, with a learned per-seat offset, so the
        # relative-seat symmetry lives in the weights rather than in
        # four copies that have to learn it separately.
        self.seat_proj = nn.Linear(2 * NUM_TYPES, d)
        self.kitty_proj = nn.Linear(NUM_TYPES, d)
        self.seat_embed = nn.Parameter(torch.zeros(NUM_REL_SEATS, d))
        self.hand_proj = nn.Linear(D_CARD, d)
        self.card_embed = nn.Parameter(torch.zeros(NUM_TYPES, d))

        self.mem_sink = nn.Parameter(torch.zeros(1, d))
        self.mem_norm = nn.LayerNorm(d)
        self.blocks = nn.ModuleList(
            _QueryBlock(d, cfg.n_heads, cfg.d_ff, cfg.ffn)
            for _ in range(cfg.n_layers_query)
        )
        self.out_norm = nn.LayerNorm(d)

        self.apply(_init_module)
        for p in (self.seat_embed, self.card_embed, self.mem_sink):
            nn.init.normal_(p, std=0.02)
        _scale_residual_outputs(self.blocks)

    def build_tokens(self, obs: ObsBatch) -> tuple[Tensor, Tensor]:
        """[B, 60, d_model] tokens and their bool[B, 60] validity mask."""
        b = obs.context.shape[0]
        d = self.cfg.d_model

        ctx_tok = self.ctx_proj(obs.context).unsqueeze(1)  # [B, 1, d]
        unseen_tok = self.unseen_proj(obs.unseen).unsqueeze(1)  # [B, 1, d]

        played = obs.planes[:, PLANE_PLAYED : PLANE_PLAYED + NUM_REL_SEATS]
        trick = obs.planes[:, PLANE_TRICK : PLANE_TRICK + NUM_REL_SEATS]
        seat_tok = self.seat_proj(torch.cat((played, trick), dim=-1))
        seat_tok = seat_tok + self.seat_embed  # [B, 4, d]

        hand_tok = self.hand_proj(obs.cards) + self.card_embed  # [B, 54, d]

        # The landlord's own burial. Zero for every other seat, and the
        # only place those eight cards appear in the observation: they
        # are subtracted out of `unseen` for the seat that buried them.
        kitty_tok = self.kitty_proj(obs.planes[:, PLANE_KITTY]).unsqueeze(1)

        tokens = torch.cat(
            (ctx_tok, unseen_tok, kitty_tok, seat_tok, hand_tok), dim=1
        )

        held = obs.planes[:, PLANE_HAND] > 0.5  # [B, 54]
        fixed = torch.ones(
            b, QUERY_HAND, dtype=torch.bool, device=tokens.device
        )
        mask = torch.cat((fixed, held), dim=1)  # [B, 60]
        return tokens * mask.unsqueeze(-1).to(tokens.dtype), mask

    def forward(
        self, obs: ObsBatch, history_enc: Tensor, history_keep: Tensor,
        with_cards: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """-> [B, d_model], the state summary h; with ``with_cards``,
        also the final card-type token states [B, 54, d_model] (zero where
        the card is not held), which the card-by-card head points at."""
        tokens, token_mask = self.build_tokens(obs)
        gate = token_mask.unsqueeze(-1).to(tokens.dtype)

        b = tokens.shape[0]
        sink = self.mem_sink.unsqueeze(0).expand(b, 1, self.cfg.d_model)
        mem = self.mem_norm(torch.cat((sink, history_enc), dim=1))
        mem_keep = torch.cat(
            (
                torch.ones(b, 1, dtype=torch.bool, device=tokens.device),
                history_keep,
            ),
            dim=1,
        )

        # [B, 1, 1, L] broadcasts over heads and query positions.
        token_attn = token_mask[:, None, None, :]
        mem_attn = mem_keep[:, None, None, :]

        x = tokens
        for block in self.blocks:
            x = block(x, token_attn, mem, mem_attn) * gate
        if not with_cards:
            return self.out_norm(x[:, QUERY_CONTEXT])
        out = self.out_norm(x)
        held = token_mask[:, QUERY_HAND:].unsqueeze(-1).to(out.dtype)
        return out[:, QUERY_CONTEXT], out[:, QUERY_HAND:] * held


# --- 3. candidate scorer --------------------------------------------------


def _card_scalar_basis() -> Tensor:
    """[D_CARD, 3]: read point value, trump-ness and strength straight
    out of the static one-hot block.

    The static block already holds a one-hot point value over {0, 5, 10},
    a one-hot effective suit whose last slot is trump, and a one-hot
    strength. A single fixed matrix turns all three back into scalars,
    so the scorer needs no card table of its own and cannot drift out of
    step with ``features.py``.
    """
    basis = torch.zeros(D_CARD, NUM_CARD_SCALARS)
    basis[STATIC_POINTS + 1, 0] = 0.5  # 5 points, normalised by 10
    basis[STATIC_POINTS + 2, 0] = 1.0  # 10 points
    basis[STATIC_SUIT + TRUMP, 1] = 1.0
    for k in range(NUM_STRENGTH):
        basis[STATIC_STRENGTH + k, 2] = k / (NUM_STRENGTH - 1)
    return basis


class CandidateScorer(nn.Module):
    """Scores every padded candidate slot against the state summary.

    A candidate is an ``int8[54]`` count vector -- a multiset, not a
    sequence -- so it is embedded as a weighted sum of projected card
    features. That is one batched matmul for all slots and is exactly
    permutation-invariant, which a per-card RNN or a sorted encoding
    would only approximate.

    Slots never interact: there is no attention across candidates. That
    is what makes the masking exact rather than approximate -- the
    contents of an invalid slot cannot influence a valid one through any
    path, so the test that scrambles them and demands bit-identical
    output is checking a structural property, not a numerical accident.

    The count vector alone loses things a linear map over card features
    cannot recover, mostly because it is summed: how many cards, whether
    they are uniformly trump, how the points concentrate. Six scalars
    are derived and folded in through a small MLP.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        # No bias: this is a basis for a multiset sum, and a bias would
        # scale with the number of cards, which scalar 0 already says.
        self.card_proj = nn.Linear(D_CARD, d, bias=False)
        self.scalar_mlp = _head(NUM_CAND_SCALARS, cfg.scalar_d, d, cfg.ffn)
        self.norm = nn.LayerNorm(d)
        self.score_q = nn.Linear(d, d)
        self.cand_bias = nn.Linear(d, 1)
        self.register_buffer("scalar_basis", _card_scalar_basis(), persistent=False)
        self.apply(_init_module)

    def candidate_scalars(self, candidates: Tensor, cards: Tensor) -> Tensor:
        """[B, N, NUM_CAND_SCALARS] from the counts and the card block."""
        per_card = cards @ self.scalar_basis  # [B, 54, 3]
        agg = torch.bmm(candidates, per_card)  # [B, N, 3]
        points = agg[..., 0:1]
        trump = agg[..., 1:2]
        strength = agg[..., 2:3]

        n = candidates.sum(dim=-1, keepdim=True)  # [B, N, 1]
        nz = n.clamp(min=1.0)
        nonempty = (n > 0.5).to(candidates.dtype)
        return torch.cat(
            (
                n / 8.0,  # cards played, over the largest legal lead
                points,  # total points, already over 10
                # All trump, and not merely empty: an invalid slot holds
                # no cards and must not read as a pure-trump play.
                ((trump - n).abs() < 0.5).to(candidates.dtype) * nonempty,
                trump / nz,  # trump fraction
                strength / nz,  # mean strength
                ((n - 1.0).abs() < 0.5).to(candidates.dtype),  # a single card
            ),
            dim=-1,
        )

    def forward(
        self, summary: Tensor, obs: ObsBatch
    ) -> tuple[Tensor, Tensor]:
        """-> (logits[B, N], log_probs[B, N]), both float32."""
        basis = self.card_proj(obs.cards)  # [B, 54, d]
        emb = torch.bmm(obs.candidates, basis)  # [B, N, d]
        emb = self.norm(
            emb + self.scalar_mlp(self.candidate_scalars(obs.candidates, obs.cards))
        )

        # Bilinear interaction with the state summary, plus a term that
        # depends on the candidate alone -- a prior over shapes that
        # does not have to be relearned inside the bilinear form.
        q = self.score_q(summary).unsqueeze(-1)  # [B, d, 1]
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        logits = torch.bmm(emb, q).squeeze(-1) * scale
        logits = logits + self.cand_bias(emb).squeeze(-1)

        # Promote before masking. MASK_LOGIT does not fit in float16,
        # so filling in the autocast dtype either overflows or lands on
        # -inf, and -inf multiplied by a zero probability is the NaN the
        # masking exists to avoid. Promoting first also makes the
        # ActorOutput contract -- every tensor float32 -- hold under
        # autocast.
        logits = logits.float()
        # Overwrite, not add: the value at an invalid slot is now
        # independent of anything that slot contained.
        logits = torch.where(
            obs.candidate_mask,
            logits,
            torch.full_like(logits, MASK_LOGIT),
        )
        log_probs = F.log_softmax(logits, dim=-1)
        return logits, log_probs


# --- 4. auxiliary heads ---------------------------------------------------


class PickHead(nn.Module):
    """Card-by-card play (E7): scores the 54 card types and SUBMIT at each
    pick step, from the state summary, the card-type token states and the
    cards picked so far.

    For step ``k`` with prefix counts ``p_k``::

        s_k = h + LN(p_k @ W_p C) + E_step[k]
        u_k = s_k + FFN(LN(s_k))
        logit(t) = <W_q u_k, W_k C_t> / sqrt(d) + b(W_k C_t) + c[copies of t picked]
        logit(SUBMIT) = w_s . u_k + b_s

    The encoders run once per decision; each step runs only this head.
    In training every step of a play is scored at once from its prefixes
    (teacher forcing). Masking is the caller's (``pick_log_probs``): this
    returns raw logits.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.key = nn.Linear(d, d)
        self.pool = nn.Linear(d, d, bias=False)
        self.pool_norm = nn.LayerNorm(d)
        self.step_embed = nn.Parameter(torch.zeros(MAX_PICKS, d))
        self.norm = nn.LayerNorm(d)
        self.ff = _FeedForward(d, cfg.d_ff, cfg.ffn)
        self.query = nn.Linear(d, d)
        self.card_bias = nn.Linear(d, 1)
        # Copies of the card already in the prefix: 0, 1, 2 or more. A
        # second copy makes a pair, which the dot product alone would
        # have to learn to see through the pooled prefix.
        self.count_bias = nn.Parameter(torch.zeros(3))
        self.submit = nn.Linear(d, 1)
        self.apply(_init_module)
        nn.init.normal_(self.step_embed, std=0.02)

    def forward(
        self, summary: Tensor, cards: Tensor, prefix: Tensor, start: int | Tensor = 0
    ) -> Tensor:
        """``summary`` [B, d], ``cards`` [B, 54, d], ``prefix`` [B, P, 54]
        (copies picked before each step), steps ``start .. start+P-1``;
        ``start`` may be an int64[B] of per-row step indices when P is 1
        (the rollout, where rows sit at different steps).
        -> logits [B, P, 55], SUBMIT last."""
        steps = prefix.shape[1]
        keys = self.key(cards)  # [B, 54, d]
        pooled = torch.bmm(prefix.to(cards.dtype), self.pool(cards))  # [B, P, d]
        if isinstance(start, Tensor):
            if steps != 1:
                raise ValueError("per-row step indices take one step per row")
            step = self.step_embed[start].unsqueeze(1)  # [B, 1, d]
        else:
            step = self.step_embed[start : start + steps].unsqueeze(0)
        s = summary.unsqueeze(1) + self.pool_norm(pooled) + step.to(summary.dtype)
        u = s + self.ff(self.norm(s))
        q = self.query(u)  # [B, P, d]
        scale = 1.0 / math.sqrt(self.cfg.d_model)
        card = torch.bmm(q, keys.transpose(1, 2)) * scale  # [B, P, 54]
        card = card + self.card_bias(keys).transpose(1, 2)
        bucket = prefix.round().clamp(0, 2).long()
        card = card + self.count_bias.to(card.dtype)[bucket]
        return torch.cat((card, self.submit(u)), dim=-1)


def pick_log_probs(logits: Tensor, mask: Tensor) -> Tensor:
    """Masked log-softmax over the 55 pick actions, float32. A step with
    no legal action (padding past a play's SUBMIT) comes out uniform and
    must be excluded by the caller."""
    masked = torch.where(mask, logits.float(), torch.full_like(logits, MASK_LOGIT, dtype=torch.float32))
    return F.log_softmax(masked, dim=-1)


def pick_actions(prefix: Tensor, mask: Tensor) -> Tensor:
    """The action taken at each step, recovered from consecutive prefixes:
    the card added between step k and k+1, or SUBMIT at a play's last step.
    ``prefix`` [B, P, 54], ``mask`` bool[B, P, 55]. -> int64[B, P], -1 past
    the last step. Prefix rows past the last step must be zero."""
    b, p, _ = prefix.shape
    valid = mask.any(dim=-1)  # [B, P]
    nxt = torch.cat((prefix[:, 1:], prefix.new_zeros(b, 1, prefix.shape[2])), dim=1)
    diff = nxt.float() - prefix.float()
    added = diff.sum(dim=-1) > 0.5  # a card was picked at this step
    card = diff.argmax(dim=-1)
    act = torch.where(added, card, torch.full_like(card, PICK_SUBMIT))
    return torch.where(valid, act, torch.full_like(act, -1))


def play_log_prob(log_probs: Tensor, actions: Tensor) -> Tensor:
    """Sum over a play's steps of the log-probability of the action taken.
    ``log_probs`` [B, P, 55] from ``pick_log_probs``, ``actions`` [B, P]
    from ``pick_actions``. -> [B]."""
    valid = actions >= 0
    taken = log_probs.gather(2, actions.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return torch.where(valid, taken, torch.zeros_like(taken)).sum(dim=1)


def pick_entropy(log_probs: Tensor, mask: Tensor) -> Tensor:
    """Sum over a play's steps of each step's entropy over its legal
    actions. -> [B]. A forced step contributes zero."""
    zero = torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)
    probs = torch.where(mask, log_probs.exp(), zero)
    terms = torch.where(mask, probs * log_probs, zero)
    return -terms.sum(dim=(1, 2))


class AuxHeads(nn.Module):
    """Value, outcome class, and per-card location beliefs off ``h``.

    The belief head is the one with a shape problem. It predicts a
    distribution over five locations for each of 54 card types, so the
    naive form is an MLP evaluated 54 times per row. The first layer is
    factored instead: it reads ``concat(h, card_features)``, and for a
    block matrix ``W = [W_a | W_b]``,

        W @ [a; b] = W_a @ a + W_b @ b

    so ``W_a @ h`` is one ``[B, d]`` product and ``W_b @ cards`` is one
    ``[B, 54, d]`` product, broadcast-added. That is two matmuls instead
    of 54 MLP calls, and it is exact rather than an approximation.

    ``W_b @ cards`` is further cacheable: 28 of the 30 card-feature
    columns are the static block, constant for a whole hand.
    ``belief_card_term`` is exposed so a caching phase can hoist it.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, hd = cfg.d_model, cfg.head_d
        self.value = _head(d, hd, 1, cfg.ffn)
        self.outcome = _head(d, hd, NUM_OUTCOMES, cfg.ffn)
        self.belief_h = nn.Linear(d, cfg.belief_d)  # W_a, carries the bias
        self.belief_c = nn.Linear(D_CARD, cfg.belief_d, bias=False)  # W_b
        # SwiGLU gates the hidden layer with a second pair of the same
        # factored form: SiLU(G_a h + G_b c) * (W_a h + W_b c).
        self.swiglu = cfg.ffn == "swiglu"
        if self.swiglu:
            self.belief_gate_h = nn.Linear(d, cfg.belief_d)
            self.belief_gate_c = nn.Linear(D_CARD, cfg.belief_d, bias=False)
        else:
            self.belief_act = nn.GELU()
        self.belief_out = nn.Linear(cfg.belief_d, NUM_BELIEF_LOCATIONS)
        self.apply(_init_module)

    def belief_card_term(self, cards: Tensor) -> Tensor:
        """``W_b @ card_features`` -> [B, 54, belief_d] (and, under
        SwiGLU, ``G_b @ card_features`` concatenated after it). Cacheable."""
        if self.swiglu:
            return torch.cat((self.belief_c(cards), self.belief_gate_c(cards)), dim=-1)
        return self.belief_c(cards)

    def forward(
        self, summary: Tensor, cards: Tensor, card_term: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        value = self.value(summary).squeeze(-1)
        outcome_logits = self.outcome(summary)

        if card_term is None:
            card_term = self.belief_card_term(cards)
        if self.swiglu:
            up_c, gate_c = card_term.chunk(2, dim=-1)
            z = F.silu(self.belief_gate_h(summary).unsqueeze(1) + gate_c) * (
                self.belief_h(summary).unsqueeze(1) + up_c
            )
        else:
            z = self.belief_act(self.belief_h(summary).unsqueeze(1) + card_term)
        belief_logits = self.belief_out(z)  # [B, 54, 5]
        belief_log_probs = F.log_softmax(belief_logits.float(), dim=-1)
        return value, outcome_logits, belief_logits, belief_log_probs


# --- the actor ------------------------------------------------------------


class TractorNet(nn.Module):
    """History encoder, query block, candidate scorer, auxiliary heads.

    This is the whole actor. The critic is a separate object on purpose;
    see ``Critic``.
    """

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.history = HistoryEncoder(self.cfg)
        self.query = QueryEncoder(self.cfg)
        if self.cfg.cards_mode:
            self.picker = PickHead(self.cfg)
        else:
            self.scorer = CandidateScorer(self.cfg)
        self.heads = AuxHeads(self.cfg)

    def encode(self, obs: ObsBatch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Card mode's once-per-decision part. -> ``(summary h,
        card states C, history_enc, history_keep)``."""
        history_enc, history_keep = self.history(obs.history, obs.history_len)
        summary, cards = self.query(obs, history_enc, history_keep, with_cards=True)
        return summary, cards, history_enc, history_keep

    def forward(self, obs: ObsBatch) -> ActorOutput:
        history_enc, history_keep = self.history(obs.history, obs.history_len)
        if self.cfg.cards_mode:
            # Every step of every play at once, from the stored prefixes:
            # ``logits`` and ``log_probs`` are [B, MAX_PICKS, 55].
            summary, card_states = self.query(
                obs, history_enc, history_keep, with_cards=True
            )
            logits = self.picker(summary, card_states, obs.candidates)
            log_probs = pick_log_probs(logits, obs.candidate_mask)
            logits = torch.where(
                obs.candidate_mask, logits.float(),
                torch.full_like(log_probs, MASK_LOGIT),
            )
        else:
            summary = self.query(obs, history_enc, history_keep)
            logits, log_probs = self.scorer(summary, obs)
        value, outcome_logits, belief_logits, belief_log_probs = self.heads(
            summary, obs.cards
        )
        return ActorOutput(
            logits=logits,
            log_probs=log_probs,
            value=value,
            outcome_logits=outcome_logits,
            belief_logits=belief_logits,
            belief_log_probs=belief_log_probs,
            summary=summary,
            history_enc=history_enc,
        )


# --- 5. critic ------------------------------------------------------------


class Critic(nn.Module):
    """Privileged value head. A separate module, trained separately.

    It reads two things: the actor's encoded history, and the four hands
    plus the kitty. The second is information no seat has, which is the
    point -- a privileged critic gives a lower-variance baseline than
    one restricted to the actor's view.

    The gradient question is settled by the ``detach`` flag rather than
    by convention. With ``detach=True`` the history tensor is cut before
    it enters, so a critic loss reaches no actor parameter; the critic's
    own parameters are disjoint from the actor's by construction. With
    ``detach=False`` the critic's gradient does flow back through the
    history encoder, which is a different training scheme (shared trunk)
    and has to be chosen deliberately.

    A learned CLS token leads the sequence. Attention here is *not*
    causal -- the critic judges the position as of now, so every real
    token should be visible to every other -- and the CLS token also
    guarantees at least one unmasked key when the history is empty.
    """

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        cd = cfg.critic_d
        self.in_proj = nn.Linear(cfg.d_model, cd)
        self.cls = nn.Parameter(torch.zeros(1, cd))
        self.pos = nn.Parameter(torch.zeros(cfg.max_history, cd))
        self.blocks = nn.ModuleList(
            _MaskedBlock(cd, cfg.critic_heads, cfg.critic_d_ff)
            for _ in range(cfg.critic_layers)
        )
        self.norm = nn.LayerNorm(cd)
        self.privileged = nn.Sequential(
            nn.Linear(NUM_PRIVILEGED_ROWS * NUM_TYPES, 2 * cd),
            nn.GELU(),
            nn.Linear(2 * cd, cd),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * cd, cd), nn.GELU(), nn.Linear(cd, 1)
        )
        self.apply(_init_module)
        for p in (self.cls, self.pos):
            nn.init.normal_(p, std=0.02)
        _scale_residual_outputs(self.blocks)

        # The context vector -- the seat's role, the level rank, the trump
        # suit, the points so far. Without it the critic learns the trump
        # context only from the card features inside history tokens, so
        # at play start, with no history, it cannot tell one trump suit
        # from another or the landlord from an attacker: exactly the
        # position declaration is scored at. Added into the first layer
        # of the privileged branch, and zero at initialisation, so a
        # checkpoint from before it existed loads (see ``load_model``)
        # and computes what it always did until training moves it.
        # Defined last, so its parameters come last in ``parameters()``
        # and an older optimiser state can be extended rather than
        # remapped.
        self.context_proj = nn.Linear(CONTEXT_DIM, 2 * cd)
        nn.init.zeros_(self.context_proj.weight)
        nn.init.zeros_(self.context_proj.bias)

    def forward(
        self,
        history_enc: Tensor,
        history_len: Tensor,
        privileged: Tensor,
        detach: bool = True,
        context: Tensor | None = None,
        cards: Tensor | None = None,
        trick: Tensor | None = None,
    ) -> Tensor:
        """-> [B]. ``privileged`` is float[B, 5, 54] of raw counts;
        ``context`` the observation's float[B, CONTEXT_DIM] vector.
        ``cards`` and ``trick`` are ``CardCritic``'s and ignored here."""
        hidden = self.hidden(history_enc, history_len, privileged, detach, context)
        return self.head(hidden).squeeze(-1)

    def hidden(
        self,
        history_enc: Tensor,
        history_len: Tensor,
        privileged: Tensor,
        detach: bool = True,
        context: Tensor | None = None,
    ) -> Tensor:
        """-> [B, 2 * critic_d]: the pooled history beside the privileged
        branch's output, what the value head reads."""
        if detach:
            history_enc = history_enc.detach()

        b = history_enc.shape[0]
        if not _static() and b > 0 and int(history_len.max()) == 0:
            # No history in any row: every key but the CLS token is
            # masked, so CLS attends to itself alone and the pooled
            # vector is the same for every row. Computed once, on the CLS
            # token by itself -- exactly what the full sequence computes
            # for it -- and broadcast. Play-start values (declaration
            # rewards, critic-scored burials) are all this case.
            x = self.cls.unsqueeze(0)
            one = torch.ones(1, 1, 1, 1, dtype=torch.bool, device=x.device)
            for block in self.blocks:
                x = block(x, one)
            pooled = self.norm(x[:, 0]).expand(b, self.cfg.critic_d)
        else:
            width = history_enc.shape[1]
            keep = _length_mask(history_len, width)
            gate = keep.unsqueeze(-1).to(history_enc.dtype)
            h = (self.in_proj(history_enc) + self.pos[:width]) * gate

            cls = self.cls.unsqueeze(0).expand(b, 1, self.cfg.critic_d)
            x = torch.cat((cls, h), dim=1)
            seq_keep = torch.cat(
                (torch.ones(b, 1, dtype=torch.bool, device=h.device), keep), dim=1
            )
            seq_gate = seq_keep.unsqueeze(-1).to(x.dtype)
            attn = seq_keep[:, None, None, :]

            for block in self.blocks:
                x = block(x, attn) * seq_gate
            pooled = self.norm(x[:, 0])  # [B, critic_d]

        flat = privileged.reshape(b, NUM_PRIVILEGED_ROWS * NUM_TYPES)
        first = self.privileged[0](flat)
        if context is not None:
            first = first + self.context_proj(context)
        priv = self.privileged[3](self.privileged[2](self.privileged[1](first)))
        return torch.cat((pooled, priv), dim=-1)


# Card-token inputs to ``CardCritic``: the static card block, then the
# card's count in each privileged location (four hands, relative, and the
# kitty) and in each seat's play to the trick in progress.
CARD_CRITIC_IN = D_STATIC + NUM_PRIVILEGED_ROWS + NUM_REL_SEATS
# Two decks: a card type has at most two copies anywhere.
_COPIES = 2.0


class CardCritic(nn.Module):
    """Privileged value head that reads the deal as cards in a trump context.

    ``Critic`` sees the four hands and the kitty as a flat 270-vector of
    counts through an MLP, with the trump context added into its first
    layer, and at play start -- no history -- that MLP is all there is.
    Play-start values are the reward for every declaration and burial, so
    that is the estimate the pre-play agents climb.

    Here one non-causal transformer reads a single sequence:

    * a CLS token, read out as the value;
    * a context token (the observation's context vector);
    * 54 card-type tokens: the card's static features in this trump
      context -- effective suit, strength, points, level and joker flags,
      the same block the actor reads -- and its count in each of the four
      hands, the kitty, and each seat's play to the current trick, plus a
      learned per-type embedding;
    * the actor's encoded history, projected, up to the batch's longest.

    The weights that read a card are shared across the 54 types, which is
    the structure a flat MLP has to learn 54 times over and the one a
    trump suit changes: the same count vector means a different hand in a
    different context, and here the context is in every card token.

    ``detach`` behaves as in ``Critic``.

    **Shared across a population** (``agents`` > 0): one critic for every
    agent, so it cannot read any one agent's history encoding -- eight
    encoders, eight representations. It reads the raw history tokens
    instead (``history_in = HISTORY_DIM``), and four more tokens say
    which agent sits in each seat, relative to the seat being valued:
    the value of a position depends on who is playing it.

    **Its own history encoder** (shared, ``cfg.critic_history_layers`` >
    0): the raw tokens first pass through a causal ``HistoryEncoder`` --
    the actor's design, ``critic_history_d`` wide -- trained with the
    critic. Raw tokens are each projected on their own; encoded, each is
    mixed with the plays before it. On the bake-off data (2026-09-29,
    README) a 384-wide, 3-layer one took held-out explained variance from
    0.304 to 0.367, near the 0.383 of a critic reading v5's trained
    actor's encoding.
    """

    def __init__(self, cfg: ModelConfig, history_in: int | None = None,
                 agents: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.agents = int(agents)
        self.history_in = int(history_in or cfg.d_model)
        encoded = bool(self.agents and cfg.critic_history_layers)
        if encoded:
            if self.history_in != HISTORY_DIM:
                raise ValueError("the critic's history encoder reads raw history tokens")
            self.history_in = cfg.critic_history_d
        cd = cfg.critic_d
        self.card_in = nn.Linear(CARD_CRITIC_IN, cd)
        self.card_embed = nn.Parameter(torch.zeros(NUM_TYPES, cd))
        self.ctx_in = nn.Linear(CONTEXT_DIM, cd)
        self.hist_in = nn.Linear(self.history_in, cd)
        if self.agents:
            self.agent_embed = nn.Parameter(torch.zeros(self.agents, cd))
            self.seat_embed = nn.Parameter(torch.zeros(NUM_REL_SEATS, cd))
        self.pos = nn.Parameter(torch.zeros(cfg.max_history, cd))
        self.cls = nn.Parameter(torch.zeros(1, cd))
        self.blocks = nn.ModuleList(
            _MaskedBlock(cd, cfg.critic_heads, cfg.critic_d_ff, cfg.ffn)
            for _ in range(cfg.critic_layers)
        )
        self.norm = nn.LayerNorm(cd)
        self.head = _head(cd, cd, 1, cfg.ffn)
        self.apply(_init_module)
        for p in (self.card_embed, self.pos, self.cls):
            nn.init.normal_(p, std=0.02)
        if self.agents:
            for p in (self.agent_embed, self.seat_embed):
                nn.init.normal_(p, std=0.02)
        _scale_residual_outputs(self.blocks)
        # Built last: it initialises itself, and the ``apply`` above would
        # undo its residual scaling.
        self.encoder: HistoryEncoder | None = None
        if encoded:
            w = cfg.critic_history_d
            self.encoder = HistoryEncoder(replace(
                cfg, d_model=w, n_heads=max(1, w // 64), d_ff=4 * w,
                n_layers_history=cfg.critic_history_layers))

    def forward(
        self,
        history_enc: Tensor,
        history_len: Tensor,
        privileged: Tensor,
        detach: bool = True,
        context: Tensor | None = None,
        cards: Tensor | None = None,
        trick: Tensor | None = None,
        seat_agents: Tensor | None = None,
    ) -> Tensor:
        """-> [B]. ``history_enc`` is the actor's encoding, or for a shared
        critic the raw history tokens; ``privileged`` float[B, 5, 54] raw
        counts; ``context`` float[B, CONTEXT_DIM]; ``cards`` float[B, 54,
        >= D_STATIC] whose first ``D_STATIC`` columns are the static block;
        ``trick`` float[B, 4, 54] raw counts, or ``None`` for no trick in
        progress; ``seat_agents`` int64[B, 4], the agent in each relative
        seat, for a shared critic."""
        if context is None or cards is None:
            raise ValueError("CardCritic needs the context and the card features")
        if self.agents and seat_agents is None:
            raise ValueError("a shared critic needs the agent in each seat")
        if detach:
            history_enc = history_enc.detach()
        if self.encoder is not None:
            # Trained with the critic: its output is never detached.
            history_enc, _keep = self.encoder(history_enc, history_len)
        b = privileged.shape[0]
        cd = self.cfg.critic_d

        counts = privileged.transpose(1, 2) / _COPIES  # [B, 54, 5]
        if trick is None:
            played = counts.new_zeros(b, NUM_TYPES, NUM_REL_SEATS)
        else:
            played = trick.transpose(1, 2) / _COPIES  # [B, 54, 4]
        feats = torch.cat((cards[..., :D_STATIC], counts, played), dim=-1)
        card_tok = self.card_in(feats) + self.card_embed
        ctx_tok = self.ctx_in(context).unsqueeze(1)
        cls = self.cls.unsqueeze(0).expand(b, 1, cd)

        parts = [cls, ctx_tok]
        if self.agents:
            parts.append(self.agent_embed[seat_agents] + self.seat_embed)  # [B, 4, cd]
        parts.append(card_tok)
        fixed = sum(p.shape[1] for p in parts)
        keep = [torch.ones(b, fixed, dtype=torch.bool, device=card_tok.device)]
        # Only to the longest real history in the batch: past it every
        # key is masked, so the rest would be arithmetic on padding.
        # Static: the width handed in. Otherwise only to the longest real
        # history in the batch.
        longest = history_enc.shape[1] if _static() else (int(history_len.max()) if b else 0)
        if longest > 0:
            hist_keep = _length_mask(history_len, longest)
            h = self.hist_in(history_enc[:, :longest]) + self.pos[:longest]
            parts.append(h * hist_keep.unsqueeze(-1).to(h.dtype))
            keep.append(hist_keep)
        x = torch.cat(parts, dim=1)
        seq_keep = torch.cat(keep, dim=1)
        gate = seq_keep.unsqueeze(-1).to(x.dtype)
        attn = seq_keep[:, None, None, :]
        for block in self.blocks:
            x = block(x, attn) * gate
        return self.head(self.norm(x[:, 0])).squeeze(-1)


def shared_critic(cfg: ModelConfig, agents: int) -> CardCritic:
    """The one critic a population of ``agents`` shares: ``CardCritic`` at
    ``cfg``'s critic widths, reading raw history -- through its own
    encoder when ``cfg.critic_history_layers`` says -- and the seats'
    agents."""
    return CardCritic(cfg, history_in=HISTORY_DIM, agents=agents)


# The card critic a "blend" holds beside the flat one: v5-cards' shape
# (nn/arch.py), 128 wide and 4 deep in GELU. The flat critic keeps
# ``cfg``'s own critic widths, which v5's checkpoints were trained at.
BLEND_CARD_CRITIC = {"critic_d": 128, "critic_layers": 4, "critic_heads": 2, "critic_d_ff": 512}


def blend_card_config(cfg: ModelConfig) -> ModelConfig:
    """The config a blend's card critic is built from."""
    return replace(cfg, critic_kind="cards", ffn="gelu", **BLEND_CARD_CRITIC)


class BlendCritic(nn.Module):
    """The flat critic and a card critic, valued as their mean (2026-11-25).

    On ``zero2-c1e4`` step 5000's play (``train/warmup_arms.py``, README
    "The card critic, again") the trained flat critic explained 0.47 of
    held-out returns and a fresh card critic, fitted at 3e-5, about the
    same after 200 rounds -- while the mean of the two explained 0.51. Each
    is fitted to the target on its own (``parts=True`` hands the learner
    both values) so that their errors stay their own; everything else reads
    the mean. Called as ``Critic`` and ``CardCritic`` are, so code that
    calls ``net.critic`` directly (search's fast forward, the starts'
    values, the warm-up) reads the blend without knowing it is one.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        # Registered flat first: its parameters then sit where a flat-critic
        # checkpoint's optimiser state has them, the card critic's after.
        self.flat = Critic(replace(cfg, critic_kind="flat"))
        self.cards = CardCritic(blend_card_config(cfg))

    def forward(
        self,
        history_enc: Tensor,
        history_len: Tensor,
        privileged: Tensor,
        detach: bool = True,
        context: Tensor | None = None,
        cards: Tensor | None = None,
        trick: Tensor | None = None,
        parts: bool = False,
    ) -> Tensor:
        """-> [B], the mean; with ``parts`` [B, 2], flat then cards."""
        kw = {"detach": detach, "context": context, "cards": cards, "trick": trick}
        both = torch.stack(
            (self.flat(history_enc, history_len, privileged, **kw),
             self.cards(history_enc, history_len, privileged, **kw)), dim=-1)
        return both if parts else both.mean(dim=-1)


class _CardQueryLayer(nn.Module):
    """Pre-LayerNorm: one query cross-attends to the card tokens, then a
    feed-forward."""

    def __init__(self, d: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm_ca = nn.LayerNorm(d)
        self.ca = _CrossAttention(d, n_heads)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = _FeedForward(d, d_ff)

    def forward(self, x: Tensor, mem: Tensor) -> Tensor:
        # Every card type is a real key: there is nothing to mask.
        x = x + self.ca(self.norm_ca(x), mem, attn_mask=None)
        return x + self.ff(self.norm_ff(x))


class CardBranch(nn.Module):
    """``CrossCritic``'s card branch: the flat critic's hidden vector asks
    the cards in their trump context what it is missing.

    Keys and values are 54 card-type tokens built as ``CardCritic`` builds
    them: each card's static features in this trump context (effective
    suit, strength, points, level and joker flags), its count in each of
    the four hands and the kitty, and in each seat's play to the trick in
    progress, plus a learned per-type embedding. The query is the hidden
    vector, projected. The answer goes back out through ``out``, which is
    zero at initialisation, so the branch adds nothing until training
    moves it.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cd = cfg.critic_d
        self.card_in = nn.Linear(CARD_CRITIC_IN, cd)
        self.card_embed = nn.Parameter(torch.zeros(NUM_TYPES, cd))
        self.card_norm = nn.LayerNorm(cd)
        self.query_in = nn.Linear(2 * cd, cd)
        self.layers = nn.ModuleList(
            _CardQueryLayer(cd, cfg.critic_heads, cfg.critic_d_ff)
            for _ in range(cfg.critic_cross_layers)
        )
        self.norm = nn.LayerNorm(cd)
        self.out = nn.Linear(cd, 2 * cd)
        self.apply(_init_module)
        nn.init.normal_(self.card_embed, std=0.02)
        _scale_residual_outputs(self.layers)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, hidden: Tensor, privileged: Tensor, cards: Tensor, trick: Tensor | None
    ) -> Tensor:
        """-> [B, 2 * critic_d], to add to ``hidden``. ``cards`` float[B,
        54, >= D_STATIC]; ``trick`` float[B, 4, 54] raw counts, or ``None``
        for no trick in progress."""
        b = privileged.shape[0]
        counts = privileged.transpose(1, 2) / _COPIES  # [B, 54, 5]
        if trick is None:
            played = counts.new_zeros(b, NUM_TYPES, NUM_REL_SEATS)
        else:
            played = trick.transpose(1, 2) / _COPIES  # [B, 54, 4]
        feats = torch.cat((cards[..., :D_STATIC], counts, played), dim=-1)
        mem = self.card_norm(self.card_in(feats) + self.card_embed)  # [B, 54, cd]
        x = self.query_in(hidden).unsqueeze(1)  # [B, 1, cd]
        for layer in self.layers:
            x = layer(x, mem)
        return self.out(self.norm(x[:, 0]))


class CrossCritic(Critic):
    """The flat critic with a card cross-attention branch (2026-11-25).

    ``Critic`` as it is -- history transformer, privileged MLP, the
    context added into its first layer -- up to the hidden vector its head
    reads. That vector becomes the query of ``CardBranch``, which attends
    over the card tokens in one or two layers; the attended summary is
    added to the vector through a projection initialised to zero, and the
    one value head reads the sum.

    The branch is registered after everything ``Critic`` holds, so its
    parameters come last in ``parameters()`` under ``critic.cards.*``: a
    flat-critic checkpoint loads whole, keys and optimiser slots as they
    were, and the critic it builds computes exactly the checkpoint's values
    until training moves the branch (``critic_warmup.add_card_critic``).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.cards = CardBranch(cfg)

    def forward(
        self,
        history_enc: Tensor,
        history_len: Tensor,
        privileged: Tensor,
        detach: bool = True,
        context: Tensor | None = None,
        cards: Tensor | None = None,
        trick: Tensor | None = None,
    ) -> Tensor:
        """-> [B], as ``Critic``; ``cards`` is required."""
        if cards is None:
            raise ValueError("CrossCritic needs the card features")
        hidden = self.hidden(history_enc, history_len, privileged, detach, context)
        hidden = hidden + self.cards(hidden, privileged, cards, trick)
        return self.head(hidden).squeeze(-1)


def card_branch(critic: nn.Module | None) -> nn.Module | None:
    """The part of a critic that a resume from a flat checkpoint adds
    fresh: a blend's card critic, a cross critic's card branch. ``None``
    for any other critic."""
    return critic.cards if isinstance(critic, (BlendCritic, CrossCritic)) else None


def relative_seat_agents(table: np.ndarray, seat: np.ndarray) -> np.ndarray:
    """int64[n, 4]: the agent in each seat relative to ``seat[i]``.

    ``table`` is int64[n, 4], row ``i`` the agents of row ``i``'s hand by
    absolute seat. Column 0 is the seat itself, 1 the next, 2 its
    partner, 3 the one before -- the order every other relative view
    here uses.
    """
    rel = (np.asarray(seat, dtype=np.int64)[:, None] + np.arange(NUM_REL_SEATS)) % NUM_REL_SEATS
    return np.take_along_axis(np.asarray(table, dtype=np.int64), rel, axis=1)


class ActorCritic(nn.Module):
    """Convenience container. The two towers stay addressable apart."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        self.actor = TractorNet(self.cfg)
        kind = self.cfg.critic_kind
        self.critic = (
            CardCritic(self.cfg) if kind == "cards"
            else None if kind == "none"
            else BlendCritic(self.cfg) if kind == "blend"
            else CrossCritic(self.cfg) if kind == "xattn"
            else Critic(self.cfg)
        )

    def forward(
        self, obs: ObsBatch, privileged: Tensor, detach_critic: bool = True,
        parts: bool = False,
    ) -> tuple[ActorOutput, Tensor | None]:
        """-> ``(ActorOutput, value)``; ``value`` is ``None`` for an actor
        whose critic is held elsewhere (``critic_kind="none"``). ``parts``
        asks a blend for both of its values, [B, 2]."""
        out = self.actor(obs)
        if self.critic is None:
            return out, None
        value = self.critic(
            out.history_enc,
            obs.history_len,
            privileged,
            detach=detach_critic,
            context=obs.context,
            cards=obs.cards,
            trick=obs.planes[:, PLANE_TRICK : PLANE_TRICK + NUM_REL_SEATS],
            **({"parts": True} if parts else {}),
        )
        return out, value

    def encode(
        self, obs: ObsBatch, privileged: Tensor
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """Card mode's rollout forward: the encoders and the critic, no
        pick head. -> ``(summary h, card states C, value)``; ``value`` is
        ``None`` for an actor whose critic is held elsewhere."""
        summary, cards, history_enc, _keep = self.actor.encode(obs)
        if self.critic is None:
            return summary, cards, None
        value = self.critic(
            history_enc,
            obs.history_len,
            privileged,
            detach=True,
            context=obs.context,
            cards=obs.cards,
            trick=obs.planes[:, PLANE_TRICK : PLANE_TRICK + NUM_REL_SEATS],
        )
        return summary, cards, value


# --- building batches -----------------------------------------------------


def _pad_candidates(
    moves: Sequence[np.ndarray], max_candidates: int
) -> tuple[np.ndarray, np.ndarray]:
    padded = np.zeros((max_candidates, NUM_TYPES), dtype=np.float32)
    mask = np.zeros(max_candidates, dtype=bool)
    kept = min(len(moves), max_candidates)
    for i in range(kept):
        padded[i] = moves[i]
        mask[i] = True
    return padded, mask


def batch_observations(
    observations: Sequence[Observation],
    candidates: Sequence[Sequence[np.ndarray]],
    cfg: ModelConfig | None = None,
    device: torch.device | str | None = None,
) -> ObsBatch:
    """Stack encoded observations and their legal moves into an ObsBatch.

    ``candidates[i]`` is the move list for ``observations[i]``: each an
    ``int8[54]`` count vector from ``MoveSet.moves``. Anything past
    ``cfg.max_candidates`` is dropped, which the enumerator's own cap
    already makes rare -- the audit put the p99 at 105.
    """
    cfg = cfg or ModelConfig()
    if len(observations) != len(candidates):
        raise ValueError("one candidate list per observation")
    n = len(observations)
    if n == 0:
        raise ValueError("empty batch")

    cand = np.zeros((n, cfg.max_candidates, NUM_TYPES), dtype=np.float32)
    mask = np.zeros((n, cfg.max_candidates), dtype=bool)
    for i, moves in enumerate(candidates):
        cand[i], mask[i] = _pad_candidates(moves, cfg.max_candidates)

    def stack(name: str, dtype=np.float32) -> Tensor:
        return torch.from_numpy(
            np.stack([getattr(o, name) for o in observations]).astype(dtype)
        )

    batch = ObsBatch(
        history=stack("history"),
        history_len=torch.tensor(
            [int(o.history_len) for o in observations], dtype=torch.int64
        ),
        context=stack("context"),
        unseen=stack("unseen"),
        planes=stack("planes"),
        cards=stack("cards"),
        candidates=torch.from_numpy(cand),
        candidate_mask=torch.from_numpy(mask),
    )
    return batch.to(device) if device is not None else batch


# Parameters a checkpoint may predate. Each is initialised so that its
# absence changes nothing, which is what makes loading without it sound.
_OPTIONAL_KEYS = ("critic.context_proj.weight", "critic.context_proj.bias")


def load_model(net: nn.Module, state: dict) -> list[str]:
    """``load_state_dict`` that tolerates the parameters in ``_OPTIONAL_KEYS``.

    Returns the keys the checkpoint did not have. Anything else missing,
    or anything unexpected, still raises.
    """
    result = net.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if k not in _OPTIONAL_KEYS]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"checkpoint does not fit the model: missing {missing}, "
            f"unexpected {list(result.unexpected_keys)}"
        )
    return [k for k in result.missing_keys if k in _OPTIONAL_KEYS]


def privileged_view(
    hands: np.ndarray, kitty: np.ndarray, seat: int
) -> np.ndarray:
    """float32[5, 54]: the four hands in relative order, then the kitty.

    Relative order so the critic reads a position the same way from all
    four chairs, matching ``features.py``.
    """
    out = np.zeros((NUM_PRIVILEGED_ROWS, NUM_TYPES), dtype=np.float32)
    for rel in range(NUM_REL_SEATS):
        out[rel] = hands[(seat + rel) % NUM_REL_SEATS]
    out[NUM_REL_SEATS] = kitty
    return out


def batch_privileged(
    views: Sequence[np.ndarray], device: torch.device | str | None = None
) -> Tensor:
    t = torch.from_numpy(np.stack(views).astype(np.float32))
    return t.to(device) if device is not None else t


def _dummy_picks(
    rng: np.random.Generator, batch: int, hand: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Card-mode ``candidates`` and ``candidate_mask`` for ``dummy_batch``:
    an ascending pick sequence out of each row's hand, its prefixes, and
    masks allowing any held type at or above the last pick, and SUBMIT
    once something is picked."""
    prefix = np.zeros((batch, MAX_PICKS, NUM_TYPES), dtype=np.float32)
    mask = np.zeros((batch, MAX_PICKS, NUM_PICK_ACTIONS), dtype=bool)
    for i in range(batch):
        held = hand[i].astype(np.int64)
        if held.sum() == 0:
            held[int(rng.integers(0, NUM_TYPES))] = 1
        pool = np.repeat(np.arange(NUM_TYPES), held)
        n = int(rng.integers(1, min(len(pool), MAX_PICKS - 1) + 1))
        chosen = np.sort(rng.choice(pool, size=n, replace=False))
        picked = np.zeros(NUM_TYPES, dtype=np.float32)
        last = -1
        for k in range(n + 1):
            prefix[i, k] = picked
            left = held - picked
            ok = (left > 0) & (np.arange(NUM_TYPES) >= max(last, 0))
            mask[i, k, :NUM_TYPES] = ok if k < MAX_PICKS - 1 else False
            mask[i, k, PICK_SUBMIT] = k > 0
            if k < n:
                t = int(chosen[k])
                mask[i, k, t] = True
                picked[t] += 1
                last = t
            else:
                mask[i, k, :NUM_TYPES] = False  # the play ends here
    return prefix, mask


def dummy_batch(
    cfg: ModelConfig | None = None,
    batch: int = 8,
    history_len: int | None = None,
    n_candidates: int = 12,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> tuple[ObsBatch, Tensor]:
    """Synthetic inputs with the right shapes, dtypes and sparsity.

    For benchmarking and for tests that do not need a real position. The
    values are nonsense but the *structure* is honest: history is a
    prefix, candidates are a prefix, the hand is a subset of card types,
    and every count is a small non-negative integer.
    """
    cfg = cfg or ModelConfig()
    rng = np.random.default_rng(seed)
    if history_len is None:
        history_len = cfg.max_history
    history_len = min(history_len, cfg.max_history)
    n_candidates = min(n_candidates, cfg.max_candidates)

    hist = rng.standard_normal(
        (batch, cfg.max_history, HISTORY_DIM), dtype=np.float32
    )
    lens = rng.integers(0, history_len + 1, size=batch)
    for i, ln in enumerate(lens):
        hist[i, ln:] = 0.0

    planes = rng.integers(
        0, 3, size=(batch, NUM_PLANES, NUM_TYPES)
    ).astype(np.float32)
    cards = rng.standard_normal((batch, NUM_TYPES, D_CARD), dtype=np.float32)

    if cfg.cards_mode:
        cand, mask = _dummy_picks(rng, batch, planes[:, PLANE_HAND])
    else:
        cand = np.zeros((batch, cfg.max_candidates, NUM_TYPES), dtype=np.float32)
        mask = np.zeros((batch, cfg.max_candidates), dtype=bool)
        for i in range(batch):
            k = int(rng.integers(1, n_candidates + 1))
            mask[i, :k] = True
            for j in range(k):
                picks = rng.integers(0, NUM_TYPES, size=int(rng.integers(1, 9)))
                for p in picks:
                    cand[i, j, p] = min(cand[i, j, p] + 1.0, 2.0)

    obs = ObsBatch(
        history=torch.from_numpy(hist),
        history_len=torch.from_numpy(lens.astype(np.int64)),
        context=torch.from_numpy(
            rng.standard_normal((batch, CONTEXT_DIM), dtype=np.float32)
        ),
        unseen=torch.from_numpy(
            rng.integers(0, 3, size=(batch, NUM_TYPES)).astype(np.float32)
        ),
        planes=torch.from_numpy(planes),
        cards=torch.from_numpy(cards),
        candidates=torch.from_numpy(cand),
        candidate_mask=torch.from_numpy(mask),
    )
    privileged = torch.from_numpy(
        rng.integers(
            0, 3, size=(batch, NUM_PRIVILEGED_ROWS, NUM_TYPES)
        ).astype(np.float32)
    )
    if device is not None:
        obs, privileged = obs.to(device), privileged.to(device)
    return obs, privileged


# --- 6. analytic FLOPs ----------------------------------------------------

# Parameter counts for the default configuration, derived by hand so a
# structural change to the model shows up as a test failure rather than
# as a quietly different number. FLOPs below are derived the same way.
#
# d = 384, ff = 1024, heads = 6, history layers = 3, query layers = 3.
#
# One pre-LN self-attention + FFN block at width d:
#   2 LayerNorms         2 * 2d                        =     1,536
#   qkv                  d * 3d + 3d                   =   443,520
#   out projection       d * d + d                     =   147,840
#   ff1                  d * ff + ff                   =   394,240
#   ff2                  ff * d + d                    =   393,600
#                                                        ---------
#                                                        1,380,736
#
# History encoder: in_proj 37*384+384 = 14,592; positional 128*384 =
#   49,152; 3 blocks = 4,142,208; final LayerNorm 768.
#                                                        4,206,720
#
# One query layer adds cross-attention to the block above:
#   block pieces as above                              = 1,380,736
#   cross LayerNorm      2d                            =       768
#   cross q              d * d + d                     =   147,840
#   cross kv             d * 2d + 2d                   =   295,680
#   cross out            d * d + d                     =   147,840
#                                                        ---------
#                                                        1,972,864
# Query encoder: 3 layers = 5,918,592; ctx 14,592; unseen 21,120;
#   seat 41,856; seat embed 1,536; hand 11,904; card embed 20,736;
#   sink 384; mem LayerNorm 768; out LayerNorm 768.
#                                                        6,032,256
#
# Scorer: card_proj 30*384 = 11,520; scalar fc1 448; scalar fc2 24,960;
#   LayerNorm 768; score_q 147,840; cand_bias 385.
#                                                          185,921
#
# Heads: value 73,920 + 193; outcome 73,920 + 1,351; belief_h 73,920;
#   belief_c 30*192 = 5,760; belief_out 965.
#                                                          230,029
#
# Actor total  4,206,720 + 6,032,256 + 185,921 + 230,029 = 10,654,926
#
# Critic at width 128, 2 heads, ff 256, 2 layers:
#   in_proj 49,280; cls 128; positional 16,384; 2 blocks 2*132,480 =
#   264,960; LayerNorm 256; privileged 69,376 + 32,896; head 32,896 +
#   129; context_proj 37*256 + 256 = 9,728.
#                                                          476,033
ANALYTIC_ACTOR_PARAMS = 10_676_046
ANALYTIC_CRITIC_PARAMS = 476_033


def analytic_flops(
    cfg: ModelConfig,
    batch: int,
    n_candidates: int,
    history_len: int,
    *,
    matmul_only: bool = False,
    causal_discount: bool = True,
) -> dict[str, int]:
    """Forward FLOPs, derived from the configuration, by component.

    Returns ``history``, ``query``, ``scorer``, ``heads``, ``critic``,
    their sum as ``actor`` (the first four) and ``total``.

    Three conventions, stated because the number is meaningless without
    them.

    *Two FLOPs per multiply-accumulate.* A ``[n, i] @ [i, o]`` matmul is
    ``2 * n * i * o``; a bias adds ``n * o``.

    *``n_candidates`` and ``history_len`` are tensor extents, not valid
    counts.* Masking saves no arithmetic on a dense padded batch: if the
    forward runs at 128 history slots, pass 128, even when the longest
    row holds 99. Passing the real length answers the different question
    of what the work would be with perfect packing.

    *Causal attention is counted over the lower triangle* --
    ``L(L+1)/2`` query-key pairs, what a causal-aware kernel actually
    does. Pass ``causal_discount=False`` for the dense ``L * L`` count,
    which is what ``torch.utils.flop_counter`` reports and what a math
    fallback would execute.

    ``matmul_only=True`` drops biases, LayerNorm, GELU and softmax,
    leaving only what a matmul-level counter sees.

    ``cfg.ffn`` and ``cfg.critic_kind`` are honoured: a SwiGLU
    feed-forward is two input projections, a SiLU and a product where
    GELU had one projection and a GELU, and ``CardCritic`` is counted over
    its ``2 + 54 + history_len`` tokens.
    """
    d = cfg.d_model
    ff = cfg.d_ff
    heads = cfg.n_heads
    n = n_candidates
    lh = history_len
    lmem = lh + 1  # + the learned sink token
    tok = NUM_QUERY_TOKENS

    def lin(rows: int, d_in: int, d_out: int, bias: bool = True) -> int:
        f = rows * 2 * d_in * d_out
        if bias and not matmul_only:
            f += rows * d_out
        return f

    def elem(count: int, per: int = 1) -> int:
        """Elementwise work: adds, gates, scalings."""
        return 0 if matmul_only else count * per

    def norm(rows: int, width: int) -> int:
        return elem(rows * width, FLOPS_PER_LAYERNORM_ELEM)

    def gelu(count: int) -> int:
        return elem(count, FLOPS_PER_GELU)

    swiglu = cfg.ffn == "swiglu"

    def hidden(rows: int, d_in: int, width: int, bias: bool = True) -> int:
        """The hidden layer of a feed-forward or head, activation included."""
        if swiglu:
            # gate and up projections, SiLU on the gate, their product
            return (2 * lin(rows, d_in, width, bias) + elem(rows * width, FLOPS_PER_SILU)
                    + elem(rows * width))
        return lin(rows, d_in, width, bias) + gelu(rows * width)

    def attn(lq: int, lk: int, width: int, nh: int, causal: bool = False) -> int:
        pairs = lq * (lq + 1) // 2 if (causal and causal_discount) else lq * lk
        # Q@K^T and A@V are each 2 FLOPs per (pair, head, head-dim).
        f = 2 * pairs * width + 2 * pairs * width
        # The scale and the softmax run on [pairs, heads] scores.
        f += elem(pairs * nh)
        f += elem(pairs * nh, FLOPS_PER_SOFTMAX_ELEM)
        return f

    def sa_ffn_block(rows: int, width: int, nh: int, width_ff: int, causal: bool,
                     keys: int) -> int:
        f = norm(rows, width)
        f += lin(rows, width, 3 * width)
        f += attn(rows, keys, width, nh, causal)
        f += lin(rows, width, width)
        f += elem(rows * width)  # residual add
        f += norm(rows, width)
        f += hidden(rows, width, width_ff)
        f += lin(rows, width_ff, width)
        f += elem(rows * width)  # residual add
        return f

    # -- history encoder ---------------------------------------------------
    hist = lin(lh, HISTORY_DIM, d)
    hist += elem(lh * d)  # + positional
    hist += elem(lh * d)  # * keep gate
    for _ in range(cfg.n_layers_history):
        hist += sa_ffn_block(lh, d, heads, ff, causal=True, keys=lh)
        hist += elem(lh * d)  # * keep gate
    hist += norm(lh, d)
    hist += elem(lh * d)  # * keep gate
    hist *= batch

    # -- query block -------------------------------------------------------
    query = lin(1, CONTEXT_DIM, d)  # context token
    query += lin(1, NUM_TYPES, d)  # unseen token
    query += lin(1, NUM_TYPES, d)  # the seat's own buried kitty
    query += lin(NUM_REL_SEATS, 2 * NUM_TYPES, d)  # four seat tokens
    query += elem(NUM_REL_SEATS * d)  # + seat embedding
    query += lin(NUM_TYPES, D_CARD, d)  # 54 hand tokens
    query += elem(NUM_TYPES * d)  # + card embedding
    query += elem(tok * d)  # * held gate
    query += norm(lmem, d)  # LayerNorm over sink + history, once
    for _ in range(cfg.n_layers_query):
        # self-attention over the query tokens
        query += norm(tok, d)
        query += lin(tok, d, 3 * d)
        query += attn(tok, tok, d, heads)
        query += lin(tok, d, d)
        query += elem(tok * d)
        # cross-attention to the history memory
        query += norm(tok, d)
        query += lin(tok, d, d)  # q
        query += lin(lmem, d, 2 * d)  # k, v over the memory
        query += attn(tok, lmem, d, heads)
        query += lin(tok, d, d)  # out
        query += elem(tok * d)
        # feed-forward
        query += norm(tok, d)
        query += hidden(tok, d, ff)
        query += lin(tok, ff, d)
        query += elem(tok * d)
        query += elem(tok * d)  # * held gate
    query += norm(1, d)  # out_norm, token 0 only
    query *= batch

    # -- candidate scorer --------------------------------------------------
    scorer = lin(NUM_TYPES, D_CARD, d, bias=False)  # card_proj basis
    scorer += 2 * n * NUM_TYPES * d  # counts @ basis
    scorer += 2 * NUM_TYPES * D_CARD * NUM_CARD_SCALARS  # cards @ scalar basis
    scorer += 2 * n * NUM_TYPES * NUM_CARD_SCALARS  # counts @ per-card scalars
    scorer += elem(n * 12)  # sums, clamps and comparisons for 6 scalars
    scorer += hidden(n, NUM_CAND_SCALARS, cfg.scalar_d)
    scorer += lin(n, cfg.scalar_d, d)
    scorer += elem(n * d)  # embedding + scalar term
    scorer += norm(n, d)
    scorer += lin(1, d, d)  # score_q on the summary
    scorer += 2 * n * d  # bilinear dot product
    scorer += elem(n)  # * scale
    scorer += lin(n, d, 1)  # candidate-only bias term
    scorer += elem(n)  # + that term
    scorer += elem(n)  # masked overwrite
    scorer += elem(n, FLOPS_PER_SOFTMAX_ELEM)  # log_softmax
    scorer *= batch

    # -- auxiliary heads ---------------------------------------------------
    hd = cfg.head_d
    bd = cfg.belief_d
    aux = hidden(1, d, hd) + lin(1, hd, 1)  # value
    aux += hidden(1, d, hd) + lin(1, hd, NUM_OUTCOMES)  # outcome
    pairs = 2 if swiglu else 1  # SwiGLU factors a gate pair beside W
    aux += pairs * lin(1, d, bd)  # W_a @ h, once
    aux += pairs * lin(NUM_TYPES, D_CARD, bd, bias=False)  # W_b @ cards, once
    aux += pairs * elem(NUM_TYPES * bd)  # broadcast add
    if swiglu:
        aux += elem(NUM_TYPES * bd, FLOPS_PER_SILU) + elem(NUM_TYPES * bd)
    else:
        aux += gelu(NUM_TYPES * bd)
    aux += lin(NUM_TYPES, bd, NUM_BELIEF_LOCATIONS)
    aux += elem(NUM_TYPES * NUM_BELIEF_LOCATIONS, FLOPS_PER_SOFTMAX_ELEM)
    aux *= batch

    # -- critic ------------------------------------------------------------
    cd = cfg.critic_d
    cff = cfg.critic_d_ff
    ch = cfg.critic_heads
    if cfg.critic_kind == "none":
        crit = 0
    elif cfg.critic_kind == "cards":
        crit = _card_critic_flops(cfg, lh, lin, elem, norm, hidden, sa_ffn_block) * batch
    else:
        lc = lh + 1  # + the CLS token
        crit = lin(lh, d, cd)
        crit += elem(lh * cd)  # + positional
        crit += elem(lh * cd)  # * keep gate
        for _ in range(cfg.critic_layers):
            crit += sa_ffn_block(lc, cd, ch, cff, causal=False, keys=lc)
            crit += elem(lc * cd)  # * keep gate
        crit += norm(1, cd)  # pooled CLS
        crit += lin(1, NUM_PRIVILEGED_ROWS * NUM_TYPES, 2 * cd)
        crit += lin(1, CONTEXT_DIM, 2 * cd)  # context_proj
        crit += elem(2 * cd)  # added into the first layer
        crit += gelu(2 * cd)
        crit += lin(1, 2 * cd, cd)
        crit += gelu(cd)
        crit += lin(1, 2 * cd, cd)
        crit += gelu(cd)
        crit += lin(1, cd, 1)
        if cfg.critic_kind == "xattn":
            crit += _cross_branch_flops(cfg, lin, elem, norm, hidden, attn)
        crit *= batch
        if cfg.critic_kind == "blend":
            crit += _card_critic_flops(
                blend_card_config(cfg), lh, lin, elem, norm, hidden, sa_ffn_block) * batch

    actor = hist + query + scorer + aux
    return {
        "history": hist,
        "query": query,
        "scorer": scorer,
        "heads": aux,
        "actor": actor,
        "critic": crit,
        "total": actor + crit,
    }


def _card_critic_flops(cfg, lh, lin, elem, norm, hidden, sa_ffn_block) -> int:
    """One row of ``CardCritic``, with ``analytic_flops``'s helpers."""
    cd = cfg.critic_d
    seq = 2 + NUM_TYPES + lh  # CLS, context, card types, history
    f = elem(NUM_TYPES * (NUM_PRIVILEGED_ROWS + NUM_REL_SEATS))  # counts / copies
    f += lin(NUM_TYPES, CARD_CRITIC_IN, cd)  # card tokens
    f += elem(NUM_TYPES * cd)  # + card-type embedding
    f += lin(1, CONTEXT_DIM, cd)  # context token
    if lh > 0:
        f += lin(lh, cfg.d_model, cd)  # history tokens
        f += elem(lh * cd)  # + positional
        f += elem(lh * cd)  # * keep gate
    for _ in range(cfg.critic_layers):
        f += sa_ffn_block(seq, cd, cfg.critic_heads, cfg.critic_d_ff, causal=False, keys=seq)
        f += elem(seq * cd)  # * keep gate
    f += norm(1, cd)  # the CLS token
    f += hidden(1, cd, cd) + lin(1, cd, 1)  # head
    return f


def _cross_branch_flops(cfg, lin, elem, norm, hidden, attn) -> int:
    """One row of ``CardBranch``, with ``analytic_flops``'s helpers."""
    cd = cfg.critic_d
    f = elem(NUM_TYPES * (NUM_PRIVILEGED_ROWS + NUM_REL_SEATS))  # counts / copies
    f += lin(NUM_TYPES, CARD_CRITIC_IN, cd)  # card tokens
    f += elem(NUM_TYPES * cd)  # + card-type embedding
    f += norm(NUM_TYPES, cd)  # the keys' LayerNorm, once
    f += lin(1, 2 * cd, cd)  # the query
    for _ in range(cfg.critic_cross_layers):
        f += norm(1, cd)
        f += lin(1, cd, cd)  # q
        f += lin(NUM_TYPES, cd, 2 * cd)  # k, v over the card tokens
        f += attn(1, NUM_TYPES, cd, cfg.critic_heads)
        f += lin(1, cd, cd)  # out
        f += elem(cd)  # residual add
        f += norm(1, cd)
        f += hidden(1, cd, cfg.critic_d_ff)
        f += lin(1, cfg.critic_d_ff, cd)
        f += elem(cd)  # residual add
    f += norm(1, cd)
    f += lin(1, cd, 2 * cd)  # out, zero at initialisation
    f += elem(2 * cd)  # added into the hidden vector
    return f


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        p.numel()
        for p in module.parameters()
        if p.requires_grad or not trainable_only
    )


__all__ = [
    "ActorCritic",
    "ActorOutput",
    "AuxHeads",
    "BlendCritic",
    "CandidateScorer",
    "CardBranch",
    "CardCritic",
    "Critic",
    "CrossCritic",
    "card_branch",
    "relative_seat_agents",
    "shared_critic",
    "history_bucket",
    "static_shapes",
    "HistoryEncoder",
    "MASK_LOGIT",
    "ModelConfig",
    "NUM_BELIEF_LOCATIONS",
    "NUM_OUTCOMES",
    "NUM_QUERY_TOKENS",
    "ObsBatch",
    "QueryEncoder",
    "TractorNet",
    "analytic_flops",
    "batch_observations",
    "batch_privileged",
    "count_parameters",
    "dummy_batch",
    "privileged_view",
]
