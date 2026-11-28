"""Named architectures, and rebuilding the pre-play networks a checkpoint holds.

``v5`` is what every run through v5-bury trained: GELU everywhere, the
flat critic, the 2 x 256 declaration MLP and the 2-layer, width-128
burial transformer. Every config class defaults to it, so a checkpoint
that predates saved configs rebuilds as ``v5``.

``v6`` is the widened set, chosen by the user on 2026-09-28:

* SwiGLU in place of every GELU (and the burial encoder's ReLU), at the
  same hidden widths, so each feed-forward holds half as many parameters
  again: actor 10.68M -> 13.27M;
* the critic reads the deal as card tokens (``model.CardCritic``): width
  128, 4 layers, 2 heads, feed-forward 512; 0.48M -> 1.17M. Width 256
  (4.51M) was the first choice; the user asked for less, and the width
  bake-off found 128 as good (held-out explained variance 0.383 against
  0.363 at 256, both far above the flat critic's 0.161);
* a population's shared critic runs the raw history through a causal
  encoder of its own, 384 wide and 3 layers deep, trained with it
  (2026-09-29): held-out explained variance 0.304 -> 0.367 in the
  bake-off; 1.13M -> 8.34M;
* declaration: a residual MLP, 3 blocks of width 512; 0.27M -> 5.0M;
* burial: 4 layers of width 256, value head 512; 0.42M -> 3.6M.

The play network's config has always been saved with a checkpoint
(``model_config``). The declaration and burial configs are saved beside
their weights from v6 on, as ``declare["config"]`` and ``bury["config"]``.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .bury_net import BuryNet, BuryNetConfig
from .declare import DeclareConfig, DeclareNet

__all__ = ["ARCHES", "saved_config", "declare_net_from", "bury_net_from", "check_saved"]

ARCHES: dict[str, dict[str, dict[str, Any]]] = {
    "v5": {"model": {}, "declare_model": {}, "bury_model": {}},
    # v5's actor, declaration and burial networks with the card critic at
    # v6's size, in GELU since ``ffn`` is the actor's and the critic's alike
    # (2026-11-25). On zero2-c1e4 step 5000's play the GELU card critic
    # generalised as well as the SwiGLU one (README, "The critic, again").
    "v5-cards": {
        "model": {
            "critic_kind": "cards",
            "critic_d": 128,
            "critic_layers": 4,
            "critic_heads": 2,
            "critic_d_ff": 512,
        },
        "declare_model": {},
        "bury_model": {},
    },
    # v5 with the card critic above beside its flat one, valued as their
    # mean (``model.BlendCritic``, 2026-11-25): on step 5000's play the mean
    # explained 0.51 of held-out returns, either critic alone 0.47-0.49.
    # Resumed from a v5 checkpoint, the flat critic is kept as trained.
    "v5-blend": {"model": {"critic_kind": "blend"}, "declare_model": {}, "bury_model": {}},
    # v5 with a card cross-attention branch inside its flat critic
    # (``model.CrossCritic``, 2026-11-25, the user's design): the critic's
    # hidden vector queries the card tokens in two layers (one in
    # "v5-xattn1"), the answer added back through a zero-initialised
    # projection before the one value head. Resumed from a v5 checkpoint it
    # starts as the flat critic exactly.
    "v5-xattn": {"model": {"critic_kind": "xattn"}, "declare_model": {}, "bury_model": {}},
    "v5-xattn1": {"model": {"critic_kind": "xattn", "critic_cross_layers": 1},
                  "declare_model": {}, "bury_model": {}},
    "v6": {
        "model": {
            "ffn": "swiglu",
            "critic_kind": "cards",
            "critic_d": 128,
            "critic_layers": 4,
            "critic_heads": 2,
            "critic_d_ff": 512,
            # The shared critic's own history encoder (2026-09-29, the
            # user's call after the bake-off): the actor's width and depth.
            "critic_history_d": 384,
            "critic_history_layers": 3,
        },
        "declare_model": {"width": 512, "depth": 3, "residual": True, "ffn": "swiglu"},
        "bury_model": {"d": 256, "layers": 4, "heads": 4, "value_width": 512, "ffn": "swiglu"},
    },
    # The "Large" set the user chose on 2026-11-19 for E7's cold start
    # (research/E7.md), with SwiGLU: the play network 512 wide with a
    # 6-layer history encoder, the card critic 384 x 6, the declaration
    # network a residual 4 x 1024, the burial network 384 x 6. The action
    # space is chosen apart (``--action-space cards``).
    "v7": {
        "model": {
            "d_model": 512,
            "n_heads": 8,
            "n_layers_history": 6,
            "n_layers_query": 3,
            "d_ff": 1536,
            "ffn": "swiglu",
            "head_d": 256,
            "belief_d": 256,
            "critic_kind": "cards",
            "critic_d": 384,
            "critic_layers": 6,
            "critic_heads": 6,
            "critic_d_ff": 1536,
        },
        "declare_model": {"width": 1024, "depth": 4, "residual": True, "ffn": "swiglu"},
        "bury_model": {"d": 384, "layers": 6, "heads": 6, "value_width": 768, "ffn": "swiglu"},
    },
}


def saved_config(part: dict | None) -> dict:
    """A checkpoint part's saved network config; ``{}`` (the v5 network)
    for one saved before configs were."""
    return {} if part is None else dict(part.get("config") or {})


def declare_net_from(part: dict) -> DeclareNet:
    """The declaration network a checkpoint's ``declare`` part holds."""
    net = DeclareNet(DeclareConfig(**saved_config(part)))
    net.load_state_dict(part["model"])
    return net


def bury_net_from(part: dict) -> BuryNet:
    """The burial network a checkpoint's ``bury`` part holds."""
    net = BuryNet(BuryNetConfig(**saved_config(part)))
    net.load_state_dict(part["model"])
    return net


def check_saved(name: str, part: dict | None, built: Any) -> None:
    """Refuse to resume a ``name`` network into a different architecture.

    ``built`` is the config the run constructed. Without this a mismatch
    surfaces as a wall of missing and unexpected keys, or -- where the
    shapes happen to agree -- not at all.
    """
    if part is None:
        return
    saved = type(built)(**saved_config(part))
    if saved != built:
        raise ValueError(
            f"the checkpoint's {name} network is {asdict(saved)}, "
            f"but this run builds {asdict(built)}"
        )
