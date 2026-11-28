"""Does the belief head know where the unseen cards are? (2026-11-25)

At card-play decisions of self-play hands, every card the seat to act
cannot see sits in one of the three other hands, or in the kitty
(unless the seat is the landlord, who buried it). Forecasts of where,
each from what that seat can see:

* ``room``: each card's share of the room left in the places public
  play allows it (no seat out of its suit, no full hand) -- the
  uniform sampler's first-step odds;
* ``uniform``: the search's sampler (``eval.search.sample_world``),
  its marginals over ``--worlds`` sampled worlds;
* ``belief``: the policy's belief head (``ActorOutput.belief_log_probs``;
  slots in ``nn.model``: the next seat, the partner, the seat before,
  the kitty, the table), restricted to the same allowed places and
  renormalised; ``belief@f`` mixes the room share back in at ``f``;
* ``tilted``: the sampler with the belief prior
  (``SearchConfig.world_prior="belief"``), its marginals likewise.

Per unseen card copy: the log-probability the forecast gives its true
place, and whether the forecast's top place is it. Overall, by trick
(early 0-4, mid 5-11, late 12+) and by the seat's role.

    python scripts/belief_check.py --checkpoint step_0006000.pt --hands 200 \\
        --frac 0.25 --worlds 64 --out belief_check.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch

EPS = 1e-3  # sampled marginals get this much of the room share, so no log 0


def _places(state, seat):
    from tractor.eval.search import known_voids
    from tractor.sim.state import NUM_SEATS

    others = [s for s in range(NUM_SEATS) if s != seat]
    knows = seat == state.landlord
    sizes = [int(state.hands[s].sum()) for s in others]
    cols = [state.hands[s] for s in others]
    if not knows:
        sizes.append(int(state.kitty.sum()))
        cols.append(state.kitty)
    truth = np.stack(cols, axis=1).astype(np.float64)  # [54, L]
    voids = known_voids(state)
    eff = state.ctx.eff
    allowed = np.ones(truth.shape, dtype=bool)
    for j, s in enumerate(others):
        allowed[:, j] = ~voids[s, eff]
    allowed &= np.asarray(sizes)[None, :] > 0
    return others, knows, np.asarray(sizes, dtype=np.float64), truth, allowed


def _norm(p, allowed):
    p = np.where(allowed, p, 0.0)
    tot = p.sum(axis=1, keepdims=True)
    return np.where(tot > 0, p / np.where(tot > 0, tot, 1.0), 0.0)


def _marginals(state, seat, others, knows, rng, worlds, belief=None):
    from tractor.eval.search import sample_world

    counts = np.zeros((54, len(others) + (0 if knows else 1)))
    for _ in range(worlds):
        w = sample_world(state, seat, rng, belief)
        for j, s in enumerate(others):
            counts[:, j] += w.hands[s]
        if not knows:
            counts[:, -1] += w.kitty
    return counts


def _score(p, truth):
    """-> (sum log p over true copies, top-1 hits, copies)."""
    n = truth.sum()
    rows = truth.sum(axis=1) > 0
    ll = float((truth[rows] * np.log(np.maximum(p[rows], 1e-12))).sum())
    top = p.argmax(axis=1)
    hits = float(truth[np.arange(54), top][rows].sum())
    return ll, hits, float(n)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--hands", type=int, default=200)
    ap.add_argument("--frac", type=float, default=0.25, help="share of decisions measured")
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--floors", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from tractor.nn.arch import bury_net_from, declare_net_from
    from tractor.nn.features import Cache
    from tractor.nn.model import ActorCritic, ModelConfig, load_model
    from tractor.train import starts as S
    from tractor.train.buffer import obs_batch_from_arrays
    from tractor.train.rollout import _InFlight, _pack

    dev = torch.device(a.device)
    blob = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    net = ActorCritic(cfg).to(dev)
    load_model(net, blob["model"])
    net.eval()
    declare_net = declare_net_from(blob["declare"]).to(dev).eval()
    bury_net = bury_net_from(blob["bury"]).to(dev).eval()
    del blob
    floors = [float(x) for x in a.floors.split(",") if x.strip()]
    rng = np.random.default_rng(a.seed)
    wrng = np.random.default_rng(a.seed + 1)
    cache = Cache()
    t0 = time.perf_counter()
    pre = S.PrePlayConfig(random_burial_frac=0.0, burial="policy")
    starts, _rows, _st = S.make_starts(rng, a.hands, net, declare_net, dev, pre=pre,
                                       cache=cache, bury_net=bury_net)
    print(f"{len(starts)} starts in {time.perf_counter() - t0:.0f}s", flush=True)

    # acc[forecast][bucket] = [ll, hits, copies, decisions]
    acc: dict = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    measured = 0
    t0 = time.perf_counter()
    for h, start in enumerate(starts):
        state = start.state()
        while not state.done:
            moves = state.legal_moves(cap=cfg.max_candidates)
            packed = _pack(_InFlight(state=state, episode=0), cache, cfg, moves=moves)
            n = int(packed.candidate_mask.sum())
            obs = obs_batch_from_arrays(
                packed.history[None], np.array([packed.history_len], dtype=np.int64),
                packed.context[None], packed.unseen[None], packed.planes[None],
                packed.cards[None], packed.candidates[None], packed.candidate_mask[None],
                device=dev,
            )
            with torch.no_grad():
                out = net.actor(obs)  # the seat's own observation; nothing privileged
            logp = torch.log_softmax(out.logits.float(), dim=-1)[0, :n].cpu().numpy()
            seat = int(state.to_act)
            if rng.random() < a.frac and int(state.unseen_from(seat).sum()) > 0:
                belief = out.belief_log_probs[0].float().exp().cpu().numpy().astype(np.float64)
                others, knows, sizes, truth, allowed = _places(state, seat)
                room = _norm(np.broadcast_to(sizes, truth.shape), allowed)
                slots = [(s - seat) % 4 - 1 for s in others] + ([] if knows else [3])
                b = _norm(belief[:, slots], allowed)
                unseen = truth.sum(axis=1, keepdims=True)
                uni = _marginals(state, seat, others, knows, wrng, a.worlds)
                tilt = _marginals(state, seat, others, knows, wrng, a.worlds, belief)
                denom = np.where(unseen > 0, a.worlds * unseen, 1.0)
                forecasts = {
                    "room": room,
                    "uniform": (1 - EPS) * uni / denom + EPS * room,
                    "belief": b,
                    **{f"belief@{f:g}": (1 - f) * b + f * room for f in floors},
                    "tilted": (1 - EPS) * tilt / denom + EPS * room,
                }
                k = len(state.tricks)
                phase = "early" if k < 5 else "mid" if k < 12 else "late"
                lord = state.landlord
                role = ("landlord" if seat == lord else
                        "partner" if seat == (lord + 2) % 4 else "attacker")
                for name, p in forecasts.items():
                    ll, hits, copies = _score(p, truth)
                    for bucket in ("all", phase, role):
                        acc[name][bucket] += (ll, hits, copies, 1.0)
                measured += 1
            p = np.exp(logp - logp.max())
            state.step(moves.moves[int(rng.choice(n, p=p / p.sum()))])
        if (h + 1) % 20 == 0:
            print(f"hand {h + 1}/{len(starts)}  {measured} decisions  "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)

    buckets = ["all", "early", "mid", "late", "landlord", "partner", "attacker"]
    table = {name: {bk: {"ll_per_card": v[0] / max(v[2], 1), "top1": v[1] / max(v[2], 1),
                         "copies": int(v[2]), "decisions": int(v[3])}
                    for bk, v in by.items()} for name, by in acc.items()}
    print("\nmean log-likelihood of the true place per unseen card (top-1 accuracy)")
    print(f"{'forecast':12s}" + "".join(f"{bk:>18s}" for bk in buckets))
    for name in table:
        cells = []
        for bk in buckets:
            c = table[name].get(bk)
            cells.append(f"{c['ll_per_card']:+8.3f} ({c['top1']:.3f})" if c else f"{'-':>18s}")
        print(f"{name:12s}" + "".join(f"{x:>18s}" for x in cells))
    print("decisions per bucket: " + ", ".join(
        f"{bk} {table['room'][bk]['decisions']}" for bk in buckets if bk in table["room"]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"checkpoint": a.checkpoint, "hands": a.hands, "frac": a.frac,
                       "worlds": a.worlds, "measured": measured, "table": table}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
