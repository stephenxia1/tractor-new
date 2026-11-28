"""Declaration and burial trained on, with play frozen: is gain left? (2026-11-25)

Within a run's pre-play phase the play network is frozen, so both
pre-play targets hold still: a declaration's return is the frozen
critic's value of the seat's play start, a burial's the start played out
by the frozen play policy (``--bury-reward playout``). This continues
that phase alone from a checkpoint -- the learners rebuilt from its own
``TrainConfig``, optimiser state and all -- for ``--steps`` steps, and at
each ``--measure`` step plays the policies so far against the
checkpoint's own, head to head on the same deals:

* both teams' declarations and burials greedy, as evaluation plays them;
* each deal twice, the teams swapped (``make_starts`` deals every hand
  before any decision, so one seed is one set of deals);
* the new side's gain, per deal, by the critic at play start (the
  declarations' target) and, on the first ``--playout-hands`` deals, by
  the starts played to the end (the burials' target, and the real one).

Points are the critic's units x 400, a team's point margin. The row at
step 0 plays the checkpoint against itself: what remains is the critic
valuing the two sides of one position differently, the measurement's
own offset. ``--against`` adds rows for other checkpoints' pre-play
policies against this one's, under this one's critic -- what the
schedule's last blocks gained. ``--save-at`` writes the checkpoint with
the pre-play policies of that step in place, for the standard eval
(the play network is the checkpoint's, untouched).

    python scripts/preplay_more.py --checkpoint step_0006000.pt --steps 600 \\
        --measure 25,50,100,200,400,600 --against step_5000.pt --workers 16 \\
        --out preplay.jsonl --save-at 200,600 --save-prefix more
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

Z95 = 1.959963984540054
POINTS = 400.0  # the critic's units are a team's margin over 2 * 100 * decks


def _ints(spec: str) -> list[int]:
    return sorted({int(x) for x in spec.split(",") if x.strip()})


def build(blob: dict, device: torch.device):
    """The checkpoint's play network and its pre-play learners, as
    ``train.loop.train`` builds them on a resume."""
    from tractor.nn.arch import check_saved
    from tractor.nn.bury_net import BuryNet, BuryNetConfig
    from tractor.nn.declare import DeclareConfig, DeclareNet
    from tractor.nn.model import ActorCritic, ModelConfig, load_model
    from tractor.sim.bury import BuryConfig
    from tractor.train.bury_loop import BuryLearner, BuryTrainConfig
    from tractor.train.declare_loop import DeclareLearner, DeclareTrainConfig
    from tractor.train.starts import PrePlayConfig

    c = blob["config"]
    if not c.get("bury_policy") or blob.get("bury") is None or blob.get("declare") is None:
        raise ValueError("the checkpoint must carry a declaration and a burial policy")
    model_cfg = ModelConfig(**blob["model_config"])
    net = ActorCritic(model_cfg)
    load_model(net, blob["model"])
    net.to(device).eval()

    bury_net = BuryNet(BuryNetConfig(**c["bury_model"])).to(device)
    check_saved("burial", blob["bury"], bury_net.cfg)
    bury_learner = BuryLearner(bury_net, BuryTrainConfig(**c["bury_train"]), device=device)
    bury_net.load_state_dict(blob["bury"]["model"])
    bury_learner.opt.load_state_dict(blob["bury"]["optimizer"])
    bury_learner.set_lr()

    bury_cfg = BuryConfig(rounds=c["bury_rounds"], consider=c["bury_consider"],
                          evaluator=c["bury_evaluator"], worlds=c["bury_worlds"])
    declare_cfg = DeclareTrainConfig(**{
        **c["declare"], "pre": PrePlayConfig(random_burial_frac=0.0, bury=bury_cfg, burial="policy"),
    })
    declare_net = DeclareNet(DeclareConfig(**c["declare_model"])).to(device)
    check_saved("declaration", blob["declare"], declare_net.cfg)
    learner = DeclareLearner(declare_net, declare_cfg, device, bury=bury_learner)
    declare_net.load_state_dict(blob["declare"]["model"])
    learner.opt.load_state_dict(blob["declare"]["optimizer"])
    declare_net.eval()
    bury_net.eval()
    return net, model_cfg, learner, bury_cfg


def _frozen(learner) -> tuple:
    return copy.deepcopy(learner.net).eval(), copy.deepcopy(learner.bury.net).eval()


def _ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    return float(x.mean() * POINTS), float(Z95 * x.std(ddof=1) / np.sqrt(len(x)) * POINTS)


def head_to_head(net, new: tuple, old: tuple, hands: int, playout_hands: int, seed: int,
                 device, bury_cfg) -> dict:
    """``new`` (declaration net, burial net) against ``old`` on ``hands``
    deals, both ways round. -> the new side's mean gain and 95% interval,
    by the critic and by play-out, in points."""
    from tractor.nn.features import Cache
    from tractor.train.starts import PrePlayConfig, critic_values, make_starts, playout_values

    pre = PrePlayConfig(random_burial_frac=0.0, bury=bury_cfg, burial="policy",
                        greedy_declare=True, greedy_bury=True)
    crit = np.zeros(hands)
    play = np.zeros(min(playout_hands, hands))
    trump_same = 0.0
    trumps = []
    for swap in (0, 1):
        # Agent 1 is the new side: seats 1 and 3, then 0 and 2.
        row = np.array([0, 1, 0, 1]) if swap == 0 else np.array([1, 0, 1, 0])
        mine = np.nonzero(row == 1)[0]
        agents = np.tile(row, (hands, 1))
        starts, _rows, _st = make_starts(
            np.random.default_rng(seed), hands, net, [old[0], new[0]], device, pre=pre,
            cache=Cache(), bury_net=[old[1], new[1]], agents=agents)
        v = critic_values(net, starts, device)
        crit += v[:, mine].mean(axis=1) / 2
        trumps.append(np.array([s.trump_suit for s in starts]))
        if len(play):
            part = starts[: len(play)]
            margin = playout_values(net, part, device, rng=np.random.default_rng(seed + 1 + swap))
            landlord = np.array([s.landlord for s in part])
            play += np.where(np.isin(landlord, mine), margin, -margin) / 2
    trump_same = float((trumps[0] == trumps[1]).mean())
    c_mean, c_ci = _ci(crit)
    p_mean, p_ci = _ci(play)
    return {"hands": hands, "critic_pts": c_mean, "critic_ci": c_ci,
            "playout_hands": len(play), "playout_pts": p_mean, "playout_ci": p_ci,
            "same_trump_both_ways": trump_same}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--measure", default="25,50,100,200,400,600")
    p.add_argument("--hands", type=int, default=8192)
    p.add_argument("--playout-hands", type=int, default=2048)
    p.add_argument("--against", default="", help="comma-separated checkpoints")
    p.add_argument("--save-at", default="")
    p.add_argument("--save-prefix", default="")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    from tractor.train.parallel import RolloutPool
    from tractor.train.starts import set_playout_pool

    device = torch.device(a.device)
    blob = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    net, model_cfg, learner, bury_cfg = build(blob, device)
    measure, save_at = set(_ints(a.measure)), set(_ints(a.save_at))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def write(row: dict) -> None:
        row = {"checkpoint": a.checkpoint, **row}
        print(json.dumps(row), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")

    # Burial play-outs on rollout workers, as the run plays them.
    pool = (RolloutPool(cfg=model_cfg, workers=a.workers, hands_per_round=1024)
            if a.workers > 1 else None)
    set_playout_pool(pool)
    try:
        origin = _frozen(learner)
        t0 = time.perf_counter()
        write({"step": 0, "label": "itself", **head_to_head(
            net, origin, origin, a.hands, a.playout_hands, a.seed, device, bury_cfg)})
        for path in [s for s in a.against.split(",") if s.strip()]:
            from tractor.nn.arch import bury_net_from, declare_net_from

            other = torch.load(path, map_location="cpu", weights_only=False)
            theirs = (declare_net_from(other["declare"]).to(device).eval(),
                      bury_net_from(other["bury"]).to(device).eval())
            write({"step": 0, "label": f"{Path(path).stem} v. this", **head_to_head(
                net, theirs, origin, a.hands, a.playout_hands, a.seed, device, bury_cfg)})
        print(f"baseline rows in {time.perf_counter() - t0:.0f}s", flush=True)

        rng = np.random.default_rng(a.seed + 7)
        for k in range(1, a.steps + 1):
            t = time.perf_counter()
            st = learner.step(net, rng)
            if k % 10 == 0 or k in measure:
                print(f"[pre-play {k}/{a.steps}] {time.perf_counter() - t:5.1f}s"
                      f"  declare ret {st.get('declare/return_mean', 0.0):+.3f}"
                      f" ent {st.get('declare/entropy', 0.0):.3f}"
                      f" clip {st.get('declare/clip_frac', 0.0):.3f}"
                      f"  bury ret {st.get('bury/return_mean', 0.0):+.3f}"
                      f" ent {st.get('bury/entropy', 0.0):.3f}", flush=True)
            if k in measure:
                write({"step": k, "label": "trained on", **head_to_head(
                    net, _frozen(learner), origin, a.hands, a.playout_hands, a.seed, device,
                    bury_cfg)})
            if k in save_at:
                saved = dict(blob)
                saved["declare"] = {**blob["declare"], "model": learner.net.state_dict(),
                                    "optimizer": learner.opt.state_dict()}
                saved["bury"] = {**blob["bury"], "model": learner.bury.net.state_dict(),
                                 "optimizer": learner.bury.opt.state_dict()}
                path = Path(f"{a.save_prefix or out.with_suffix('')}-{k}.pt")
                torch.save(saved, path)
                print(f"saved {path}", flush=True)
    finally:
        if pool is not None:
            pool.close()
        set_playout_pool(None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
