"""How often two checkpoints choose the same move (2026-11-25).

``head_to_head.py`` found steps 3000 to 6000 of the clean lineage equally
strong at card play. Equal strength is either a policy that stopped
moving or one that kept moving without getting better -- drifting, or
cycling between strategies, where past opponents in training are the
usual remedy. This tells them apart: play deals greedily with the first
checkpoint of each pair and, at every decision with a choice, ask both
networks for their move.

    python scripts/move_agreement.py --deals 300 --pair a.pt b.pt ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def agreement(x_path: str, y_path: str, deals: int, seed: int, device: str) -> dict:
    from tractor.cluster import _load_net
    from tractor.eval.duplicate import _rng
    from tractor.gen.episode import generate
    from tractor.train.evaluate import net_policy

    nets = []
    for path in (x_path, y_path):
        net, cfg = _load_net(path, device)
        net.eval()
        nets.append(net_policy(net, device, cfg, greedy=True)(np.random.default_rng(0)))
    x, y = nets
    same = choices = 0
    by_trick = np.zeros((2, 26))
    for i in range(deals):
        state, _info = generate(_rng(seed, i, 0))
        while not state.done:
            seat = int(state.to_act)
            mx = x(state, seat)
            if len(state.legal_moves(cap=128).moves) > 1:
                agree = bool(np.array_equal(mx, y(state, seat)))
                same += agree
                choices += 1
                t = min(len(state.tricks), 25)
                by_trick[0, t] += agree
                by_trick[1, t] += 1
            state.step(mx)
    with np.errstate(invalid="ignore"):
        per_trick = (by_trick[0] / by_trick[1]).tolist()
    return {"agree": same / max(choices, 1), "choices": choices, "per_trick": per_trick}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("X", "Y"))
    ap.add_argument("--deals", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    for xp, yp in a.pair:
        r = agreement(xp, yp, a.deals, a.seed, device)
        r.update(x=xp, y=yp)
        out.append(r)
        print(f"{Path(xp).name} vs {Path(yp).name}: same move on {r['agree']:.3f} of "
              f"{r['choices']} decisions with a choice", flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
