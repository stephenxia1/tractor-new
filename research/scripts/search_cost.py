"""What a search label costs at each lookahead depth (2026-11-25).

The followers label on CPUs, one single-threaded process per core
(``train/labels.py``): each plays hands from training starts with the
policy and, wherever search acts, runs ``eval/search.py`` and keeps the
position. This times exactly that -- ``distill.generate`` on ``--hands``
starts from the checkpoint's own pre-play -- at one ``--extra-tricks``
depth, single-threaded unless ``--device cuda``, and prints seconds per
searched decision (a label) and per hand. Run one process per depth on
the same ``--seed`` (the same starts; the hands diverge once search has
drawn its first worlds) and compare.

    python scripts/search_cost.py --checkpoint step_0006000.pt --extra-tricks 1 \\
        --hands 32 --out cost-x1.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--extra-tricks", type=int, required=True)
    p.add_argument("--hands", type=int, default=32)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--confident", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="")
    a = p.parse_args()

    import torch

    if a.device == "cpu":
        # As a follower's worker runs (labels._single_thread).
        torch.set_num_threads(1)
        os.environ.setdefault("OMP_NUM_THREADS", "1")

    from tractor.eval.search import SearchConfig
    from tractor.nn.features import Cache
    from tractor.train import starts as S
    from tractor.train.distill import generate
    from tractor.train.labels import load_agent

    dev = torch.device(a.device)
    net, declare_net, bury_net, cfg, step = load_agent(a.checkpoint, dev)
    cache = Cache()
    t0 = time.perf_counter()
    starts, _rows, _st = S.make_starts(
        np.random.default_rng(a.seed), a.hands, net, declare_net, dev,
        pre=S.PrePlayConfig(random_burial_frac=0.0, burial="policy"), cache=cache,
        bury_net=bury_net)
    t_starts = time.perf_counter() - t0
    search = SearchConfig(worlds=a.worlds, top_k=a.top_k, confident=a.confident,
                          extra_tricks=a.extra_tricks)
    t1 = time.perf_counter()
    rows, stats = generate(net, starts, search, np.random.default_rng(a.seed + 1), dev, cfg,
                           cache)
    seconds = time.perf_counter() - t1
    searched = float(stats["searched"])
    out = {
        "checkpoint": a.checkpoint, "step": step, "device": a.device, "seed": a.seed,
        "hands": a.hands, "search": search.as_dict(), "starts_s": t_starts,
        "seconds": seconds, "rows": len(rows), **{k: float(v) for k, v in stats.items()},
        "s_per_label": seconds / max(searched, 1.0), "s_per_hand": seconds / a.hands,
    }
    print(json.dumps(out), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
