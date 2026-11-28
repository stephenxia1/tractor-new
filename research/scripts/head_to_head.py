"""Checkpoints against each other on duplicate deals (2026-11-25).

The clean lineage stopped gaining against the fair bots from about step
4000. That is either a plateau in strength or the bots no longer telling
the checkpoints apart. Here each pair plays the same deals both ways
round (``eval/duplicate.py``), greedily, from generated starts -- random
declaration and burial, as ``--pre-play random`` -- so it measures card
play alone. X's edge is clustered by deal, the duplicate harness's unit.

    python scripts/head_to_head.py --deals 1000 --procs 8 --out h2h.json \\
        --pair zero2-3000.pt zero2-lr1e4-4000.pt --pair ...

Labels are taken from the file names unless given as LABEL=PATH.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

Z95 = 1.959963984540054
_NETS: dict = {}


def _spec(s: str) -> tuple[str, str]:
    label, sep, path = s.partition("=")
    return (label, path) if sep else (Path(s).stem, s)


def _policy(path: str, device: str):
    from tractor.cluster import _load_net
    from tractor.train.evaluate import net_policy

    if path not in _NETS:
        net, cfg = _load_net(path, device)
        net.eval()
        _NETS[path] = net_policy(net, device, cfg, greedy=True)
    return _NETS[path]


def _work(job: tuple) -> list[tuple]:
    """Deals ``indices`` of one pair, in a worker: per deal X's paired
    level and point scores, wins and sides."""
    import torch

    from tractor.eval.duplicate import play_deal

    x_path, y_path, seed, indices, device = job
    torch.set_num_threads(1)
    x, y = _policy(x_path, device), _policy(y_path, device)
    out = []
    for i in indices:
        d = play_deal(x, y, seed, int(i))
        out.append((d.index, d.score, d.point_score, d.wins, d.attacked, d.decisions))
    return out


def _interval(v: np.ndarray) -> tuple[float, float]:
    return float(v.mean()), float(Z95 * v.std(ddof=1) / np.sqrt(len(v)))


def summarise(rows: list[tuple]) -> dict:
    rows = sorted(rows)
    levels = np.array([r[1] for r in rows])
    points = np.array([r[2] for r in rows])
    wins = np.array([r[3] for r in rows], dtype=bool)  # [deals, 2]
    attacked = np.array([r[4] for r in rows], dtype=bool)
    # A deal's two hands are a matched pair: its win score is their mean.
    win_by_deal = wins.mean(axis=1)
    out = {"deals": len(rows), "decisions": int(sum(r[5] for r in rows))}
    for name, v in (("win", win_by_deal), ("levels", levels), ("points", points)):
        m, h = _interval(v)
        out[name], out[name + "_ci95"] = m, h
    out["win_attacking"] = float(wins[attacked].mean())
    out["win_defending"] = float(wins[~attacked].mean())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("X", "Y"))
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    import torch.multiprocessing as mp

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    chunks = np.array_split(np.arange(a.deals), max(1, a.procs * 4))
    results = []
    with mp.get_context("spawn").Pool(a.procs) as pool:
        for xs, ys in a.pair:
            (xl, xp), (yl, yp) = _spec(xs), _spec(ys)
            t0 = time.perf_counter()
            jobs = [(xp, yp, a.seed, c.tolist(), device) for c in chunks if len(c)]
            rows = [r for part in pool.map(_work, jobs) for r in part]
            s = summarise(rows)
            s.update(x=xl, y=yl, x_path=xp, y_path=yp, seed=a.seed,
                     seconds=time.perf_counter() - t0)
            results.append(s)
            print(f"{xl} vs {yl}: {xl} wins {s['win']:.3f} +/- {s['win_ci95']:.3f}  "
                  f"levels {s['levels']:+.3f} +/- {s['levels_ci95']:.3f}  "
                  f"points {s['points']:+.2f} +/- {s['points_ci95']:.2f}  "
                  f"(attacking {s['win_attacking']:.3f}, defending {s['win_defending']:.3f}; "
                  f"{s['deals']} deals, {s['seconds']:.0f}s)", flush=True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
