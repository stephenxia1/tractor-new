"""Where a paired eval comparison's error bar comes from, and what would shrink it.

    python scripts/eval_variance.py A1.jsonl B1.jsonl [A2.jsonl B2.jsonl ...]

Each A/B pair is two `tractor.cluster eval` files (one record per bot, on one
seed). For the fair bots it reports, per metric (points, levels, win):

* per bot: the half-width of B - A, and corr(A, B) per deal -- how much the
  pairing already cancels;
* the bots against each other: the correlation of B - A between bots on the
  same deal. Every bot on one seed replays the same deals, and a deal that
  suits B suits it against all three, so the pooled interval barely narrows
  past one bot's;
* the pooled half-width as `tab_evals.py --paired` computes it (clustered by
  deal), and what it would be with `--seed-per-bot` (each bot on deals of its
  own, so the three are independent) at 1x, 2x and 4x the deals.

The projection assumes the per-deal spread of B - A on fresh deals matches
the spread on these, which holds because the deals are i.i.d. draws; play is
deterministic given the deal (repeat measurements of one checkpoint agree on
767-770 of 770 deals), so the deal is the only source of variance left.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tab_evals import FAIR, Z, cluster_ci, deal_keys, load, seed_of  # noqa: E402


def _per_deal(r: dict, metric: str, n: int) -> list[float]:
    if metric == "points":
        return [float(x) for x in r["per_deal_points"][:n]]
    if metric == "levels":
        return [float(x) for x in r["per_deal_levels"][:n]]
    w = r["per_hand_wins"]
    return [0.5 * (w[2 * i] + w[2 * i + 1]) for i in range(n)]


def _mean(x: list[float]) -> float:
    return sum(x) / len(x)


def _var(x: list[float]) -> float:
    m = _mean(x)
    return sum((v - m) ** 2 for v in x) / (len(x) - 1)


def _corr(x: list[float], y: list[float]) -> float:
    mx, my = _mean(x), _mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")


def analyse(pairs: list[tuple[list[dict], list[dict]]], metric: str) -> dict:
    """Per-bot and pooled statistics of B - A on `metric`, over all pairs."""
    per_bot_var: dict[str, list[float]] = {b: [] for b in FAIR}
    corr_ab: dict[str, list[float]] = {b: [] for b in FAIR}
    cross: list[float] = []
    pooled_vals: list[float] = []
    pooled_keys: list = []
    zero_frac: list[float] = []
    ns: list[int] = []
    for a, b in pairs:
        ra = {r["bot"]: r for r in a}
        rb = {r["bot"]: r for r in b}
        bots = [x for x in FAIR if x in ra and x in rb and seed_of(ra[x]) == seed_of(rb[x])]
        if len(bots) < 2:
            continue
        n = min(min(len(ra[x]["per_deal_points"]), len(rb[x]["per_deal_points"])) for x in bots)
        ns.append(n)
        diffs = {}
        for x in bots:
            av, bv = _per_deal(ra[x], metric, n), _per_deal(rb[x], metric, n)
            d = [q - p for p, q in zip(av, bv)]
            diffs[x] = d
            per_bot_var[x].append(_var(d))
            corr_ab[x].append(_corr(av, bv))
            zero_frac.append(sum(v == 0 for v in d) / n)
            pooled_vals += d
            pooled_keys += deal_keys(rb[x], n)
        for i, x in enumerate(bots):
            for y in bots[i + 1:]:
                cross.append(_corr(diffs[x], diffs[y]))
    if not ns:
        raise SystemExit("no pairable fair-bot records")
    n = min(ns)
    var_b = [_mean(v) for v in per_bot_var.values() if v]
    one_bot_hw = Z * math.sqrt(_mean(var_b) / n)
    # The pool as tab_evals computes it, over the pairs given; per pair it is
    # the same-deal pool, and pairs on one seed cluster together too.
    _m, pooled_hw = cluster_ci(pooled_vals, pooled_keys)
    # Each bot on its own deals: the mean of three independent means.
    k = len(var_b)
    own = {mult: Z * math.sqrt(sum(var_b) / k**2 / (n * mult)) for mult in (1, 2, 4)}
    # The same-deal pool of one pair, from the variances and the correlation,
    # for comparison with the projection on equal footing.
    rho = _mean(cross) if cross else float("nan")
    same = Z * math.sqrt(_mean(var_b) * (1 + (k - 1) * rho) / k / n)
    return {
        "metric": metric, "deals": n, "pairs": len(ns),
        "per_bot_hw": {x: Z * math.sqrt(_mean(v) / n) for x, v in per_bot_var.items() if v},
        "corr_ab": {x: _mean(v) for x, v in corr_ab.items() if v},
        "cross_bot_corr": rho, "zero_frac": _mean(zero_frac),
        "one_bot_hw": one_bot_hw, "same_deals_pool_hw": same, "pooled_hw_all_pairs": pooled_hw,
        "own_deals_hw": own,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="A/B pairs of eval files")
    args = ap.parse_args()
    if len(args.files) % 2:
        raise SystemExit("give A/B pairs of files")
    pairs = [(load(fa), load(fb)) for fa, fb in zip(args.files[0::2], args.files[1::2])]
    for metric in ("points", "levels", "win"):
        s = analyse(pairs, metric)
        print(f"== {metric}  ({s['pairs']} pair(s), {s['deals']} deals each)")
        print("  per bot, B - A half-width: " + ", ".join(
            f"{x} ±{h:.3f}" for x, h in s["per_bot_hw"].items()))
        print("  corr(A, B) per deal:        " + ", ".join(
            f"{x} {c:+.2f}" for x, c in s["corr_ab"].items()))
        print(f"  deals with B - A exactly 0: {s['zero_frac']:.1%}")
        print(f"  corr of B - A between bots, deal index by deal index: "
              f"{s['cross_bot_corr']:+.2f} (near 0 when each bot has deals of its own)")
        print(f"  pooled over the bots{' and pairs' if s['pairs'] > 1 else ''}, clustered by deal "
              f"as tab_evals does: ±{s['pooled_hw_all_pairs']:.3f} "
              f"(one bot alone ±{s['one_bot_hw']:.3f})")
        print("  one pair, each bot on deals of its own (--seed-per-bot): " + ", ".join(
            f"{m}x these deals ±{h:.3f}" for m, h in s["own_deals_hw"].items()))


if __name__ == "__main__":
    main()
