"""Summaries of v36dev/match.ts records, and paired differences between arms.

    python research/scripts/v36dev/paired.py ARM.jsonl [ARM2.jsonl ...]

Each file is one arm (an A against the same B, seed and pre-play). For
each arm: A's win rate, level swing and attacker points per deal (both
halves of a deal averaged, as research/src/botMatch.ts reports them),
with 95% intervals clustered by deal. For every later arm, its
difference from the first arm on the deals both played, paired deal by
deal.
"""
from __future__ import annotations

import json
import math
import sys

Z = 1.959963984540054
A_SEATS = ([True, False, True, False], [False, True, False, True])


def hand_result(points: int) -> tuple[str, int]:
    if points == 0:
        return "defenders", 3
    if points < 40:
        return "defenders", 2
    if points < 80:
        return "defenders", 1
    if points < 120:
        return "attackers", 0
    if points < 160:
        return "attackers", 1
    if points < 200:
        return "attackers", 2
    return "attackers", 3


def deal_scores(rec: dict) -> tuple[float, float, float, list[tuple[bool, int]]]:
    win = lev = pts = 0.0
    sides = []
    for half, h in enumerate(rec["halves"]):
        attacking = not A_SEATS[half][h["landlord"]]
        winner, delta = hand_result(h["attacker_points"])
        won = (winner == "attackers") == attacking
        win += won
        lev += delta if won else -delta
        pts += h["attacker_points"] if attacking else -h["attacker_points"]
        sides.append((attacking, int(won)))
    return win / 2, lev / 2, pts / 2, sides


def mean_ci(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    m = sum(xs) / n
    v = sum((x - m) ** 2 for x in xs) / max(n - 1, 1)
    return m, Z * math.sqrt(v / n)


def load(path: str) -> dict[int, dict]:
    out = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            out[r["game"]] = r
    return out


def main(paths: list[str]) -> None:
    arms = [load(p) for p in paths]
    for p, arm in zip(paths, arms):
        if not arm:
            print(f"{p}: no deals")
            continue
        s = [deal_scores(r) for r in arm.values()]
        w, l, pt = (mean_ci([x[i] for x in s]) for i in range(3))
        att = [won for x in s for a, won in x[3] if a]
        dfd = [won for x in s for a, won in x[3] if not a]
        a_s = sum(h["a_s"] for r in arm.values() for h in r["halves"])
        a_n = sum(h["a_plays"] for r in arm.values() for h in r["halves"])
        b_s = sum(h["b_s"] for r in arm.values() for h in r["halves"])
        hands = 2 * len(arm)
        r0 = next(iter(arm.values()))
        print(f"{p}\n  {r0['a']} vs {r0['b']}, pre-play {r0['pre_play']}, seed {r0['seed']}: {len(arm)} deals")
        print(f"  win {w[0]:.3f} ± {w[1]:.3f}  levels {l[0]:+.3f} ± {l[1]:.3f}  points {pt[0]:+.2f} ± {pt[1]:.2f}"
              f"  (attacking {sum(att) / max(len(att), 1):.3f}, defending {sum(dfd) / max(len(dfd), 1):.3f})")
        print(f"  A {a_s / hands:.2f} s/hand ({1000 * a_s / max(a_n, 1):.0f} ms/play), B+engine {b_s / hands:.2f} s/hand")
    base = arms[0]
    for p, arm in zip(paths[1:], arms[1:]):
        common = sorted(set(base) & set(arm))
        if not common:
            continue
        d = [[deal_scores(arm[g])[i] - deal_scores(base[g])[i] for g in common] for i in range(3)]
        w, l, pt = (mean_ci(x) for x in d)
        print(f"{p} - {paths[0]} on {len(common)} deals: win {w[0]:+.3f} ± {w[1]:.3f}"
              f"  levels {l[0]:+.3f} ± {l[1]:.3f}  points {pt[0]:+.2f} ± {pt[1]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
