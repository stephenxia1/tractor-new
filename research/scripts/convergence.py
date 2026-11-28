"""Has a run stopped improving against the fair bots?

    python research/scripts/convergence.py --evals RUNS/evals --run NAME \
        [--block 4] [--max-gain 0.5] [--confirm 2] [--min-step 10000] [--stop-file RUN/STOP]

Reads the run's policy evals, ``<run>-<step>-policy.jsonl`` (one record per
fair bot; a milestone counts once all three are in), sorted by step. The
test compares the last ``--block`` milestones, pooled, with the
``--block`` before them: B - A in points per deal, paired deal by deal and
clustered by deal as tab_evals.py does. The run has converged when the
upper end of that 95% interval is below ``--max-gain`` points at each of
the last ``--confirm`` milestones (each the end of its own pair of blocks),
and the newest milestone is at least ``--min-step``.

With 500-step milestones and the defaults, that is: over the last two
checks, the newest 2,000 steps cannot be shown to have gained 0.5 points
on the 2,000 before, i.e. the run is gaining well under 0.25 points per
1,000 steps. At 1540 deals per bot a block difference is good to about
+/-0.4 points (2026-11-28: +/-0.36 for four pairs of soft-long and tau-1
milestones), so a run still gaining 0.25 points per 1,000 steps (0.5 a
block) passes one check about one time in forty, and a flat run about
two times in three.

Prints one line per check and a verdict. ``--stop-file``: once converged,
writes the verdict there (train.sbatch's trainer ends at its next
checkpoint when that file exists). Exit status 0 either way.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tab_evals as T  # noqa: E402


def load_run(evals: Path, run: str) -> dict[int, list[dict]]:
    """step -> the fair bots' records, for milestones with all of them."""
    pat = re.compile(rf"{re.escape(run)}-(\d+)-policy\.jsonl")
    out: dict[int, list[dict]] = {}
    for p in sorted(evals.glob(f"{run}-*-policy.jsonl")):
        m = pat.fullmatch(p.name)
        if m is None:
            continue
        rows = {r["bot"]: r for r in T.load(str(p)) if r["bot"] in T.FAIR}
        if len(rows) == len(T.FAIR) and all("per_deal_points" in r for r in rows.values()):
            out[int(m.group(1))] = [rows[b] for b in T.FAIR]
    return out


def block_diff(by_step: dict[int, list[dict]], a: list[int], b: list[int]) -> dict:
    """Block B pooled minus block A pooled, deal-clustered (equal-sized blocks)."""
    assert len(a) == len(b)
    pool = T.Pool()
    for sa, sb in zip(a, b):
        ra = {r["bot"]: r for r in by_step[sa]}
        for rb in by_step[sb]:
            x, y, _n = T.shared_prefix(ra[rb["bot"]], rb)
            pool.add(x, y)
    mp, hp = pool.point()
    mw, hw = pool.win()
    return {"points": mp, "points_half": hp, "win": mw, "win_half": hw}


def check(by_step: dict[int, list[dict]], block: int = 4, max_gain: float = 0.5,
          confirm: int = 2, min_step: int = 10000) -> dict:
    steps = sorted(by_step)
    checks = []
    for end in range(len(steps), 2 * block - 1, -1):
        if len(checks) == confirm:
            break
        a, b = steps[end - 2 * block:end - block], steps[end - block:end]
        d = block_diff(by_step, a, b)
        d.update(a=a, b=b, ok=d["points"] + d["points_half"] < max_gain)
        checks.append(d)
    newest = steps[-1] if steps else None
    converged = (len(checks) == confirm and all(c["ok"] for c in checks)
                 and newest is not None and newest >= min_step)
    return {"newest": newest, "milestones": len(steps), "checks": checks,
            "converged": converged,
            "rule": f"upper 95% of last {block} - previous {block} < {max_gain} points, "
                    f"at the last {confirm} milestones, newest >= {min_step}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--evals", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--max-gain", type=float, default=0.5)
    ap.add_argument("--confirm", type=int, default=2)
    ap.add_argument("--min-step", type=int, default=10000)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    v = check(load_run(Path(a.evals), a.run), a.block, a.max_gain, a.confirm, a.min_step)
    if a.json:
        print(json.dumps(v))
    else:
        for c in v["checks"]:
            print(f"{c['b'][0]}-{c['b'][-1]} minus {c['a'][0]}-{c['a'][-1]}: "
                  f"points {c['points']:+.2f} +/- {c['points_half']:.2f}, "
                  f"win {c['win']:+.3f} +/- {c['win_half']:.3f}  {'flat' if c['ok'] else 'gaining'}")
        print(f"{a.run}: {v['milestones']} milestones to step {v['newest']}; "
              f"{'CONVERGED' if v['converged'] else 'not converged'} ({v['rule']})")
    if v["converged"] and a.stop_file:
        c = v["checks"][0]
        Path(a.stop_file).write_text(
            f"converged at step {v['newest']}: {c['b'][0]}-{c['b'][-1]} minus "
            f"{c['a'][0]}-{c['a'][-1]} points {c['points']:+.2f} +/- {c['points_half']:.2f} "
            f"({v['rule']})\n")


if __name__ == "__main__":
    main()
