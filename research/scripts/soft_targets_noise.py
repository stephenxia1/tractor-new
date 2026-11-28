"""How noisy are search's labels as one-hot choices, and as soft targets?

Reads label shards written since 2026-11-24 (``train/distill.py`` keeps
every world's score of every candidate search tried) and splits each
position's worlds into two halves. The halves are independent world
samples of the same position, so two targets built from them differ only
by search's sampling noise. For one-hot choices and for soft targets at a
range of temperatures, it reports:

* how far the target moves from the labelling policy (total variation
  from p0, and how often its top move differs from the policy's), built
  from all the worlds -- the signal a label carries;
* how far apart the two halves' targets are (total variation), and how
  often their top moves agree -- the noise;
* the expected target under search's noise: the target averaged over
  bootstrap resamples of the position's worlds, and the probability it
  puts on its top move -- over all positions, and over those where the
  policy's own top move holds at least 0.9. A policy fitted to many
  labels learns their average, not any one of them: where search's choice
  is noise, one-hot labels average to a spread over the tried moves, and
  a policy fitted to that is flatter than the one that made the labels.

The halves have half the worlds, so their disagreement overstates a
full search's; it is the comparison between targets that matters.

    python scripts/soft_targets_noise.py 'LABELS/*.npz'
"""

from __future__ import annotations

import sys

import numpy as np

from tractor.train.distill import load_rows, soft_targets


def one_hot(prior_logp: np.ndarray, top: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Search's choice as a distribution: the tried move with the best mean
    (ties to the policy's order, as ``search_plays`` breaks them)."""
    valid = top >= 0
    means = np.where(valid, np.nan_to_num(scores).mean(axis=1), -np.inf)
    pick = top[np.arange(len(top)), means.argmax(axis=1)]
    t = np.zeros(prior_logp.shape, dtype=np.float64)
    t[np.arange(len(top)), pick] = 1.0
    return t


def tv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * np.abs(a - b).sum(axis=1)


def main(pattern: str, taus: list[float]) -> None:
    r = load_rows(pattern)
    if not r.has_values:
        raise SystemExit("these shards carry no search values (written before 2026-11-24)")
    n, w, k = r.search_scores.shape
    p0 = np.exp(r.prior_logp.astype(np.float64))
    valid = r.search_top >= 0
    means = np.where(valid, np.nan_to_num(r.search_scores).mean(axis=1), -np.inf)
    order = np.argsort(-means, axis=1)
    i = np.arange(n)
    gap = means[i, order[:, 0]] - means[i, order[:, 1]]
    diff = r.search_scores[i, :, order[:, 0]] - r.search_scores[i, :, order[:, 1]]
    se = diff.std(axis=1, ddof=1) / np.sqrt(w)
    print(f"{n:,} labelled positions, {w} worlds x top {k}; "
          f"{int(valid.sum(axis=1).mean() * 100) / 100} moves tried on average")
    print(f"policy's top move: mean probability {p0.max(axis=1).mean():.3f}; "
          f"search overrules it on {np.mean(r.target != r.prior_top):.3f}")
    q = np.percentile(gap, [25, 50, 75, 90])
    print(f"best - second-best tried move, points: mean {gap.mean():.2f}, "
          f"quartiles {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f}, 90th {q[3]:.2f}")
    qs = np.percentile(se, [25, 50, 75])
    print(f"its standard error over the worlds: mean {se.mean():.2f}, "
          f"quartiles {qs[0]:.2f} / {qs[1]:.2f} / {qs[2]:.2f}")
    z = gap / np.maximum(se, 1e-9)
    print(f"gap / its standard error: below 1 on {np.mean(z < 1):.3f}, below 2 on "
          f"{np.mean(z < 2):.3f} of positions")

    # Two independent halves of the worlds.
    rng = np.random.default_rng(0)
    perm = rng.permutation(w)
    a_w, b_w = np.sort(perm[: w // 2]), np.sort(perm[w // 2: 2 * (w // 2)])
    sa, sb = r.search_scores[:, a_w, :], r.search_scores[:, b_w, :]
    print(f"\nhalves: worlds {a_w.tolist()} against {b_w.tolist()}")
    confident = p0.max(axis=1) >= 0.9
    boots = rng.integers(0, w, size=(64, w))
    print(f"expected target: {len(boots)} bootstrap resamples of the worlds; "
          f"{confident.mean():.3f} of positions have the policy's top move at 0.9 or more")
    print(f"{'target':>14} {'TV from p0':>11} {'top moved':>10} {'max prob':>9} "
          f"{'TV halves':>10} {'halves agree':>13} {'E[t] max prob':>14} {'(p0 >= 0.9)':>12}")

    def report(name: str, make) -> None:
        full = make(r.search_scores)
        ta, tb = make(sa), make(sb)
        expect = sum(make(r.search_scores[:, b, :]) for b in boots) / len(boots)
        print(f"{name:>14} {tv(full, p0).mean():11.3f} "
              f"{np.mean(full.argmax(1) != r.prior_top):10.3f} {full.max(1).mean():9.3f} "
              f"{tv(ta, tb).mean():10.3f} {np.mean(ta.argmax(1) == tb.argmax(1)):13.3f} "
              f"{expect.max(1).mean():14.3f} {expect[confident].max(1).mean():12.3f}")

    report("one-hot", lambda s: one_hot(r.prior_logp, r.search_top, s))
    for tau in taus:
        report(f"soft tau {tau:g}",
               lambda s, tau=tau: soft_targets(r.prior_logp, r.search_top, s, tau).astype(np.float64))
    report("policy (p0)", lambda s: p0)


if __name__ == "__main__":
    taus = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else \
        [0.25, 0.5, 1, 2, 4, 8, 16]
    main(sys.argv[1], taus)
