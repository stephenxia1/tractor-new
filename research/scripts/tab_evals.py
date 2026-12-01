"""Tabulate `modal_eval.py::smart` result files, and pair two of them.

    python scripts/tab_evals.py evals/2026-09-24/v4-final-*.jsonl
    python scripts/tab_evals.py A.jsonl B.jsonl --paired [--a step_0002000] [--b final]
    python scripts/tab_evals.py A1.jsonl B1.jsonl A2.jsonl B2.jsonl --paired   # pooled

One line per (checkpoint, pre-play, bot). `--paired` takes two files
measured on the same seed and prints B - A hand for hand, bot by bot; given
several A/B pairs (milestones, say) it prints each and then each bot's
hands pooled over the pairs. Results are reported bot by bot (since
2026-11-30, when smart-v35 / v36 joined the evals); `--fair-mean` adds the
older summary, pooled over smart-v18 / v28 / v34, the three fair search bots
the README tables before then average. Records of different lengths pair on
the deals both played (a longer record on one seed starts with the shorter
one's deals); a bot whose two records are on different seeds (a
`--seed-per-bot` record against a shared-seed one, for smart-v28/v34) is
reported as not paired and left out of the pool. Levels are
paired deal by deal when both files keep `per_deal_levels` (records from
2026-11-19 on); otherwise they come from the two standard errors as if
independent, marked `u`, which overstates the error. Same seed means the
same deals, so the difference is valid for any two runs; it is tightest
when both sides also start play from the same positions (two
`--pre-play random` files), and wider when pre-play differs (two burial
modes), because the burial then changes the position being played.

Every interval is clustered by deal (`cluster_ci`): results from the same
cards count as one draw, however many hands, bots, milestones or runs
measured them. A deal's two hands pull opposite ways, which tightens a
win rate, and every record on one seed replays the same deals, which
widens a pool: a deal that suits B suits it against all three bots and
at every milestone. Treating the hands as independent understated pooled
intervals about 2.5x (clean1: 24 records on one seed). The deal is
identified by the host's own seed hash (`deal_key`), so two seeds that
deal some of the same cards -- 20260923 and 20261114 share 554 of their
770 deals -- are clustered too. `--independent` gives the old intervals.
"""

from __future__ import annotations

import argparse
import json
import math

Z = 1.959963984540054
FAIR = ("smart-v18", "smart-v28", "smart-v34")
DEFAULT_SEED = 20260923  # modal_eval.py::smart's default
# evalhost.ts plays one hand per GameSlot, and env.ts numbers a slot's
# first hand 1. Any fixed value finds the same matches (see deal_key).
HAND = 1
# Set by --independent: every value its own draw, the intervals as they
# were computed before 2026-11-24.
INDEPENDENT = False
# Set by --fair-mean: also print results pooled over FAIR (the summary
# before 2026-11-30); otherwise everything is bot by bot.
FAIR_MEAN = False


def load(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def label(r: dict) -> tuple[str, str]:
    parts = r["checkpoint"].rstrip("/").split("/")
    # A population's agent k is `.../final.pt#k` -> `run/final#k`.
    ckpt = f"{parts[-3]}/{parts[-1].replace('.pt', '')}" if len(parts) >= 3 else r["checkpoint"]
    mode = r.get("pre_play", "bot")
    if r.get("search"):
        mode += "+search"
    # The simulator's candidate list (`--candidates sim`) rather than the
    # engine's: a different measurement basis, so never pooled with it.
    if r.get("candidates", "host") != "host":
        mode += f"+{r['candidates']}"
    return ckpt, mode


def seed_of(r: dict) -> int:
    # Rows from before 2026-09-24 carry no seed; they used the default.
    return int(r.get("seed", DEFAULT_SEED))


# --- which cards ---------------------------------------------------------------


def _imul(a: int, b: int) -> int:
    return (a * b) & 0xFFFFFFFF


def mix32(a: int, b: int, c: int) -> int:
    """research/src/env.ts `mix32`, bit for bit."""
    m = 0xFFFFFFFF
    x = ((a & m) ^ 0x9E3779B9) & m
    x = _imul(x ^ ((b + 0x85EBCA6B) & m), 0xCC9E2D51)
    x = (((x << 15) | (x >> 17)) & m) ^ ((c + 0xC2B2AE35) & m)
    x = _imul(x, 0x1B873593)
    x ^= x >> 16
    x = _imul(x, 0x85EBCA6B)
    x ^= x >> 13
    x = _imul(x, 0xC2B2AE35)
    return (x ^ (x >> 16)) & m


def deal_key(seed: int, game: int) -> int:
    """The value the host seeds game `game` of a `seed` record's deal from.

    Every card, the landlord and the level are drawn from it (env.ts,
    duplicate mode), so two games with equal keys were dealt the same.
    Equal (seed, game) is the obvious case. Seeds that differ in their low
    bits are the other: mix32's first step XORs the seed into the game
    index, so such seeds deal mostly the same cards at shifted indices.
    """
    return mix32(seed, game, HAND)


def deal_keys(r: dict, n: int) -> list:
    """One key per deal, for a per-deal series of `n` from record `r`."""
    seed = seed_of(r)
    if INDEPENDENT:
        return [object() for _ in range(n)]
    return [deal_key(seed, g) for g in range(n)]


def hand_keys(r: dict, n: int) -> list:
    """One key per hand, for `per_hand_wins` (half 0, half 1, deal by deal)."""
    seed = seed_of(r)
    if INDEPENDENT:
        return [object() for _ in range(n)]
    return [deal_key(seed, i // 2) for i in range(n)]


def cluster_ci(values: list[float], keys: list) -> tuple[float, float]:
    """Mean and 95% half-width, with values sharing a key counted as one draw.

    The cluster-robust variance of a mean: the clusters' sums, less what
    the mean predicts for them, squared and summed. With one value a key
    it is the usual s / sqrt(n). Equal-sized clusters (the same deals in
    every record) weight every value equally, as the plain mean does.
    """
    n = len(values)
    m = sum(values) / n
    sums: dict = {}
    for v, k in zip(values, keys):
        s = sums.setdefault(k, [0.0, 0])
        s[0] += v
        s[1] += 1
    g = len(sums)
    if g < 2:
        return m, float("nan")
    var = g / (g - 1) * sum((s - c * m) ** 2 for s, c in sums.values()) / n**2
    return m, Z * math.sqrt(var)


# --- one file ----------------------------------------------------------------


def table(rows: list[dict]) -> None:
    print(f"{'checkpoint':24} {'pre-play':20} {'bot':10} {'win':>12} {'levels':>8} "
          f"{'points':>7} {'win LL':>7} {'win att':>7} {'net decl':>8}")
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in sorted(rows, key=lambda r: (label(r), r["bot"])):
        ck, mode = label(r)
        groups.setdefault((ck, mode), []).append(r)
        if "per_hand_wins" in r:
            _m, half = cluster_ci(r["per_hand_wins"], hand_keys(r, len(r["per_hand_wins"])))
        else:
            half = r["winrate"] - r["winrate_ci_low"]
        print(f"{ck:24} {mode:20} {r['bot']:10} {r['winrate']:6.3f}±{half:.3f} "
              f"{r['levels']:+8.3f} {r['points']:+7.1f} "
              f"{r.get('winrate_defending', float('nan')):7.3f} "
              f"{r.get('winrate_attacking', float('nan')):7.3f} "
              f"{r.get('net_declared_frac', float('nan')):8.2f}")
    if not FAIR_MEAN:
        return
    print()
    print("mean over", ", ".join(FAIR))
    for (ck, mode), rs in groups.items():
        fair = [r for r in rs if r["bot"] in FAIR]
        if len(fair) != len(FAIR):
            continue
        wins = [w for r in fair for w in r["per_hand_wins"]]
        keys = [k for r in fair for k in hand_keys(r, len(r["per_hand_wins"]))]
        m, h = cluster_ci(wins, keys)
        avg = lambda k: sum(r.get(k, float("nan")) for r in fair) / len(fair)  # noqa: E731
        print(f"  {ck:24} {mode:20} win {m:.3f}±{h:.3f}  levels {avg('levels'):+.3f}  "
              f"points {avg('points'):+.1f}  win LL {avg('winrate_defending'):.3f}  "
              f"win att {avg('winrate_attacking'):.3f}")


# --- two files, B - A --------------------------------------------------------


class Pool:
    """B - A differences gathered over pairs of records, each value tagged
    with the deal it was played on."""

    def __init__(self) -> None:
        self.wins: list[float] = []
        self.win_keys: list = []
        self.points: list[float] = []
        self.point_keys: list = []
        self.levels: list[float] = []
        self.level_keys: list = []
        # Each pair's (difference, variance), for when some pair has no
        # per-deal levels and the pool falls back to the rows.
        self.level_rows: list[tuple[float, float, bool]] = []
        self.pairs = 0

    def add(self, ra: dict, rb: dict) -> None:
        dw = [y - x for x, y in zip(ra["per_hand_wins"], rb["per_hand_wins"])]
        dp = [y - x for x, y in zip(ra["per_deal_points"], rb["per_deal_points"])]
        self.wins += dw
        self.win_keys += hand_keys(rb, len(dw))
        self.points += dp
        self.point_keys += deal_keys(rb, len(dp))
        if "per_deal_levels" in ra and "per_deal_levels" in rb:
            dl = [y - x for x, y in zip(ra["per_deal_levels"], rb["per_deal_levels"])]
            m, h = cluster_ci(dl, deal_keys(rb, len(dl)))
            self.levels += dl
            self.level_keys += deal_keys(rb, len(dl))
            self.level_rows.append((m, (h / Z) ** 2, True))
        else:
            self.level_rows.append((rb["levels"] - ra["levels"],
                                    ra["levels_stderr"] ** 2 + rb["levels_stderr"] ** 2, False))
        self.pairs += 1

    def extend(self, other: Pool) -> None:
        self.wins += other.wins
        self.win_keys += other.win_keys
        self.points += other.points
        self.point_keys += other.point_keys
        self.levels += other.levels
        self.level_keys += other.level_keys
        self.level_rows += other.level_rows
        self.pairs += other.pairs

    def win(self) -> tuple[float, float]:
        return cluster_ci(self.wins, self.win_keys)

    def point(self) -> tuple[float, float]:
        return cluster_ci(self.points, self.point_keys)

    def level(self) -> tuple[float, float, bool]:
        """(difference, half-width, paired). Paired deal by deal, clustered,
        when every pair keeps per-deal levels; otherwise an equal-weight mean
        of the pairs' differences, their variances added as if independent."""
        if all(p for _d, _v, p in self.level_rows):
            m, h = cluster_ci(self.levels, self.level_keys)
            return m, h, True
        n = len(self.level_rows)
        d = sum(d for d, _v, _p in self.level_rows) / n
        var = sum(v for _d, v, _p in self.level_rows) / n**2
        return d, Z * math.sqrt(var), False

    def deals(self) -> int:
        return len(set(self.point_keys))


def _fmt_levels(d: float, half: float, paired_: bool) -> str:
    return f"{d:+8.3f}±{half:.3f}{'' if paired_ else 'u':1}"


def shared_prefix(ra: dict, rb: dict) -> tuple[dict, dict, int]:
    """Two records of one bot cut to the deals both played.

    A record's deal g is a pure function of its seed and g (evalhost.ts), so a
    longer record on the same seed holds the shorter one's deals as its first
    games, and the two pair on that prefix. Records without per-deal series
    must match in length. -> ``(ra, rb, n)``, cut to ``n`` deals when they
    differ, with the summary win rates recomputed on the prefix."""
    na, nb = int(ra["deals"]), int(rb["deals"])
    if na == nb:
        return ra, rb, na
    n = min(na, nb)
    if "per_deal_points" not in ra or "per_deal_points" not in rb:
        raise SystemExit(f"{rb['bot']}: {na} v. {nb} deals and no per-deal series to cut")

    def cut(r: dict) -> dict:
        if int(r["deals"]) == n:
            return r
        c = dict(r)
        c["deals"] = float(n)
        c["per_hand_wins"] = r["per_hand_wins"][: 2 * n]
        c["per_deal_points"] = r["per_deal_points"][:n]
        if "per_deal_levels" in r:
            c["per_deal_levels"] = r["per_deal_levels"][:n]
        c["winrate"] = sum(c["per_hand_wins"]) / (2 * n)
        return c

    return cut(ra), cut(rb), n


def paired(a: list[dict], b: list[dict], pool: Pool | None = None,
           per_bot: dict[str, Pool] | None = None) -> None:
    """B - A, one line per bot both files hold (and the FAIR pool with
    --fair-mean). ``pool`` gathers the FAIR bots' differences, ``per_bot``
    each bot's, for pooling over several pairs."""
    by_bot = {r["bot"]: r for r in a}
    print(f"{'bot':10} {'A':>6} {'B':>6} {'B - A win':>16} {'B - A levels':>18} {'B - A points':>16}")
    fair = Pool()
    fair_bots: list[str] = []
    for rb in sorted(b, key=lambda r: r["bot"]):
        ra = by_bot.get(rb["bot"])
        if ra is None:
            continue
        if seed_of(ra) != seed_of(rb):
            # A --seed-per-bot record meets a shared-seed one only on
            # smart-v18, whose deals are the base seed's either way.
            print(f"{rb['bot']:10} not paired: A on seed {seed_of(ra)}, B on {seed_of(rb)}")
            continue
        ra, rb, n = shared_prefix(ra, rb)
        one = Pool()
        one.add(ra, rb)
        if rb["bot"] in FAIR:
            fair.extend(one)
            fair_bots.append(rb["bot"])
        if per_bot is not None:
            per_bot.setdefault(rb["bot"], Pool()).extend(one)
        mw, hw = one.win()
        mp, hp = one.point()
        print(f"{rb['bot']:10} {ra['winrate']:6.3f} {rb['winrate']:6.3f} "
              f"{mw:+8.3f}±{hw:.3f} {_fmt_levels(*one.level())} {mp:+9.2f}±{hp:.2f}"
              f"  ({n} deals)")
    if fair.pairs and FAIR_MEAN:
        mw, hw = fair.win()
        mp, hp = fair.point()
        name = "v18-v34" if len(fair_bots) == len(FAIR) else "+".join(
            x.replace("smart-", "") for x in fair_bots)
        print(f"{name:10} {'':6} {'':6} {mw:+8.3f}±{hw:.3f} "
              f"{_fmt_levels(*fair.level())} {mp:+9.2f}±{hp:.2f}  ({fair.deals()} distinct deals)")
    if pool is not None:
        pool.extend(fair)


def bot_order(bot: str) -> tuple:
    """smart-v18 before smart-v28 ... before smart-v36, then the rest by name."""
    tail = bot.removeprefix("smart-v")
    return (0, int(tail), bot) if tail.isdigit() else (1, 0, bot)


def main() -> None:
    global INDEPENDENT, FAIR_MEAN
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--paired", action="store_true")
    # A file holding several checkpoints: keep the rows whose checkpoint
    # path contains this text (e.g. `step_0002000`).
    ap.add_argument("--a", default="", help="checkpoint filter for the first file")
    ap.add_argument("--b", default="", help="checkpoint filter for the second file")
    ap.add_argument("--independent", action="store_true",
                    help="every hand its own draw: the intervals as computed before 2026-11-24")
    ap.add_argument("--fair-mean", action="store_true",
                    help="also pool over smart-v18 / v28 / v34, the summary before 2026-11-30")
    args = ap.parse_args()
    INDEPENDENT = args.independent
    FAIR_MEAN = args.fair_mean
    if args.paired:
        if len(args.files) < 2 or len(args.files) % 2:
            raise SystemExit("--paired takes A/B pairs of files")
        pairs = list(zip(args.files[0::2], args.files[1::2]))
        everything = Pool()
        by_bot: dict[str, Pool] = {}
        for fa, fb in pairs:
            if len(pairs) > 1:
                print(f"A = {fa}\nB = {fb}")
            a = [r for r in load(fa) if args.a in r["checkpoint"]]
            b = [r for r in load(fb) if args.b in r["checkpoint"]]
            paired(a, b, everything, by_bot)
        if len(pairs) > 1 and by_bot:
            print(f"pooled over the {len(pairs)} pairs, bot by bot: B - A")
            for bot in sorted(by_bot, key=bot_order):
                p = by_bot[bot]
                mw, hw = p.win()
                mp, hp = p.point()
                print(f"  {bot:10} win {mw:+.3f}±{hw:.3f}  levels {_fmt_levels(*p.level()).strip()}  "
                      f"points {mp:+.2f}±{hp:.2f}  ({p.pairs} pairs, {p.deals()} distinct deals)")
        if len(pairs) > 1 and everything.pairs and FAIR_MEAN:
            mw, hw = everything.win()
            mp, hp = everything.point()
            dl, hl, pl = everything.level()
            print(f"pooled over {len(pairs)} pairs, fair bots: B - A win {mw:+.3f}±{hw:.3f}, "
                  f"levels {dl:+.3f}±{hl:.3f}{'' if pl else ' (unpaired)'}, "
                  f"points {mp:+.2f}±{hp:.2f} ({len(everything.wins)} hands on "
                  f"{everything.deals()} distinct deals)")
    else:
        table([r for f in args.files for r in load(f)])


if __name__ == "__main__":
    main()
