"""research/scripts/tab_evals.py pairing across deal counts and seeds, and
research/scripts/eval_variance.py's projection."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import eval_variance as EV  # noqa: E402
import tab_evals as T  # noqa: E402

FAIR = T.FAIR


def _record(bot: str, seed: int, points: list[float], wins: list[float],
            levels: list[float] | None = None) -> dict:
    n = len(points)
    assert len(wins) == 2 * n
    levels = levels if levels is not None else [p / 40.0 for p in points]
    return {
        "bot": bot, "seed": seed, "deals": float(n), "checkpoint": "/r/run/milestones/x.pt",
        "pre_play": "agent-policy", "search": None,
        "per_deal_points": points, "per_deal_levels": levels, "per_hand_wins": wins,
        "winrate": sum(wins) / len(wins), "levels": sum(levels) / n,
        "levels_stderr": 0.01, "points": sum(points) / n,
    }


def _series(rng: random.Random, n: int) -> tuple[list[float], list[float]]:
    pts = [float(rng.randint(-60, 60)) for _ in range(n)]
    wins = [float(rng.random() < 0.55) for _ in range(2 * n)]
    return pts, wins


def test_shared_prefix_cuts_the_longer_record() -> None:
    rng = random.Random(1)
    pa, wa = _series(rng, 10)
    pb, wb = _series(rng, 20)
    ra, rb = _record("smart-v18", 7, pa, wa), _record("smart-v18", 7, pb, wb)
    ca, cb, n = T.shared_prefix(ra, rb)
    assert n == 10 and ca is ra
    assert cb["per_deal_points"] == pb[:10] and cb["per_hand_wins"] == wb[:20]
    assert cb["per_deal_levels"] == rb["per_deal_levels"][:10]
    assert cb["deals"] == 10.0 and cb["winrate"] == pytest.approx(sum(wb[:20]) / 20)
    assert rb["deals"] == 20.0  # the input is not modified


def test_prefix_pairing_equals_pairing_the_short_records(capsys, monkeypatch) -> None:
    monkeypatch.setattr(T, "FAIR_MEAN", True)
    rng = random.Random(2)
    a_long, b_short = [], []
    a_short = []
    for bot in FAIR:
        pa, wa = _series(rng, 30)
        pb, wb = _series(rng, 15)
        a_long.append(_record(bot, 7, pa, wa))
        a_short.append(_record(bot, 7, pa[:15], wa[:30]))
        b_short.append(_record(bot, 7, pb, wb))
    p1, p2 = T.Pool(), T.Pool()
    T.paired(a_long, b_short, p1)
    T.paired(a_short, b_short, p2)
    out = capsys.readouterr().out
    assert "(15 deals)" in out and "v18-v34" in out
    assert p1.point() == p2.point() and p1.win() == p2.win() and p1.level() == p2.level()
    assert p1.deals() == 15


def test_a_bot_on_another_seed_is_left_out(capsys, monkeypatch) -> None:
    monkeypatch.setattr(T, "FAIR_MEAN", True)
    rng = random.Random(3)
    a, b = [], []
    for bot in FAIR:
        pa, wa = _series(rng, 12)
        pb, wb = _series(rng, 12)
        a.append(_record(bot, 7, pa, wa))
        # B measured with --seed-per-bot: smart-v18 keeps the base seed.
        seed = 7 if bot == "smart-v18" else 7 ^ (1 << 24)
        b.append(_record(bot, seed, pb, wb))
    pool = T.Pool()
    T.paired(a, b, pool)
    out = capsys.readouterr().out
    assert out.count("not paired") == 2
    assert pool.pairs == 1  # smart-v18 only
    assert "\nv18 " in out  # the pooled row names the bots it holds


def test_bot_by_bot_by_default(capsys) -> None:
    """Without --fair-mean nothing is pooled over bots: one line per bot,
    the benchmarks included, and each bot's differences gathered on their
    own across pairs."""
    rng = random.Random(5)
    bots = (*FAIR, "smart-v35", "smart-v36")
    per_bot: dict = {}
    for _milestone in range(2):
        a, b = [], []
        for bot in bots:
            pa, wa = _series(rng, 12)
            pb, wb = _series(rng, 12)
            a.append(_record(bot, 7, pa, wa))
            b.append(_record(bot, 7, pb, wb))
        T.paired(a, b, T.Pool(), per_bot)
    out = capsys.readouterr().out
    assert "v18-v34" not in out
    assert all(f"\n{bot} " in out for bot in bots)
    assert sorted(per_bot, key=T.bot_order) == list(bots)
    assert all(p.pairs == 2 and p.deals() == 12 for p in per_bot.values())


def test_seed_per_bot_projection() -> None:
    """Bots that agree deal for deal are one bot: the projection to deals of
    their own divides the one-bot variance by the number of bots."""
    rng = random.Random(4)
    n = 400
    a, b = [], []
    pa, wa = _series(rng, n)
    pb, wb = _series(rng, n)
    for bot in FAIR:
        a.append(_record(bot, 7, pa, wa))
        b.append(_record(bot, 7, pb, wb))
    s = EV.analyse([(a, b)], "points")
    assert s["cross_bot_corr"] == pytest.approx(1.0)
    assert s["same_deals_pool_hw"] == pytest.approx(s["one_bot_hw"])
    assert s["own_deals_hw"][1] == pytest.approx(s["one_bot_hw"] / math.sqrt(3))
    assert s["own_deals_hw"][4] == pytest.approx(s["own_deals_hw"][1] / 2)
