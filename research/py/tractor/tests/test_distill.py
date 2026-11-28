"""Expert iteration: search-labelled positions and the distillation step."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch

from ..eval.search import SearchConfig
from ..gen.episode import generate as deal
from ..nn.model import ActorCritic, ModelConfig
from ..sim.bury import heuristic_burial
from ..train.critic_bakeoff import _arm_config
from ..train.distill import (Distiller, DistillRows, concat_rows, generate, load_rows,
                             soft_targets)
from ..train.starts import Start

SMALL = ModelConfig(d_model=32, n_layers_history=1, n_layers_query=1, n_heads=2, d_ff=64,
                    critic_d=16, critic_layers=1, critic_heads=2, critic_d_ff=32,
                    max_candidates=16)


def _starts(n: int, seed: int) -> list:
    # The heuristic only makes test positions here; nothing trains on it
    # beyond this test.
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        state, _info = deal(rng)
        pool = (state.hands[state.landlord] + state.kitty).astype(np.int64)
        burial = heuristic_burial(pool, state.ctx).astype(np.int64)
        hands = state.hands.astype(np.int8).copy()
        hands[state.landlord] = (pool - burial).astype(np.int8)
        out.append(Start(hands=hands, kitty=burial.astype(np.int8), landlord=state.landlord,
                         level_rank=state.ctx.level_rank, trump_suit=state.ctx.trump_suit))
    return out


def test_generated_rows_are_searched_positions_and_round_trip() -> None:
    torch.manual_seed(0)
    net = ActorCritic(SMALL).eval()
    search = SearchConfig(worlds=2, top_k=2, confident=0.999)
    rows, stats = generate(net, _starts(2, 1), search, np.random.default_rng(2), "cpu", SMALL)
    assert len(rows) == stats["searched"] > 0
    assert 0 < stats["searched_frac"] <= 1
    assert np.all(rows.candidate_mask[np.arange(len(rows)), rows.target])
    assert np.all(rows.candidate_mask.sum(axis=1) > 1)
    with tempfile.TemporaryDirectory() as tmp:
        rows.save(os.path.join(tmp, "a.npz"))
        rows.save(os.path.join(tmp, "b.npz"))
        both = load_rows(os.path.join(tmp, "*.npz"))
    assert len(both) == 2 * len(rows)
    assert np.array_equal(both.target[: len(rows)], rows.target)


def test_distillation_moves_the_actor_toward_the_targets() -> None:
    torch.manual_seed(0)
    net = ActorCritic(SMALL).eval()
    search = SearchConfig(worlds=2, top_k=2, confident=0.999)
    rows, _ = generate(net, _starts(2, 3), search, np.random.default_rng(4), "cpu", SMALL)
    critic_before = {k: v.clone() for k, v in net.critic.state_dict().items()}
    d = Distiller(net, rows, "cpu", lr=3e-3, minibatch=64)
    first = d.step(1, np.random.default_rng(5))
    for _ in range(20):
        last = d.step(1, np.random.default_rng(6))
    assert last["distill/ce"] < first["distill/ce"]
    # The actor alone: the critic is not this step's to change.
    assert all(torch.equal(v, net.critic.state_dict()[k]) for k, v in critic_before.items())


# --- soft targets (2026-11-24) -----------------------------------------------


def _soft_case():
    """Two rows over four candidates. Row 0: every candidate listed, the
    first three tried. Row 1: two listed, both tried, top_k 3 padded."""
    p0 = np.array([[0.5, 0.3, 0.15, 0.05], [0.6, 0.4, 0.0, 0.0]])
    with np.errstate(divide="ignore"):
        prior_logp = np.log(p0).astype(np.float32)
    top = np.array([[0, 1, 2], [0, 1, -1]])
    nan = np.nan
    # Two worlds; row 0's means are 0, 2, 0 and row 1's are 1, -1.
    scores = np.array([[[1.0, 3.0, -1.0], [2.0, -3.0, nan]],
                       [[-1.0, 1.0, 1.0], [0.0, 1.0, nan]]], dtype=np.float32)
    scores = scores.transpose(1, 0, 2).copy()  # -> [R, W, K]
    return p0, prior_logp, top, scores


def test_soft_targets_reweight_only_the_tried_moves() -> None:
    p0, prior_logp, top, scores = _soft_case()
    assert np.allclose(scores[0].mean(axis=0), [0.0, 2.0, 0.0])
    t = soft_targets(prior_logp, top, scores, tau=1.0)
    assert np.allclose(t.sum(axis=1), 1.0, atol=1e-6)
    # Row 0: the untried candidate keeps its probability; the tried three
    # share their 0.95 in proportion to p0 * exp(q / tau).
    w = np.array([0.5, 0.3 * np.e**2, 0.15])
    assert np.isclose(t[0, 3], 0.05)
    assert np.allclose(t[0, :3], 0.95 * w / w.sum(), atol=1e-6)
    # Row 1: the padded column (it points at candidate 0) does not
    # overwrite candidate 0's new probability; unlisted slots stay 0.
    w1 = np.array([0.6 * np.e**1, 0.4 * np.e**-1])
    assert np.allclose(t[1, :2], w1 / w1.sum(), atol=1e-6)
    assert np.all(t[1, 2:] == 0)


def test_soft_targets_span_the_policy_and_search_s_choice() -> None:
    p0, prior_logp, top, scores = _soft_case()
    # No trust in search: the policy back.
    assert np.allclose(soft_targets(prior_logp, top, scores, tau=np.inf), p0, atol=1e-6)
    # All trust: the tried moves' whole mass on the best of them.
    t = soft_targets(prior_logp, top, scores, tau=1e-6)
    assert np.allclose(t[0], [0.0, 0.95, 0.0, 0.05], atol=1e-6)
    assert np.allclose(t[1], [1.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_generated_rows_carry_what_soft_targets_need() -> None:
    torch.manual_seed(0)
    net = ActorCritic(SMALL).eval()
    search = SearchConfig(worlds=3, top_k=3, confident=0.999)
    rows, stats = generate(net, _starts(2, 1), search, np.random.default_rng(2), "cpu", SMALL)
    n_rows = len(rows)
    assert rows.has_values
    assert rows.prior_logp.shape == rows.candidate_mask.shape
    assert rows.search_top.shape == (n_rows, 3) and rows.search_scores.shape == (n_rows, 3, 3)
    # The labelling policy: a distribution over the listed candidates only.
    p = np.exp(rows.prior_logp.astype(np.float64))
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(p[~rows.candidate_mask] == 0)
    assert np.array_equal(p.argmax(axis=1), rows.prior_top)
    # Search tries the policy's top moves in order, and its choice is the
    # tried move with the best mean score.
    assert np.array_equal(rows.search_top[:, 0], rows.prior_top)
    valid = rows.search_top >= 0
    assert np.all(np.isnan(rows.search_scores) == ~valid[:, None, :])
    means = np.where(valid, np.nan_to_num(rows.search_scores).mean(axis=1), -np.inf)
    chosen = means[np.arange(n_rows), np.argmax(rows.search_top == rows.target[:, None], axis=1)]
    assert np.all(np.isin(rows.target[:, None], rows.search_top).ravel())
    assert np.all(chosen >= means.max(axis=1) - 1e-4)
    assert stats["search_gap_mean"] >= 0 and stats["search_gap_se_mean"] >= 0


def test_old_shards_load_and_mix_but_train_only_one_hot() -> None:
    torch.manual_seed(0)
    net = ActorCritic(SMALL).eval()
    search = SearchConfig(worlds=2, top_k=2, confident=0.999)
    rows, _ = generate(net, _starts(2, 3), search, np.random.default_rng(4), "cpu", SMALL)
    old = DistillRows(**{**rows.__dict__, "prior_logp": None, "search_top": None,
                         "search_scores": None})
    with tempfile.TemporaryDirectory() as tmp:
        old.save(os.path.join(tmp, "a.npz"))
        with np.load(os.path.join(tmp, "a.npz")) as z:
            assert "prior_logp" not in z.files
        back = load_rows(os.path.join(tmp, "a.npz"))
        assert not back.has_values and len(back) == len(rows)
        rows.save(os.path.join(tmp, "b.npz"))
        mixed = load_rows(os.path.join(tmp, "*.npz"))
    assert len(mixed) == 2 * len(rows) and not mixed.has_values
    assert concat_rows([rows, rows]).has_values
    # One-hot reads the mixed window; soft refuses it rather than guess.
    Distiller(net, mixed, "cpu", minibatch=8).step(1, np.random.default_rng(0))
    soft = Distiller(net, mixed, "cpu", minibatch=8, target="soft", tau=1.0)
    try:
        soft.step(1, np.random.default_rng(0))
    except ValueError:
        pass
    else:
        raise AssertionError("soft targets trained on shards without search values")


def test_soft_distillation_fits_the_soft_targets() -> None:
    torch.manual_seed(0)
    net = ActorCritic(SMALL).eval()
    search = SearchConfig(worlds=2, top_k=2, confident=0.999)
    rows, _ = generate(net, _starts(2, 3), search, np.random.default_rng(4), "cpu", SMALL)
    d = Distiller(net, rows, "cpu", lr=3e-3, minibatch=64, target="soft", tau=1.0)
    first = d.step(1, np.random.default_rng(5))
    for _ in range(20):
        last = d.step(1, np.random.default_rng(6))
    assert last["distill/kl"] < first["distill/kl"]
    assert first["distill/kl"] >= -1e-5 and first["distill/target_shift"] >= -1e-5
    assert 0.0 <= first["distill/target_moved"] <= 1.0
    # At tau = inf the target is the labelling policy -- here, the network
    # itself before any step -- so there is nothing to fit.
    torch.manual_seed(0)
    fresh = ActorCritic(SMALL).eval()
    still = Distiller(fresh, rows, "cpu", lr=3e-3, minibatch=64, target="soft", tau=np.inf)
    m = still.step(1, np.random.default_rng(5))
    assert abs(m["distill/kl"]) < 1e-3 and abs(m["distill/target_shift"]) < 1e-6


def test_the_gelu_card_critic_arm_keeps_the_actor_s_gelu() -> None:
    cfg = _arm_config("cards-gelu-128", SMALL)
    assert cfg.critic_kind == "cards" and cfg.ffn == "gelu" and cfg.critic_d == 128
    assert _arm_config("cards-128", SMALL).ffn == "swiglu"
    net = ActorCritic(cfg)
    assert type(net.critic).__name__ == "CardCritic"


def test_soft_targets_skip_the_worlds_an_adaptive_search_did_not_need() -> None:
    rng = np.random.default_rng(0)
    prior = np.log(np.full((2, 4), 0.25, dtype=np.float32))
    top = np.array([[0, 1, 2], [3, 1, -1]])
    scores = rng.normal(size=(2, 6, 3)).astype(np.float32)
    scores[1, :, 2] = np.nan            # a padded column
    padded = scores.copy()
    padded[0, 2:, :] = np.nan           # row 0 needed only two worlds
    trimmed = scores.copy()
    trimmed[0, 2:, :] = trimmed[0, :2, :].mean(axis=0)  # same mean, all worlds
    np.testing.assert_allclose(soft_targets(prior, top, padded, 2.0),
                               soft_targets(prior, top, trimmed, 2.0), rtol=1e-6)


def test_adaptive_labels_record_their_world_counts() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=48, n_layers_history=1, n_layers_query=1, n_heads=4, d_ff=96,
                      critic_d=32, critic_layers=1, max_candidates=16)
    net = ActorCritic(cfg).eval()

    class _Start:
        def __init__(self, s):
            self._s = s

        def state(self):
            return self._s.clone()

    starts = [_Start(deal(np.random.default_rng(i))[0]) for i in range(2)]
    search = SearchConfig(worlds=2, top_k=3, confident=1.1, max_worlds=6, resolve_z=50.0)
    rows, stats = generate(net, starts, search, np.random.default_rng(0), "cpu", cfg,
                           max_rows=6)
    assert rows.search_scores.shape[1] == 6
    # Worlds come in steps of 2 up to 6. A gap that is the same in every
    # world has no spread, so it settles early; any other cannot reach z 50.
    used = (~np.isnan(rows.search_scores)).any(axis=2).sum(axis=1)
    assert set(used.tolist()) <= {2, 4, 6} and used.max() == 6
    assert stats["search_worlds_mean"] == used.mean()
    t = soft_targets(rows.prior_logp, rows.search_top, rows.search_scores, 2.0)
    assert np.isfinite(t).all() and np.allclose(t.sum(axis=1), 1.0, atol=1e-5)
