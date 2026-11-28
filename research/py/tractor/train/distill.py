"""Expert iteration: train the policy toward its own search's choices.

Search (``eval/search.py``) adds +0.03 to +0.05 win against the fair bots
at every checkpoint measured (README, *A zero bot that beats the fair
search bots*): sampled deals consistent with the seat's view, each of
the policy's top candidates played forward, the critic's value at the
leaves. That is a policy-improvement operator built only from the
policy, the critic and the rules -- zero, as AlphaZero's search is.
This module turns it into training signal.

``generate`` plays hands from training-distribution starts with the
policy, sampling each move as training does (so the positions are the
learner's own), and wherever search would act -- more than one move and
no move above ``search.confident`` -- runs it and records the position
with search's choice, the policy's own probabilities there, and every
world's score of every candidate search tried. ``Distiller`` then fits
the actor to those labels with a cross-entropy step of its own, beside
the PPO update (its own optimiser, so the PPO optimiser's state and any
CUDA graphs captured around it are left alone).

Two kinds of target (``Distiller(target=...)``):

* ``choice`` -- search's chosen move, one-hot: every round before
  2026-11-24. Search overrules the policy on ~half the positions it acts
  on, and a second search of the same position disagrees with the first
  on ~28% (README, "Distillation flattened the policy"), so the policy is
  trained hard toward choices search's few worlds cannot make, and
  flattens.
* ``soft`` (``soft_targets``) -- the labelling policy itself, with the
  probability it gave the candidates search tried shared out again by
  their search values: ``p0(a) * exp(q(a) / tau)`` within that set,
  renormalised to the set's own mass, and every other candidate left as
  it was. A gap of ``tau`` points between two tried moves shifts their
  odds by a factor of ``e``; moves search cannot tell apart keep the
  policy's preference. The target is fixed per label (it is the
  labelling policy's, not the current one's), so refitting a label many
  times converges on it rather than compounding toward search's argmax.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass, fields
from typing import Any, Mapping

import numpy as np
import torch

from ..eval.search import SearchConfig, search_move
from ..nn.features import Cache
from ..nn.model import ModelConfig
from .buffer import obs_batch_from_arrays
from .rollout import _InFlight, _evaluate, _pack

__all__ = ["DistillRows", "NoLabels", "generate", "load_rows", "rows_from", "concat_rows",
           "soft_targets", "Distiller", "TARGETS"]

TARGETS = ("choice", "soft")


class NoLabels(RuntimeError):
    """``generate`` kept no label: search acted on no decision, or with
    ``agree`` no two searches agreed. Still a ``RuntimeError``, as before."""


@dataclass
class DistillRows:
    """Positions where search acted, as the rollout packs them, the index
    of the candidate search chose, and what a soft target is made from."""

    history: np.ndarray  # float16[R, H, D]
    history_len: np.ndarray  # int64[R]
    context: np.ndarray  # float16[R, ...]
    unseen: np.ndarray
    planes: np.ndarray
    cards: np.ndarray
    candidates: np.ndarray  # float16[R, C, 54]
    candidate_mask: np.ndarray  # bool[R, C]
    privileged: np.ndarray  # float16[R, ...]
    target: np.ndarray  # int64[R]
    prior_top: np.ndarray  # int64[R], the policy's own argmax there
    # Written from 2026-11-24 on; None in older shards, which ``choice``
    # targets still read.
    # float32[R, C]: the labelling policy's log-probabilities, -inf past the list.
    prior_logp: np.ndarray | None = None
    # int64[R, K]: the candidates search tried, in the policy's order; -1 pads
    # (a list shorter than top_k).
    search_top: np.ndarray | None = None
    # float32[R, W, K]: each world's score of each tried candidate, in points
    # for the searching team (``search_plays``); NaN where ``search_top`` pads.
    search_scores: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.target)

    def save(self, path: str) -> None:
        np.savez(path, **{f.name: getattr(self, f.name) for f in fields(self)
                          if getattr(self, f.name) is not None})

    @property
    def has_values(self) -> bool:
        """Carries what ``soft_targets`` needs."""
        return self.prior_logp is not None and self.search_top is not None \
            and self.search_scores is not None


_OPTIONAL = frozenset(f.name for f in fields(DistillRows) if f.default is None)


def rows_from(z: Mapping[str, np.ndarray]) -> DistillRows:
    """A shard as ``np.load`` opens it; the soft-target fields may be absent."""
    names = set(z.files) if hasattr(z, "files") else set(z)
    return DistillRows(**{f.name: z[f.name] for f in fields(DistillRows)
                          if f.name in names or f.name not in _OPTIONAL})


def concat_rows(parts: list[DistillRows]) -> DistillRows:
    """``parts`` end to end. A soft-target field is kept only if every part
    has it (a window mixing old and new shards trains ``choice`` only)."""
    out: dict[str, Any] = {}
    for f in fields(DistillRows):
        got = [getattr(p, f.name) for p in parts]
        out[f.name] = None if any(g is None for g in got) else np.concatenate(got)
    return DistillRows(**out)


def load_rows(pattern: str) -> DistillRows:
    """Every shard matching ``pattern``, concatenated."""
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no distillation shards match {pattern}")
    parts = []
    for p in paths:
        with np.load(p) as z:
            parts.append(rows_from(z))
    return concat_rows(parts)


def _world_mean(search_scores: np.ndarray) -> np.ndarray:
    """float64[R, K]: each tried move's mean over the worlds it was scored
    in, NaN padding skipped (0 where a column was never scored)."""
    sc = search_scores.astype(np.float64)
    seen = ~np.isnan(sc)
    total = np.where(seen, sc, 0.0).sum(axis=1)
    return total / np.maximum(seen.sum(axis=1), 1)


def soft_targets(prior_logp: np.ndarray, search_top: np.ndarray,
                 search_scores: np.ndarray, tau: float) -> np.ndarray:
    """float32[R, C]: the labelling policy, with the mass of the candidates
    search tried shared out again by their search values.

    With ``p0 = exp(prior_logp)``, ``S`` a row's tried candidates and
    ``q(a)`` the mean of ``a``'s scores over the worlds (points):

        t(a) = p0(a)                                     a not in S
        t(a) = p0(S) * p0(a) exp(q(a)/tau) / sum_S p0 exp(q/tau)    a in S

    ``tau`` = inf gives ``p0`` back; ``tau`` -> 0 puts all of ``S``'s mass
    on its best-scoring move. Rows sum to one; candidates past the list
    get zero.
    """
    p0 = np.exp(prior_logp.astype(np.float64))
    n_rows, _k = search_top.shape
    valid = search_top >= 0
    col = np.where(valid, search_top, 0)
    rows = np.arange(n_rows)[:, None]
    p_s = np.where(valid, p0[rows, col], 0.0)
    # Padded columns are NaN in every world; a tried column is NaN only in
    # the worlds an adaptive search did not need (rows past its count).
    q = _world_mean(search_scores)
    q = np.where(valid, q, 0.0)
    z = np.where(valid, np.log(np.maximum(p_s, 1e-300)) + q / float(tau), -np.inf)
    z -= z.max(axis=1, keepdims=True)
    w = np.where(valid, np.exp(z), 0.0)
    w /= w.sum(axis=1, keepdims=True)
    share = p_s.sum(axis=1, keepdims=True) * w
    t = p0.copy()
    # Assign tried columns only: padding repeats column 0 and must not
    # overwrite a tried candidate 0.
    r, k = np.nonzero(valid)
    t[r, search_top[r, k]] = share[r, k]
    return t.astype(np.float32)


def _actor(net: Any) -> Any:
    return getattr(net, "actor", net)


def generate(
    net: Any,
    starts: list,
    search: SearchConfig,
    rng: np.random.Generator,
    device: Any,
    cfg: ModelConfig,
    cache: Cache | None = None,
    max_rows: int | None = None,
    agree: bool = False,
) -> tuple[DistillRows, dict[str, float]]:
    """Play ``starts`` to the end with the policy; label the positions
    where search acts with search's choice, the policy's log-probabilities
    there and every world's score of every tried move. -> (rows, stats).

    ``agree``: search each such position a second time, on worlds of its
    own, and keep the label only where both searches choose the same
    move. Two searches of one position agree on ~72% of them (README,
    "Distillation flattened the policy"); the rest are search choosing
    between moves its few worlds cannot tell apart. Costs a second search
    per label."""
    from ..eval.search import CandidatePolicy

    cache = cache or Cache()
    keep: dict[str, list] = {f.name: [] for f in fields(DistillRows)}
    decisions = searched = changed = agreed = 0
    # An adaptive search (SearchConfig.max_worlds) scores up to max_worlds;
    # fewer are NaN-padded.
    k_max, w_max = int(search.top_k), max(int(search.worlds), int(search.max_worlds))
    net.eval()
    # Search's forward (eval/fastnet.py): the policy's logits computed as
    # the training forward computes them, without the work not read.
    policy = CandidatePolicy(net, cache, cfg, device)
    fast = policy.fast
    for start in starts:
        state = start.state()
        while not state.done:
            moves = state.legal_moves(cap=cfg.max_candidates)
            packed = _pack(_InFlight(state=state, episode=0), cache, cfg, moves=moves)
            n = int(packed.candidate_mask.sum())
            obs = obs_batch_from_arrays(
                packed.history[None], np.array([packed.history_len], dtype=np.int64),
                packed.context[None], packed.unseen[None], packed.planes[None],
                packed.cards[None], packed.candidates[None], packed.candidate_mask[None],
                device=device,
            )
            priv = torch.from_numpy(packed.privileged[None].astype(np.float32)).to(device)
            with torch.no_grad():
                if fast is not None:
                    logits = fast.logits(obs)
                else:
                    logits = _evaluate(net, obs, priv)[0].logits
                logp_all = torch.log_softmax(logits.float(), dim=-1)
            logp = logp_all[0, :n].cpu().numpy()
            decisions += 1
            top = int(np.argmax(logp))
            if n > 1 and float(np.exp(logp[top])) < search.confident:
                details: dict = {}
                index, did = search_move(net, state, list(moves.moves[:n]), logp, search,
                                         rng, cache, cfg, device, policy=policy,
                                         details=details)
                if did:
                    searched += 1
                    changed += int(index != top)
                if did and agree:
                    again, _ = search_move(net, state, list(moves.moves[:n]), logp, search,
                                           rng, cache, cfg, device, policy=policy)
                    did = again == index
                    agreed += int(did)
                if did:
                    for name in ("history", "context", "unseen", "planes", "cards",
                                 "candidates", "candidate_mask", "privileged"):
                        keep[name].append(getattr(packed, name))
                    keep["history_len"].append(packed.history_len)
                    keep["target"].append(index)
                    keep["prior_top"].append(top)
                    # What a soft target is made from (the first search's,
                    # with ``agree``).
                    prior = np.full(packed.candidate_mask.shape[0], -np.inf, dtype=np.float32)
                    prior[:n] = logp
                    tried = details["top"]
                    scores = np.asarray(details["scores"], dtype=np.float32).reshape(
                        -1, len(tried))
                    if not search.worlds <= scores.shape[0] <= w_max or len(tried) > k_max:
                        raise RuntimeError(f"search scored {scores.shape} for {search}")
                    cols = np.full(k_max, -1, dtype=np.int64)
                    cols[: len(tried)] = tried
                    padded = np.full((w_max, k_max), np.nan, dtype=np.float32)
                    padded[: scores.shape[0], : len(tried)] = scores
                    keep["prior_logp"].append(prior)
                    keep["search_top"].append(cols)
                    keep["search_scores"].append(padded)
            # The learner's own move, sampled as the rollout samples it.
            p = np.exp(logp - logp.max())
            state.step(moves.moves[int(rng.choice(n, p=p / p.sum()))])
            if max_rows is not None and len(keep["target"]) >= max_rows:
                break
        if max_rows is not None and len(keep["target"]) >= max_rows:
            break
    if not keep["target"]:
        raise NoLabels("search acted on no decision" + (" both searches agreed on" if agree else ""))
    rows = DistillRows(**{
        name: np.asarray(v, dtype=np.int64) if name in ("history_len", "target", "prior_top")
        else np.stack(v) for name, v in keep.items()})
    # How far apart search found its candidates, and how sure it was: the
    # mean gap between the best and second-best tried move, in points,
    # and that gap's standard error over the worlds (paired: every
    # candidate meets the same worlds).
    tried_cols = ~np.isnan(rows.search_scores).all(axis=1)  # [R, K]
    means = np.where(tried_cols, _world_mean(rows.search_scores), -np.inf)  # [R, K]
    order = np.argsort(-means, axis=1)
    r = np.arange(len(rows))
    gap = means[r, order[:, 0]] - means[r, order[:, 1]]
    diff = rows.search_scores[r, :, order[:, 0]] - rows.search_scores[r, :, order[:, 1]]  # [R, W]
    n_w = (~np.isnan(diff)).sum(axis=1)
    dev = np.where(np.isnan(diff), 0.0, diff - np.nanmean(diff, axis=1, keepdims=True))
    se = np.where(n_w > 1, np.sqrt((dev ** 2).sum(axis=1) / np.maximum(n_w - 1, 1))
                  / np.sqrt(np.maximum(n_w, 1)), 0.0)
    stats = {"decisions": float(decisions), "searched": float(searched),
             "search_changed": float(changed),
             "searched_frac": searched / max(decisions, 1),
             "changed_frac": changed / max(searched, 1),
             "search_gap_mean": float(gap.mean()), "search_gap_se_mean": float(se.mean()),
             "search_worlds_mean": float(n_w.mean())}
    if agree:
        stats.update(search_agreed=float(agreed), agree_frac=agreed / max(searched, 1))
    return rows, stats


class Distiller:
    """Cross-entropy toward search's labels on the actor alone."""

    def __init__(self, net: Any, rows: DistillRows | None, device: Any, lr: float = 1e-5,
                 minibatch: int = 512, coef: float = 1.0, max_grad_norm: float = 0.5,
                 bf16: bool = True, source: str | None = None,
                 window_rows: int = 0, max_age: int = 0, target: str = "choice",
                 tau: float = 1.0, augment: str = "none") -> None:
        """``rows`` fixed for the run, or ``source`` (a shard glob) read by
        ``refresh`` -- the newest shards up to ``window_rows`` rows, none
        older than ``max_age`` steps (0: any age) -- for labels made while
        the run trains (``train/labels.py``). Until a refresh finds any,
        ``step`` does nothing. ``target``: ``choice`` (search's move,
        one-hot) or ``soft`` (``soft_targets`` at ``tau`` points; needs
        shards written since 2026-11-24). ``augment``: each minibatch row
        renamed by a random suit permutation (``nn/suitperm.py``: ``offsuit``
        keeps the trump suit, ``full`` renames it too; ``none`` as before).
        Targets are indexed by candidate and the renaming keeps the
        candidates' order, so they carry over unchanged."""
        from ..nn.suitperm import MODES

        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, not {target!r}")
        if target == "soft" and not float(tau) > 0:
            raise ValueError(f"tau must be positive, not {tau!r}")
        if augment not in MODES:
            raise ValueError(f"augment must be one of {MODES}, not {augment!r}")
        self.target = target
        self.tau = float(tau)
        self.augment = augment
        self.net = net
        self.rows = rows
        self.fresh = None
        if source is not None:
            from .labels import FreshRows

            self.fresh = FreshRows(source, window_rows, max_age)
        self.device = torch.device(device)
        self.minibatch = int(minibatch)
        self.coef = float(coef)
        self.max_grad_norm = float(max_grad_norm)
        self.params = [p for p in _actor(net).parameters() if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        self.amp = bool(bf16) and self.device.type == "cuda"

    def refresh(self, step: int | None = None) -> dict[str, float]:
        """Reload the freshest shards from ``source``; ``step``, the
        trainer's, ages them. -> metrics."""
        if self.fresh is None:
            return {}
        rows, metrics = self.fresh.load(step)
        if rows is not None:
            self.rows = rows
        elif self.fresh.max_age > 0:
            # Every shard is past its age: stop distilling rather than
            # keep fitting the last window, until fresh labels arrive.
            self.rows = None
        return metrics

    def step(self, n_minibatches: int, rng: np.random.Generator) -> dict[str, float]:
        r = self.rows
        if r is None or len(r) == 0:
            return {"distill/rows": 0.0}
        soft = self.target == "soft"
        if soft and not r.has_values:
            raise ValueError("soft targets need label shards that carry search's values "
                             "(written by train/distill.py since 2026-11-24)")
        actor = _actor(self.net)
        actor.train()
        ce_sum = agree_sum = 0.0
        kl_sum = shift_sum = moved_sum = 0.0
        # The PPO update may run as captured CUDA graphs that own the
        # parameters' gradient buffers; this step's backward must not
        # replace them, so they are set aside and put back.
        stash = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        for _ in range(int(n_minibatches)):
            idx = rng.integers(0, len(r), size=min(self.minibatch, len(r)))
            blocks = {"history": r.history[idx], "context": r.context[idx],
                      "unseen": r.unseen[idx], "planes": r.planes[idx], "cards": r.cards[idx],
                      "candidates": r.candidates[idx]}
            if self.augment != "none":
                from ..nn.suitperm import permute_rows, sample_perms

                perm = sample_perms(rng, blocks["context"], self.augment)
                blocks = permute_rows(perm, **blocks)
            obs = obs_batch_from_arrays(
                blocks["history"], r.history_len[idx], blocks["context"], blocks["unseen"],
                blocks["planes"], blocks["cards"], blocks["candidates"],
                r.candidate_mask[idx], device=self.device,
            )
            if soft:
                t_np = soft_targets(r.prior_logp[idx], r.search_top[idx],
                                    r.search_scores[idx], self.tau)
                probs = torch.from_numpy(t_np).to(self.device)
                target = probs.argmax(dim=1)
            else:
                target = torch.from_numpy(r.target[idx]).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.amp):
                out = actor(obs)
            # Finite everywhere: slots past the list sit near MASK_LOGIT,
            # and a soft target is zero there.
            logp = out.log_probs.float()
            if soft:
                ce = -(probs * logp).sum(dim=1).mean()
            else:
                ce = -logp.gather(1, target[:, None]).squeeze(1).mean()
            loss = self.coef * ce
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
            self.opt.step()
            ce_sum += float(ce.detach())
            agree_sum += float((logp.argmax(dim=1) == target).float().mean())
            if soft:
                # KL(t || policy) = cross-entropy - H(t); and how far the
                # targets sit from the labelling policy: KL(t || p0), and
                # how often they move its top move.
                ent = -np.where(t_np > 0, t_np * np.log(np.maximum(t_np, 1e-30)), 0.0).sum(1)
                kl_sum += float(ce.detach()) - float(ent.mean())
                lp0 = np.where(t_np > 0, r.prior_logp[idx], 0.0)
                shift_sum += float((-ent - (t_np * lp0).sum(1)).mean())
                moved_sum += float((t_np.argmax(1) != r.prior_top[idx]).mean())
        for p, g in zip(self.params, stash):
            p.grad = g
        actor.eval()
        n = max(int(n_minibatches), 1)
        out_m = {"distill/ce": ce_sum / n, "distill/agree": agree_sum / n,
                 "distill/rows": float(len(r))}
        if soft:
            out_m.update({"distill/kl": kl_sum / n, "distill/target_shift": shift_sum / n,
                          "distill/target_moved": moved_sum / n})
        return out_m
