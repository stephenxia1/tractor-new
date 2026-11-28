"""Fit a checkpoint's policy to a fixed label set: why does distillation stall?
(2026-11-25; a measurement only -- the labels never train a run.)

In the soft and adapt runs ``ppo/distill/kl`` sat near 0.28 nats from
step 5000 to 6000. Labels there are fresh from the live policy, so a flat
KL cannot tell a policy that cannot fit them from labels that are noise.
This fits a frozen checkpoint to a fixed set (``scripts/label_draws.py``:
two independent 8-world searches of every position) with
``distill.Distiller``'s loss -- cross-entropy toward ``soft_targets`` at
``--tau`` on the actor alone, AdamW, bf16, gradient norm 0.5 -- and logs,
from step 0:

* train KL(t_A || policy) on a fixed sample of the training rows;
* held-out KL(t_A || policy) on whole deals kept out of the fit, and
  against draw B and the 16-world target (both halves' worlds);
* how often the policy's top move is t_A's.

A target of ``wN`` fits to the first N of draw A's worlds alone (scores are
kept per world), so the same positions measure what fewer worlds would give.

Suit renaming (2026-11-27, ``nn/suitperm.py``): an arm ``target:lr:aug``
with ``aug`` = ``offsuit`` or ``full`` trains every minibatch row under a
random suit permutation (``none``, the default, as before); a fourth field
seeds the minibatch order apart from the split (a replicate). Every
evaluation also scores the held-out rows under one fixed random renaming
each (``heldout_perm``) and how far the renamed prediction sits from the
plain one (``consistency``, KL(p || p_renamed)); the last also scores the
prediction averaged over all 24 renamings (``heldout_sym``), and writes the
per-row held-out KLs beside ``--out`` for paired, deal-clustered comparisons
(``--dump-rows``). Since the soft targets keep the labelling policy's own
probabilities on every move search did not try, a KL to them also rewards
copying that policy's suit-specific quirks, which renaming removes; every
evaluation therefore also reports ``regret_top``/``regret_mean``: points lost
against the best tried move by the policy's choice among the tried moves,
on the 16-world values, which no quirk of the labelling policy enters.

The labels' own noise, from the two draws: KL(t_A || t_B) (about twice
the floor a policy fitted to one draw can reach on new positions), and
KL(t_A || p0), how far search moves the target from the labelling
policy (training's ``distill/target_shift``).

    python scripts/distill_fit.py --checkpoint step_0006000.pt \\
        --labels 'runs/dfit/soft6000/draws_*.npz' --arms a:1e-4,a:3e-4,16:1e-4 \\
        --steps 6000 --out fit.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

FIELDS = ("history", "history_len", "context", "unseen", "planes", "cards", "candidates",
          "candidate_mask")


def load(pattern: str) -> dict[str, np.ndarray]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    parts = []
    for p in paths:
        with np.load(p) as z:
            parts.append({k: z[k] for k in z.files})
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def kl_np(t: np.ndarray, q_log: np.ndarray) -> np.ndarray:
    """Per row KL(t || q), q given as log-probabilities (-inf allowed where t is 0)."""
    pos = t > 0
    lt = np.log(np.where(pos, t, 1.0))
    lq = np.where(pos, q_log, 0.0)
    return np.where(pos, t * (lt - lq), 0.0).sum(axis=1)


def _log(t: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(t.astype(np.float64))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--labels", required=True, help="glob of label_draws.py shards")
    p.add_argument("--tau", type=float, default=2.0)
    p.add_argument("--arms", default="a:1e-4,a:3e-4",
                   help="target:lr[:aug[:order_seed]], target a (one 8-world draw), 16 (both "
                        "draws) or wN (the first N worlds of draw A); aug none, offsuit or full")
    p.add_argument("--dump-rows", action="store_true",
                   help="write each arm's per-row held-out KLs at the last step to "
                        "<out>.<arm>.npz")
    p.add_argument("--no-sym", action="store_true",
                   help="skip the 24-renaming average at the last step")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--eval-at", default="0,50,100,250,500,1000,2000,3000,4500,6000")
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--heldout-frac", type=float, default=0.2)
    p.add_argument("--train-frac", type=float, default=1.0,
                   help="fit on this share of the training deals (a learning curve in data)")
    p.add_argument("--train-eval-rows", type=int, default=8192)
    p.add_argument("--heldout-rows", type=int, default=16384)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    from tractor.nn import suitperm as SP
    from tractor.nn.model import ActorCritic, ModelConfig, load_model
    from tractor.train.buffer import obs_batch_from_arrays
    from tractor.train.distill import _world_mean, soft_targets

    device = torch.device(a.device)
    amp = device.type == "cuda"
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def write(row: dict) -> None:
        print(json.dumps(row), flush=True)
        with out_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    t0 = time.perf_counter()
    z = load(a.labels)
    n_rows = len(z["target"])
    t_a = soft_targets(z["prior_logp"], z["search_top"], z["search_scores"], a.tau)
    t_b = soft_targets(z["prior_logp"], z["search_top"], z["search_scores_b"], a.tau)
    t_16 = soft_targets(z["prior_logp"], z["search_top"],
                        np.concatenate([z["search_scores"], z["search_scores_b"]], axis=1), a.tau)
    lp0 = z["prior_logp"].astype(np.float64)
    m = 0.5 * (t_a + t_b)
    noise = {
        "rows": n_rows, "deals": int(len(np.unique(z["deal"]))),
        "load_s": time.perf_counter() - t0,
        "kl_a_p0": float(kl_np(t_a, lp0).mean()),  # training's distill/target_shift
        "kl_a_b": float(kl_np(t_a, _log(t_b)).mean()),
        "kl_b_a": float(kl_np(t_b, _log(t_a)).mean()),
        "kl_a_mean_ab": float(kl_np(t_a, _log(m)).mean()),
        "kl_a_16": float(kl_np(t_a, _log(t_16)).mean()),
        "kl_16_p0": float(kl_np(t_16, lp0).mean()),
        "top_a_eq_b": float((t_a.argmax(1) == t_b.argmax(1)).mean()),
        "top_a_eq_p0": float((t_a.argmax(1) == z["prior_top"]).mean()),
        "choice_a_eq_b": float((z["target"] == z["target_b"]).mean()),
        "entropy_a": float(-np.where(t_a > 0, t_a * np.log(np.maximum(t_a, 1e-30)), 0).sum(1).mean()),
    }
    # Search values per tried candidate, points (draw A, draw B, all 16 worlds). The
    # soft targets are anchored on the labelling policy p0 -- every untried candidate
    # keeps p0's probability -- so a KL to them also scores how well a policy copies
    # p0's own quirks. Regret, in points, among the moves search tried is not: the
    # best tried move's value less the value of the policy's choice there (``top``,
    # its argmax within the tried set) or its expectation (``mean``, the policy
    # renormalised to the tried set), scored on the 16-world means.
    valid = z["search_top"] >= 0
    q_a = _world_mean(z["search_scores"])
    q_b = _world_mean(z["search_scores_b"])
    q16 = _world_mean(np.concatenate([z["search_scores"], z["search_scores_b"]], axis=1))
    rows_ = np.arange(n_rows)

    def regret_np(q: np.ndarray, choice: np.ndarray) -> np.ndarray:
        best = np.where(valid, q, -np.inf).max(1)
        return best - q[rows_, choice]

    neg = np.where(valid, 0.0, -np.inf)
    p0_s = np.where(valid, lp0[rows_[:, None], np.where(valid, z["search_top"], 0)], -np.inf)
    noise.update({
        # The labels' own headroom, scored on worlds the choice never saw: search's
        # pick from draw A against the policy's top tried move, both on draw B.
        "regret_b_label": float(regret_np(q_b, (q_a + neg).argmax(1)).mean()),
        "regret_b_p0_top": float(regret_np(q_b, p0_s.argmax(1)).mean()),
        "regret_16_p0_top": float(regret_np(q16, p0_s.argmax(1)).mean()),
    })
    write({"kind": "noise", "tau": a.tau, **noise})

    # Whole deals held out.
    rng = np.random.default_rng(a.seed)
    deals = np.unique(z["deal"])
    held = set(rng.choice(deals, size=max(1, int(len(deals) * a.heldout_frac)), replace=False).tolist())
    is_held = np.array([d in held for d in z["deal"]])
    held_idx = np.nonzero(is_held)[0]
    # The held-out sample first, so every --train-frac scores the same rows.
    ho_eval = rng.choice(held_idx, size=min(a.heldout_rows, len(held_idx)), replace=False)
    if a.train_frac < 1.0:
        rest = np.array(sorted(set(deals.tolist()) - held))
        kept = set(np.random.default_rng(a.seed + 2).choice(
            rest, size=max(1, int(len(rest) * a.train_frac)), replace=False).tolist())
        train_idx = np.nonzero(np.array([d in kept for d in z["deal"]]))[0]
    else:
        train_idx = np.nonzero(~is_held)[0]
    tr_eval = rng.choice(train_idx, size=min(a.train_eval_rows, len(train_idx)), replace=False)
    write({"kind": "split", "train_rows": int(len(train_idx)), "heldout_rows": int(len(held_idx)),
           "heldout_deals": len(held), "train_frac": a.train_frac})

    renamed_fields = ("history", "context", "unseen", "planes", "cards", "candidates")

    def obs_of(idx: np.ndarray, perm: np.ndarray | None = None):
        rows = {k: z[k][idx] for k in FIELDS}
        if perm is not None:
            rows.update(SP.permute_rows(perm, **{k: rows[k] for k in renamed_fields}))
        return obs_batch_from_arrays(*(rows[k] for k in FIELDS), device=device)

    # One fixed renaming per held-out row (any of the 24), the same for every arm.
    ho_perm = np.random.default_rng(a.seed + 3).integers(0, SP.N_PERMS, size=len(ho_eval))

    def parse_arm(arm: str) -> tuple[str, float, str, int]:
        parts = arm.split(":")
        which, lr = parts[0], float(parts[1])
        aug = parts[2] if len(parts) > 2 else "none"
        if aug not in SP.MODES:
            raise SystemExit(f"unknown augmentation {aug!r} in {arm!r}: {SP.MODES}")
        order = int(parts[3]) if len(parts) > 3 else a.seed + 1
        return which, lr, aug, order

    targets = {"a": t_a, "b": t_b, "16": t_16}
    worlds = z["search_scores"].shape[1]
    for arm in a.arms.split(","):
        which = parse_arm(arm)[0]
        if which in targets:
            continue
        if not (which[:1] == "w" and which[1:].isdigit() and 1 <= int(which[1:]) <= worlds):
            raise SystemExit(f"unknown target {which!r}: a, b, 16 or w1..w{worlds}")
        t_w = soft_targets(z["prior_logp"], z["search_top"], z["search_scores"][:, : int(which[1:])],
                           a.tau)
        targets[which] = t_w
        # Draw B shares none of these worlds: its top-move agreement is a fair noise reading.
        write({"kind": "noise_target", "target": which, "worlds": int(which[1:]),
               "kl_t_p0": float(kl_np(t_w, lp0).mean()),
               "top_t_eq_b": float((t_w.argmax(1) == t_b.argmax(1)).mean()),
               "top_t_eq_p0": float((t_w.argmax(1) == z["prior_top"]).mean()),
               "entropy_t": float(-np.where(t_w > 0, t_w * np.log(np.maximum(t_w, 1e-30)),
                                            0).sum(1).mean())})

    def kl_rows(t: torch.Tensor, logp: torch.Tensor) -> torch.Tensor:
        pos = t > 0
        return torch.where(pos, t * (torch.log(torch.where(pos, t, torch.ones_like(t))) - logp),
                           torch.zeros_like(t)).sum(1)

    st_t = torch.from_numpy(np.where(valid, z["search_top"], 0))
    valid_t = torch.from_numpy(valid)
    q16_t = torch.from_numpy(np.where(valid, q16, 0.0).astype(np.float32))

    def regret_rows(logp: torch.Tensor, j: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-row regret (points, 16-world values) of the policy among the tried moves:
        its top tried move, and its expectation renormalised to the tried set."""
        jt = torch.from_numpy(j)
        cols, ok, q = st_t[jt].to(device), valid_t[jt].to(device), q16_t[jt].to(device)
        lp = torch.where(ok, logp.gather(1, cols), torch.full_like(q, -torch.inf))
        best = torch.where(ok, q, torch.full_like(q, -torch.inf)).max(1).values
        top = best - q.gather(1, lp.argmax(1, keepdim=True)).squeeze(1)
        mean = best - (torch.softmax(lp, dim=1) * q).sum(1)
        return top, mean

    def forward_logp(actor, j: np.ndarray, perm: np.ndarray | None = None) -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = actor(obs_of(j, perm))
        return out.log_probs.float()

    def evaluate(actor, idx: np.ndarray, against: tuple[str, ...],
                 perm: np.ndarray | None = None, keep: dict | None = None) -> dict:
        """Mean KLs over ``idx``; ``perm`` renames each row first (targets
        are per candidate, so they carry over). ``keep`` collects per-row
        KLs (and, with ``perm``, the plain-vs-renamed consistency)."""
        actor.eval()
        per = {k: [] for k in against}
        per["regret_top"], per["regret_mean"] = [], []
        cons: list = []
        agree = ent = 0.0
        with torch.no_grad():
            for s in range(0, len(idx), 1024):
                j = idx[s: s + 1024]
                logp = forward_logp(actor, j, None if perm is None else perm[s: s + 1024])
                for k in against:
                    per[k].append(kl_rows(torch.from_numpy(targets[k][j]).to(device), logp)
                                  .cpu().numpy())
                r_top, r_mean = regret_rows(logp, j)
                per["regret_top"].append(r_top.cpu().numpy())
                per["regret_mean"].append(r_mean.cpu().numpy())
                agree += float((logp.argmax(1).cpu().numpy() == t_a[j].argmax(1)).sum())
                pr = torch.exp(logp)
                ent += float(-(torch.where(pr > 0, pr * logp, torch.zeros_like(pr))).sum())
                if perm is not None:
                    plain = forward_logp(actor, j)
                    p_plain = torch.exp(plain)
                    cons.append(kl_rows(p_plain, logp).cpu().numpy())
        actor.train()
        n = max(len(idx), 1)
        per_np = {(k if k.startswith("regret") else f"kl_{k}"): np.concatenate(v)
                  for k, v in per.items()}
        if keep is not None:
            keep.update(per_np)
            if cons:
                keep["consistency"] = np.concatenate(cons)
        row = {**{k: float(v.mean()) for k, v in per_np.items()},
               "top_eq_a": agree / n, "entropy": ent / n}
        if cons:
            row["consistency"] = float(np.concatenate(cons).mean())
        return row

    def evaluate_sym(actor, idx: np.ndarray, against: tuple[str, ...],
                     keep: dict | None = None) -> dict:
        """The prediction averaged over all 24 renamings of each row."""
        actor.eval()
        per = {k: [] for k in against}
        per["regret_top"], per["regret_mean"] = [], []
        agree = 0.0
        with torch.no_grad():
            for s in range(0, len(idx), 1024):
                j = idx[s: s + 1024]
                # In log space: a probability can underflow in every renaming.
                stack = torch.stack([forward_logp(actor, j, np.full(len(j), p))
                                     for p in range(SP.N_PERMS)])
                logp = torch.logsumexp(stack, dim=0) - float(np.log(SP.N_PERMS))
                for k in against:
                    per[k].append(kl_rows(torch.from_numpy(targets[k][j]).to(device), logp)
                                  .cpu().numpy())
                r_top, r_mean = regret_rows(logp, j)
                per["regret_top"].append(r_top.cpu().numpy())
                per["regret_mean"].append(r_mean.cpu().numpy())
                agree += float((logp.argmax(1).cpu().numpy() == t_a[j].argmax(1)).sum())
        actor.train()
        per_np = {(k if k.startswith("regret") else f"kl_{k}"): np.concatenate(v)
                  for k, v in per.items()}
        if keep is not None:
            keep.update(per_np)
        return {**{k: float(v.mean()) for k, v in per_np.items()},
                "top_eq_a": agree / max(len(idx), 1)}

    blob = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    eval_at = sorted({int(x) for x in a.eval_at.split(",")} | {a.steps})
    for arm_i, arm in enumerate(a.arms.split(",")):
        which, lr, aug, order = parse_arm(arm)
        net = ActorCritic(cfg)
        load_model(net, blob["model"])
        net.to(device)
        actor = getattr(net, "actor", net)
        params = [q for q in actor.parameters() if q.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        tgt = targets[which]
        brng = np.random.default_rng(order)
        arng = np.random.default_rng([order, 7])  # renamings, apart from the row draws
        actor.train()
        t1 = time.perf_counter()
        for step in range(a.steps + 1):
            if step in eval_at:
                last = step == a.steps
                keep_ho: dict = {}
                keep_perm: dict = {}
                keep_sym: dict = {}
                tr = evaluate(actor, tr_eval, (which,))
                ho = evaluate(actor, ho_eval, ("a", "b", "16"), keep=keep_ho)
                hp = evaluate(actor, ho_eval, ("a", "16"), perm=ho_perm, keep=keep_perm)
                row = {"kind": "fit", "arm": arm, "aug": aug, "step": step,
                       "epochs": step * a.minibatch / len(train_idx),
                       "train": tr, "heldout": ho, "heldout_perm": hp}
                # The checkpoint itself (step 0 of the first arm) and every arm's end.
                if (last or (step == 0 and arm_i == 0)) and not a.no_sym:
                    row["heldout_sym"] = evaluate_sym(actor, ho_eval, ("a", "16"),
                                                      keep=keep_sym if last else None)
                row["seconds"] = time.perf_counter() - t1
                write(row)
                if last and a.dump_rows:
                    tag = arm.replace(":", "_")
                    np.savez(out_path.with_name(out_path.stem + f".{tag}.npz"),
                             rows=ho_eval, deal=z["deal"][ho_eval], perm=ho_perm,
                             **{f"plain_{k}": v for k, v in keep_ho.items()},
                             **{f"perm_{k}": v for k, v in keep_perm.items()},
                             **{f"sym_{k}": v for k, v in keep_sym.items()})
            if step == a.steps:
                break
            j = brng.choice(train_idx, size=a.minibatch)
            t = torch.from_numpy(tgt[j]).to(device)
            perm = None if aug == "none" else SP.sample_perms(arng, z["context"][j], aug)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                out = actor(obs_of(j, perm))
            ce = -(t * out.log_probs.float()).sum(dim=1).mean()
            opt.zero_grad(set_to_none=True)
            ce.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
        del net, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
