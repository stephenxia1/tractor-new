"""Two independent searches of the same positions: the labels' own noise.
(2026-11-25; a measurement only -- these labels never train a run.)

``train/distill.generate`` labels each position with one search over
``--worlds`` sampled deals. This plays hands the same way (the
checkpoint's own declarations and burials, the policy sampling every
move, search acting where no move has ``--confident`` of the mass), but
scores every searched position on ``2 * --worlds`` worlds at once and
keeps the two halves apart: draw A (the first ``--worlds``) and draw B
(the rest) are two independent searches of one position, with the same
candidates (the policy's top ``--top-k``, which do not depend on the
worlds). Draw A is stored exactly as ``generate`` stores a label, so
``distill.rows_from`` reads these shards; draw B's scores and choice sit
beside it (``search_scores_b``, ``target_b``), with each row's deal id
(``deal``) so a fit can hold out whole deals.

    python scripts/label_draws.py --checkpoint step_0006000.pt \\
        --out-dir runs/dfit/soft6000 --hands 1600 --workers 32 --task 0
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

PACKED = ("history", "context", "unseen", "planes", "cards", "candidates",
          "candidate_mask", "privileged")


def label_worker(args: tuple) -> dict:
    checkpoint, hands, seed, worlds, top_k, confident, out, deal_base = args
    import torch

    torch.set_num_threads(1)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from tractor.eval.search import CandidatePolicy, SearchConfig, sample_world, search_move
    from tractor.nn.features import Cache
    from tractor.train import starts as S
    from tractor.train.buffer import obs_batch_from_arrays
    from tractor.train.labels import load_agent
    from tractor.train.rollout import _InFlight, _evaluate, _pack

    device = torch.device("cpu")
    net, declare_net, bury_net, cfg, _step = load_agent(checkpoint)
    rng = np.random.default_rng(seed)
    cache = Cache()
    pre = S.PrePlayConfig(random_burial_frac=0.0, burial="policy")
    starts, _rows, _st = S.make_starts(rng, hands, net, declare_net, device, pre=pre,
                                       cache=cache, bury_net=bury_net)
    search = SearchConfig(worlds=2 * worlds, top_k=top_k, confident=confident)
    policy = CandidatePolicy(net, cache, cfg, device)
    fast = policy.fast
    keep: dict[str, list] = {k: [] for k in (*PACKED, "history_len", "target", "target_b",
                                             "prior_top", "prior_logp", "search_top",
                                             "search_scores", "search_scores_b", "deal")}
    decisions = searched = 0
    t0 = time.perf_counter()
    net.eval()
    for d, start in enumerate(starts):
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
            with torch.no_grad():
                if fast is not None:
                    logits = fast.logits(obs)
                else:
                    priv = torch.from_numpy(packed.privileged[None].astype(np.float32))
                    logits = _evaluate(net, obs, priv)[0].logits
                logp = torch.log_softmax(logits.float(), dim=-1)[0, :n].cpu().numpy()
            decisions += 1
            top = int(np.argmax(logp))
            if n > 1 and float(np.exp(logp[top])) < confident:
                seat = int(state.to_act)
                ws = [sample_world(state, seat, rng) for _ in range(2 * worlds)]
                details: dict = {}
                _index, did = search_move(net, state, list(moves.moves[:n]), logp, search, rng,
                                          cache, cfg, device, worlds=ws, details=details,
                                          policy=policy)
                if did:
                    searched += 1
                    tried = list(details["top"])
                    sc = np.asarray(details["scores"], dtype=np.float32).reshape(-1, len(tried))
                    a, b = sc[:worlds], sc[worlds:]
                    # Ties go to the policy's order, as search_plays breaks them.
                    choice_a = tried[int(np.argmax(a.mean(axis=0)))]
                    choice_b = tried[int(np.argmax(b.mean(axis=0)))]
                    cols = np.full(top_k, -1, dtype=np.int64)
                    cols[: len(tried)] = tried
                    pa = np.full((worlds, top_k), np.nan, dtype=np.float32)
                    pb = np.full((worlds, top_k), np.nan, dtype=np.float32)
                    pa[:, : len(tried)] = a
                    pb[:, : len(tried)] = b
                    prior = np.full(packed.candidate_mask.shape[0], -np.inf, dtype=np.float32)
                    prior[:n] = logp
                    for name in PACKED:
                        keep[name].append(getattr(packed, name))
                    keep["history_len"].append(packed.history_len)
                    keep["target"].append(choice_a)
                    keep["target_b"].append(choice_b)
                    keep["prior_top"].append(top)
                    keep["prior_logp"].append(prior)
                    keep["search_top"].append(cols)
                    keep["search_scores"].append(pa)
                    keep["search_scores_b"].append(pb)
                    keep["deal"].append(deal_base + d)
            p = np.exp(logp - logp.max())
            state.step(moves.moves[int(rng.choice(n, p=p / p.sum()))])
    arrays = {k: (np.asarray(v, dtype=np.int64) if k in ("history_len", "target", "target_b",
                                                           "prior_top", "deal")
                  else np.stack(v)) for k, v in keep.items()}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, out)
    return {"out": str(out), "hands": hands, "decisions": decisions, "searched": searched,
            "rows": int(len(arrays["target"])), "seconds": time.perf_counter() - t0}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--hands", type=int, default=1600, help="per task")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--task", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--worlds", type=int, default=8, help="per draw")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--confident", type=float, default=0.99)
    a = p.parse_args()

    import multiprocessing as mp

    workers = max(1, min(a.workers, a.hands))
    each = [a.hands // workers + (1 if w < a.hands % workers else 0) for w in range(workers)]
    jobs = [(a.checkpoint, each[w], [a.seed, a.task, w], a.worlds, a.top_k, a.confident,
             str(Path(a.out_dir) / f"draws_t{a.task:02d}_w{w:02d}.npz"),
             (a.task * 1000 + w) * 100000) for w in range(workers) if each[w] > 0]
    t0 = time.perf_counter()
    if len(jobs) == 1:
        results = [label_worker(jobs[0])]
    else:
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            results = pool.map(label_worker, jobs)
    total = {k: sum(r[k] for r in results) for k in ("hands", "decisions", "searched", "rows")}
    print(json.dumps({"checkpoint": a.checkpoint, "task": a.task, "workers": len(jobs),
                      "worlds_per_draw": a.worlds, "top_k": a.top_k, "confident": a.confident,
                      "seconds": time.perf_counter() - t0, **total}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
