"""The research stack without Modal: training, search labels and
evaluation on a machine or a Slurm cluster with a shared filesystem.

    python -m tractor.cluster train --root RUNS --name zero2-dst3 --resume CKPT ... [launch's flags]
    python -m tractor.cluster gen   --checkpoint CKPT --out-dir DIR --shard 0 --hands 1250
    python -m tractor.cluster eval  --checkpoint CKPT --bot smart-v34 --out RECORDS.jsonl

Each subcommand is the body of the Modal function it stands in for, with
the volume replaced by ``--root`` (a run lives in ``ROOT/<name>/``:
``checkpoints/``, ``milestones/``, ``metrics.jsonl``):

* ``train`` -- ``modal_train.py::launch`` and ``::_train``: the same flags,
  mapped to the same ``TrainConfig`` overrides. Milestones (every
  ``--milestone-every`` steps) are copied as each checkpoint is written,
  in place of ``::keep_milestones``. Under Slurm the job id stands in for
  Modal's call id, so a requeued job resumes from the run's newest
  checkpoint rather than starting over.
* ``gen`` -- ``modal_perf.py::_distill_gen``: one shard of expert-iteration
  labels (``train/distill.py``).
* ``eval`` -- ``modal_eval.py::_play``: one checkpoint against one bot on
  ``--deals`` duplicate deals (1540, each bot on deals of its own, by
  default), appended to a JSONL record in the layout
  ``modal_eval.py`` writes (so the pairing scripts read both). A pair
  already in the record is skipped.
* ``follow`` -- CPU processes labelling a training run's newest checkpoint
  into a rolling shard directory (``train/labels.py``).
* ``bakeoff`` -- ``modal_train.py::critic_bakeoff``: critics fitted on a
  checkpoint's own play and scored on hands held out
  (``train/critic_bakeoff.py``).
* ``warmup-arms`` -- card-critic warm-up settings side by side on the same
  rounds of a frozen policy's play, scored against the Monte-Carlo return
  before each round's fit, after a check that the rollout's recorded
  values match the fitting path's (``train/warmup_arms.py``).

research/ycrc/ holds the Slurm scripts that call these.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

FAIR = "smart-v18,smart-v28,smart-v34"
# What `cluster eval` measures by default (since 2026-11-30): the fair bots
# and the two benchmarks above them, smart-v35 and smart-v36 (each on deals
# of its own; eval/bots.py BOT_DEAL_SLOT). FAIR stays the three the older
# tables pool over; the benchmarks are reported bot by bot.
EVAL_BOTS = FAIR + ",smart-v35,smart-v36"
# eval/search.py WORLD_PRIORS, spelled out so the parsers need no torch.
WORLD_PRIORS = ("uniform", "belief")


# --- train ------------------------------------------------------------------


def _train_parser(sub: Any) -> None:
    p = sub.add_parser("train", help="a training run (modal_train.py::launch)")
    p.add_argument("--root", default=os.environ.get("TRACTOR_ROOT", "runs"))
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--hands", type=int, default=1024)
    p.add_argument("--resume", default="")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--milestone-every", type=int, default=250)
    p.add_argument("--wandb", action="store_true")
    # Everything below is modal_train.py::launch's, with its defaults.
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-deals", type=int, default=96)
    p.add_argument("--eval-bots", default="")
    p.add_argument("--eval-bot-deals", type=int, default=24)
    p.add_argument("--eval-bot-workers", type=int, default=8)
    p.add_argument("--eval-bot-budget-s", type=float, default=600.0)
    p.add_argument("--checkpoint-every", type=int, default=125)
    p.add_argument("--rollout-workers", type=int, default=7)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--buffer-capacity", type=int, default=0)
    p.add_argument("--keep-last", type=int, default=24)
    p.add_argument("--anneal-steps", type=int, default=0)
    p.add_argument("--final-level-weight", type=float, default=0.0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--play-phase-steps", type=int, default=250)
    p.add_argument("--declare-phase-steps", type=int, default=0)
    p.add_argument("--declare-hands", type=int, default=1024)
    p.add_argument("--random-burial-frac", type=float, default=0.2)
    p.add_argument("--bury-rounds", type=int, default=8)
    p.add_argument("--bury-consider", type=int, default=0)
    p.add_argument("--length-buckets", type=int, default=0)
    p.add_argument("--prefetch-starts", action="store_true")
    p.add_argument("--bury-evaluator", default="actor")
    p.add_argument("--bury-policy", action="store_true")
    p.add_argument("--restart-schedule", action="store_true")
    p.add_argument("--population", type=int, default=0)
    p.add_argument("--reshuffle-every", type=int, default=10)
    p.add_argument("--pool", type=int, default=0)
    p.add_argument("--arch", default="v5")
    p.add_argument("--forward-chunks", type=int, default=1)
    p.add_argument("--rollout-overlap", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--cuda-graphs", action="store_true")
    p.add_argument("--rollout-forwards", default="")
    p.add_argument("--fixed-shapes", action="store_true")
    p.add_argument("--target-kl", type=float, default=0.0)
    # The actor's card-tracking (belief) auxiliary; PPOConfig's 0.1 unless set.
    p.add_argument("--belief-coef", type=float, default=-1.0)
    # A blend's card critic (--arch v5-blend) at its own learning rate; 0
    # keeps it at --lr with the rest.
    p.add_argument("--critic2-lr", type=float, default=0.0)
    p.add_argument("--bury-samples", type=int, default=1)
    p.add_argument("--bury-lr", type=float, default=0.0)
    p.add_argument("--bury-epochs", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)
    p.add_argument("--minibatch", type=int, default=0)
    p.add_argument("--no-bury-scale-minibatch", dest="bury_scale_minibatch",
                   action="store_false", default=True)
    p.add_argument("--bury-reward", default="critic")
    p.add_argument("--bury-landlords", type=int, default=0)
    p.add_argument("--distill-paths", default="")
    p.add_argument("--distill-coef", type=float, default=1.0)
    p.add_argument("--distill-lr", type=float, default=3e-5)
    p.add_argument("--distill-steps", type=int, default=2)
    p.add_argument("--distill-minibatch", type=int, default=512)
    # Labels made while the run trains (`follow`): reread the newest shards
    # every this many steps, up to --distill-window-rows rows (0: all).
    p.add_argument("--distill-reload-every", type=int, default=0)
    p.add_argument("--distill-window-rows", type=int, default=0)
    # ... and none labelled more than this many steps ago (0: any age).
    p.add_argument("--distill-max-age", type=int, default=0)
    # "soft": the labelling policy reweighted by search's values within the
    # moves search tried (train/distill.py soft_targets), a gap of tau
    # points shifting two moves' odds by e. "choice" is search's move
    # one-hot, as every run before 2026-11-24. Soft at tau 2 is the default
    # since 2026-11-25: two runs from zero2-c1e4 step 5000 beat the plain
    # control by +1.44 and +1.94 points (README, "Levers in flight").
    p.add_argument("--distill-target", default="soft", choices=("choice", "soft"))
    p.add_argument("--distill-tau", type=float, default=2.0)
    # Resuming a checkpoint under a different critic (--arch v5-cards over a
    # v5 checkpoint): fit the fresh critic alone on this many rounds of play
    # by the frozen policy before the first step (train/critic_warmup.py).
    p.add_argument("--critic-warmup-rounds", type=int, default=0)
    p.add_argument("--critic-warmup-lr", type=float, default=3e-4)
    p.add_argument("--critic-warmup-minibatch", type=int, default=256)
    p.add_argument("--critic-warmup-passes", type=int, default=1)
    # Past checkpoints across the table (train/league.py): comma-separated
    # paths, and the share of each round's hands they play in.
    p.add_argument("--league-paths", default="")
    p.add_argument("--league-frac", type=float, default=0.5)
    p.add_argument("--declare-reward", default="critic")
    p.add_argument("--action-space", default="", choices=("", "candidates", "cards"))
    # TrainConfig.seed (torch and numpy); unset keeps its default, which
    # every run before 2026-11-21 trained with.
    p.add_argument("--seed", type=int, default=None)


def _bot_list(spec: str) -> tuple[str, ...]:
    from .eval.bots import resolve_bots

    return resolve_bots([b.strip() for b in spec.split(",") if b.strip()]) if spec else ()


def _soft_target(a: argparse.Namespace) -> dict:
    if not a.distill_tau > 0:
        raise SystemExit("--distill-target soft needs --distill-tau (points, > 0)")
    return {"target": "soft", "tau": a.distill_tau}


def train_overrides(a: argparse.Namespace) -> dict:
    """``TrainConfig`` overrides from launch's flags, exactly as
    ``modal_train.py::launch`` builds them."""
    from .nn.arch import ARCHES

    extra = dict(ARCHES[a.arch])
    if a.action_space:
        # "cards": every play chosen card by card (research/E7.md).
        extra["model"] = {**extra.get("model", {}), "action_space": a.action_space}
    eval_every = a.eval_every
    if a.population:
        eval_every = 0
        extra.update(agents=a.population, reshuffle_every=a.reshuffle_every)
    if a.pool:
        extra["pool"] = a.pool
    extra["forward_chunks"] = a.forward_chunks
    extra["rollout_overlap"] = a.rollout_overlap
    extra["rollout_forwards"] = a.rollout_forwards or ("compiled" if a.compile else "eager")
    return {
        **extra,
        "eval_every": eval_every,
        "eval_deals": a.eval_deals,
        "eval_bots": _bot_list(a.eval_bots),
        "eval_bot_deals": a.eval_bot_deals,
        "eval_bot_workers": a.eval_bot_workers,
        "eval_bot_budget_s": a.eval_bot_budget_s,
        "checkpoint_every": a.checkpoint_every,
        "keep_last": a.keep_last,
        "anneal_steps": a.anneal_steps,
        "final_level_weight": a.final_level_weight,
        "rollout_workers": a.rollout_workers,
        "ppo": {"epochs": a.epochs, "length_buckets": a.length_buckets,
                **({"lr": a.lr} if a.lr else {}),
                **({"minibatch": a.minibatch} if a.minibatch else {}),
                **({"belief_coef": a.belief_coef} if a.belief_coef >= 0 else {}),
                **({"critic2_lr": a.critic2_lr} if a.critic2_lr > 0 else {}),
                "compile": a.compile,
                "cuda_graphs": a.cuda_graphs,
                "fixed_shapes": a.fixed_shapes,
                "target_kl": a.target_kl or None},
        "buffer_capacity": a.buffer_capacity or a.hands * 100,
        "warmup_steps": a.warmup_steps,
        "play_phase_steps": a.play_phase_steps,
        "declare_phase_steps": a.declare_phase_steps,
        "random_burial_frac": a.random_burial_frac,
        "bury_rounds": a.bury_rounds,
        "bury_consider": a.bury_consider,
        "declare": {"hands_per_step": a.declare_hands, "bury_samples": a.bury_samples,
                    "bury_scale_minibatch": a.bury_scale_minibatch,
                    "bury_reward": a.bury_reward, "bury_landlords": a.bury_landlords,
                    "declare_reward": a.declare_reward},
        "bury_train": {k: v for k, v in (("lr", a.bury_lr), ("epochs", a.bury_epochs)) if v},
        "prefetch_starts": a.prefetch_starts,
        "bury_evaluator": a.bury_evaluator,
        "bury_policy": a.bury_policy,
        "restart_schedule": a.restart_schedule,
        "distill": ({"paths": a.distill_paths, "coef": a.distill_coef, "lr": a.distill_lr,
                     "steps": a.distill_steps, "minibatch": a.distill_minibatch,
                     "reload_every": a.distill_reload_every,
                     "window_rows": a.distill_window_rows,
                     **({"max_age": a.distill_max_age} if a.distill_max_age else {}),
                     **(_soft_target(a) if a.distill_target == "soft" else {})}
                    if a.distill_paths else {}),
        **({"critic_warmup": {"rounds": a.critic_warmup_rounds, "lr": a.critic_warmup_lr,
                              "minibatch": a.critic_warmup_minibatch,
                              "passes": a.critic_warmup_passes}}
           if a.critic_warmup_rounds > 0 else {}),
        **({"league": {"paths": [x for x in a.league_paths.split(",") if x],
                       "frac": a.league_frac}}
           if a.league_paths else {}),
        **({"seed": a.seed} if a.seed is not None else {}),
    }


def _keep_milestone(written: Any, milestones: Path, every: int) -> None:
    """Copy ``written`` to ``milestones/`` when its step is a multiple of
    ``every``. On a local or network filesystem the checkpoint is whole by
    the time the training loop reports it."""
    import re

    path = Path(str(written))
    m = re.fullmatch(r"step_(\d+)\.pt", path.name)
    if m is None or every <= 0 or int(m.group(1)) % every:
        return
    milestones.mkdir(parents=True, exist_ok=True)
    out = milestones / path.name
    if out.exists():
        return
    tmp = out.with_suffix(".tmp")
    shutil.copyfile(path, tmp)
    os.replace(tmp, out)
    print(f"kept milestone {path.name}", flush=True)


# A file of this name in the run directory ends the run at its next
# checkpoint: written by hand, or by scripts/convergence.py once the
# milestones stop improving (ycrc/milestone_evals.sh, TRACTOR_AUTO_STOP).
STOP_FILE = "STOP"


class StopRun(Exception):
    """The run directory holds a STOP file: end at the checkpoint just written."""

    def __init__(self, path: Path) -> None:
        super().__init__(str(path))
        self.path = path


def checkpoint_hook(run_dir: Path, every: int) -> Any:
    """``on_checkpoint`` for a run: keep milestones, and stop on a STOP file."""

    def hook(written: Any) -> None:
        _keep_milestone(written, run_dir / "milestones", every)
        path = Path(str(written))
        if path.name != "final.pt" and (run_dir / STOP_FILE).exists():
            raise StopRun(path)

    return hook


def finish_stopped(run_dir: Path, path: Path) -> None:
    """A stopped run's last checkpoint becomes a milestone, whatever its
    step, and ``final.pt``, which is what the followers and a requeued
    job read as the end of the run."""
    _keep_milestone(path, run_dir / "milestones", 1)
    final = run_dir / "checkpoints" / "final.pt"
    tmp = final.with_suffix(".tmp")
    shutil.copyfile(path, tmp)
    os.replace(tmp, final)


def run_train(a: argparse.Namespace) -> int:
    import torch

    from .telemetry import Run
    from .train.loop import TrainConfig, train
    from .train.population import PopulationConfig, train_population
    from .train.relaunch import resolve_resume

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = Path(a.root) / a.name
    ckpt = run_dir / "checkpoints"
    ckpt.mkdir(parents=True, exist_ok=True)
    if (run_dir / STOP_FILE).exists() and (ckpt / "final.pt").exists():
        # Stopped already; a requeue or resubmit must not train on past it.
        print(f"{run_dir / STOP_FILE} and final.pt present: the run is over", flush=True)
        return 0
    # The Slurm job id plays the part of Modal's call id: a requeued job
    # (same id) resumes from the run's newest checkpoint.
    job = os.environ.get("SLURM_JOB_ID")
    resume = resolve_resume(run_dir, a.resume, f"slurm-{job}" if job else None,
                            overwrite=a.overwrite)
    if resume:
        print(f"resuming from {resume}", flush=True)
    overrides = train_overrides(a)
    Config, fit = ((PopulationConfig, train_population) if overrides.get("agents")
                   else (TrainConfig, train))
    cfg = Config(total_steps=a.steps, hands_per_step=a.hands,
                 checkpoint_dir=str(ckpt), **overrides)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    enabled = a.wandb and bool(os.environ.get("WANDB_API_KEY"))
    try:
        with Run(project="tractor-rl", name=a.name,
                 config={**asdict(cfg), "device": device, "gpu": gpu, "slurm_job": job},
                 enabled=enabled, jsonl=str(run_dir / "metrics.jsonl")) as run:
            out = fit(cfg, device=device, run=run, resume=resume or None,
                      on_checkpoint=checkpoint_hook(run_dir, a.milestone_every))
    except StopRun as stop:
        finish_stopped(run_dir, stop.path)
        reason = (run_dir / STOP_FILE).read_text().strip()[:300]
        print(json.dumps({"stopped_at": stop.path.name, "reason": reason}), flush=True)
        return 0
    print(json.dumps({k: v for k, v in out.items() if isinstance(v, (int, float, str))}))
    return 0


# --- gen ----------------------------------------------------------------------


def _gen_parser(sub: Any) -> None:
    p = sub.add_parser("gen", help="one shard of search labels (modal_perf.py::_distill_gen)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shard", type=int,
                   default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    p.add_argument("--hands", type=int, default=1250)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--confident", type=float, default=0.99)
    # Adaptive search budget (eval/search.py SearchConfig.max_worlds): 0 keeps
    # it at --worlds.
    p.add_argument("--max-worlds", type=int, default=0)
    p.add_argument("--resolve-z", type=float, default=2.0)
    # Worlds tilted by the belief head (eval/search.py SearchConfig.world_prior).
    p.add_argument("--world-prior", choices=WORLD_PRIORS, default="uniform")
    # Above 1: that many single-threaded processes on the CPU, one per core
    # (search is cheap there: train/labels.py), merged into the one shard.
    p.add_argument("--workers", type=int, default=1)


def run_gen(a: argparse.Namespace) -> int:
    import numpy as np
    import torch

    from .eval.search import SearchConfig
    from .nn.arch import bury_net_from, declare_net_from
    from .nn.features import Cache
    from .nn.model import ActorCritic, ModelConfig, load_model
    from .train import starts as S
    from .train.distill import generate

    out = Path(a.out_dir) / f"shard_{a.shard:03d}.npz"
    if out.exists():
        print(f"{out} exists; nothing to do", flush=True)
        return 0
    if a.workers > 1:
        from .train.labels import generate_pool

        t0 = time.perf_counter()
        stats = generate_pool(a.checkpoint, a.hands,
                              SearchConfig(worlds=a.worlds, top_k=a.top_k,
                                           confident=a.confident, max_worlds=a.max_worlds,
                                           resolve_z=a.resolve_z, world_prior=a.world_prior),
                              [a.seed, a.shard], a.workers, out)
        print(json.dumps({"checkpoint": a.checkpoint, "shard": a.shard, "hands": a.hands,
                          "workers": a.workers, "seconds": time.perf_counter() - t0,
                          **stats}), flush=True)
        return 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**blob["model_config"])
    net = ActorCritic(cfg).to(dev)
    load_model(net, blob["model"])
    net.eval()
    declare_net = declare_net_from(blob["declare"]).to(dev).eval()
    bury_net = bury_net_from(blob["bury"]).to(dev).eval()
    step = int(blob.get("step", 0))
    del blob
    rng = np.random.default_rng([a.seed, a.shard])
    cache = Cache()
    t0 = time.perf_counter()
    pre = S.PrePlayConfig(random_burial_frac=0.0, burial="policy")
    starts, _rows, _st = S.make_starts(rng, a.hands, net, declare_net, dev, pre=pre,
                                       cache=cache, bury_net=bury_net)
    rows, stats = generate(net, starts, SearchConfig(worlds=a.worlds, top_k=a.top_k,
                                                     confident=a.confident,
                                                     max_worlds=a.max_worlds,
                                                     resolve_z=a.resolve_z,
                                                     world_prior=a.world_prior),
                           rng, dev, cfg, cache)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    rows.save(str(tmp))
    os.replace(tmp, out)
    print(json.dumps({"checkpoint": a.checkpoint, "step": step, "shard": a.shard,
                      "hands": a.hands, "rows": len(rows),
                      "seconds": time.perf_counter() - t0, **stats}), flush=True)
    return 0


# --- eval ---------------------------------------------------------------------


def _eval_parser(sub: Any) -> None:
    p = sub.add_parser("eval", help="one checkpoint against bots (modal_eval.py::_play)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--bots", default=EVAL_BOTS)
    # 1540 deals per bot, each bot on deals of its own: +/-0.65 points and
    # +/-0.010 win per paired milestone comparison, against +/-1.6 / 0.025
    # for the old 770 shared deals (the default since 2026-11-28; README,
    # "Tighter evals"). The first 770 smart-v18 deals are the old records'
    # deals, so tab_evals.py --paired still pairs with them on that prefix.
    # `--deals 770 --no-seed-per-bot` reproduces the old setup, e.g. for a
    # searched eval that must pair with a plain shared-seed one.
    p.add_argument("--deals", type=int, default=1540)
    p.add_argument("--seed", type=int, default=20260923)
    # Each bot on deals of its own, derived from --seed (eval/bots.py
    # bot_deal_seed); the record's `seed` is the bot's. Pooled over the
    # bots that is three times the deals for the same hands played. Pairs
    # only with records measured the same way (smart-v18's deals are
    # --seed's own either way).
    p.add_argument("--seed-per-bot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    p.add_argument("--pre-play", default="agent-policy")
    p.add_argument("--search-worlds", type=int, default=0)
    p.add_argument("--search-top", type=int, default=3)
    p.add_argument("--search-extra-tricks", type=int, default=0)
    p.add_argument("--search-confident", type=float, default=0.9)
    p.add_argument("--search-max-worlds", type=int, default=0)
    p.add_argument("--search-world-prior", choices=WORLD_PRIORS, default="uniform")
    p.add_argument("--candidates", default="host")
    # Processes the shards are spread over (CPU nodes: about half the
    # cores, since each shard's bot host is a process of its own).
    p.add_argument("--procs", type=int, default=1)
    p.add_argument("--out", required=True)


def _load_net(checkpoint: str, device: str) -> tuple[Any, Any]:
    from .nn.model import ActorCritic, ModelConfig, load_model
    from .train.population import read_checkpoint

    blob = read_checkpoint(checkpoint)
    cfg = ModelConfig(**blob["model_config"])
    net = ActorCritic(cfg)
    load_model(net, blob["model"])
    return net.to(device), cfg


def play_pair(checkpoint: str, bot: str, deals: int, seed: int, workers: int,
              pre_play: str, search: dict | None, device: str,
              candidates: str = "host", procs: int = 1) -> dict:
    """``modal_eval.py::_play`` without the volume: the same arguments,
    the same record.

    ``procs`` above 1 spreads the ``workers`` shards over that many
    processes, each with its own copy of the networks: on a CPU node,
    where search runs in each shard's own thread, one process's
    interpreter lock would otherwise serialise them."""
    if procs > 1:
        return _play_pair_procs(checkpoint, bot, deals, seed, workers, pre_play, search,
                                device, candidates, procs)
    stats, cfg, declare_net = _play_shards(checkpoint, bot, deals, seed, workers, pre_play,
                                          search, device, candidates, None)
    return _record(stats, cfg, declare_net is not None, checkpoint, bot, pre_play, search,
                   candidates, seed)


def _record(stats: dict, cfg: Any, declared: bool, checkpoint: str, bot: str, pre_play: str,
            search: dict | None, candidates: str, seed: int) -> dict:
    stats.update(checkpoint=checkpoint, bot=bot, pre_play=pre_play, search=search,
                 # What the network was actually shown: card mode has no list.
                 candidates="cards" if cfg.cards_mode else candidates,
                 declare_net=declared, seed=seed)
    return stats


def _play_shards_worker(args: tuple) -> dict:
    stats, _cfg, _declare = _play_shards(*args)
    return stats


def _play_pair_procs(checkpoint: str, bot: str, deals: int, seed: int, workers: int,
                     pre_play: str, search: dict | None, device: str, candidates: str,
                     procs: int) -> dict:
    import multiprocessing as mp

    from .eval.bots import summarise_hands

    started = time.perf_counter()
    shards = max(1, min(int(workers), int(deals)))
    procs = max(1, min(int(procs), shards))
    jobs = [(checkpoint, bot, deals, seed, workers, pre_play, search, device, candidates,
             [k for k in range(shards) if k % procs == p]) for p in range(procs)]
    with mp.get_context("spawn").Pool(procs) as pool:
        parts = pool.map(_play_shards_worker, jobs)
    merged: dict = {}
    for part in parts:
        merged.update(part["halves"])
    if len(merged) != deals:
        raise RuntimeError(f"asked for {deals} deals, the processes reported {len(merged)}")
    stats = summarise_hands(merged, sum(p["searched"] for p in parts), per_hand=True)
    _net, cfg = _load_net(checkpoint, "cpu")
    stats["seconds"] = time.perf_counter() - started
    declared = pre_play in ("agent", "agent-heur", "agent-critic", "agent-policy")
    return _record(stats, cfg, declared, checkpoint, bot, pre_play, search, candidates, seed)


def _play_shards(checkpoint: str, bot: str, deals: int, seed: int, workers: int,
                 pre_play: str, search: dict | None, device: str, candidates: str,
                 subset: list | None) -> tuple[dict, Any, Any]:
    """One process's part of an evaluation: ``subset`` of the shards, or
    all of them. -> ``(stats, cfg, declare_net)``; with a subset the
    stats are the raw hands."""
    import torch

    from .eval.bots import play_against_bot
    from .eval.search import SearchConfig
    from .sim.bury import BuryConfig

    torch.set_num_threads(1)
    net, cfg = _load_net(checkpoint, device)
    net.eval()
    host_pre = "agent" if pre_play.startswith("agent") else pre_play
    declare_net = bury_net = None
    if pre_play in ("agent", "agent-heur", "agent-critic", "agent-policy"):
        from .nn.arch import bury_net_from, declare_net_from
        from .train.population import read_checkpoint

        blob = read_checkpoint(checkpoint)
        if blob.get("declare") is not None:
            declare_net = declare_net_from(blob["declare"]).to(device).eval()
        if pre_play == "agent-policy":
            if blob.get("bury") is None:
                raise ValueError(f"{checkpoint} carries no burial policy")
            bury_net = bury_net_from(blob["bury"]).to(device).eval()
    started = time.perf_counter()
    stats = play_against_bot(
        net, bot, device=device, cfg=cfg, num_deals=deals, seed=seed, workers=workers,
        per_hand=True, pre_play=host_pre,
        search=SearchConfig(**search) if search else None,
        declare_net=declare_net, bury_net=bury_net,
        bury=(BuryConfig(evaluator="critic", worlds=8, rounds=8)
              if pre_play == "agent-critic" else
              BuryConfig(rounds=0 if pre_play == "agent-heur" else 8, consider=12)),
        candidates=candidates, shard_subset=subset, raw=subset is not None)
    if subset is None:
        stats["seconds"] = time.perf_counter() - started
    return stats, cfg, declare_net


def eval_search(a: argparse.Namespace) -> dict | None:
    """``cluster eval``'s search settings as its records carry them, or
    ``None`` without search. A setting left at its default stays out of
    the dict, so records measured before it existed still match."""
    if a.search_worlds <= 0:
        return None
    return {"worlds": a.search_worlds, "top_k": a.search_top,
            "extra_tricks": a.search_extra_tricks, "confident": a.search_confident,
            **({"max_worlds": a.search_max_worlds} if a.search_max_worlds else {}),
            **({"world_prior": a.search_world_prior}
               if a.search_world_prior != "uniform" else {})}


def run_eval(a: argparse.Namespace) -> int:
    import torch

    from .eval.bots import bot_deal_seed

    search = eval_search(a)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    done: set[tuple[str, str, int]] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            if (r["deals"] == a.deals
                    and r.get("pre_play") == a.pre_play and r.get("search") == search
                    and r.get("candidates", "host") == a.candidates):
                done.add((r["checkpoint"], r["bot"], r.get("seed")))
    out.parent.mkdir(parents=True, exist_ok=True)
    for bot in [b.strip() for b in a.bots.split(",") if b.strip()]:
        seed = bot_deal_seed(a.seed, bot) if a.seed_per_bot else a.seed
        if (a.checkpoint, bot, seed) in done:
            print(f"{bot}: already measured", flush=True)
            continue
        r = play_pair(a.checkpoint, bot, a.deals, seed, a.workers, a.pre_play, search,
                      device, a.candidates, procs=a.procs)
        with out.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"{bot:10} win {r['winrate']:.3f}  levels {r['levels']:+.3f}  "
              f"points {r['points']:+.2f}  {r['seconds'] / 60:.1f} min", flush=True)
    return 0


# --- follow -------------------------------------------------------------------


def _follow_parser(sub: Any) -> None:
    p = sub.add_parser("follow", help="label shards on CPUs from a training run's newest checkpoint")
    p.add_argument("--run-dir", required=True, help="the run's directory (holds checkpoints/)")
    p.add_argument("--out-dir", required=True, help="the rolling shard directory")
    p.add_argument("--hands", type=int, default=16, help="hands per shard")
    p.add_argument("--worlds", type=int, default=12)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--confident", type=float, default=0.99)
    # Adaptive search budget (eval/search.py SearchConfig.max_worlds): 0 keeps
    # it at --worlds.
    p.add_argument("--max-worlds", type=int, default=0)
    p.add_argument("--resolve-z", type=float, default=2.0)
    p.add_argument("--extra-tricks", type=int, default=0)
    p.add_argument("--world-prior", choices=WORLD_PRIORS, default="uniform")
    p.add_argument("--workers", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    p.add_argument("--task", type=int,
                   default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0")))
    p.add_argument("--keep", type=int, default=50, help="each worker's newest shards kept")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--poll-s", type=float, default=60.0)
    p.add_argument("--initial-checkpoint", default="",
                   help="label from this checkpoint until the run writes one of its own; "
                        "'auto': the one it resumed from (launch.json). '' waits")
    p.add_argument("--agree", action="store_true",
                   help="search each labelled position twice; keep it only where both agree")
    p.add_argument("--cleanup", action="store_true",
                   help="once the run has finished, delete this follower's shards")


def run_follow(a: argparse.Namespace) -> int:
    from .eval.search import SearchConfig
    from .train.labels import follow_pool

    search = SearchConfig(worlds=a.worlds, top_k=a.top_k, confident=a.confident,
                          extra_tricks=a.extra_tricks, max_worlds=a.max_worlds,
                          resolve_z=a.resolve_z, world_prior=a.world_prior)
    written = follow_pool(a.workers, run_dir=a.run_dir, out_dir=a.out_dir, hands=a.hands,
                          search=search, seed=a.seed, task=a.task, keep=a.keep,
                          poll_s=a.poll_s, initial=a.initial_checkpoint, agree=a.agree,
                          cleanup=a.cleanup)
    print(json.dumps({"run_dir": a.run_dir, "task": a.task, "workers": a.workers,
                      "shards": written}), flush=True)
    return 0


# --- bakeoff ------------------------------------------------------------------


def _bakeoff_parser(sub: Any) -> None:
    p = sub.add_parser("bakeoff", help="which critic generalises (modal_train.py::critic_bakeoff)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--arms", default="v5,flat,cards-128,cards-gelu-128")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--hands", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seed", type=int, default=20260928)
    p.add_argument("--workers", type=int,
                   default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) - 4))
    p.add_argument("--pool", type=int, default=512)
    p.add_argument("--out", required=True, help="the result, as JSON")


def run_bakeoff(a: argparse.Namespace) -> int:
    import torch

    from .train.critic_bakeoff import run
    from .train.population import read_checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    out = run(read_checkpoint(a.checkpoint), dev, rounds=a.rounds, hands=a.hands,
              epochs=a.epochs, seed=a.seed,
              arms=tuple(s.strip() for s in a.arms.split(",") if s.strip()),
              workers=a.workers, pool=a.pool)
    out.update(checkpoint=a.checkpoint, seconds=time.perf_counter() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print("\npaired against the fresh flat critic, same held-out hands:")
    for arm, rows in out["paired"].items():
        for r in rows:
            h, s = r["held"], r["start"]
            print(f"  {arm:15} pass {r['epoch']}: held {h[0]:+.3f} [{h[1]:+.3f},{h[2]:+.3f}]"
                  f"  start {s[0]:+.3f} [{s[1]:+.3f},{s[2]:+.3f}]", flush=True)
    print(f"raw: {a.out}", flush=True)
    return 0


# --- warmup-arms --------------------------------------------------------------


def _warmup_arms_parser(sub: Any) -> None:
    from .train.warmup_arms import DEFAULT_ARMS

    p = sub.add_parser("warmup-arms", help="card-critic warm-ups side by side (train/warmup_arms.py)")
    p.add_argument("--checkpoint", required=True, help="the policy, with its own (flat) critic")
    p.add_argument("--consistency-checkpoint", default="",
                   help="a card-critic checkpoint: check its rollout values against the fitting path first")
    p.add_argument("--arms", nargs="+", default=list(DEFAULT_ARMS))
    p.add_argument("--rounds", type=int, default=160)
    p.add_argument("--hands", type=int, default=1024)
    p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--seed", type=int, default=20261125)
    p.add_argument("--workers", type=int,
                   default=max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")) - 4))
    p.add_argument("--pool", type=int, default=512)
    p.add_argument("--forwards", default="compiled", choices=("eager", "static", "compiled"))
    p.add_argument("--replay", type=int, default=1, help="rounds fitted each round, the newest first")
    p.add_argument("--blend", nargs="*", default=[], help="A+B: the mean of two arms' values, scored")
    p.add_argument("--out", required=True, help="the result, as JSON (rewritten every 10 rounds)")


def run_warmup_arms(a: argparse.Namespace) -> int:
    import torch

    from .train.population import read_checkpoint
    from .train.warmup_arms import compare, consistency, parse_arm, parse_blend

    for spec in a.arms:
        parse_arm(spec)  # a typo fails before any GPU time is spent
    for spec in a.blend:
        parse_blend(spec, list(a.arms))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    check = None
    if a.consistency_checkpoint:
        check = consistency(read_checkpoint(a.consistency_checkpoint), dev, hands=a.hands,
                            seed=a.seed, workers=a.workers, pool=a.pool, forwards=a.forwards)
    out = compare(read_checkpoint(a.checkpoint), dev, arms=tuple(a.arms), rounds=a.rounds,
                  hands=a.hands, minibatch=a.minibatch, seed=a.seed, workers=a.workers,
                  pool=a.pool, forwards=a.forwards, out=a.out, replay=a.replay,
                  blends=tuple(a.blend))
    out.update(checkpoint=a.checkpoint, consistency=check, seconds=time.perf_counter() - t0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    ref = out["arms"][0]
    print(f"\nexplained variance of the Monte-Carlo return before each round's fit; "
          f"difference from {ref} on the same rounds:")
    for arm, rows in out["summary"].items():
        print(f"  {arm}")
        for r in rows:
            print(f"    rounds {r['rounds'][0]:3}-{r['rounds'][1]:3}: {r['ev_mc']:+.3f} "
                  f"(own target {r['ev_own']:+.3f})  vs {ref} {r['vs_ref']:+.3f} "
                  f"+/- {1.96 * r['vs_ref_se']:.3f}", flush=True)
    print(f"raw: {a.out}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tractor.cluster", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    _train_parser(sub)
    _gen_parser(sub)
    _eval_parser(sub)
    _follow_parser(sub)
    _bakeoff_parser(sub)
    _warmup_arms_parser(sub)
    a = ap.parse_args(argv)
    return {"train": run_train, "gen": run_gen, "eval": run_eval,
            "follow": run_follow, "bakeoff": run_bakeoff,
            "warmup-arms": run_warmup_arms}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
