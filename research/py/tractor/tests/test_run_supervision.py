"""Keeping a long run going unattended: the STOP file (cluster.checkpoint_hook),
the convergence rule (scripts/convergence.py), the compute ledger
(scripts/compute_ledger.py), and the job scripts' helpers (ycrc/lib.sh,
ycrc/milestone_evals.sh) driven with stand-ins for sbatch and scontrol."""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tractor import cluster

RESEARCH = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RESEARCH / "scripts"))

import compute_ledger as L  # noqa: E402
import convergence as C  # noqa: E402

FAIR = ("smart-v18", "smart-v28", "smart-v34")


# --- STOP ----------------------------------------------------------------------


def _ckpt(run: Path, step: int) -> Path:
    p = run / "checkpoints" / f"step_{step:07d}.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * step)
    return p


def test_stop_file_ends_the_run(tmp_path):
    hook = cluster.checkpoint_hook(tmp_path, 100)
    hook(_ckpt(tmp_path, 100))
    assert (tmp_path / "milestones" / "step_0000100.pt").exists()
    (tmp_path / cluster.STOP_FILE).write_text("converged\n")
    p150 = _ckpt(tmp_path, 150)
    with pytest.raises(cluster.StopRun) as e:
        hook(p150)
    cluster.finish_stopped(tmp_path, e.value.path)
    # The stopping checkpoint is kept whatever its step, and is final.pt.
    assert (tmp_path / "milestones" / "step_0000150.pt").read_bytes() == p150.read_bytes()
    assert (tmp_path / "checkpoints" / "final.pt").read_bytes() == p150.read_bytes()
    # final.pt itself never raises (the loop's own end).
    hook(tmp_path / "checkpoints" / "final.pt")


# --- convergence -----------------------------------------------------------------


def _records(rng: random.Random, means: dict[int, float], n: int = 200) -> dict[int, list[dict]]:
    """step -> three bots' records on shared per-bot deals, points = deal + mean + noise."""
    deal = {b: [rng.gauss(0, 20) for _ in range(n)] for b in FAIR}
    out = {}
    for step, mu in means.items():
        rows = []
        for k, b in enumerate(FAIR):
            pts = [deal[b][g] + mu + rng.gauss(0, 1) for g in range(n)]
            wins = [float(rng.random() < 0.5) for _ in range(2 * n)]
            rows.append({"bot": b, "seed": 1000 + k, "deals": float(n), "checkpoint": f"/r/x/step_{step}.pt",
                         "pre_play": "agent-policy", "search": None, "per_deal_points": pts,
                         "per_deal_levels": [p / 40 for p in pts], "per_hand_wins": wins,
                         "winrate": sum(wins) / len(wins), "points": sum(pts) / n,
                         "levels": 0.0, "levels_stderr": 0.01})
        out[step] = rows
    return out


def test_convergence_flat_rising_and_min_step(tmp_path):
    rng = random.Random(7)
    # Nine milestones: two checks of two 4-milestone blocks, one milestone apart.
    steps = list(range(6000, 10001, 500))
    flat = _records(rng, {s: 8.0 for s in steps})
    v = C.check(flat, block=4, max_gain=0.5, confirm=2, min_step=10000)
    assert v["converged"] and len(v["checks"]) == 2
    assert v["checks"][0]["b"] == [8500, 9000, 9500, 10000]
    rising = _records(rng, {s: 8.0 + (s - 6500) / 1000 for s in steps})
    assert not C.check(rising)["converged"]
    early = {s: r for s, r in flat.items() if s < 10000}
    assert not C.check(early, min_step=10000)["converged"]
    # Files on disk: only complete milestones count, and searched evals are ignored.
    for s, rows in flat.items():
        (tmp_path / f"run-{s}-policy.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "run-10000-search8-policy.jsonl").write_text(json.dumps(flat[10000][0]) + "\n")
    (tmp_path / "run-10500-policy.jsonl").write_text(json.dumps(flat[10000][0]) + "\n")
    assert sorted(C.load_run(tmp_path, "run")) == steps


# --- compute ledger ----------------------------------------------------------------


def test_ledger_tres_and_accumulate():
    assert L.parse_tres("billing=20,cpu=20,gres/gpu:l40s=1,gres/gpu=1,mem=160G,node=1") == \
        {"cpu": 20.0, "gpu": 1.0}
    t0 = datetime(2026, 11, 28, 3, 0, 0)
    runs = [{"id": "1", "start": t0, "end": t0 + timedelta(hours=2), "cpu": 20.0, "gpu": 1.0},
            {"id": "2_0", "start": t0, "end": None, "cpu": 32.0, "gpu": 0.0},
            {"id": "3", "start": t0, "end": t0 + timedelta(minutes=30), "cpu": 32.0, "gpu": 1.0}]
    roles = {"1": "train", "2_0": "follow", "3": "policy"}
    now = t0 + timedelta(hours=5)
    a = L.accumulate(runs, roles, t0 + timedelta(hours=1), now)
    assert a == {"train_gpu_h": 1.0, "train_cpu_h": 20.0, "label_cpu_h": 32.0, "eval_gpu_h": 0.5}
    b = L.accumulate(runs, roles, now, now)
    assert b["train_gpu_h"] == 2.0 and b["label_cpu_h"] == 160.0


# --- the job scripts' helpers, with stand-in sbatch/scontrol ------------------------

pytestmark_bash = pytest.mark.skipif(shutil.which("bash") is None or os.name == "nt",
                                     reason="needs bash")


def _fakes(tmp: Path) -> dict[str, str]:
    bin_ = tmp / "bin"
    bin_.mkdir()
    (bin_ / "sbatch").write_text(f'#!/bin/sh\necho "$@" >> {tmp}/sbatch.log\necho 777\n')
    (bin_ / "scontrol").write_text(
        "#!/bin/sh\necho 'JobId=1 Partition=gpu Account=acct TimeLimit=2-00:00:00 "
        "MinMemoryNode=160G TresPerNode=gres/gpu:l40s:1'\n")
    # squeue -h -j ID -o %i: the job is still queued while FAKE_QUEUED is set.
    (bin_ / "squeue").write_text('#!/bin/sh\n[ -n "$FAKE_QUEUED" ] && echo 777\nexit 0\n')
    for f in bin_.iterdir():
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp / "home"),
           "SLURM_JOB_ID": "1", "SLURM_SUBMIT_DIR": str(RESEARCH.parent), "TRACTOR_ACCOUNT": "acct",
           "TRACTOR_ROOT": str(tmp)}
    env.pop("SLURM_ARRAY_TASK_ID", None)
    return env


@pytestmark_bash
def test_milestone_evals_once(tmp_path):
    env = _fakes(tmp_path)
    run = tmp_path / "run1"
    (run / "milestones").mkdir(parents=True)
    old = time.time() - 600
    for s in (500, 1000, 1050):
        p = run / "milestones" / f"step_{s:07d}.pt"
        p.write_bytes(b"x")
        os.utime(p, (old, old))
    env.update(TRACTOR_EVAL_EVERY="500", TRACTOR_SEARCH_EVAL_EVERY="1000",
               TRACTOR_BACKUP_DIR=str(tmp_path / "backup"), FAKE_QUEUED="1")
    script = RESEARCH / "ycrc" / "milestone_evals.sh"
    for _ in range(2):  # the second pass submits nothing new: the jobs are still queued
        subprocess.run(["bash", str(script), str(run), "--once"], env=env, check=True,
                       capture_output=True, text=True)
    log = [line.split()[:3] for line in (run / "milestone-evals.txt").read_text().splitlines()]
    assert log == [["500", "policy", "777"], ["1000", "policy", "777"], ["1000", "search", "777"],
                   ["1050", "policy", "777"], ["1050", "search", "777"]]
    sb = (tmp_path / "sbatch.log").read_text().splitlines()
    assert len(sb) == 5 and all("research/ycrc/eval.sbatch" in x and "-A acct" in x for x in sb)
    # Both kinds of eval play the fair bots and the benchmarks.
    assert all("--bots smart-v18,smart-v28,smart-v34,smart-v35,smart-v36" in x for x in sb)
    assert "--search-worlds 8" in sb[2] and "run1-1000-search8-policy.jsonl" in sb[2]
    assert sorted(p.name for p in (tmp_path / "backup").iterdir()) == \
        ["step_0000500.pt", "step_0001000.pt", "step_0001050.pt"]
    assert len((run / "jobs.txt").read_text().splitlines()) == 5

    # The jobs end. Step 500's record is whole (a line for each of the five
    # bots); the rest are not -- step 1000's holds only the fair three -- and
    # are submitted again until each has had 3 jobs.
    (tmp_path / "evals").mkdir(exist_ok=True)
    (tmp_path / "evals" / "run1-500-policy.jsonl").write_text("{}\n" * 5)
    (tmp_path / "evals" / "run1-1000-policy.jsonl").write_text("{}\n" * 3)
    env.pop("FAKE_QUEUED")
    for _ in range(4):
        subprocess.run(["bash", str(script), str(run), "--once"], env=env, check=True,
                       capture_output=True, text=True)
    log = [line.split()[:2] for line in (run / "milestone-evals.txt").read_text().splitlines()]
    assert log.count(["500", "policy"]) == 1
    assert all(log.count([s, k]) == 3 for s, k in
               (("1000", "policy"), ("1000", "search"), ("1050", "policy"), ("1050", "search")))


@pytestmark_bash
def test_successor_guards(tmp_path):
    env = _fakes(tmp_path)
    run = tmp_path / "run2"
    lib = RESEARCH / "ycrc" / "lib.sh"

    def succ(step: int, min_free: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", "-c", f'source {lib}; tractor_successor train {run} {step} '
                           f'research/ycrc/train.sbatch --name run2 --resume latest'],
            env={**env, "TRACTOR_MIN_FREE_GB": min_free}, capture_output=True, text=True)

    assert succ(100, "0").returncode == 0            # first failure: resubmitted, 5 min
    assert succ(100, "0").returncode == 1            # no progress, space fine: a crash, stop
    assert succ(100, "999999999").returncode == 0    # no progress but the quota is short: wait
    assert succ(150, "0").returncode == 0            # progress: resubmitted
    sb = (tmp_path / "sbatch.log").read_text().splitlines()
    assert len(sb) == 3
    assert "--begin=now+5minutes" in sb[0] and "--begin=now+30minutes" in sb[1]
    assert all("-p gpu" in x and "-A acct" in x and "--gres=gpu:l40s:1" in x and "--mem=160G" in x
               and "--time=2-00:00:00" in x and x.endswith("--name run2 --resume latest") for x in sb)
    assert subprocess.run(["bash", "-c", f"source {lib}; tractor_arg name --x 1 --name a --name=b"],
                          capture_output=True, text=True).stdout == "b"
