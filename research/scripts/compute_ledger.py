"""Compute spent on a run up to each milestone, beside its evals: the
strength-against-compute curve.

    python research/scripts/compute_ledger.py RUN_DIR [--evals DIR] [--csv OUT]

Reads RUN_DIR/jobs.txt (one line per job: id, role, start; written by
train.sbatch, follow.sbatch and milestone_evals.sh), asks sacct for every
run of those jobs (a requeue is a second run under the same id), and for
each milestone in RUN_DIR/milestones (its file time) adds up what had run
by then:
  * train: the trainer's GPU-hours and its CPU core-hours;
  * label: the followers' CPU core-hours (in-run labels count toward the
    run's compute: research/README.md, the in-run-labels rule);
  * eval: GPU-hours of evals, reported as a total, since an eval measures
    the run rather than producing it.
Then the milestone's policy eval (mean over the fair bots of win and
points) and its searched eval when there is one. Run it on Bouchet, where
sacct is.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

FAIR = ("smart-v18", "smart-v28", "smart-v34")


def parse_tres(s: str) -> dict[str, float]:
    """``billing=20,cpu=20,gres/gpu:l40s=1,gres/gpu=1,mem=160G,node=1`` -> cpu, gpu."""
    out = {"cpu": 0.0, "gpu": 0.0}
    for part in s.split(","):
        k, _, v = part.partition("=")
        if k == "cpu":
            out["cpu"] = float(v)
        elif k == "gres/gpu":
            out["gpu"] = float(v)
    return out


def parse_time(s: str) -> datetime | None:
    if not s or s in ("Unknown", "None"):
        return None
    return datetime.fromisoformat(s)


def read_jobs(run_dir: Path) -> dict[str, str]:
    """job id -> role, from jobs.txt (the first role a job was logged with)."""
    roles: dict[str, str] = {}
    p = run_dir / "jobs.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                roles.setdefault(parts[0], parts[1])
    return roles


def sacct_runs(ids: list[str]) -> list[dict]:
    """Every run of these jobs: id, start, end (None while running), cpu, gpu."""
    if not ids:
        return []
    out = subprocess.run(
        ["sacct", "-D", "-X", "-n", "-P", "-j", ",".join(ids),
         "--format=JobID,Start,End,State,AllocTRES"],
        capture_output=True, text=True, check=True).stdout
    runs = []
    for line in out.splitlines():
        jid, start, end, state, tres = (line.split("|") + [""] * 5)[:5]
        t0 = parse_time(start)
        if t0 is None:
            continue  # never started
        runs.append({"id": jid, "start": t0, "end": parse_time(end), "state": state,
                     **parse_tres(tres)})
    return runs


def accumulate(runs: list[dict], roles: dict[str, str], at: datetime,
               now: datetime) -> dict[str, float]:
    """Hours of each resource spent by role up to ``at``."""
    tot = {"train_gpu_h": 0.0, "train_cpu_h": 0.0, "label_cpu_h": 0.0, "eval_gpu_h": 0.0}
    for r in runs:
        role = roles.get(r["id"], "")
        end = min(r["end"] or now, at)
        h = max(0.0, (end - r["start"]).total_seconds() / 3600.0)
        if role == "train":
            tot["train_gpu_h"] += h * r["gpu"]
            tot["train_cpu_h"] += h * r["cpu"]
        elif role == "follow":
            tot["label_cpu_h"] += h * r["cpu"]
        elif role in ("policy", "search"):
            tot["eval_gpu_h"] += h * r["gpu"]
    return tot


def eval_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("bot") in FAIR:
                rows[r["bot"]] = r
    if len(rows) < len(FAIR):
        return None
    return {"win": sum(r["winrate"] for r in rows.values()) / len(FAIR),
            "points": sum(r["points"] for r in rows.values()) / len(FAIR)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--evals", default="")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    name = run_dir.name
    evals = Path(a.evals) if a.evals else run_dir.parent / "evals"
    roles = read_jobs(run_dir)
    if not roles:
        sys.exit(f"no jobs.txt in {run_dir}")
    runs = sacct_runs(sorted(roles))
    now = datetime.now()
    first = min((r["start"] for r in runs), default=now)
    rows = []
    for p in sorted(run_dir.glob("milestones/step_*.pt")):
        step = int(re.fullmatch(r"step_(\d+)\.pt", p.name).group(1))
        at = datetime.fromtimestamp(p.stat().st_mtime)
        row = {"step": step, "wall_h": (at - first).total_seconds() / 3600.0,
               **{k: v for k, v in accumulate(runs, roles, at, now).items() if k != "eval_gpu_h"}}
        pol = eval_summary(evals / f"{name}-{step}-policy.jsonl")
        sea = eval_summary(evals / f"{name}-{step}-search8-policy.jsonl")
        row.update(win=pol["win"] if pol else None, points=pol["points"] if pol else None,
                   search_points=sea["points"] if sea else None)
        rows.append(row)
    total = accumulate(runs, roles, now, now)
    print(f"{'step':>7} {'wall h':>7} {'GPU h':>7} {'label core-h':>12} {'win':>6} {'points':>7} {'search pts':>10}")
    for r in rows:
        f = lambda v, fmt: format(v, fmt) if v is not None else "-"  # noqa: E731
        print(f"{r['step']:7d} {r['wall_h']:7.1f} {r['train_gpu_h']:7.1f} {r['label_cpu_h']:12.0f} "
              f"{f(r['win'], '6.3f'):>6} {f(r['points'], '+7.2f'):>7} {f(r['search_points'], '+10.2f'):>10}")
    print(f"total: trainer {total['train_gpu_h']:.1f} GPU-h ({total['train_cpu_h']:.0f} core-h), "
          f"labels {total['label_cpu_h']:.0f} core-h, evals {total['eval_gpu_h']:.1f} GPU-h, "
          f"{len(runs)} job runs")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["step"])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
