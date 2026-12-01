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
Then the milestone's policy eval, bot by bot (win rate / points against
each of smart-v18, v28, v34, v35 and v36, and any other bot the record
holds), and its searched eval when there is one. Run it on Bouchet, where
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

# The milestone evals' bots (milestone_evals.sh TRACTOR_EVAL_BOTS), in the
# order they are reported; others a record holds follow by name.
BOTS = ("smart-v18", "smart-v28", "smart-v34", "smart-v35", "smart-v36")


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


def eval_by_bot(path: Path) -> dict[str, dict]:
    """bot -> {"win", "points"} for each bot the record holds ({} without one)."""
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "bot" in r and "winrate" in r:
                out[r["bot"]] = {"win": r["winrate"], "points": r["points"]}
    return out


def _cell(e: dict | None) -> str:
    return f"{e['win']:.3f}/{e['points']:+.1f}" if e else "-"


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
    rows, pols, seas = [], {}, {}
    for p in sorted(run_dir.glob("milestones/step_*.pt")):
        step = int(re.fullmatch(r"step_(\d+)\.pt", p.name).group(1))
        at = datetime.fromtimestamp(p.stat().st_mtime)
        rows.append({"step": step, "wall_h": (at - first).total_seconds() / 3600.0,
                     **{k: v for k, v in accumulate(runs, roles, at, now).items()
                        if k != "eval_gpu_h"}})
        pols[step] = eval_by_bot(evals / f"{name}-{step}-policy.jsonl")
        seas[step] = eval_by_bot(evals / f"{name}-{step}-search8-policy.jsonl")
    seen = {b for d in (*pols.values(), *seas.values()) for b in d}
    bots = [b for b in BOTS if b in seen] + sorted(seen - set(BOTS))
    for row in rows:
        for kind, evs in (("", pols), ("search_", seas)):
            for b in bots:
                e = evs[row["step"]].get(b)
                row[f"{kind}{b}_win"] = e["win"] if e else None
                row[f"{kind}{b}_points"] = e["points"] if e else None
    total = accumulate(runs, roles, now, now)
    short = [b.replace("smart-", "") for b in bots]
    print("policy evals, win rate / points against each bot")
    print(f"{'step':>7} {'wall h':>7} {'GPU h':>7} {'label core-h':>12} "
          + " ".join(f"{s:>12}" for s in short))
    for r in rows:
        print(f"{r['step']:7d} {r['wall_h']:7.1f} {r['train_gpu_h']:7.1f} {r['label_cpu_h']:12.0f} "
              + " ".join(f"{_cell(pols[r['step']].get(b)):>12}" for b in bots))
    searched = [r["step"] for r in rows if seas[r["step"]]]
    if searched:
        print("searched evals (8 worlds), win rate / points against each bot")
        print(f"{'step':>7} " + " ".join(f"{s:>12}" for s in short))
        for s in searched:
            print(f"{s:7d} " + " ".join(f"{_cell(seas[s].get(b)):>12}" for b in bots))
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
