# Tractor RL research stack

Standalone self-play RL for the 4-player, 2-deck Tractor variant defined in
[`rules.md`](../rules.md). Independent of the web app: it consumes
`@tractor/engine` as a library and nothing in `apps/` or `packages/` depends
on it.

The agent currently learns **in-trick play only**. Trump declaration and
kitty burial are delegated to the `smart-v34` heuristic.

---

## Why it is split TypeScript / Python

The rules already exist, tested, in TypeScript, and the ML ecosystem is in
Python. Rather than port either one, the boundary sits between them:

```
Node worker (N games in flight)  --binary frames-->  Python learner
   engine + candidate generation                     features + Q-net + DMC
                                 <----action idx----
```

* The **network never leaves Python**, so there is no weight export, no
  ONNX, no second forward-pass implementation to keep in sync.
* The **rules never leave TypeScript**, so there is no engine port and no
  parity-drift risk (`plan.md` calls that the project's biggest risk).
* Frames carry *raw game facts* — 54-slot card-count planes and small
  integers — not features. Every modelling decision lives in
  `py/tractor_rl/features.py`, so changing the representation is a
  Python-only edit.

Measured on the dev laptop (i7-1270P, 16 threads, no GPU):

| Component | Throughput |
| --- | --- |
| TS actor (engine + candidates + encoding) | ~9k decisions/s per worker |
| PyTorch inference, 0.74M params, K≈8 candidates | 8–10k decisions/s |
| PyTorch training step | ~3.5k samples/s |
| numpy featurisation | ~12k decisions/s in-loop |
| Wire volume | ~0.7 KB/decision |
| **End-to-end training loop** | **~4k decisions/s, ~56 hands/s** (tuned; see RESULTS.md) |

The network, not TypeScript, is the bottleneck; on a GPU box the actors
become the constraint and scale by adding workers.

---

## Layout

```
src/                     TypeScript: environment only
  cards.ts               54-slot card index
  record.ts              wire format + ByteWriter; source of truth for spec.json
  candidates.ts          fair-play candidate generation
  encode.ts              decision + episode serialisation
  env.ts                 one game slot: hands end to end, pausing at learner decisions
  worker.ts              N games per process, batched stdio protocol
  selftest.ts            random-policy run with wire-format invariants
  spec.ts                regenerates spec.json
spec.json                layout mirror, asserted by py/tractor_rl/layout.py
py/tractor_rl/
  layout.py              spec.json loader + version check
  features.py            records -> tensors (trump anchoring, unseen pool, scalars)
  protocol.py            worker pool, frame protocol
  model.py               Q-net (shared trunk, per-candidate scoring)
  dmc.py                 replay buffer, Monte-Carlo returns, learner
py/train_dmc.py          training loop
py/smoke_protocol.py     random-policy throughput/validity check
checkpoints/  runs/      artifacts (gitignored)
```

## Running

```sh
# from research/
npm run selftest                       # environment + wire format
npm run spec                           # regenerate spec.json after editing record.ts

# Python side needs numpy + torch (CPU is fine). On this machine:
#   /c/Users/xiast/anaconda3/envs/tractor/python.exe
PYTHONPATH=py python py/smoke_protocol.py --workers 4 --games 96 --seconds 20
PYTHONPATH=py python py/train_dmc.py --workers 4 --games 96 --minutes 60
```

Checkpoints land in `checkpoints/<run>_latest.pt`; per-round metrics stream
to `runs/<run>.jsonl`. The v2 trainers — `py/train2.py` and
`py/train_pop.py` — also take `--wandb`, which mirrors those same rows to
Weights & Biases (`--wandb-mode offline` needs no key); the JSONL stays the
source of truth.

---

## Running in the cloud

The laptop runs this loop at **base clock** under sustained load: 70-second
benchmarks report ~4.1k decisions/s, but an hour-long run settles at
~1.9k. A server CPU (or any box that holds its clocks) is worth roughly 2x
before any extra cores are counted.

Two ways to stand a box up, both from the `rl-research` branch:

```sh
# 1. Bare VM (Ubuntu/Debian), leaves training running after you disconnect
bash research/scripts/bootstrap_vm.sh --workers 24 --games 64 --threads 12 --minutes 1440

# 2. Container (build from the repo root, not from research/)
docker build -f research/Dockerfile -t tractor-train .
docker run --rm -v $PWD/out:/app/research/checkpoints tractor-train     --workers 12 --games 64 --threads 8 --groups 2 --minutes 600
```

Both verify the stack (`dupcheck`, `selftest`, return tests) before
starting, so a broken image fails in seconds rather than after an hour.
`bootstrap_vm.sh` switches to `--device cuda` automatically when torch sees
a GPU. `research/scripts/publish_progress.sh <run>` pushes metrics and the
latest checkpoint to a `training-progress` branch so another machine can
pull them.

A third way, and the one to use for anything that is a *set* of arms rather
than one long run:

```sh
# one container per arm, launched together, artifacts on a shared volume
modal run --detach research/modal_app.py::sweep \
    --run-prefix spt --minutes 300 --size a10g \
    --arms "one:--steps-per-train 1;two:--steps-per-train 2"
```

See [MODAL.md](MODAL.md). It answers A/B questions in one arm's wall clock
instead of the sum, puts every arm on the same declared shape, and resumes
itself after a preemption. The AWS path stays for long single-agent runs,
where a spot box is cheaper per core-hour.

**Sizing.** The tuned loop splits roughly 50% learner / 40% acting forward
pass / 6% featurisation / 2% environment, so it is torch-bound, and a GPU
is worth having. But the Node workers need about a core each to feed it:
prefer ~16 vCPU alongside a modest GPU over 8 vCPU alongside a large one.
Do not port the thread settings — on any new box run
`python3 py/sweep_throughput.py`, because the actor/torch thread split was
worth 3x here and is machine-specific.

**What to expect from a GPU.** Two things currently sized for a CPU will
need attention before one is saturated: the per-round batch (~384
decisions, ~2,700 candidate rows) is small, so raise games-in-flight; and
featurisation is numpy on the host, which is 6% of the loop now but becomes
the ceiling once the forward pass gets 10x faster. The wire format ships
raw bytes precisely so featurisation can move onto the device.

---

## Design notes

**Episodes are single hands.** Landlord seat and both team levels are
randomised per hand, so training sees all 13 trump ranks and all four
landlord positions instead of the narrow slice a single game sequence
visits.

**Fair play is enforced structurally.** The engine's `allLegalPlayActions`
runs the §7.6 throw-safety check against the other seats' actual hands,
which would leak hidden information into the *action set*. The research
layer passes `includeThrows: false` and generates throws from public
information only: a component is offered only when no unseen card can beat
it. That is a guarantee rather than an estimate, and `GameSlot.choose`
asserts the engine never fires the forced-lead penalty on a learner move —
if the derivation were wrong, training would silently learn from an action
that was never played.

**One network, not three.** The earlier attempt in
`packages/engine/src/rl/dmc` used a separate Q-net per role; here role is an
input feature, so all three roles share a representation and every sample
trains every parameter.

**Trump anchoring.** Card slots are permuted so the trump suit always
occupies the first 13 positions. One "trump" representation transfers
across all 13 trump ranks. No-trump hands (joker declarations — ~20% of
hands under smart declaration, and *not* rare enough to ignore) use the
identity permutation and are flagged.

**Reward** (from the acting seat's point of view): per-trick attacker point
captures, positive for attacking seats and negative for defending seats;
the kitty bonus attributed to the last trick; plus a terminal term for the
level swing, because the 80-point cliff in §8.3 makes raw points a
non-linear objective.

---

## Status

Working end to end and measured — see [`RESULTS.md`](./RESULTS.md) for every
number, including how the evaluation harness was validated before any agent
result was believed.

- **Duplicate-deal arena** (`py/arena.py`): each deal played twice with the
  teams swapped, scored on point and level margins with 95% CIs. Verified
  by a null test (same bot both sides ⇒ exactly 0.00 on 96/96 pairs) and by
  reproducing known gaps (`smart` vs `random` +84 pts).
- **Deterministic deals** (`src/dupcheck.ts`): 3,888 cards compared
  card-for-card across paired runs, plus negative controls.
- **Trained agent**: a 20-minute pilot moved the net from −17.4 (untrained,
  worse than random) to **+62.4 pts vs `random`** over 252 pairs.
- **Throughput**: tuned from 1.4k to ~4.1k decisions/s. The dominant term
  was torch thread count starving the Node actors, not the loop structure.

## Measurements on the PPO track (`py/tractor/`)

All reproducible: `modal run modal_train.py::critic`,
`::critic_hands`, `::rollout`.

### The reward is trick points, and the terminal term is off

The learner's `explained_variance` is computed on the rows the update
is about to train on, so it says how well the behaviour critic fit
returns it had already seen. `py/tractor/train/critic_diag.py` asks the
other question: keep a quarter of the *hands* out of the fit, run the
real update on the rest, score both halves. Hands, not rows — the
critic reads a privileged view of all four, so a seat held out of a
fitted hand is not held out at all.

256 hands, 4 epochs, `gamma = 1`, against the step-2500 checkpoint:

| `level_weight` | fitted | held out | gap | slope |
| --- | --- | --- | --- | --- |
| 0.00 | +0.842 | +0.405 | 0.437 | 0.71 |
| 0.25 | +0.903 | +0.167 | 0.736 | 0.59 |
| 0.50 | +0.919 | −0.105 | 1.025 | 0.45 |
| 0.75 | +0.939 | −0.196 | 1.135 | 0.40 |
| 1.00 | +0.941 | −0.324 | 1.265 | 0.34 |

Negative is worse than predicting the mean, so past the middle of the
anneal the value function was adding variance to the policy gradient
instead of removing it. The mechanism is effective sample size: with
`gamma = 1` and a terminal level reward every row of a hand carries the
same terminal term, so as weight moves onto it the returns within a
hand converge and ~11,000 rows collapse towards ~512 targets.

Two candidate remedies do nothing, measured at `level_weight = 1.0` on
the same rollouts so the arms are paired: `gamma = 0.99` gives −0.328
and `detach_critic = True` gives −0.320, against a −0.324 baseline. A
hand is about 22 decisions per seat, so that discount barely separates
rows sharing a terminal term, and the memorisation is in the critic
head reading the privileged view rather than in the shared encoder.

So the reward is trick points only: `anneal_steps` and
`final_level_weight` both default to 0, which is the regime the table
above shows the critic generalising in. Set them to restore the
annealed hand-outcome reward.

Two things the points-only reward cannot see. The kitty bonus is folded
into the attackers' total by `PlayState._finish` and was never in a
trick record, so no dense credit exists for it — and it is up to eight
times the kitty's points. And the game is scored on levels: 119 points
and 0 points are the same result, and the dense reward rates them 119
apart. The ladder win rate is where that proxy would show itself
failing.

### One epoch, and 1024 hands a round

Epoch count is the only lever that moved the anneal number (−0.324 →
−0.226 → +0.030 for 4, 2, 1), and the penalty shrinks but does not
vanish on the points-only reward. Paired on identical hands:

| hands | epochs | fitted | held out | gap | slope |
| --- | --- | --- | --- | --- | --- |
| 256 | 1 | +0.618 | +0.404 | 0.214 | 0.73 |
| 256 | 4 | +0.846 | +0.407 | 0.438 | 0.71 |
| 1024 | 1 | +0.615 | **+0.473** | **0.142** | **0.95** |
| 1024 | 4 | +0.826 | +0.424 | 0.402 | 0.79 |

What the critic actually wants is independent targets, and a hand is
about one target per seat however many rows it writes. Widening the
round at one epoch, points-only:

| hands | targets | fitted | held out | 95% CI | gap | slope |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 384 | +0.481 | +0.023 | [−0.435, +0.312] | 0.459 | 0.51 |
| 256 | 768 | +0.618 | +0.404 | [+0.213, +0.539] | 0.214 | 0.73 |
| 512 | 1536 | +0.640 | +0.378 | [+0.267, +0.465] | 0.262 | 0.82 |
| 1024 | 3072 | +0.615 | +0.473 | [+0.406, +0.525] | 0.142 | 0.95 |
| 2048 | 6144 | +0.636 | +0.479 | [+0.438, +0.516] | 0.157 | 0.90 |

The rise stops at 1024, where the calibration slope also peaks at 0.95;
2048 buys +0.006 for twice the rollout. `launch` therefore defaults to
`--hands 1024 --epochs 1`. Note that the rollout cost is exactly linear
in hands (7.0, 13.3, 25.8, 52.3, 102.6 seconds) and that the forward
batch is set by `pool`, not by round width, so past this point a wider
round buys neither throughput nor statistics.

### The rollout was using one of eight reserved cores

Span breakdown of a serial round on an A10G (128 hands, bf16):
enumerate 2.20 s, encode 1.54 s, simulator step 1.10 s, network forward
1.91 s. About two thirds is host work in pure Python, where threads
cannot help because the enumerator holds the GIL.

`py/tractor/train/parallel.py` moves the simulator into worker
processes and keeps one batched forward in the parent. Two measurements
shaped it.

*The observations never travel through a queue.* `py/bench_ipc.py` puts
a `multiprocessing.Queue` carrying the 28,466-byte observation per
decision at ~1,150 decisions/s — slower than the loop it replaces —
against ~23,600 for a shared-memory ring with the queue carrying a row
index, at a batch of 32. So the buffer *is* the transport
(`py/tractor/train/shared.py`) and the queues carry tags and integers.

*The workers are persistent.* A spawned worker takes ~9.5 s to reach
its first instruction, nearly all of it `import torch`. The first
version spawned per round and measured 1.08x, with the entire gain
inside the start-up. `RolloutPool` starts its workers once and a round
is a message.

| hands | serial | x4 | x7 | x11 | x15 |
| --- | --- | --- | --- | --- | --- |
| 128 | 6.16 s | 2.16x | 2.28x | — | — |
| 512 | 19.59 s | 2.08x | 2.40x | — | — |
| 1024 | 38.91 s | — | 2.47x | 2.69x | 2.81x |

Past seven workers it keeps improving and stops mattering. Fitting
`T(w) = A/w + B` to the 1024-hand row gives `A = 24.3`, `B = 12.25`,
and that model reproduces the eleven-worker point to the second: there
is a 12.25 s floor of parent work — the forward, the sampler, the
transport — that no number of workers touches, so the ceiling is 3.18x
and fifteen workers already reach 88% of it. The floor exists because
the design is lockstep: the parent's forward does not overlap the
workers' packing. Breaking it needs two batches in flight per worker,
not more cores.

Sixteen reserved cores are not worth buying for this. They lift collect
from 15.72 s to 13.87 s at 1024 hands, which against a ~35 s update is
under 4% of the step, for about 20% more per hour. `cpu=8.0` and seven
workers is the configuration the training functions use.

### The full hand: declaration and burial, trained in alternation with play

Play used to start from `gen/episode.py`'s draw — a declaration uniform
over the legal ones, a burial uniform over the landlord's cards. The
agent now makes both decisions itself (landlord-set hands only):

- **Declaration** is its own environment, `sim/deal.py`: 100 cards dealt
  one at a time from the landlord, every card a decision for the seat
  that received it (pass, or one of 10 declarations), then a closing
  round until four seats pass. Legality matches the engine on 600
  scenarios dumped by `src/dumpDeclare.ts`. A small network
  (`nn/declare.py`) is trained by PPO (`train/declare_loop.py`) with
  play frozen; each seat's reward is its privileged critic's value at
  play start, i.e. its team's expected point margin from there.
- **Burial** (`sim/bury.py`) is a hill climb over complete burials —
  swap one buried card for one kept card, keep the best improvement —
  scored by the actor's own value head from the landlord's seat. Every
  position it scores is a legal 25-card play start, which the value head
  was trained on; removing cards one at a time would pass through
  32-card hands it has never seen.
- **The schedule** (`train/loop.py`): `warmup_steps` of play on the
  uniform draw, then blocks of `play_phase_steps`, each opened by
  `declare_phase_steps` of declaration training. A block's play starts
  come from the frozen declaration policy and the burial climb, except
  `random_burial_frac` (20%) buried at random so the value head stays
  accurate on burials the climb would not propose.

Two changes the design forced:

- **The kitty bonus is credited** with the last trick (`_credit_trick`).
  A reward blind to it rates burying every point card as free.
- **The critic reads the context vector.** It knew the trump context
  only through the card features inside history tokens, so at play
  start, with no history, it could not tell one trump suit from another
  or the landlord from an attacker — exactly the position declaration
  is scored at. The new input starts at zero, so old checkpoints load
  and compute what they did (`load_model`). On resuming v3 step 2000 its
  explained variance went from ~0.37 to ~0.55 within 16 steps.

### Where a full-hand step goes, and what was bought back

L40S, 1024 hands, v3 step 2000 weights:

| change | measured |
| --- | --- |
| history encoder runs to the batch's longest history (exact) | rollout forward 3.4 s → 2.4 s a step |
| burial rows built on the device from per-hand bases | burial 22.5 s → 17.1 s (1024 hands, every swap) |
| burial considers the 12 lowest-scoring kept types, not all | 17.1 s → ~7.4 s, keeping ~83% of the value gain (+4.03 of +4.85 pts) |
| burial forward in TF32 | ~9.7 s → ~7 s at training scale |
| `ppo.length_buckets = 4` | update 9.7 s → 7.9 s, same losses and KL |
| prefetching starts on a thread | **no gain** (GIL): step 28.2 → 26.4 s, all of it the buckets |
| critic's pooled vector computed once when no row has history (exact) | play-start critic values cost only the privileged MLP |
| burial scored by the critic over 8 deals, every swap, instead of the actor | full-hand play step 22 s → 17.6 s; declaration step ~9 s → 2.4 s |

A warm-up step went from ~19 s to ~16 s with these. The declaration
phase costs ~9–14 s a step at 1024 hands, nearly all of it burial.
`modal run modal_perf.py::update` and `modal_train.py::pipeline`
reproduce the numbers.

### What the full hand bought, at v4-full step 2400

770 deals a bot (1,540 hands, ±0.025 on a win rate), seed 20260923, so
every row shares its shuffles. Raw per-hand rows: `evals/2026-09-24/`.

**Play only** (`--pre-play random`: both sides start from the uniform
draw, so the positions are identical and the change is paired):

| bot | v3 step 2000 | v4 step 2400 | paired win change | paired points change |
| --- | --- | --- | --- | --- |
| smart | 0.518 | 0.614 | +0.096 ± 0.020 | +12.0 ± 1.4 |
| smart-v18 | 0.499 | 0.569 | +0.071 ± 0.022 | +7.8 ± 2.0 |
| smart-v28 | 0.499 | 0.570 | +0.071 ± 0.022 | +7.8 ± 2.0 |
| smart-v34 | 0.498 | 0.574 | +0.076 ± 0.022 | +8.0 ± 1.9 |

The play policy, flat from step 500 to 2000, moved +0.07 against the
fair search bots in 400 steps. What changed together: the critic's
context input, the kitty bonus in the reward, and play from the agent's
own starts. Nothing here separates them.

**The full hand** (`--pre-play agent` and its ablations; positions differ
between rows, so these are unpaired). Win rate against smart-v18 / v28 /
v34, averaged:

| pre-play | win | levels | points | win as landlord |
| --- | --- | --- | --- | --- |
| v3: the bots declare and bury for everyone | 0.510 | −0.01 | −0.5 | 0.47 |
| v3: buries by its value head, never declares | 0.480 | −0.05 | −1.8 | 0.43 |
| v4: declares, buries by the actor's value climb | 0.521 | +0.05 | +2.2 | 0.45 |
| v4: never declares, actor climb | 0.513 | +0.03 | +1.7 | 0.46 |
| v4: declares, **critic** climb over 8 deals | 0.536 | +0.08 | +3.1 | 0.48 |
| v4: declares, the heuristic the climb starts from | 0.543 | +0.10 | +4.2 | 0.50 |

- Declaring is worth about +0.01, nearly all of it as attacker (0.566 →
  0.592 when attacking).
- **The actor-scored burial climb lost to its own starting point**, by
  0.045 in the hands the network was landlord: the best of ~100 noisy
  estimates is the one the estimate overrates. Scoring with the
  privileged critic averaged over sampled deals of the unseen cards
  recovers most of it and is within noise of the heuristic; the run
  switched to it at step 2550. Value-guided burial has not yet beaten
  a plain rule.

### Where v4-full ended (step 3150)

Same protocol. **Play only**, paired against earlier checkpoints on the
same positions:

| bot | v3 step 2000 | v4 step 2400 | v4 final | final − v3 | final − 2400 |
| --- | --- | --- | --- | --- | --- |
| smart | 0.518 | 0.614 | 0.619 | +0.101 ± 0.021 | +0.005 ± 0.019 |
| smart-v18 | 0.499 | 0.569 | 0.574 | +0.075 ± 0.022 | +0.005 ± 0.021 |
| smart-v28 | 0.499 | 0.570 | 0.577 | +0.077 ± 0.022 | +0.006 ± 0.021 |
| smart-v34 | 0.498 | 0.574 | 0.571 | +0.073 ± 0.022 | −0.003 ± 0.021 |

The whole gain over v3 (+8 points a deal against the fair bots) arrived
by step 2400; the last 750 steps added nothing measurable. The policy
has plateaued again, one level higher.

**The full hand** at the final checkpoint, averaged over smart-v18 /
v28 / v34:

| configuration | win | levels | points | win as landlord | win attacking | vs smart |
| --- | --- | --- | --- | --- | --- | --- |
| declares, critic-scored burial (as trained) | 0.525 | +0.08 | +3.7 | 0.454 | 0.596 | 0.706 |
| declares, heuristic burial | 0.553 | +0.11 | +4.8 | 0.510 | 0.596 | 0.718 |
| declares, critic-scored burial, + search (8 worlds, top 3) | **0.566** | **+0.17** | **+6.7** | 0.507 | 0.625 | **0.729** |

- **Value-guided burial still loses to the heuristic**, and by more at
  the end than at step 2400: 0.056 in the hands the network is
  landlord. Six hundred steps of training on its own burials did not
  close it. What a new session should try: a trust region around the
  heuristic (swap only when the estimated gain exceeds the estimate's
  own noise), more deals per candidate, or a burial *policy* trained
  from play outcomes rather than a climb on a value estimate.
- **Search adds about +0.04** on top of the full hand, as it did on the
  play-only policy.
- The network declares in 61% of hands; the bots in the rest.

**Deep search** (v3 step 2000, play only, 16 worlds, top 4, three
tricks past the current one before the critic): 0.575 / 0.556 / 0.555
against smart / v18 / v28, paired +0.056 over no search and +0.02 over
the shallow search (±0.022), at about 7× the cost — five hours a bot
at 770 deals. The v34 pair hit the 8-hour container limit.

### Where v5-bury ended (step 4150)

The burial is a policy now, `nn/bury_net.py`: the landlord picks eight
cards one at a time from the 33 it holds, scored by a set encoder over
the 54 card types with every type not held masked out. Every pick shares one
return, the privileged critic's value at the play start the burial
produced, from the landlord's seat, ×10 (`train/bury_loop.py`). It
trains in the pre-play phase on the declaration's hands with play
frozen, sampling in training and taking the argmax in evaluation. It
costs about 0.1 s per 1024 hands, where the critic climb cost about 7 s.

`v5-bury` resumed v4-full final and ran five blocks of 100 pre-play
steps and 200 play steps, with a fifth of play starts still buried at
random. The burial return, averaged over each pre-play phase:

| phase | from step | burial return | entropy | kitty points buried |
| --- | --- | --- | --- | --- |
| 0 | 3150 | +0.625 | 1.99 | 2.2 |
| 1 | 3350 | +0.917 | 1.41 | 2.8 |
| 2 | 3550 | +0.970 | 1.27 | 1.9 |
| 3 | 3750 | +0.921 | 1.22 | 2.1 |
| 4 | 3950 | +0.925 | 1.18 | 2.0 |

×40 turns the return into points of expected margin, so the landlord's
expected margin rose from +25 to +37 and was flat from the third phase.
That is the critic grading the policy trained to please it, so it
cannot show the burial is better. The benchmarks below can.

Same protocol, 770 deals a bot, seed 20260923. Averaged over smart-v18 /
v28 / v34 (±0.014 on the win rate):

| configuration | win | levels | points | win as landlord | win attacking | vs smart |
| --- | --- | --- | --- | --- | --- | --- |
| declares, **learned burial** (as trained) | **0.566** | **+0.17** | **+7.1** | **0.523** | 0.608 | 0.719 |
| declares, heuristic burial | 0.561 | +0.15 | +6.3 | 0.513 | 0.608 | 0.713 |
| declares, critic-scored climb (v4's method) | 0.552 | +0.16 | +6.5 | 0.495 | 0.608 | 0.725 |
| play only (`--pre-play random`) | 0.580 | +0.23 | +9.2 | 0.322 | 0.838 | 0.632 |

Paired on the same deals, pooled over the three search bots:

| comparison | win change | points change |
| --- | --- | --- |
| v5: learned burial − heuristic burial | +0.005 ± 0.011 | +0.80 ± 0.57 |
| v5: learned burial − critic climb | **+0.014 ± 0.010** | +0.60 ± 0.53 |
| v5 critic climb − v4 critic climb | +0.027 ± 0.014 | +2.85 ± 0.98 |
| v5 heuristic burial − v4 heuristic burial | +0.008 ± 0.014 | +1.56 ± 0.90 |
| play only: v5 final − v4 final | +0.006 ± 0.012 | +0.51 ± 1.02 |
| v5 learned burial − v4 critic climb + search | −0.000 ± 0.015 | +0.39 ± 0.94 |

(2026-11-24: these pool three bots that play nearly alike on the same
deals. Clustered by deal the intervals are about 1.7x wider: learned
burial − critic climb is +0.014 ± 0.017 win, while v5 − v4 critic climb,
+0.027 ± 0.025 and +2.85 ± 1.67 points, still holds. See "Intervals
clustered by deal".)

- **Value-guided burial has now caught the heuristic.** The learned
  policy matches the heuristic and edges it (0.523 against 0.513 as
  landlord, not paired: the result files do not record each hand's
  side), and it beats the climb it replaced. Its points gain over the
  heuristic, +0.8 a deal, is at the edge of its interval.
- **It buries points.** The policy puts 2.1 points in the kitty on
  average against the heuristic's 0.04 (the bots bury 9.6), and still
  concedes fewer (76.1 a deal against 77.8, versus smart-v18). It
  trades a few kitty points for the shape of the hand it keeps.
- **Play did not move.** Play only, v5 is +0.006 over v4 final, inside
  the noise: the policy is still on the plateau v4 reached at step 2400.
  Most of the v5 − v4 gain under the critic climb is then likely the
  critic scoring burials better: under the heuristic burial, where only
  declaration and play changed, v5 gained +0.008.
- **The learned burial without search equals v4 with search.** Search
  on top of v5 is not measured yet; it added about +0.04 every time it
  was measured before.
- The network declares in 60% of hands, as v4 did. In training, a third
  of its declarations are no-trump, against about a fifth under the
  bots' declarations.

### A population of eight (built and smoke-tested 2026-09-28)

The single agent's partner is always itself. `train/population.py`
trains eight independently initialised agents instead, each a whole
single agent: its own play network and privileged critic, declaration
network and burial policy, each with its own optimiser. They sit one to
a seat at two tables, so a partner and both opponents are other agents,
and are reseated every 10 steps. Landlord-set hands only. These are the
user's choices: eight agents, random initialisation, two tables, the
10-step reshuffle, and 4096 hands a step.

- **Routing, not a new rollout.** Hand `i` is played at table `i % 2`;
  the table and the seat name the agent. That table, int64[hands, 4],
  goes to `rollout.collect` / `RolloutPool.collect` and to
  `make_starts`, which route every decision to its seat's network,
  every value to its seat's critic, every burial to the landlord's
  agent and every declaration return to the declaring seat's critic.
  The workers are unchanged; the parent groups a lockstep batch by
  agent and runs one forward per agent. GAE already groups by hand and
  seat, and each agent's learner then updates on its own rows.
  With one agent the routed path is the old one exactly: same batches,
  same random draws (`tests/test_population.py`).
- **Sample size.** An agent sits in one seat of half the hands, so it
  learns from an eighth of the seat-trajectories the single agent took
  from the same round. At 4096 hands a step each agent gets 2048, half
  what the single agent's 1024-hand round gave it. The pre-play phase
  needs 8192 hands a step to give each agent the declarations and
  burials a 1024-hand phase gave the single agent (each agent is
  landlord in about 1024 of them).
- **Seatings** are a function of `(seed, epoch)`, not of a live
  generator, so a resumed run seats every agent where the original
  would have. Pre-play phases draw their own seatings on the same
  10-step schedule.
- **Checkpoints** hold all eight agents (about 1 GB with optimiser
  state). `read_checkpoint("…/final.pt#3")` returns agent 3 in the
  single agent's layout, and `modal_train._load_net`,
  `modal_eval.py` and `eval/bots.py` all read through it. So an agent
  is benchmarked with the usual command and `--checkpoints
  /vol/<run>/checkpoints/final.pt#3`.
- In-loop evaluation is off for a population: it measures one network.

**Measured on the smoke run** (`pop8-smoke`, L40S, 4096 hands a step,
four steps from random initialisation, 2026-09-28):

| | step | collect (forward) | update | decisions | per hand |
| --- | --- | --- | --- | --- | --- |
| warm-up step 2 | 101.7 s | 46.6 s (15.2 s) | 54.5 s | 362,756 | 88.6 |
| full-hand step 4 | 102.9 s | 46.9 s (15.0 s) | 52.5 s | 354,368 | 86.5 |
| v5, for scale (1024 hands) | 18.2 s | 8.5 s (2.2 s) | 8.9 s | 61,614 | 60.2 |

- Per decision, a population step costs what a v5 step did: the update
  0.148 ms against v5's 0.144, the collect 0.132 ms against 0.138. The
  step is long because an untrained agent plays ~88 decisions a hand
  against v5's ~60. At v5's hand length the same step would be about
  72 s.
- Splitting the forward eight ways costs about 17% (0.042 ms a decision
  against 0.036); `pool` 2048 gives a mean lockstep batch of ~1,500, so
  ~190 rows an agent.
- A pre-play step at 8192 hands takes 12–15 s; building the play starts
  for 4096 hands about 3 s.
- Peak GPU memory 4.1 GB of 48; host RSS 28.7 GB of 64. A checkpoint is
  1.1 GB.
- Every agent trained on 44–45k rows a step.

### The v6 architecture, and the critic bake-off (2026-09-28)

The user asked for SwiGLU in place of every GELU and for bigger critic,
declaration and burial networks. `nn/arch.py` names the set `v6`; every
config still defaults to `v5`, and fixtures pin the v5 networks'
layouts and outputs to the bit (`tests/test_arch.py`).

| | v5 | v6 |
| --- | --- | --- |
| feed-forwards and heads | GELU | SwiGLU at the same hidden width |
| actor | 10.68M | 13.27M |
| critic | flat: history transformer (128 × 2) + MLP over raw counts, 0.48M | `CardCritic`: one transformer (256 × 4, ff 1024) over CLS, context, 54 card tokens and the history, 4.51M |
| declaration | MLP 2 × 256, 0.27M | residual SwiGLU MLP 3 × 512, 5.0M |
| burial | transformer 128 × 2 (ReLU), 0.42M | SwiGLU blocks 256 × 4, value head 512, 3.6M |

The card critic's token for each card type carries the card's static
features in this trump context -- the block the actor reads -- and its
count in each hand, the kitty and each seat's play to the current
trick. At play start, where the flat critic is an MLP over a
270-vector of counts, that value is the reward for every declaration
and burial.

**Bake-off** (`train/critic_bakeoff.py`, `modal run
modal_train.py::critic_bakeoff`, L40S): 8 rounds of 1024 hands played by
v5-bury final from its own declarations and burials; the last round's
1024 hands held out; targets the Monte-Carlo return. Each arm trains
from scratch on the same 426,296 rows in the same order (AdamW 3e-4,
batch 256) reading v5's frozen history encodings; `v5` is the
checkpoint's own trained critic, for reference. Explained variance on
the held-out hands, every row and at play start (95% intervals
resample hands):

| arm | params | pass | fit | held out | at play start | s/pass |
| --- | --- | --- | --- | --- | --- | --- |
| v5, trained over the whole run | 0.48M | – | 0.425 | 0.404 [0.360, 0.443] | 0.400 [0.353, 0.440] | – |
| flat, fresh | 0.48M | 1 | 0.313 | 0.213 [0.174, 0.249] | 0.227 [0.188, 0.262] | 12.9 |
| flat, fresh | 0.48M | 4 | 0.643 | 0.161 [0.109, 0.212] | 0.135 [0.070, 0.197] | 12.9 |
| flat widened to 256 × 4 | 3.71M | 1 | 0.302 | 0.212 [0.174, 0.245] | 0.223 [0.185, 0.259] | 29.3 |
| flat widened to 256 × 4 | 3.71M | 4 | 0.697 | 0.180 [0.124, 0.230] | 0.145 [0.081, 0.205] | 29.4 |
| **cards** | 4.51M | 1 | 0.374 | 0.338 [0.303, 0.370] | 0.340 [0.296, 0.384] | 39.5 |
| **cards** | 4.51M | 4 | 0.501 | **0.368** [0.330, 0.403] | **0.364** [0.317, 0.411] | 39.6 |

Paired on the same held-out hands, cards minus flat at pass 4: **+0.206
[+0.168, +0.250]** on every row and **+0.229 [+0.178, +0.283]** at play
start; at pass 1, +0.125 and +0.112. Widened flat minus flat is within
±0.025 at every pass.

- **The card critic generalises; the flat one memorises.** From the same
  data the flat critic peaks after one pass and then declines on unseen
  hands while its fit keeps climbing (0.64 fitted, 0.16 held out, slope
  0.66). The card critic holds or improves on unseen hands through four
  passes (0.338, 0.352, 0.369, 0.368), its gap is 0.13 against 0.48,
  and it stays calibrated (slope 0.94–0.98).
- **Size is not what does it.** The flat design at the card critic's
  width and depth is indistinguishable from the original. The gain is
  the structure (card tokens in the trump context); SwiGLU is inside the
  card arm and is not separated here.
- **Fresh, on 28 steps' worth of data, it nearly reaches v5's critic**,
  which trained over the whole v2-v5 lineage (0.368 against 0.404 held
  out, 0.364 against 0.400 at play start).
- It costs about 3× the flat critic's training time per row here (the
  frozen history encoder is in both numbers).

Raw: `evals/2026-09-28/critic-bakeoff-20260928.json`.

**The v6 population smoke run** (`pop8v6-smoke`, same four steps as
`pop8-smoke`, `--arch v6`):

| | v5 shapes | v6 |
| --- | --- | --- |
| warm-up play step (step 2) | 101.7 s | 141.0 s |
| full-hand play step (step 4) | 102.9 s | 134.2 s |
| pre-play step, 8192 hands | 12–15 s | 26 s |
| peak GPU memory | 4.1 GB | 8.7 GB |
| host RSS | 28.7 GB | 28.7 GB |
| checkpoint (8 agents, with optimisers) | 1.1 GB | 2.4 GB |
| critic explained variance, steps 1–4 | −0.009, +0.214, +0.252, +0.265 | −0.007, +0.008, +0.038, +0.189 |

A v6 step costs about 1.35× a v5-shaped one; at v5's hand length (~60
decisions against the untrained ~87) it would be about 94 s. The card
critic starts slower from random weights -- the deeper, residual-scaled
network takes a few hundred minibatches to move where the flat MLP moves
in one step -- and had nearly caught up by step 4; the bake-off has it
ahead after about 1,700 minibatches, some ten population steps.

**The critic's width, and where a v6 step goes** (2026-09-28). The user
asked for a narrower critic. The same bake-off data, paired, at three
widths (`evals/2026-09-28/critic-bakeoff-widths.json`):

| card critic | params | held out, pass 1 / 4 | at play start, pass 4 | s/pass |
| --- | --- | --- | --- | --- |
| 128 × 4, ff 512 | 1.17M | 0.270 / **0.383** | **0.379** | 25.2 |
| 192 × 4, ff 768 | 2.57M | 0.350 / 0.368 | 0.364 | 31.5 |
| 256 × 4, ff 1024 | 4.51M | 0.338 / 0.363 | 0.368 | 40.2 |

Width 128 is level with 256 from the second pass on and slower only in
the first; v6's critic is now 128.

`modal run modal_perf.py::pop_profile` breaks a population step apart
(`evals/2026-09-28/pop-profile-v6-128.json`). What it and two v6 smoke
runs showed:

- **Two full copies of the round are gone.** The rollout compacted the
  shared block and then copied it out: two single-threaded passes over
  ~10 GB, 3.3–4.8 s a step in training. `shared.copy_ranges` puts each
  worker's rows straight into the learner's buffer on threads: 0.3 s.
- **10 rollout workers beat 7** on the 12-core container: the parent's
  wait on them fell from ~24 s to ~18 s (`--rollout-workers 10`).
- **Splitting a forward by history length does not pay.** Each forward
  carries a fixed ~3 ms; two splits added ~12 s of forward a step in
  training (22.6 → 34.8 s), three were worse still in the profile.
  `forward_chunks` stays at 1.
- **The update looked dispatch-bound, and is not.** Shrinking the critic
  3.8× moved it only from 75.7 s to 73.8 s, but that compared two
  containers; measured in one (below), the cost per row is flat from 256
  to 1024 rows a minibatch. It is arithmetic and memory traffic.
- **Host CPUs differ between containers** enough to swamp these savings
  when two runs are compared; compare inside one container.

### A shared critic, and a step that costs 80 s (2026-09-28)

**The critic is shared** (the user's call): one `CardCritic` for all
eight agents, trained on every row of every step (`train/critic_learner.py`),
reading the raw history -- eight agents have eight history encoders, so
a shared critic can read none of them -- and told which agent sits in
each seat. The agents are actors alone. It values a whole round in one
forward, and its explained variance in the smoke run was +0.40 at step 2,
where the per-agent critics were at +0.008: it learns from eight times
the rows. On the bake-off data, reading raw history rather than a
trained actor's encoding costs it 0.08 of held-out explained variance
(0.295 against 0.376, `evals/2026-09-28/critic-bakeoff-raw.json`) -- an
unequal comparison, since the encoding came from v5's fully trained
actor and pop8's actors start from nothing.

**Optimisations**, measured in one container each (`modal run
modal_perf.py::opt_bench`, `::opt_probe`; `evals/2026-09-28/opt-bench-v6.json`,
`opt-probe-v6.json`):

| | eager | optimised |
| --- | --- | --- |
| rollout round, 4096 hands | 42.8 s lockstep | **28.4 s** overlapped, pool 4096 |
| actor update, per row | 135 µs | **95 µs** compiled |
| shared critic training step, 256 rows | 12.8 ms | **8.6 ms** compiled |
| shared critic forward, 1536 rows | 32.7 ms | 21.2 ms compiled |
| actor forward, 192 rows | 7.4 ms | 5.4 ms compiled |

- **Rollout overlap** (`--rollout-overlap --pool 4096`): each worker's
  hands are two halves taking turns with the parent's forward, so a
  round costs about the larger of the parent's and the workers' time,
  not their sum. Doubling the pool without the overlap bought nothing
  (41.0 s); the doubled pool keeps each half's forward as wide.
- **`torch.compile`** (`--compile`) on fixed shapes: every minibatch
  exactly 256 rows (the ragged tails skipped, 0.014% of rows), history
  trimmed to a multiple of 16 (`model.history_bucket`), the model in
  `static_shapes` mode so it reads no length back to the host. At most
  eight widths, each compiled once and shared by all eight agents (a
  second agent recompiled nothing); loss within bf16 rounding of eager.
  The first compile attempt's two failures were exactly those: new
  shapes every minibatch, and inductor failing to lower the mask's
  `torch.arange` -- now a cumulative sum of ones.
- **Not worth it**: larger minibatches (flat per-row cost: 141 / 122 /
  128 µs at 256 / 512 / 1024); CUDA graphs (`reduce-overhead`, 5-13×
  slower in training); a history-length split of the rollout forward;
  stacking the eight agents' updates with `vmap` (the backward fails in
  the memory-efficient attention kernel under `vmap`).

**All of it together** (`pop8v6c-smoke`, v6 with the shared critic,
10 workers, overlap, pool 4096, compiled; from random weights, so hands
run ~88 decisions):

| per step | v6, before | now |
| --- | --- | --- |
| collect | ~55–60 s | 24.2 s |
| actor updates | ~74 s (with their critics) | 37.4 s |
| shared critic update | – | 13.8 s |
| **step** | **~135 s** | **~80 s** |

Compiling costs ~5–6 minutes spread over the first steps of a launch
(and once more when a history width first appears). The pre-play step
is still ~26 s, most of it the burial network's PPO update, uncompiled.

### Keeping the round on the GPU, and a 63 s step (2026-09-28)

A second round of measurements, each the code the run used against a
candidate, in one L40S container (`modal run modal_perf.py::opt_bench2`;
`evals/2026-09-28/opt2-v6.json`; v6, eight agents, 4096 hands):

| | today | candidate |
| --- | --- | --- |
| collection, 10 → 20 rollout workers | 30.8 s | 30.8 s: the parent is the bound, busy 28.2 s of it |
| the parent's round, ~1140 rows | 101.8 ms | 100.1 ms, one gather and one read-back a round |
| | | 164.6 ms, the eight agents stacked into one `vmap` forward |
| | | **62.7 ms, compiled with dynamic shapes** |
| actor update, a 256-row minibatch | 30.5 ms | 27.4 ms, the rows already on the device |
| | | **20.9 ms, and nothing read back a minibatch** |
| | | 447 ms, gathered on a thread into pinned memory |
| shared critic update, a minibatch | 16.3 ms | **11.6 ms, rows on the device, nothing read back** |
| burial update, one agent's rows | 1.79 s | **0.92 s in bf16**; 0.64 s bf16 and compiled |
| declaration update, one agent's rows | 0.33 s | 0.23 s compiled -- 2.6 s a step in all, left alone |

- **The rollout's forward was the parent's cost**, not its gathers or
  its syncs: batching those saved 2%. Compiling the forwards saved 37%.
  Under `vmap` the attention kernel falls back and the stack is slower.
- **The update was waiting on the host.** Each minibatch was gathered
  from pageable memory -- every such upload a stream sync -- and read
  about fifteen numbers back. With the round on the device and the
  reads gone, the profile shows 20.2 ms of device time in a 20.9 ms
  minibatch: 38% matmuls, 12% attention, 7% the fused AdamW, 12% the
  largest fused elementwise and norm kernels, and ~31% smaller kernels
  below the profile's cut. The device is busy the whole time, and most
  of that time is memory traffic rather than matmul arithmetic.
- **The padded move slots are free.** 128 slots, a median of 4 filled
  (mean 11), but every round and 89% of minibatches hold a list over
  32, so trimming to a batch's longest saves nothing -- and at 16 slots
  an eager minibatch costs what it does at 128 (35.2 against 35.4 ms).

**What went in:**

- `buffer.DeviceRows`: the round copied to the device once a step
  (~10 GiB at 4096 hands, 1.2 s), every learner's minibatches indexed
  there. `PPOLearner` and `CriticLearner` then run `_update_on_device`:
  the legal-action check once per update; a non-finite loss or gradient
  refused on the device by the fused AdamW's `found_inf` -- weights,
  moments and step count untouched, as the host path's not stepping;
  the metrics summed on the device and read once. Taken with fixed
  shapes (`--compile`), a fused optimiser and no `target_kl`
  (`PopulationConfig.device_rows`, on by default). The tests hold it to
  the host path's weights and metrics, and to refusing a NaN step.
- `rollout.routed_step(forwards=)`: `"static"` cuts each forward's
  history on the host to its width bucket; `"compiled"` runs those
  through `torch.compile(dynamic=True)`, one graph for every batch size,
  width and agent. `--compile` turns it on (`TrainConfig.rollout_forwards`).
  Tested: the static path collects the same actions, log-probabilities
  and values as eager, serially and through the pool.
- `BuryTrainConfig.bf16`, on by default and on CUDA only: the burial
  update's forward under bf16 autocast, as the play network's and the
  critic's already were. Its picks are still sampled in float32.

**The smoke run** (`pop8v6d-smoke`, the flags of `pop8v6c-smoke`):

| per step | `pop8v6c` | `pop8v6d` |
| --- | --- | --- |
| collect | 24.2 s | 20.7 s (the parent's forward 9.3 s) |
| actor updates | 37.4 s | 27.6 s |
| shared critic update | 13.8 s | 9.3 s |
| the round's upload | -- | 1.2 s |
| **step** | **~80 s** | **~63 s** |
| pre-play step | ~26 s | ~18 s |

The first step compiles (493 s), the second is still compiling the
rollout (105 s), and the first play step after a pre-play block compiled
newly seen widths (update 57.8 s, critic 24.7 s). The GPU peaked at
15.5 GB. What remains is the parent's own work -- busy 18.5 s of the
20.7 s collection: the compiled forward 9.3 s, the critic 4.2 s, the
gather 3.5 s -- and arithmetic in the updates, which only changing what
is computed (model size, minibatches a step) would move.

**A bigger GPU, more CPUs** (`modal run modal_perf.py::hw_bench`; an H100
SXM and, as the control, an L40S, 32 CPUs each; the code the run uses;
`evals/2026-09-28/hw-h100.json`, `hw-l40s.json`):

| | L40S | H100 |
| --- | --- | --- |
| collect, 10 / 16 / 24 / 30 workers | 21.1 / **18.2** / 20.5 / 20.6 s | 19.7 / **15.2** / 17.8 / 18.3 s |
| actor updates, eight agents | 29.4 s (20.9 ms a minibatch) | 23.9 s (17.0 ms) |
| shared critic update | 9.4 s | 11.8 s |
| pre-play step | 17.1 s | 13.9 s |
| a play step, 16 workers (sum of the parts) | ~62 s | ~56 s |

- **More workers help up to 16**, ~3 s a step, then the parent is the
  bound again (busy 17.0 s of 18.2 on the L40S) and more cost time.
  At 10 workers 32 CPUs are no faster than 12 (21.1 s against 20.7).
- **The H100 buys ~10% of a step.** The rollout's forwards are small
  batches and barely speed up (8.1 → 6.6 s), and the updates stop being
  the device's: the critic's is *slower* on the H100, and the H100
  host's copies were ~15% slower too (the parent's gather 3.8 against
  3.3 s), so the updates are bound by the host launching their kernels
  -- ~17 ms an actor minibatch, ~8 ms a critic one there. (On the L40S
  both updates are the device's: the capture below, which removes the
  host's time, moved them 2% and 6%.) Removing that host time is what
  would let the faster GPU pay; the H100 at ~2x the price an hour does
  not, as things stand.

### The update as a CUDA graph, and a 35 s step on an H100 (2026-09-28)

`train/graphs.py`: each update step -- the minibatch's gather from the
device rows, the forward and loss, the backward, the clip, the fused
AdamW's step (made `capturable`) with its on-device refusal of a
non-finite step, the metric sums -- captured as one CUDA graph per
history width after two uncaptured steps of that width, and replayed.
The graphs are dropped when anything they read by address may have
moved (the device rows, the optimiser state, the learning rate), and a
learner's graphs share one memory pool, which is safe because nothing
in it outlives a replay. `--cuda-graphs` (`PPOConfig.cuda_graphs`, and
the critic's through it); `DeviceRows` now persists across steps,
refilled in place, so the graphs keep their addresses.

Per minibatch (`modal run modal_perf.py::graph_bench`;
`evals/2026-09-28/graph-{l40s,h100}.json`):

| | L40S | L40S, captured | H100 | H100, captured |
| --- | --- | --- | --- | --- |
| actor | 20.7 ms | 20.3 ms | 16.4 ms | **9.4 ms** |
| shared critic | 6.45 ms | 6.05 ms | 8.46 ms | **3.27 ms** |

The capture changes nothing it should not (`::graph_lockstep`,
`graph-lockstep-l40s.json`: three copies stepped together on the same
minibatches, the weight gap after every step). The actor's captured
weights equal the uncaptured ones exactly at every one of 352 steps.
The critic's stay as close to an uncaptured run as a second uncaptured
run does -- 9.9e-5 against 1.6e-4 after the first replay, 0.070 against
0.080 after 704 steps -- because its attention backward accumulates in
a different order each run, captured or not. `tests/test_cuda_graphs.py`
(GPU only; `modal run modal_perf.py::gpu_tests`) holds the captured
update to the uncaptured one, eager and compiled, through a refused
NaN step, an optimiser reload and new device rows.

**The smoke run** (`pop8v6e-h100-smoke`: H100, 20 CPUs, 16 workers,
`--compile --cuda-graphs`, otherwise the flags of `pop8v6d-smoke`):

| per step | L40S, 10 workers (`pop8v6d`) | H100, 16 workers, captured (`pop8v6e`) |
| --- | --- | --- |
| collect | 20.7 s | 13.6–14.1 s |
| actor updates | 27.6 s | 12.5–13.2 s |
| shared critic update | 9.3 s | 4.6–4.9 s |
| **play step** | **~63 s** | **~35–37 s** |
| pre-play step | ~18 s | ~13–15 s |

The first step compiles and captures (608 s), and the first play step
after a pre-play block compiles and captures newly seen widths (134 s).
16.6 GiB of GPU, 27.4 GiB of host memory.

**What a run costs in time.** At the v5-bury lineage's 4150 play steps,
on pop8's schedule (300 warm-up, then 100 pre-play steps before each
200 play), from these untrained-agent step times -- hands shorten as
the agents learn, so these are high:

| | play step | pre-play step | 4150 steps | GPU hours at list price |
| --- | --- | --- | --- | --- |
| L40S, 10 workers | ~63.7 s | ~17.5 s | ~83 h | ~83 × $1.95 |
| H100, 16 workers, captured | ~37 s | ~14 s | ~50 h | ~50 × $3.95 |

About 1.65x faster for about 1.2x the GPU cost, before CPUs and memory
(the H100 container asks for 20 CPUs to the L40S's 12).

### What reading raw history costs the shared critic (2026-09-29)

The shared critic reads the raw history tokens, and on the bake-off
data that cost it ~0.08 of held-out explained variance against a critic
reading v5's trained actor's encoding -- a comparison unfair to a
population whose agents start from nothing. Two more arms, on the same
data and seed as before (`train/critic_bakeoff.py`; `modal run
modal_train.py::critic_bakeoff --arms flat,cards-128,cards-raw-128,cards-rand-128,cards-pre-128`;
`evals/2026-09-28/critic-bakeoff-shared-arms.json`), paired against the
raw-history arm on the same held-out hands:

| arm, width 128 | held-out EV, pass 4 | against raw history, pass 4 |
| --- | --- | --- |
| flat | 0.161 | −0.145 [−0.186, −0.102] |
| raw history (`model.shared_critic`) | 0.306 | -- |
| **an untrained actor's encoding, frozen** | **0.358** (0.365 at pass 3) | **+0.052 [+0.024, +0.081]** |
| v5's trained actor's encoding | 0.383 | +0.077 [+0.052, +0.103] |
| its own two-layer encoder, trained with it | 0.300 (0.004 for two passes) | −0.006 [−0.028, +0.015] |

(The first three repeat the earlier runs to within 0.01.)

- **Most of the gap is not what v5 learned.** A randomly initialised
  history encoder of the actor's design (384 wide, 3 causal layers),
  frozen, recovers about two thirds of it. Raw history tokens, each
  projected on its own, are harder for the critic to use than tokens
  that have each been mixed with the plays before them -- even by
  random weights.
- **The critic's own encoder, trained end to end, did not help here.**
  It sat at the mean for two passes and was still climbing at the
  fourth. (Not the gradient clip, as first guessed -- see below.)
- This is the small-data regime (about 28 PPO steps of critic data). A
  population's shared critic fits eight times the rows every step, which
  may narrow the raw arm's gap on its own.

**The critic's own encoder, again** (`--arms cards-raw-128,cards-rand-128,
cards-pre-128,cards-pre128x2-sep-128,cards-pre384x3-sep-128 --epochs 6`;
`evals/2026-09-28/critic-bakeoff-pre-sep.json`). `cards-pre<W>x<L>-sep`
is an encoder `W` wide and `L` deep whose gradients are clipped apart
from the critic's; every pre-encoder arm logs both gradient norms.

| arm | parameters | best held-out EV | pass 6 | against raw, pass 4 |
| --- | --- | --- | --- | --- |
| raw history | 1.13M | 0.304 | 0.304 | -- |
| untrained encoder, frozen | 1.17M | 0.352 (pass 4) | 0.277 | +0.059 [+0.031, +0.090] |
| own encoder 128x2, one clip | 1.69M | 0.057 (pass 6) | 0.057 | −0.289 |
| own encoder 128x2, clipped apart | 1.69M | 0.353 (pass 6) | 0.353 | +0.054 [+0.022, +0.084] |
| **own encoder 384x3, clipped apart** | 8.34M | **0.367 (pass 3)** | 0.293 | **+0.070 [+0.042, +0.097]** |

- **The clip was not the problem.** The narrow encoder's gradient norms
  before clipping were 4e-5 falling to 2e-7, the critic's ~0.014 --
  both far under the 0.5 bound, so neither clip ever acted. The 128x2
  arm starts collapsed -- the critic predicting the mean, EV 0.004 --
  and escapes at a pass that differs from run to run (the third before,
  the sixth and the second here; clipped together or apart made no
  difference, since the clip never bit). Why it collapses is not known.
- **At the actor's width it does not collapse,** and it learns fastest:
  0.328 after one pass, 0.367 after three, level with the frozen random
  encoder and 0.07 above raw history, then over-fits the seven rounds
  (0.293 by pass 6, as the frozen encoder does). It is 7M parameters
  of encoder in front of a 1.2M critic.
- Over-fitting a fixed set of seven rounds is this measurement's limit,
  not a run's: a run's critic sees new rows every step. The best-pass
  numbers are the comparable ones.

**Adopted** (the user's call, 2026-09-29): v6's shared critic runs the
raw history through its own causal encoder, 384 wide and 3 layers deep,
trained with it (`ModelConfig.critic_history_d` / `critic_history_layers`,
`CardCritic`; 0 layers reads it raw as before). 8.34M parameters, 7.16M
of them the encoder. What it costs a step (`pop8v6f-smoke`,
`pop8v6f-h100-smoke`, the flags of `pop8v6d` / `pop8v6e`):

| per play step | L40S, raw | L40S, encoder | H100 captured, raw | H100 captured, encoder |
| --- | --- | --- | --- | --- |
| collect (its critic forward) | 21.3 s (4.2) | 26.0 s (7.7) | 13.6 s (1.3) | 16.1 s (2.4) |
| actor updates | 29.1 s | 28.3 s | 13.2 s | 12.9 s |
| shared critic update | 9.5 s | 22.7 s | 4.8 s | 10.5 s |
| **step** | **~63 s** | **~80 s** | **~36 s** | **~44 s** |
| pre-play step | ~18 s | ~19 s | ~14 s | ~15 s |

About a quarter more a step: the critic's update more than doubles, its
rollout forward nearly doubles, and nothing else moves. Compiling the
encoder adds ~3-6 minutes to a launch. Peak GPU memory is unchanged
(16.1 / 16.7 GiB). At the v5-bury lineage's 4150 play steps: ~102 h on
the L40S, ~60 h on the H100.

**The history, encoded a trick at a time -- tried and removed** (the
user's call on these numbers; built in `d7eea4b`, reverted in `47c7385`,
where `model.HistoryStore` and `rollout.RolloutCaches` can be restored
from). Within a hand a seat's
history only grows and the encoder is causal, so each decision needs
only the plays since the seat's last -- about four, where the history
averages ~44 -- plus the open trick's last three cached tokens again,
whose trick-won flag is written when the trick closes (resuming without
them measurably goes stale; the tests hold both). One store per agent's
encoder over the (hand, seat) slots it plays, and one for the shared
critic's; about 20 GB of GPU at 4096 hands. Measured against the same
flags without it (`pop8v6g-smoke`, `pop8v6g-h100-smoke`), at equal
decision counts:

| parent, per play step | L40S | L40S, cached | H100 | H100, cached |
| --- | --- | --- | --- | --- |
| actors' forward | 10.6 s | 9.9 s | 6.4 s | 7.1 s |
| critic's forward | 7.9 s | 4.9 s | 2.4 s | 2.0 s |
| collect | 26.3 s | 22.1 s | 15.8 s | 15.3 s |
| peak GPU memory | 16 GiB | ~36 GiB | 16 GiB | 36 GiB |

- **About 4 s a step on the L40S** (~80 -> ~76 s), nearly all of it the
  critic's forward. Its updates were a further ~2 s faster in that run,
  but the cache does not touch them: that is container variation.
- **Nothing on the H100.** The store's incremental encoding runs
  uncompiled -- some sixty small launches per agent per round -- and on
  the faster card that host time costs what the arithmetic saves; the
  actors' forward got slower.
- Compiling the store's encoding (dynamic shapes, as the rollout's
  forwards are) is what would turn the actors' half into a gain; not
  done. Not worth 20 GB and a code path for ~5% on one card.

---

### Why pop8 diverged (2026-09-29)

`pop8` (H100; compiled rollout and update, CUDA graphs) was healthy for
35 steps -- approx_kl ~0.006 -- and then each agent in turn ran away:
agent 0 at step 36, the last at 83; approx_kl to ~1e8, half an agent's
rows at the log-ratio clamp, gradients 1e17 before clipping, logits from
~30 to ~1e4 in a few steps (`evals/2026-09-29/`: the run's metrics,
`diag-pop8.json`, `logit-scan-diag-r1.json`). Nothing preceded it in the
auxiliary losses; each agent's entropy had been falling, and it broke
somewhere between 1.0 and 1.4.

Runs from scratch, same seed, 70-90 warm-up steps each, isolated it:

| run | rollout | update | first agent broken | play step |
| --- | --- | --- | --- | --- |
| R1 | compiled | compiled, CUDA graphs | step 35 (six by 44) | ~42 s |
| R3 | eager | compiled, CUDA graphs | step 30 (seven by 51) | -- |
| R2 | eager | eager, host | none by 90 (one spike, recovered) | ~73 s |
| R4 | compiled | eager, host | none by 60 | ~67 s |
| R5 | compiled | fixed shapes, CUDA graphs, **not compiled** | none by 40+ | ~51 s |

- **`torch.compile` of the update is the cause.** The compiled rollout
  is not (R4), nor the fixed shapes, the device rows or the CUDA graphs
  (R5; graphs matched compiled-without-graphs exactly in the diagnostic).
  On healthy networks every path agrees with eager to bf16 noise; what
  the compiled training graph does differently shows only as logits grow.
- **The recipe has a milder version of it.** The all-eager run's agent 7
  spiked to approx_kl 0.27 at step 64 (entropy 1.07) and recovered. A KL
  guard on the update (stop an agent's update past a threshold) would
  keep such a spike from compounding; not added, the user's call.
- Once an agent's logits are ~1e4, bf16 rounding makes every path's
  log-probabilities disagree by tens of nats (up to 64), so a broken
  agent never recovers: the precision is the amplifier, not the cause.
- **Not an extreme reward.** Kitty multipliers can make a row's reward
  ~4.8 (a normal trick's is at most ~0.25), but advantages are normalised
  per minibatch and clipped, the returns' own value loss is flat through
  the onset, agents broke one at a time rather than a table at once, and
  the eager runs see the same rewards without breaking.

`pop8b` runs R5's configuration.

### pop8b's KL spikes, and the guard (2026-09-29)

`pop8b` did not diverge, but its milder instability grew. Agent-steps
with approx_kl over 0.05, per 50 steps: 0, 1, 6, 13, 24, 6 to step 300;
then 39, 23, 114, 100 once learned declaring and burial changed the
hands. By steps 401-500 agents 1 and 6 were over 0.05 on nearly every
step (peaks 0.4-0.7, up to 3% of their rows at the log-ratio clamp),
recovering each time but never settling; the other six stayed near
0.01. Explained variance fell from ~0.19 to ~0.04 at step 300 with the
critic's loss unchanged: the kitty's large, predictable rewards left
with random burial (15 points buried -> 0.3), not a critic fault.

`modal_perf.py::diag_kl` on the step-400 checkpoint
(`evals/2026-09-29/diag-kl-pop8b-400.json`) settled where the KL comes
from. Before the update, every agent's eager log-probabilities match the
compiled rollout's (KL 0.0003-0.0014 in bf16, no clamped rows), so it is
not a rollout/learner mismatch. Within one update agent 6's
per-minibatch KL climbs: 0.002-0.005 for the first minibatches, 0.05 by
the 16th of 136, 0.2-0.34 through the second half, 1.05 at worst. A
healthy agent's never passes 0.045. The run's path (fixed shapes, CUDA
graphs, device rows) gives the eager host update's KL to four digits.

So the policy walks too far within a pass, which is what PPO's
`target_kl` early stop is for. It now runs on the device path as well
(`_update_on_device`: a flag set by the first minibatch over the
threshold refuses it and every later one through the fused optimiser's
`found_inf`, as for a non-finite step; the weights are the host path's),
reports `kl_at_stop` and, per agent, `early_stop` and `n_minibatches`,
and is `--target-kl` at launch. At 0.05 it would have stopped agent 6 at
minibatch 16 of that update and left a healthy agent untouched.

**`pop8c` -- `pop8b`'s step 900 to 1300 with `--target-kl 0.05`
(2026-09-30, `evals/2026-09-30/pop8c-metrics.jsonl`).** The spikes went:
no update's approx_kl passed 0.025 (`pop8b`'s reached 0.7), no agent was
ever left without a step, and the guard refused single minibatches that
had jumped to KL 1.25 and 1.8. But by step 900 the threshold bound almost
every update, not only the spikes: 88-100% of agent-updates stopped
early, the median one after 13 of ~125 minibatches, and the agents took
24% of their minibatches overall (agent 7 5%, agent 4 8%, agent 5 48%).
The KL at a stop sat just past the line (median 0.079, 99th percentile
0.27). At step 400 a healthy agent's minibatches never passed 0.045; by
step 900, with entropy 0.40 against ~0.55, the same learning rate
crosses 0.05 within a few dozen steps. So 0.05 cut the learning roughly
fourfold. Entropy kept falling (0.40 -> 0.37), the critic's loss rose
(0.0016 -> 0.0017).

Ladder at step 1300 (`evals/2026-09-30/pop8c-final-*`): the population's
mean went from -9.0 points at step 500 to -3.2 with random pre-play
(-10.1 to -3.5 with its own), the best agent to +2.9 (0.537 win) and
+0.9 (0.500). Whether the guard helped is not separable from that: the
gain spans 400 unguarded and 400 guarded steps (`pop8b` step 900 is kept
to split them).

**Continued to step 2800 with the guard at 0.15** (2026-10-01, the
user's call). Updates stopped early 56% of the time and took 58% of
their minibatches (agents from 20%, agent 3, to 84%); no update's KL
passed 0.086, none went without a step, and 37 single minibatches that
had jumped past KL 1 (up to 3.7) were refused. Entropy held (0.38 ->
0.37); the critic's loss kept rising (0.0017 -> 0.0023).

### Which follows the network is shown, in training and in evaluation (2026-11-13)

**Training and evaluation offer the network different follows.** Training
shows it the simulator's MoveSet (`legal_moves(cap=max_candidates)`, 128).
The evaluation host shows it the engine's `enumerateCandidates` at 128,
and the agent can only pick from what it is shown. Both were compared with
the exact legal set: brute force, judged by the respective rules, which
agree exactly (below). Random play over 2,000 hands (simulator) and
600 hands (host), policy weighted toward large plays:

| multi-card follows | simulator (training) | host (evaluation) |
| --- | --- | --- |
| offered set incomplete | 0.8% | 13.8% |
| a trick-winning follow is legal, none offered | **1.3%** (52 of 4,060) | **11.8%** (149 of 1,264) |
| the same, pair leads only | 0.2% | 7.2% |
| the same, 4-card leads | 28% | 49% |

With a uniform random policy the losses are 0.7% and 9.8%. So the network
trains with nearly every follow on offer and is benchmarked with a
thinner list: about 0.25 lost winning follows a hand in evaluation, against
~0.03 in training. Every number against the bots so far was measured
through the host's list, so they are likely to understate the agents. The
remaining simulator gap sits at tractor and throw leads, where it falls
back to the single canonical follow once 1,024 fills are exceeded.

```bash
python scripts/follow_coverage.py 2000 128 big      # the simulator
npx tsx src/followCoverage.ts 600 big                # the evaluation host
```

**The two follow rules agree.** `src/dumpFollowAll.ts` judges *every*
follow of 600 structure-rich positions (trump led half the time, throws
carrying tractors), not a random hundred as `tests/test_differential.py`
does: 212,585 follows, 1,968 of them legal, and the Python rule matches
the engine on all of them (`scripts/compare_follow_all.py`).

**`smart` was the bot refusing its own follows.** pop8c's agent 3 against
`smart` with bot pre-play failed on every attempt with "must include
tractors of length 2 in trump". The host's candidates all pass the
reducer (412,084 checked over 700 hands); `smart`'s own follows did not.
Its follow paths predate the order-independent obligations, and on 20 of
the 600 positions above it played loose pairs where the rule demands a
tractor. `pickBotAction` now repairs a refused follow on its way out and
counts it (`botFollowRepairs()`), leaving legal follows, and the bots'
internal simulations, exactly as they were. `smart-v18`/`v28`/`v34` needed
no repairs over 48 real positions with a live tractor obligation, too few
to clear them; the guard covers them either way. Re-running the failing
pair would confirm the fix end to end; it did (2026-11-13: all 770 deals,
0.562 win, +0.18 levels, +7.0 points, `evals/2026-11-13/`).

**Evaluating on the training list** (`--candidates sim`, 2026-11-14). The
client can list the network's moves itself, with the simulator's
`legal_moves(cap=max_candidates)` on the rebuilt position -- the rollout's
exact call -- and send the chosen cards (`{"t": "play", "cards": [...]}`);
the host maps them to the seat's cards and the engine's reducer judges
them as before. That list also carries throws that are possible but not
provably safe, as training's does, so a blocked throw is played out with
the engine's penalty and counted (`learner_blocked`), not raised. The
default stays `host`, so every stored result keeps its meaning and its
key; `sim` results are stored apart and `tab_evals.py` labels them
`+sim`.

```bash
TRACTOR_EVAL_APP=tractor-eval-v5-sim modal run --detach modal_eval.py::smart \
  --checkpoints /vol/v5-bury/checkpoints/final.pt --pre-play random --candidates sim
TRACTOR_EVAL_APP=tractor-eval-pop8c-sim modal run --detach modal_eval.py::population \
  --checkpoint /vol/pop8c/milestones/step_0002800.pt --pre-play random --candidates sim \
  --out pop8c-2800-random-sim.jsonl
```

**What it changes** (2026-11-14, `evals/2026-11-14/`, random pre-play, paired
on the same 770 deals a bot, host list -> training's list):

| | win | points a hand | levels a hand |
| --- | --- | --- | --- |
| `v5-bury` final, over v18/v28/v34 | -0.002 +/- 0.011 | **+1.67 +/- 1.02** | +0.226 -> +0.256 |
| `pop8c` step 2800, 8 agents x 4 bots | -0.002 +/- 0.003 | +0.20 +/- 0.31 | -0.011 -> -0.011 |

Smaller than the coverage numbers suggested. The list also gives back the
throws that are possible but not provably safe, and the agents take them:
`v5-bury` was blocked about once a hand (6,389 over 6,160 hands), the
population on 2.4% of its decisions, each paying the engine's penalty.
Records on the two lists are not like for like; which one later
benchmarks use is the user's call.

### The burial update, and why the critic caps it (E3, 2026-11-14)

From `pop8c` step 2800, every agent's burial network trained 60-100
more PPO steps with play, declaration and the shared critic frozen
(`modal_perf.py::bury_warmstart`; metrics `evals/2026-11-14/e3*-metrics.jsonl`).
Greedy burials on 2,048 landlords, valued by the critic from the
landlord's seat (heuristic 0.0762, step 2800 0.0687):

| arm | update | critic value | ladder vs step 2800 as trained | vs heuristic burial |
| --- | --- | --- | --- | --- |
| A | imitate the heuristic, then 100 PPO steps (not zero) | 0.076 -> 0.074 | -- | -- |
| B | as trained (value-head baseline), 100 steps | 0.0740 | -0.001 +/- 0.004 win, -0.13 +/- 0.20 pts | -0.028, -2.05 |
| C | leave-one-out over 4 burials per landlord, 100 steps | **0.0828** | **+0.007 +/- 0.004, +0.53 +/- 0.20** | -0.019, -1.40 |
| D | C with the minibatch scaled by 4, 60 steps | 0.0730 | -- | -- |
| E | D at lr 1e-4 and 2 epochs, 60 steps | 0.0714 | -- | -- |

Ladders: all 8 agents with their own declarations and burials against
smart-v18/v28/v34, 770 deals, paired (`evals/2026-11-14/pop8c-e3{b,c}-policy.jsonl`).
C against B directly: +0.008 +/- 0.004 win, +0.65 +/- 0.20 points, 7 of 8
agents up.

- **The update as trained learns nothing that shows in play.** B's critic
  value rose, its play did not move. Its baseline is the burial network's
  value head, which must predict how good the whole hand is, so the
  advantage is mostly the hand's luck. Every update clipped ~55% of its rows.
- **Leave-one-out is a real gain** (`--bury-samples 4`, zero): each
  burial is judged against the same landlord's other three, so the
  hand's luck cancels.
- **The critic is the ceiling.** C's burials beat the heuristic by the
  critic (0.0828 against 0.0762) and lose to it in play. Optimising the
  critic harder finds its mistakes. A reward from playing each burial out
  with the frozen play policy would not have them; that is a change to
  the reward, so it is the user's call.

**Arm F2: the burial's return played out (2026-11-14, the user approved
the test).** C's update with `--bury-reward playout`: each of the 4
burials is played to the end by the frozen play policy and returns the
landlord team's actual margin (`train/starts.py::playout_values`, on the
rollout's worker pool), 2,048 landlords a step, 100 steps, ~74 s a step.
Ladder, paired as above (`evals/2026-11-14/pop8c-e3f2-policy.jsonl`):

| F2 against | win | points |
| --- | --- | --- |
| C (critic return) | **+0.007 +/- 0.004** | **+0.44 +/- 0.20** |
| B (as trained) | +0.016 +/- 0.004 | +1.09 +/- 0.20 |
| step 2800 as trained | +0.015 +/- 0.003 | +0.96 +/- 0.19 |
| heuristic burial | -0.012 +/- 0.003 | -0.96 +/- 0.19 |

The gap to the heuristic halves (-0.026 as trained, -0.019 with
leave-one-out, -0.012 played out), with a quarter of C's landlords a
step. `zero2` took the play-out return from step 900
(`--bury-reward playout --bury-landlords 512`).

### A zero bot that beats the fair search bots (2026-11-14)

The user's condition: the bot must be zero, trained without any
heuristic knowledge. `zero2` is: random initialisation, single-agent
self-play, its own declaration and burial policies learned from
scratch (no climb, no heuristic burial, no bot data). v5 networks with
the v5 lineage's update settings (lr 3e-4, minibatch 256, one epoch, no
KL guard), 1024 hands a step, warm-up 300 steps on uniform declarations
and burials, then blocks of 100 pre-play and 200 play steps. Burial:
leave-one-out over 4 burials per landlord (E3 arm C), with played-out
returns from step 900 (arm F2, 512 landlords a step). Launched
2026-11-14 05:16; step 1000 at 09:40.

Own declarations and burials against smart-v18/v28/v34, 770 deals a bot:

| step | search | seed | win | levels | points |
| --- | --- | --- | --- | --- | --- |
| 500 | -- | 20260923 | 0.473 | -0.038 | -1.0 |
| 500 | 8 worlds | 20260923 | 0.523 | +0.048 | +2.0 |
| 750 | -- | 20260923 | 0.493 | -0.007 | +0.2 |
| 750 | 8 worlds | 20260923 | 0.527 | +0.068 | +3.2 |
| 1000 | -- | 20260923 | 0.516 | +0.057 | +2.5 |
| 1000 | 8 worlds | 20260923 | **0.556** | **+0.125** | **+4.4** |
| 1000 | 8 worlds | **20261114** | **0.572** | **+0.165** | **+6.2** |
| 3000 | -- | 20260923 | 0.556 | +0.135 | +6.0 |
| 3000 | 8 worlds | 20260923 | 0.563 | +0.161 | +7.3 |
| 3000 | 8 worlds | 20261114 | 0.580 | +0.197 | +8.0 |
| 3000 | 8 worlds, confident 0.99 | 20260923 | **0.582** | **+0.202** | **+8.5** |
| 3000 | 8 worlds, confident 0.99 | **20261114** | **0.597** | **+0.223** | **+9.1** |

Play only (random pre-play for both sides): 0.513 / +1.5 points at step
500, 0.531 / +3.4 at step 1000. Search (`eval/search.py`: worlds dealt
under the public constraints, the policy and the critic) is zero too;
it added +0.050, +0.034 and +0.041 win at steps 500, 750 and 1000
(paired). By step 3000 the policy is confident enough that search at the default
threshold (skip a decision when one move holds 0.9 of the policy) adds
only +0.008 win; searching every decision under 0.99 adds +0.026 +/-
0.014 win and +2.53 +/- 0.87 points over the plain policy, paired. The
run continued to step 4000 and declined from its peak (0.528 at step
4000; `evals/2026-11-15/`). For comparison, v5-bury -- not zero, its v4 parent played
from heuristic-seeded burials -- reached 0.566 with its own pre-play
and no search. Records: `evals/2026-11-14/zero2-*`.

`zero1` (v6 networks, same zero recipe) stalled at 0.48-0.49 play only:
on v6, lr 3e-4 crossed the KL guard within a pass, and at the lower
rates that kept it inside the guard it learned little. Stopped at step 1950.

### Holding the peak, and expert iteration (2026-11-15 to 17)

**A lower learning rate holds the peak.** `zero2-lr1e4` resumed `zero2`
at step 3000 with lr 1e-4 and reached 0.562 / +6.9 points at step 4000.
That is +0.034 win over `zero2` at step 4000, paired, and +0.017 +/-
0.007 pooled over the milestones from 3250 to 4000. Continuing it to
step 5000 at 1e-4 (`zero2-c1e4`) holds the level: 0.571 / +7.8, and
0.582 / +9.3 play only. Lowering lr to 5e-5 (`zero2-c5e5`) adds nothing:
0.554 / +6.5 at step 5000. Two other arms from step 4000 also showed
nothing:
- **A play-out return for declarations** (`zero2-dpo`, the user approved
  the test): −0.002 +/- 0.009 win at 4250 and 4500; stopped.
- **v6 networks on `zero2`'s recipe** (`zero3`): reached 0.517 at step
  750, then collapsed to 0.360 at step 1000 in KL bursts; stopped.

**Expert iteration** (`train/distill.py`). Search is a policy-improvement
operator built only from the policy, the critic and the rules, so
training the policy toward search's choices is zero, as AlphaZero's
search targets are.
- **Labels.** `modal_perf.py::distill_gen` plays hands from
  `zero2-lr1e4` step 4000's own deals, declarations and burials, sampling
  moves as training does. Wherever search would act (more than one move,
  none above 0.99) it labels the position with search's choice: 8
  worlds, top 3. That gave 126k positions from about 7,500 hands. Search acted
  on ~28% of decisions and overruled the policy's top move on ~60% of
  those.
- **Update.** After each PPO update, a cross-entropy step on the actor
  alone toward those labels, with its own AdamW optimiser
  (`--distill-paths`).

Two arms from `zero2-lr1e4` step 4000 to 5000, paired with `zero2-c1e4`
over the milestones from 4250 to 5000:

| arm | distillation | win | points |
| --- | --- | --- | --- |
| `zero2-dst` | lr 3e-5, 2 minibatches of 512 a step | +0.000 +/- 0.007 | +0.43 +/- 0.43 |
| `zero2-dst2` | lr 1e-4, 8 minibatches of 512 a step | +0.001 +/- 0.007 | **+0.75 +/- 0.43** |

`zero2-dst2`'s agreement with search rose from 0.43 to 0.46. Its step
5000 scores 0.579 / +0.225 / +9.0, the best plain result, and 0.583 /
+8.8 play only. The policy gain shows most with search on top, where
search's labels and the policy now agree on more positions:

| search 8 worlds, confident 0.99 | seed | win | levels | points |
| --- | --- | --- | --- | --- |
| `zero2-lr1e4` step 4000 | 20260923 | 0.597 | +0.229 | +9.5 |
| `zero2-lr1e4` step 4000 | 20261114 | 0.592 | +0.224 | +9.1 |
| `zero2-c1e4` step 5000 | 20260923 | 0.592 | +0.229 | +9.4 |
| `zero2-c1e4` step 5000 | 20261114 | 0.598 | +0.221 | +9.5 |
| `zero2-dst2` step 5000 | 20260923 | **0.607** | **+0.259** | **+10.0** |
| `zero2-dst2` step 5000 | **20261114** | **0.610** | **+0.266** | **+10.8** |

Over both seeds `zero2-dst2` with search beats `zero2-c1e4` with search
by **+0.014 +/- 0.010 win and +0.99 +/- 0.65 points** a hand, paired
(9,240 hands), and `zero2-lr1e4` with search by +0.014 +/- 0.010 and
+1.15 +/- 0.66. It is the strongest zero bot so far. Search adds +0.028
+/- 0.014 win and +1.06 +/- 0.93 points over its own plain policy.
(2026-11-24: clustered by deal, the gap over `zero2-c1e4` is +0.014 +/-
0.019 win and +0.99 +/- 1.20 points, not established; search's gain,
+0.028 +/- 0.023 win, stands. See "Intervals clustered by deal".)

A second round is running: fresh labels from `zero2-dst2` step 5000
(`/vol/distill/dst2-5000`) train `zero2-dst3` to step 6000, against a
plain-PPO control from the same checkpoint (`zero2-d2c`). Records:
`evals/2026-11-16/`.

### Card-by-card play, E7 (built 2026-11-19, not yet trained)

The user's design, in `E7.md`: every play chosen card by card in
ascending type order, then SUBMIT, so the network is no longer limited
to a capped list of 128 moves or the simulator's one hard-coded follow
past 1,024 fills. One play is one PPO action (the sum of its picks'
log-probabilities). It ships with the Large SwiGLU networks (`--arch
v7`: actor 38.1M, critic 14.8M, declaration 12.7M, burial 11.0M) and is
to be trained from scratch (`--action-space cards`).

- `sim/picks.py` decides which next pick is legal. It agrees exactly
  with brute force over `rules/follow.py::is_legal_follow` on 4,338
  simulated follow positions and 2,338 synthetic heavy ones, with no
  dead ends (`tests/test_picks.py`).
- The serial collector, the worker pool (with and without overlap), the
  learner and both evaluators run in card mode. At the rollout's
  weights the learner recovers each play's stored log-probability to
  1e-6 (`tests/test_cards_mode.py`).
- A CPU smoke run of v7 card mode for 2 steps, through `tractor.cluster
  train` with declaration and burial phases, peaks at 6 GB. Its
  checkpoint evaluates through `tractor.cluster eval`.
- Card mode does not yet support compiled or graph-captured forwards,
  distillation, search, or the app's TypeScript port. The loop refuses
  the first three at launch.

The launch command for Bouchet is in `ycrc/README.md` §6.

### Search on CPUs (2026-11-19)

The user's plan: wider search for the labels, and search moved off the
GPU so that labels can be made beside training. The cost was re-measured
first: the note in `modal_eval.py` (a CPU thread at ~100 ms a forward row,
so search needs a GPU) no longer described anything.

Measured in a cloud session's container (an Intel Xeon with AVX-512 and
AMX, torch 2.15, one single-threaded process per core) on `zero2-dst2`
step 5000's actor and critic (the app's float16 export), over 60 searched
decisions from the policy's own self-play, confidence 0.99, look-ahead
to the end of the trick. Milliseconds per searched decision:

| forward | 8 x 3 | 12 x 4 | same choice as the training forward |
| --- | --- | --- | --- |
| training forward (`ActorCritic.forward`, as before) | 603 | 1,169-1,223 | (reference) |
| search's own forward (`eval/fastnet.py`), float32 | **138** | **197-214** | 60 of 60 |
| the same under bfloat16 autocast | | 207 | 57 of 60 |
| int8 dynamic quantization (before prefix sharing) | | 334 | 15 of 60 |

Four processes on four cores ran at 210-225 ms each (12 x 4): it scales
with cores. `torch.compile` made the forward slower on the CPU (78.9
against 71.2 ms a batch, after 87 s of compiling) and was dropped; bf16
no longer pays once the exact savings are in, and int8 breaks the
policy. ONNX Runtime (1.32, CPU, one thread, full graph optimisation)
loses to torch on the very same graph: the training forward exported
whole (`torch.onnx.export`, dynamic batch) scored 40 real batches of 48
worlds at 1,329 ms a batch against torch's 601 (logits within 4e-4,
argmax 1,920 of 1,920), where search's own forward takes 118. An export
with the history trimmed to the batch's longest, which search's forward
relies on, fails: the model fixes the history at 128 positions. The
forward's data-dependent compaction and prefix sharing would have to be
rebuilt as many small graphs, each starting 2.2x behind.

Where the factor of six comes from, all of it exact: the query block runs
only the seven fixed tokens and the held card types (the others are
masked keys, zeroed after every block), and only the context token in
its last layer; plies run the actor alone and leaves the critic alone;
the history, the query block's cross-attention memory and the critic run
to the batch's longest history rather than 128 positions; a search
batch's shared history prefix (per seat to act, the tokens being
seat-relative) is encoded once, with its keys and values in every
history layer and its cross-attention keys and values in every query
layer; and the candidate list is built once per state, not at all for a
leaf. Logits agree to 3e-5, values to 2e-7, the argmax on 1,824 of 1,824
rows (`tests/test_fastnet.py`).

What it buys: a hand is ~100 decisions, two thirds searched, so ~14 s of
one core and ~65 label rows at 12 x 4. A 1,250-hand shard is about 10
minutes on 32 cores, where an A10G took about an hour at 8 x 3.

Built on it (`train/labels.py`): `cluster eval --procs`, an evaluation's
shards spread over processes rather than threads of one (the same
record, per deal); `cluster gen --workers` for a fixed shard on CPUs; `cluster follow` (`ycrc/follow.sbatch`), CPU processes
that follow a training run's newest checkpoint and keep writing shards
into a rolling directory; and `--distill-reload-every` /
`--distill-window-rows`, which make `train/distill.py` reread the newest
shards every N steps instead of loading them once, logging the label lag.
The search itself (`search_plays`) now takes a policy rather than a
network, so a card-by-card network can use it with its root plays from a
beam over picks (`eval/search_cards.py`; checked, not yet wired in while
E7 is on hold). The CPU forward serves card mode too (`SearchNet.encode`,
the card critic): at v7's sizes a 12 x 4 search costs ~1.6 s a decision
on one core against ~6.0 s through the training forward.

### Wider search, 12 x 4 against 8 x 3 (2026-11-19)

The user's plan widens search from 8 worlds x top 3 to 12 x 4 for the
round-2 labels, after checking cost and gain. `zero2-dst2` step 5000 +
search (confidence 0.99, look-ahead to the end of the trick) at both
widths, 770 deals per fair bot on the two usual seeds, all four runs on
the same platform: CPUs in this container (`cluster eval --procs 3
--workers 6`) with a float32 network rebuilt from the app's float16
export, the original checkpoint having stayed on Modal. Paired hand for
hand (`tab_evals.py --paired`); levels pair deal by deal on seed 20261114,
where both records keep `per_deal_levels`, and on seed 20260923 come from
the two standard errors (`u`), the first 12 x 4 record predating the field.

| fair bots v18 / v28 / v34 | 8 x 3 win | 12 x 4 win | 12 x 4 - 8 x 3 win | levels | points |
| --- | --- | --- | --- | --- | --- |
| seed 20260923 | 0.604 | 0.598 | -0.006 +/- 0.013 | -0.000 +/- 0.032 u | +0.63 +/- 0.82 |
| seed 20261114 | 0.611 | 0.611 | +0.000 +/- 0.013 | -0.005 +/- 0.023 | -0.40 +/- 0.82 |
| **both seeds, 9,240 hands** | | | **-0.003 +/- 0.009** | **-0.003 +/- 0.020** | **+0.12 +/- 0.58** |

The wider search plays no better: every per-bot difference is inside its
interval (win +/- 0.022, points +/- 1.4), the signs flip between seeds,
and the pooled interval excludes a gain of a point of win rate. It
searches the same share of decisions (64%; 32,700 of 50,700 a bot) and
costs ~1.45x as much per searched decision (197-214 against 138 ms on a
core, above), ~1.2x a whole evaluation (52.4 against 42.8 minutes a bot,
the bots' own turns and the unsearched decisions diluting it).

The platform does not matter: the same 8 x 3 search on the rebuild and on
CPUs against the 2026-11-16 records (the original on a Modal GPU), paired,
is -0.001 +/- 0.001 win and -0.01 +/- 0.07 points (seed 20260923 -0.004 +/-
0.002, seed 20261114 +0.001 +/- 0.001); the two make almost every decision
alike. Against those records 12 x 4 is -0.004 +/- 0.009 win, +0.10 +/- 0.58
points. Records: `evals/2026-11-19/zero2-dst2-5000-f16-policy-search{12x4,8x3}-c99-*.jsonl`.

### Distillation flattened the policy, and search's labels are noisy (2026-11-19)

**The distilled policy is far less sure of itself.** Search acts where
the policy's top move is below 0.99. In the evaluation records (8 x 3,
same pipeline) that is 26-29% of decisions for the plain-PPO policies and
65% for the distilled one:

| checkpoint | share of decisions searched |
| --- | --- |
| `zero2-lr1e4` step 4000 (round 1's label source) | 0.287 |
| `zero2-c1e4` step 5000 (plain PPO, the control) | 0.255 |
| `zero2-dst2` step 5000 (distilled on round 1's labels) | **0.645** |

Round 1's labels were one search's choice, one-hot, and search overruled
the policy's top move on ~60% of the positions it labelled. A policy
trained toward such targets spreads its mass. Round 2 from `zero2-dst2`
therefore yields ~41 label rows a hand against ~17.

**How noisy the labels are.** Positions where search acts in
`zero2-dst2` step 5000's own play (sampled moves, as label generation
plays), each searched twice at each width with independent world
samples; 7,183 positions from 160 hands (`scripts/cpu_search/label_noise.py`,
two runs pooled):

| | 8 x 3 | 12 x 4 | 12 x 4 - 8 x 3 |
| --- | --- | --- | --- |
| two searches choose the same move | 0.719 +/- 0.010 | 0.725 +/- 0.010 | +0.007 +/- 0.013 |
| search overrules the policy's top move | 0.535 +/- 0.012 | 0.577 +/- 0.011 | +0.042 +/- 0.011 |

The two widths choose the same move on 0.663 +/- 0.011 of positions. More
than a quarter of labels would come out different from a second search
of the same position, at either width: 12 x 4's extra worlds are spent on
a fourth candidate, and its labels are no cleaner. By the policy's own
confidence (8 x 3):

| policy's top move | positions | two searches agree | search overrules |
| --- | --- | --- | --- |
| below 0.5 | 1,865 | 0.682 | 0.628 |
| 0.5 to 0.8 | 2,906 | 0.722 | 0.572 |
| 0.8 to 0.95 | 1,465 | 0.734 | 0.455 |
| 0.95 to 0.99 | 947 | 0.758 | 0.360 |

Even where the policy puts 95-99% on a move, search overrules it on 36%
of positions, and a second search disagrees with the first on a quarter:
there, search is mostly choosing between moves its few worlds cannot
tell apart. Both widths train toward that noise, so 12 x 4 labels should
flatten the policy no less than 8 x 3 labels did.

Changes this suggests, for the user to decide (none is made): soft
targets from search's per-candidate values rather than one-hot choices
(the generator would have to keep the values); labelling only positions
where two independent searches agree (72% of them); or labels from more
worlds at the same top 3 (12 x 3), which spends the width on the values
rather than on another candidate.

### Expert iteration round 2 (2026-11-19, Bouchet)

`zero2-dst3` resumed `zero2-dst2` step 5000 with distillation (coef 1.0,
lr 1e-4, 8 minibatches of 512 a step) on fresh labels from that
checkpoint, 290,357 positions searched at 8 worlds x top 3 (the plan said
12 x 4; the user approved 8 x 3 on 2026-11-22, 12 x 4 having shown no gain
in play or in label agreement, above); `zero2-d2c`
resumed the same checkpoint on plain PPO. Both trained to step 6000 on
YCRC Bouchet. Step 6000, its own pre-play, 770 deals per fair bot, seed
20260923 (the records predate per-deal levels, so levels are unpaired, `u`):

| step 6000 | win | levels | points | win attacking |
| --- | --- | --- | --- | --- |
| `zero2-d2c` (plain PPO) | 0.578 | +0.183 | +7.6 | 0.623 |
| `zero2-dst3` (distilled) | **0.595** | **+0.230** | **+9.6** | 0.650 |
| (`zero2-dst2` step 5000, for reference) | 0.579 | +0.225 | +9.0 | 0.634 |

Paired over smart-v18 / v28 / v34:

| | win | levels | points |
| --- | --- | --- | --- |
| `zero2-dst3` - `zero2-d2c` | **+0.018 +/- 0.014** | +0.048 +/- 0.031 u | **+1.94 +/- 0.91** |
| `zero2-d2c` - `zero2-dst2` step 5000 | -0.002 +/- 0.013 | -0.042 +/- 0.032 u | -1.35 +/- 0.90 |
| `zero2-dst3` - `zero2-dst2` step 5000 | +0.016 +/- 0.013 | +0.005 +/- 0.032 u | +0.60 +/- 0.88 |

At the same point of round 1, its last milestone, `zero2-dst2` led its
control by +0.008 +/- 0.014 win and +1.12 +/- 0.92 points: round 2's gap
is larger, but within the error of round 1's. Plain PPO from step 5000 loses about a point and a half a hand of what
round 1 bought; distillation keeps it and adds a little. `zero2-dst3`
step 6000 is the best plain policy so far. Against smart-v35 (below), on
the same deals, it wins 0.531 +/- 0.025, levels +0.045, points +1.7,
where against smart-v34 it gives 0.596 / +0.231 / +9.5: the loss is in
its attacking hands (0.655 against v34, 0.538 against v35).

**The rest of the plan (2026-11-21).** Every evaluation `ycrc/round2.sh`
planned, measured again with per-deal levels so that levels pair deal by
deal (Bouchet's CPU partition, `cluster eval --procs 16`). The step 6000
policy records come out as above (0.578 / +0.183 / +7.6 and 0.596 /
+0.231 / +9.6). `zero2-dst3` - `zero2-d2c`, paired over smart-v18 / v28 /
v34; search is 8 worlds x top 3, confidence 0.99:

| | win | levels | points |
| --- | --- | --- | --- |
| step 5250 | +0.006 +/- 0.014 | +0.023 +/- 0.025 | +0.74 +/- 0.87 |
| step 5500 | +0.015 +/- 0.014 | +0.049 +/- 0.026 | +2.34 +/- 0.93 |
| step 5750 | +0.008 +/- 0.014 | +0.016 +/- 0.026 | +0.74 +/- 0.95 |
| step 6000 | +0.018 +/- 0.014 | +0.048 +/- 0.025 | +1.96 +/- 0.91 |
| **the four milestones, 18,480 hands** | **+0.012 +/- 0.007** | **+0.034 +/- 0.013** | **+1.45 +/- 0.46** |
| step 6000 + search, seed 20260923 | +0.013 +/- 0.014 | +0.015 +/- 0.026 | +1.13 +/- 0.94 |
| step 6000 + search, seed 20261114 | +0.009 +/- 0.014 | +0.029 +/- 0.026 | +1.37 +/- 0.93 |
| **step 6000 + search, both seeds, 9,240 hands** | **+0.011 +/- 0.010** | **+0.022 +/- 0.018** | **+1.25 +/- 0.66** |
| random pre-play, 5500 and 6000, 9,240 hands | -0.003 +/- 0.009 | +0.009 +/- 0.020 | +0.76 +/- 0.78 |

| step 6000 + search (win / levels / points) | seed 20260923 | seed 20261114 |
| --- | --- | --- |
| `zero2-d2c` (plain PPO) | 0.607 / +0.267 / +10.6 | 0.616 / +0.264 / +10.6 |
| `zero2-dst3` (distilled) | **0.620 / +0.282 / +11.8** | **0.626 / +0.293 / +11.9** |
| (`zero2-dst2` step 5000, round 1) | 0.607 / +0.259 / +10.0 | 0.610 / +0.266 / +10.8 |

**Round 2's gain holds.** Pooled over the milestones, distillation leads
plain PPO by +0.012 +/- 0.007 win, +0.034 +/- 0.013 levels and +1.45 +/-
0.46 points, every milestone's difference positive (2026-11-24: clustered
by deal, +/- 0.014, 0.026 and 0.93, so levels and points hold and win
rate does not; see "Intervals clustered by deal"); round 1's pooled
milestones read +0.001 +/- 0.007 win and +0.75 +/- 0.43 points. With
search on top the gap is +0.011 +/- 0.010 win and +1.25 +/- 0.66 points
over both seeds, about round 1's +0.014 +/- 0.010 and +0.99 +/- 0.65.
From random declarations and burials the two arms play alike (-0.003 +/-
0.009 win, +0.76 +/- 0.78 points): the gain shows in the positions the
agent's own pre-play leads to, not as stronger play from any start.
`zero2-dst3` step 6000 + search is the best bot measured, 0.620 / +11.8
and 0.626 / +11.9 on the two seeds; against `zero2-dst2` step 5000 +
search on the same deals it gains +0.014 +/- 0.010 win and +1.44 +/- 0.65
points (levels unpaired, the round-1 records keeping none per deal). The
flattening of the section above went on: search acts on 72% of
`zero2-dst3`'s decisions, against 64.5% for `zero2-dst2` and 29% for the
plain-PPO `zero2-d2c`, so a third round from it would label still more
positions per hand. Records:
`evals/2026-11-19/zero2-{d2c,dst3}-6000-policy*.jsonl` (step 6000, first
pass) and `evals/2026-11-21/zero2-{d2c,dst3}-*.jsonl` (all sixteen).

### smart-v35, a harder fair benchmark (2026-11-19)

The best zero agents beat smart-v18 / v28 / v34 at ~0.58-0.61, so those
bots are running out of room to separate them. `smart-v35`
(`packages/engine/src/bot.ts`) is a fair search bot built to be clearly
stronger than smart-v34. It is for evaluation only: it is not in
`VISIBLE_BOT_TYPES`, `LADDER` or `cluster.py`'s default `FAIR`, so
nothing trains against it or is tuned to it by accident. Name it
explicitly: `python -m tractor.cluster eval ... --bots smart-v35`, or
`--bot smart-v35` wherever a single bot is named.

What it changes from v34:

- **Worlds consistent with the table.** v34 deals the unseen cards
  uniformly. v35 deals them respecting everything public: hand sizes,
  shown voids, pair shortfalls (a follower who gave fewer pairs than a
  pair or tractor lead demanded holds no pair in that suit), and declared
  cards (still in the declarer's hand unless played, or possibly in the
  kitty if the declarer is the landlord). Only the landlord knows its
  burial.
- **Rollouts to the last card, scored like the hand.** v34 plays five
  tricks with a 0.6 discount and adds a hand-tuned card cost, so the
  kitty bonus (up to 8x the kitty) never reaches its estimate. v35 plays
  every candidate to the end of the hand with v1 (`smart`) at every
  seat, about 30x cheaper per move than v34's smart-v3 rollouts. The
  score is the final attacker total with the kitty bonus, plus 20 for
  the win (the 80-point cliff) and 10 per level.
- **Budget where the decision is.** Forced moves are not searched.
  Otherwise candidates share worlds (common random numbers) and the worse
  half is dropped round by round (sequential halving). The budget is
  counted in simulated plays rather than time, so a move is a pure
  function of the position.
- **Fair by construction.** Lead throws come only from
  `rl/v2/candidates.ts`'s public-information throws (safe in every deal);
  the engine's throw enumerator, which checks against real hands, is
  never called. The world seed hashes only this seat's hand, the cards
  played and public counts. `test/smart-v35.test.ts` re-deals every
  hidden card and checks the move does not change.
- Declares as v34 does. Burial: v34's burial or a keep-the-points
  burial, whichever plays out better over 64 shared worlds.

**Against smart-v34** on duplicate deals (`src/botMatch.ts`): each deal
is played twice from the same cards with the teams swapped, using
GameSlot's duplicate seeding as `evalhost.ts` does. 95% intervals are
clustered by deal, and the seeds were not used during development:

| pre-play | seed | deals | v35 win | levels | points | v35 / v34 time |
| --- | --- | --- | --- | --- | --- | --- |
| random (same play start both halves) | 20260923 | 320 | **0.613 ± 0.028** | **+0.380 ± 0.062** | **+14.8 ± 2.4** | 7.67 / 25.74 s a hand (0.30x) |
| each team declares and buries with its own bot | 20261114 | 192 | **0.586 ± 0.040** | **+0.206 ± 0.071** | **+7.6 ± 2.6** | 6.10 / 20.37 s a hand (0.30x) |

The edge is smaller when each side does its own pre-play (a different
seed too, so the two rows are not paired). v35 declares exactly as v34
does, so there only its play and its burial differ. Random pre-play
buries eight random cards, which leaves the play much more lopsided:
v35 won 0.85 of its hands as attacker and 0.37 as defender there, and
0.65 / 0.53 with its own pre-play.

**At benchmark size (2026-11-21, Bouchet).** 770 deals on both usual
seeds, each pre-play mode, 32 processes a match (about 5 minutes each):

| pre-play | seed | v35 win | levels | points | v35 / v34 time |
| --- | --- | --- | --- | --- | --- |
| random | 20260923 | **0.601 ± 0.018** | **+0.345 ± 0.040** | **+13.7 ± 1.7** | 1.32 / 4.47 s a hand (0.29x) |
| random | 20261114 | **0.619 ± 0.018** | **+0.356 ± 0.041** | **+14.3 ± 1.8** | 1.32 / 4.50 s a hand (0.29x) |
| each team its own bot | 20260923 | **0.599 ± 0.020** | **+0.247 ± 0.041** | **+10.1 ± 1.6** | 1.23 / 4.19 s a hand (0.29x) |
| each team its own bot | 20261114 | **0.605 ± 0.020** | **+0.266 ± 0.040** | **+10.6 ± 1.5** | 1.20 / 4.10 s a hand (0.29x) |

The laptop rows above hold up: v35 beats v34 by about 0.60 win on every
seed and in both modes. Records: `evals/2026-11-21/v35-vs-v34-*-2026*.jsonl`,
each with its summary as `.txt`.

**The zero agents against it.** Their own pre-play, 770 deals, seed
20260923 (records `evals/2026-11-19/zero2-dst3-6000-policy-v35.jsonl` and
`evals/2026-11-21/*-policy-v35.jsonl`):

| checkpoint | win vs smart-v35 | levels | points | (win vs v18 / v28 / v34) |
| --- | --- | --- | --- | --- |
| `zero2-lr1e4` step 4000 | 0.499 ± 0.025 | -0.016 | -0.6 | 0.562 |
| `zero2-c1e4` step 5000 | 0.497 ± 0.025 | -0.023 | +0.1 | 0.571 |
| `zero2-d2c` step 6000 | 0.502 ± 0.025 | +0.023 | +1.0 | 0.578 |
| `zero2-live` step 6000 | 0.490 ± 0.025 | -0.005 | +0.0 | 0.563 |
| `zero2-dst3` step 6000 | **0.531 ± 0.025** | **+0.045** | **+1.7** | 0.595 |

Every agent but `zero2-dst3` is level with v35. The spread between them
(0.49-0.53) is about what it is against the fair bots (0.56-0.60), now
centred on an even game rather than near 0.58, which leaves room above.

Time is each bot's own decisions for its two seats over a hand, measured
in the same processes on the same deals (v34's includes the engine's own
small share). At 770 deals a benchmark against v35 costs about a third
of the bot time of one against v34.

Development, on 64 deals of seed 20261119, paired against the first
version (records in `evals/2026-11-19/v35-dev/`, scripts in
`scripts/v35dev/`):

| change | win | levels | points | cost |
| --- | --- | --- | --- | --- |
| v1 rollouts, 6,000 plays a decision (first version) | 0.633 ± 0.070 vs v34 | +0.43 ± 0.15 | +16.5 ± 5.7 | 0.18x v34 |
| 4x the budget | +0.023 ± 0.083 | −0.02 ± 0.17 | +0.7 ± 6.9 | 2.5x |
| smart-v3 plays each rollout's first trick (kept) | +0.016 ± 0.090 | +0.04 ± 0.18 | +5.7 ± 7.7 | 1.55x |

More worlds bought nothing. A better rollout policy leaned positive and
was kept, though the gain is not significant on its own. For the burial
(`scripts/v35dev/bury_eval.ts`, 2,000 deals, the landlord's eight cards
the only difference, v1 playing every seat), the rollout choice held the
attackers to 3.45 ± 0.69 fewer points than v34's burial and raised the
landlord's win rate by 0.035 ± 0.013, burying 4.9 kitty points against
9.3. The keep-score burial alone was no better (−0.2 ± 1.0 points,
−0.029 ± 0.020 win). Note that this harness plays v1 at every seat, the
same policy the chooser's rollouts use.

smart-v18 / v28 / v34 are unchanged: `test/fair-bots-unchanged.test.ts`
replays their moves on 60 positions (every declaration and burial and
32 plays) against a fixture made from the engine before smart-v35.

```bash
# from the repo root
npx tsx research/src/botMatch.ts --a smart-v35 --b smart-v34 --deals 320 \
  --seed 20260923 --pre-play random --procs 8 --out v35-v34.jsonl
npx tsx research/src/botMatch.ts --summary v35-v34.jsonl
# a checkpoint against it (from research/py)
python -m tractor.cluster eval --checkpoint CKPT --bots smart-v35 --out RECORDS.jsonl
```

### Expert iteration in the run, and a clean round (2026-11-20 to 22, Bouchet)

**Labels must be made in the run (the user's rule, 2026-11-20).**
Distillation labels have to come from the run's own current network and
search while it trains (`cluster follow` beside the trainer,
`--distill-reload-every`, `ycrc/README.md` §5b), so that their compute is
part of the run's: labels generated beforehand from a frozen checkpoint
(rounds 1 and 2) put that compute outside it. `zero2-dst2` was distilled
on such labels, so it and everything resumed from it (`zero2-d2c`,
`zero2-dst3`, `zero2-live`) do not qualify. The clean lineage is `zero2`
-> `zero2-lr1e4` (resumed at 3000) -> `zero2-c1e4` (plain PPO to 5000).

All runs below use `zero2-dst2`'s `COMMON` settings and its distillation
(coef 1.0, lr 1e-4, 8 minibatches of 512 a step), labels at 8 worlds x
top 3, confidence 0.99, from CPU followers on the run's newest checkpoint:
a 200,000-row window reread every 25 steps, none older than 150 steps.
Evaluation is the standing benchmark: their own pre-play, 770 deals per
fair bot, seed 20260923, levels paired deal by deal. Differences are the
distilled arm minus a plain-PPO control from the same checkpoint.

**From `zero2-dst2` step 5000 (`zero2-live`, not clean): nothing.**
Against `zero2-d2c`:

| | win | levels | points |
| --- | --- | --- | --- |
| step 5250 | +0.020 +/- 0.014 | +0.047 +/- 0.026 | +1.19 +/- 0.91 |
| step 5500 | -0.014 +/- 0.014 | +0.003 +/- 0.025 | +0.59 +/- 0.94 |
| step 5750 | +0.007 +/- 0.015 | +0.011 +/- 0.027 | +0.10 +/- 0.98 |
| step 6000 | -0.014 +/- 0.015 | -0.020 +/- 0.026 | -1.12 +/- 0.94 |
| the four milestones | -0.000 +/- 0.007 | +0.010 +/- 0.013 | +0.19 +/- 0.47 |

At step 6000 it trails round 2's `zero2-dst3` by -0.032 +/- 0.015 win and
-3.07 +/- 0.97 points (levels -0.068 +/- 0.032 u). The machinery worked
(labels from step 5000 at the first refresh, a full window from step
5025, labels 25-50 steps old), and search's share of decisions rose from
0.647 to 0.72 within 100 steps and held: the policy, already flattened by
round 1, flattened further.

**From `zero2-c1e4` step 5000 (clean).** Three arms against
`zero2-c1e4-ppo`: in-run labels (`zero2-c1e4-live`), the same with only
the labels two independent searches agree on (`zero2-c1e4-agree`,
`follow --agree`, which kept 0.74 of them), and a second training seed
of both the distilled arm and the control (`--seed 2`; every earlier run
trained with TrainConfig's 20260921):

| live - ppo | win | levels | points |
| --- | --- | --- | --- |
| step 5250 | +0.008 +/- 0.015 | +0.021 +/- 0.026 | +0.69 +/- 0.96 |
| step 5500 | +0.011 +/- 0.015 | +0.059 +/- 0.025 | +2.28 +/- 0.91 |
| step 5750 | +0.011 +/- 0.015 | +0.016 +/- 0.026 | +0.50 +/- 0.93 |
| step 6000 | -0.010 +/- 0.015 | -0.004 +/- 0.027 | -0.25 +/- 0.97 |
| the four milestones | +0.005 +/- 0.007 | **+0.023 +/- 0.013** | **+0.80 +/- 0.47** |
| seed 2, the four milestones | +0.009 +/- 0.007 | +0.011 +/- 0.013 | +0.35 +/- 0.48 |
| **both seeds, 36,960 hands** | **+0.007 +/- 0.005** | **+0.017 +/- 0.009** | **+0.58 +/- 0.34** |
| agreed labels - ppo, the four milestones | +0.006 +/- 0.007 | +0.026 +/- 0.013 | +1.19 +/- 0.48 |
| agreed labels - live | +0.001 +/- 0.007 | +0.003 +/- 0.013 | +0.38 +/- 0.45 |

| win / levels / points | step 5250 | step 5500 | step 5750 | step 6000 |
| --- | --- | --- | --- | --- |
| `zero2-c1e4-ppo` | 0.566 / +0.165 / +6.7 | 0.568 / +0.146 / +6.2 | 0.570 / +0.184 / +7.5 | 0.563 / +0.163 / +7.0 |
| `zero2-c1e4-live` | 0.574 / +0.186 / +7.4 | 0.579 / +0.205 / +8.5 | 0.582 / +0.200 / +8.0 | 0.553 / +0.159 / +6.7 |
| `zero2-c1e4-agree` | 0.568 / +0.171 / +6.8 | **0.584 / +0.207 / +8.5** | 0.582 / +0.211 / +8.8 | 0.559 / +0.175 / +8.1 |
| `zero2-c1e4-ppo-s2` | 0.570 / +0.182 / +7.7 | 0.581 / +0.203 / +8.1 | 0.575 / +0.183 / +7.8 | 0.563 / +0.162 / +6.4 |
| `zero2-c1e4-live-s2` | **0.594 / +0.194 / +7.8** | 0.573 / +0.196 / +8.0 | 0.582 / +0.195 / +8.0 | 0.579 / +0.190 / +7.7 |

(`zero2-c1e4` step 5000 itself: 0.571 / +0.196 / +7.8.)

- **A small gain, on both seeds** (2026-11-24: not established. Clustered
  by deal the intervals are +/- 0.011, 0.021 and 0.79, and the seed 2 -
  seed 1 gap below is +/- 0.81 points; see "Intervals clustered by
  deal"). Pooled over both seeds the distilled
  arm leads by +0.007 +/- 0.005 win, +0.017 +/- 0.009 levels and +0.58
  +/- 0.34 points, about round 1's size (+0.001 win, +0.75 points) and
  below round 2's fixed labels (+0.012 win, +1.45 points). It peaks
  around step 5500 and is gone in win rate by 6000 on seed 1.
- **A second seed moves a run as much.** Seed 2 - seed 1 of the same
  configuration: plain PPO +0.006 +/- 0.007 win, +0.018 +/- 0.012
  levels, **+0.65 +/- 0.44 points**; distilled +0.010 +/- 0.007, +0.006
  +/- 0.013, +0.20 +/- 0.46. The intervals in this README cover the
  deals, not the training run, and a run-to-run difference is the size of
  the distillation effect: every single-run comparison here (rounds 1-3
  included) is less certain than its interval says.
- **Agreement filtering changes nothing measurable.** The policy fits the
  agreed labels better (agreement with search 0.54-0.56 against 0.50,
  cross-entropy 1.13 against 1.25) and plays the same.
- **The policy still flattens.** Search acted on about a quarter of
  `zero2-c1e4`'s decisions (0.255 in its evaluation records) and on
  0.72-0.74 of the distilled arms' by mid-run, with or without filtering,
  which points at the one-hot targets rather than their noise or their
  age.

Cost: 9.1-9.4 hours a distilled arm on an A5000, with 580-600 core-hours
of followers (two 32-core tasks on `day`; 1,183 for the four tasks the
agreement filter used), and 8.4 hours a control (5.9 on an RTX 5000 Ada).
In round 3 the followers wrote ~2.6x the rows the trainer read; one task
would have done. Records: `evals/2026-11-20/zero2-{live,d2c}-*-policy*.jsonl` and
`evals/2026-11-22/zero2-c1e4-*.jsonl`.

### A clean run from scratch, `clean1` (2026-11-22 to 24, Bouchet)

Every arm above starts from `zero2`'s checkpoints, whose settings before
step 900 were not saved, so none of them can be rerun or have its
compute counted from zero. `clean1` (`ycrc/fromscratch.sh`) is the whole
thing in one lineage from random initialisation, every label made in
the run. The trunk is plain PPO on `zero2`'s recipe (lr 3e-4 to step
3000, 1e-4 to 4000, training seed 3), with the burial's play-out return
from step 0. From its step 4000, two
pairs of arms run to step 5000, on training seeds 31 and 32. Each pair is
an in-run distilled arm (`clean1-live`, labels from the run's own newest
checkpoint, 8 worlds x 3, as `zero2-c1e4-live`) and a plain-PPO control
(`clean1-ppo`). Intervals are clustered by deal (next section).

The trunk lands a little behind `zero2`'s lineage at the same steps
(paired on the same deals):
- **Step 3000:** 0.552 / +0.121 / +4.6, against `zero2`'s 0.556 / +0.135 /
  +6.0 (-1.42 +/- 1.62 points).
- **Step 4000:** 0.540 / +0.107 / +4.8, against `zero2-lr1e4`'s 0.562 /
  +0.171 / +6.9 (-0.022 +/- 0.024 win, -2.12 +/- 1.62 points).

| win / levels / points | step 4250 | step 4500 | step 4750 | step 5000 |
| --- | --- | --- | --- | --- |
| `clean1-ppo` (seed 31) | 0.548 / +0.143 / +5.7 | **0.577 / +0.171 / +6.9** | 0.553 / +0.143 / +5.7 | 0.568 / +0.139 / +5.7 |
| `clean1-live` (seed 31) | 0.547 / +0.139 / +6.1 | 0.556 / +0.133 / +5.4 | 0.558 / +0.146 / +6.0 | 0.544 / +0.128 / +5.7 |
| `clean1-ppo-s2` (seed 32) | 0.554 / +0.147 / +6.1 | 0.574 / +0.161 / +6.3 | 0.550 / +0.126 / +5.4 | 0.549 / +0.139 / +5.7 |
| `clean1-live-s2` (seed 32) | 0.551 / +0.133 / +5.8 | 0.556 / +0.157 / +6.9 | 0.561 / +0.151 / +6.2 | 0.551 / +0.125 / +5.2 |

| live - ppo | win | levels | points |
| --- | --- | --- | --- |
| step 4250, both seeds | -0.002 +/- 0.019 | -0.009 +/- 0.033 | +0.03 +/- 1.21 |
| step 4500, both seeds | -0.020 +/- 0.020 | -0.021 +/- 0.036 | -0.42 +/- 1.35 |
| step 4750, both seeds | +0.008 +/- 0.019 | +0.014 +/- 0.034 | +0.57 +/- 1.27 |
| step 5000, both seeds | -0.011 +/- 0.019 | -0.012 +/- 0.034 | -0.27 +/- 1.24 |
| seed 31, the four milestones | -0.010 +/- 0.015 | -0.012 +/- 0.028 | -0.19 +/- 1.03 |
| seed 32, the four milestones | -0.002 +/- 0.015 | -0.002 +/- 0.028 | +0.15 +/- 1.07 |
| **both seeds, 36,960 hands on 770 deals** | **-0.006 +/- 0.013** | **-0.007 +/- 0.023** | **-0.02 +/- 0.89** |

- **In-run labels buy nothing from a clean start.** No milestone on
  either seed differs from its control. Pooled, the interval rules out a
  gain above 0.9 points or 0.7 points of win rate.
- **A thousand more steps barely move the trunk.** All four arms at step
  5000 against the trunk at 4000: +0.012 +/- 0.018 win, +0.79 +/- 1.19
  points.
- **The training seeds agree.** Seed 32 - seed 31: plain PPO -0.12 +/-
  0.79 points, distilled +0.22 +/- 0.78.

On 2026-11-24 at 03:46 the class's shared project quota filled, and three
branches died writing their Slurm logs (`OSError: [Errno 122]`). They
resumed from their newest checkpoints with logs and records on scratch:
`clean1-live` lost 7 steps, and the seed-32 arms resumed from step 4700. Followers: 430 core-hours (seed 31) and 560 (seed 32), each
two 32-core tasks on `day`. The branch checkpoints are on scratch
(`/nfs/roberts/scratch/cpsc4880/cpsc4880_sx279/runs/`), which purges
after 30 days. Records: `evals/2026-11-23/clean1-{3000,4000}-policy.jsonl`
and `evals/2026-11-24/clean1-*.jsonl`.

### Intervals clustered by deal (2026-11-24)

Every evaluation plays each deal twice with the teams swapped, from the
same cards, and two checkpoints measured on one seed meet the same
deals. So a B - A difference cancels the cards, and that part was right.
The pooled intervals were not. Pooling over the three fair bots, over
milestones, over training seeds, or over the two deal seeds treated each
record's deals as fresh draws, but every record replays the same 770.

- **The three fair bots are nearly one opponent.** On the same deal a
  checkpoint gets the same hand result against smart-v18 and smart-v28 on
  98.8% of hands. For v18 and v34 it is 98.6%, and for v28 and v34 97.5%
  (v5's records); against `smart` it is 69%. `zero2-dst3`'s per-deal points
  correlate 0.93-0.97 across the three bots, and a B - A difference
  0.88-0.94. A mean over the bots is about one bot's worth of evidence,
  and its interval was about sqrt(3) too narrow.
- **Milestones share deals as well**, though their B - A differences
  correlate only about 0.15 (round 2, against smart-v34).
- **The two deal seeds overlap.** The host deals game `g` from
  `mix32(seed, g, hand)` (`src/env.ts`), whose first step XORs the seed
  into the game index. Seeds that differ in their low bits therefore deal
  the same cards at shifted indices: 20261114 shares 554 of 20260923's 770
  deals, at shifts of 63, 65, 191 and 193. The matched games really are
  the same deals: `zero2-dst3` step 6000 with search agrees with itself
  on them (half-0 win correlation +0.48, against 0.00 for unmatched
  games). "Both seeds" is 986 distinct deals, not 1,540.
- **A single record's win interval was too wide.** It counted a deal's
  two hands as independent, and they anti-correlate (about -0.3). One
  bot's 770 deals give +/-0.021 on a win rate, not +/-0.025.

What changed in the code:
- **`scripts/tab_evals.py` clusters every interval by deal.** The deal is
  identified by the host's own seed hash (`deal_key`), so overlapping
  seeds cluster too. `--independent` gives the old intervals, and
  reproduces every figure as reported exactly.
- **`eval/bots.py` computes a record's win interval per deal.**
- **`cluster eval --seed-per-bot` measures each bot on deals of its own.**
  The bot's slot is XORed into the seed from bit 24 up, where mix32 cannot
  collide below 2^24 games, and smart-v18 keeps the base seed. Pooled
  over the bots this is three samples rather than one, for the same
  hands played. It pairs only with records measured the same way.

The README's pooled figures, recomputed (B - A, mean over smart-v18 / v28
/ v34):
- **Clustered by deal** is the honest interval for the records as
  measured.
- **Separate deals per bot** is what the same number of hands would have
  given with `--seed-per-bot`, estimated by clustering on bot and deal.
- **Levels marked `u`** come from the records' standard errors, have no
  per-deal values to cluster, and are left as they were.

| comparison | as reported | clustered by deal | separate deals per bot | holds? |
| --- | --- | --- | --- | --- |
| v5 learned burial - critic climb, win | +0.014 +/- 0.010 | +/- 0.017 | +/- 0.010 | no |
| v5 critic climb - v4 critic climb, win / points | +0.027 +/- 0.014 / +2.85 +/- 0.98 | +/- 0.025 / +/- 1.67 | +/- 0.015 / +/- 0.98 | narrowly |
| `zero2-lr1e4` - `zero2`, 3250-4000, win / points | +0.017 +/- 0.007 / +1.39 +/- 0.46 | +/- 0.013 / +/- 0.89 | +/- 0.008 / +/- 0.52 | yes |
| `zero2-dst2` - `zero2-c1e4`, 4250-5000, points | +0.75 +/- 0.43 | +/- 0.88 | +/- 0.52 | no |
| `zero2-dst2` - `zero2-c1e4`, with search, both seeds, win / points | +0.014 +/- 0.010 / +0.99 +/- 0.65 | +/- 0.019 / +/- 1.20 | +/- 0.011 / +/- 0.70 | no |
| `zero2-dst2` step 5000: search - plain, win | +0.028 +/- 0.014 | +/- 0.023 | +/- 0.014 | yes |
| 12 x 4 - 8 x 3, both seeds, win | -0.003 +/- 0.009 | +/- 0.016 | +/- 0.009 | still no gain |
| `zero2-dst3` - `zero2-d2c` step 6000, win / points | +0.018 +/- 0.014 / +1.94 +/- 0.91 | +/- 0.023 / +/- 1.54 | +/- 0.014 / +/- 0.91 | points only |
| round 2, the four milestones, win | +0.012 +/- 0.007 | +/- 0.014 | +/- 0.008 | no |
| round 2, the four milestones, levels / points | +0.034 +/- 0.013 / +1.45 +/- 0.46 | +/- 0.026 / +/- 0.93 | +/- 0.015 / +/- 0.55 | yes |
| round 2 with search, both seeds, win / points | +0.011 +/- 0.010 / +1.25 +/- 0.66 | +/- 0.019 / +/- 1.27 | +/- 0.011 / +/- 0.75 | no |
| `zero2-live` - `zero2-dst3` step 6000, win / points | -0.032 +/- 0.015 / -3.07 +/- 0.97 | +/- 0.025 / +/- 1.64 | | yes |
| `zero2-c1e4-live` - `-ppo`, both seeds, win / levels / points | +0.007 +/- 0.005 / +0.017 +/- 0.009 / +0.58 +/- 0.34 | +/- 0.011 / +/- 0.021 / +/- 0.79 | +/- 0.007 / +/- 0.012 / +/- 0.46 | no |
| `zero2-c1e4-agree` - `-ppo`, points | +1.19 +/- 0.48 | +/- 0.98 | +/- 0.57 | narrowly |
| `zero2-c1e4-ppo` seed 2 - seed 1, points | +0.65 +/- 0.44 | +/- 0.81 | +/- 0.48 | no |
| `clean1-live` - `-ppo`, both seeds, win / points | -0.006 +/- 0.005 / -0.02 +/- 0.34 | +/- 0.013 / +/- 0.89 | +/- 0.007 / +/- 0.52 | (no gain either way) |

What survives:
- **Lowering the learning rate holds the peak.**
- **Search on top of the policy adds win rate.**
- **Round 2's fixed labels beat plain PPO** in levels and points: +1.45
  +/- 0.93 points over the four milestones, though not in win rate.
- **The in-run arm `zero2-live` trails round 2.**

What does not:
- **No distillation round but round 2 shows a measurable gain.** That
  covers round 1, `zero2-c1e4-live` on both seeds, and `clean1`. The bold
  "small gain, on both seeds" and "a second seed moves a run as much"
  readings above were inside the noise.
- **Every interval pooled over the bots, milestones or seeds is about
  twice too narrow** (1.6x to 2.6x). Single-bot figures stand: a paired
  difference against one bot is unchanged, and one record's win
  interval tightens slightly.

The cheap remedy is to measure with `--seed-per-bot`, which gives
intervals the size this README used to report, for the same compute.
Alternatively, since the bots are nearly one opponent, measure against
one of them on three times the deals.

### The plateau, measured three ways (2026-11-24 to 25, Bouchet)

**Against the fair bots.** Over the clean lineage (`zero2` -> `zero2-lr1e4`
-> `zero2-c1e4` -> `zero2-c1e4-ppo`), the per-deal slope from step 4000 to
6000 is +0.000 +/- 0.009 win and -0.09 +/- 0.60 points per 1000 steps,
clustered by deal. Entropy kept falling over the same steps, the KL per
update held constant, and the critic's explained variance sat at ~0.56.

**Head to head** (`scripts/head_to_head.py`). Checkpoints play each other
on 1000 duplicate deals each, greedily, from generated starts, so this is
card play only. A win is for the earlier checkpoint, and points are later
minus earlier:

| pair | earlier wins | points, later - earlier |
| --- | --- | --- |
| 3000 v 4000 | 0.506 +/- 0.014 | -0.62 +/- 1.23 |
| 4000 v 5000 | 0.484 +/- 0.014 | +0.51 +/- 1.20 |
| 5000 v 6000 | 0.508 +/- 0.013 | -0.65 +/- 1.12 |
| 4000 v 6000 | 0.490 +/- 0.014 | +1.22 +/- 1.26 |
| 3000 v 6000 | 0.497 +/- 0.014 | +1.75 +/- 1.31 |

Card play has gained at most ~1.5 points since step 3000. The fair bots
were not hiding progress.

**The same move?** (`scripts/move_agreement.py`, 300 deals, ~15,800
decisions with a choice per pair):

| pair | same move |
| --- | --- |
| `zero2-c1e4-ppo` 6000, seed 1 v seed 2 (both from 5000) | 0.842 |
| 5000 v 6000 | 0.853 |
| 4000 v 5000 | 0.822 |
| 3000 v 4000 | 0.801 |
| 3000 v 6000 | 0.760 |

The policy keeps moving at constant strength: steps 3000 and 6000 differ
on a quarter of their choices. Some of that is between equally good
cards, and no pair shows a cycle, where each checkpoint beats the one
before.

**Where the edge comes from**, `zero2-c1e4-ppo` step 6000 against the fair
bots:

| | win | points | win defending | win attacking |
| --- | --- | --- | --- | --- |
| its own declarations and burials | 0.563 | +7.0 | 0.519 | 0.606 |
| the bots' at every seat (`--pre-play bot`) | 0.541 | +4.7 | 0.510 | 0.573 |
| difference, paired | -0.021 +/- 0.022 | **-2.24 +/- 1.58** | | |

The learned declaration and burial beat the bots' by ~2 points a hand,
so pre-play is not the gap. Under identical pre-play, defending card
play (0.510) is barely ahead of the bots, against 0.573 attacking.

**Search on top**, step 5000, both seeds pooled (9,240 hands on 986
deals): **+0.023 +/- 0.019 win, +1.61 +/- 1.15 points**, clustered by
deal. The site's `rl-zero-search` already plays this setting (8 worlds,
top 3, confident 0.99).

### Search's labels, and soft targets (2026-11-24)

Search overrules the policy's top move on ~60% of the positions it
labels, yet its best-minus-second gap has a median of 1.5 points with a
standard error of 0.93. The gap is under 2 standard errors on 60% of
labels. One-hot labels average, over that noise, to a flatter target
than the policy where the policy is confident (expected top probability
0.86 against the policy's 0.96).

Soft targets keep the labelling policy's probabilities off the searched
moves. Over the searched moves they share out the same mass by
`p0 * exp(q / tau)`, with `q` search's mean value in points
(`train/distill.py soft_targets`). At tau 2 the top move changes on 21%
of labels, at a total variation of 0.17 from `p0`. Run `zero2-c1e4-soft`
(5000 to 6000) tests it.

`SearchConfig.max_worlds` (2026-11-25) makes the label budget adaptive.
While the best two tried moves are within `resolve_z` (2) standard
errors of their paired per-world difference, search draws `worlds` more,
up to `max_worlds`. Run `zero2-c1e4-adapt` (soft tau 2, up to 24 worlds,
three followers) tests it.

### The card critic, again (2026-11-24 to 25)

The bake-off on step 5000's own play (`cluster.py bakeoff`, 15 rounds)
found a fresh GELU card critic at 0.455 held-out explained variance of
the Monte-Carlo return, against 0.475 for the flat critic trained over
the whole run, and at most 0.30 for a fresh flat critic.
`zero2-c1e4-cards` swapped one onto step 5000's actor
(`train/critic_warmup.py`, `--arch v5-cards`) and warmed it up for 200
rounds at lr 3e-4. Its held-out score rose to ~0.53 by round 40 against
its own target, then fell to ~0.40 by round 200 while its fitting loss
kept falling. In PPO it sat at 0.36-0.44 against the control's ~0.57,
and it was cancelled at step ~5150.

`cluster.py warmup-arms` (`train/warmup_arms.py`) found why.

- **The values were scored consistently.** On the cancelled run's step
  5150, the values the compiled rollout recorded match the warm-up's
  fitting path: correlation 0.9994, mean difference 0.002 against a
  spread of 0.10. The same checkpoint explained only 0.27 of the
  Monte-Carlo return, though 0.43 of its own lambda-0.95 target.
- **The learning rate was the cause.** Seven warm-ups ran on the same
  160 rounds and the same minibatches, each scored on a round before
  fitting it:

| explained variance of the MC return | rounds 41-60 | rounds 141-160 | v. trained flat, 141-160 |
| --- | --- | --- | --- |
| trained flat critic, frozen | 0.486 | 0.462 | |
| trained flat critic, still fitted at 1e-4 | 0.485 | 0.464 | +0.003 +/- 0.002 |
| card critic, lr 3e-4 (the run's) | 0.411 | 0.302 | -0.160 +/- 0.013 |
| card critic, lr 1e-4 | 0.426 | 0.445 | -0.016 +/- 0.006 |
| card critic, lr 3e-5 | 0.431 | 0.461 | -0.001 +/- 0.005 |
| card critic on the MC return (lambda 1), lr 3e-4 | 0.367 | 0.202 | -0.260 +/- 0.021 |

At lr 3e-4 the card critic peaks by round 50 and then degrades, which
is the run's failure. At 3e-5 it catches the trained flat critic by
round 160 but does not pass it. Fitting the MC return directly is worse
at every rate: the bootstrapped target's lower variance helps. Further
fitting does not improve the trained flat critic either.

Run longer (240 rounds, a new seed), the card critic at 3e-5 does pass
the flat critic, and the mean of the two beats both:

| explained variance of the MC return | rounds 41-60 | rounds 141-160 | rounds 221-240 | v. flat, 221-240 |
| --- | --- | --- | --- | --- |
| trained flat critic, frozen | 0.465 | 0.475 | 0.470 | |
| card critic, lr 3e-5 | 0.409 | 0.473 | 0.485 | +0.015 +/- 0.006 |
| card critic, lr 1e-5 | 0.387 | 0.431 | 0.457 | -0.013 +/- 0.006 |
| card critic, lr 3e-5, fitted to the flat critic's values for 40 rounds first | 0.414 | 0.434 | 0.447 | -0.023 +/- 0.008 |
| mean of flat and card (3e-5) | 0.470 | 0.502 | 0.507 | +0.037 +/- 0.003 |
| mean of flat and card (taught) | 0.469 | 0.488 | 0.492 | +0.022 +/- 0.003 |

Teaching the card critic from the flat one hurts: it starts closer, then
keeps the flat critic's errors, and its mean with the flat critic gains
less. The untaught mean is ahead of the flat critic from round 41 and
still widening at 240.

More fitting per round brings the collapse back. With `--replay 4`
(each round refitted together with the three before it, four times the
updates), the card critic at 3e-5 fell from 0.373 at rounds 41-60 to
0.068 at 141-160 (own target 0.257), dragging the mean to 0.386 against
the flat critic's 0.473. At 1e-5 it peaked near 0.44 and was sliding
(0.412). So the card critic degrades once it has taken enough updates,
sooner at a higher rate, and 240 rounds at 3e-5 without replay may
simply not have reached that point. A run fitting it for 1,000 rounds
has to be watched for it.

So training can use the mean (`--arch v5-blend`, `nn.model.BlendCritic`).
Resumed from a flat-critic checkpoint, the flat critic is kept as trained
with its optimiser state (`critic_warmup.add_card_critic`), and a fresh
card critic sits beside it, in its own optimiser group at `--critic2-lr`.
The warm-up fits the card critic alone. PPO fits each critic to the
target on its own, so that their errors stay their own, and the
advantages use the mean. FLOP accounting counts both critics.

### Levers in flight (2026-11-25)

Each branch runs from `zero2-c1e4` step 5000, paired against
`zero2-c1e4-ppo` on the same 770 deals per bot:

| run | change | question |
| --- | --- | --- |
| `zero2-c1e4-b4` | 4x hands and 4x minibatch per update, 250 updates | does a less noisy gradient help? (v. control 5250 at equal updates, 6000 at equal hands) |
| `zero2-c1e4-soft` | in-run distillation to soft targets, tau 2 | cleaner labels |
| `zero2-c1e4-adapt` | as soft, with labels searched adaptively up to 24 worlds | cleaner still |
| `zero2-c1e4-belief5` | belief auxiliary 0.5 (0.1 before; its loss sat flat at 0.74 over 5000-6000) | does card tracking hold play back? |
| `zero2-c1e4-league` | steps 3000/4000/5000 as the opposing team in half the hands | does meeting past strategies stop the drift? |
| `zero2-c1e4-blend` | the flat critic and a card critic (lr 3e-5, 40 warm-up rounds), advantages from their mean | does a better baseline help? |

**Soft targets** (`zero2-c1e4-soft`, finished 2026-11-25). Paired by deal
on the fair bots, pooled over the four milestones (18,480 hands on 770
deals, clustered by deal):

| | win | levels | points |
| --- | --- | --- | --- |
| soft - ppo | **+0.017 +/- 0.013** | **+0.041 +/- 0.024** | **+1.44 +/- 0.84** |
| soft - live (one-hot in-run labels) | +0.012 +/- 0.013 | +0.018 +/- 0.024 | +0.64 +/- 0.89 |
| for scale: live - ppo | +0.005 +/- 0.015 | +0.023 +/- 0.026 | +0.80 +/- 0.96 |
| for scale: ppo seed 2 - seed 1 | +0.006 +/- 0.013 | +0.018 +/- 0.023 | +0.65 +/- 0.81 |

| soft | step 5250 | step 5500 | step 5750 | step 6000 |
| --- | --- | --- | --- | --- |
| win / levels / points | 0.584 / +0.203 / +8.1 | 0.571 / +0.192 / +7.7 | 0.589 / +0.226 / +8.9 | 0.590 / +0.203 / +8.4 |
| minus ppo, points | +1.40 +/- 1.51 | +1.53 +/- 1.41 | +1.41 +/- 1.54 | +1.43 +/- 1.61 |

The lead over the control is the same at every milestone and does not
fade by 6000, as the one-hot arm's did. It is the largest of any arm from
step 5000 and about twice the gap between two seeds of the control, but
the deal-clustered intervals do not cover run-to-run variation. Against
the one-hot arm it is not separable. Step 6000 (0.590 / +8.4) is above
step 5000 itself (0.571 / +7.8), where the control fell back (0.563 /
+7.0).

**Bigger batches** (`zero2-c1e4-b4`, finished 2026-11-25): no gain. Each
update saw 4x the hands of the control's, so step 5125 has seen the
hands of control 5500, and 5250 those of control 6000.

| b4 - ppo, fair bots | win | levels | points |
| --- | --- | --- | --- |
| 5250 v. 5250 (equal updates) | +0.008 +/- 0.023 | +0.001 +/- 0.042 | -0.25 +/- 1.53 |
| 5125 v. 5500 (equal hands) | -0.009 +/- 0.022 | +0.039 +/- 0.037 | +1.51 +/- 1.30 |
| 5250 v. 6000 (equal hands) | +0.012 +/- 0.022 | +0.003 +/- 0.040 | -0.52 +/- 1.42 |
| equal hands, pooled | +0.002 +/- 0.016 | +0.021 +/- 0.028 | +0.50 +/- 0.99 |

A gradient with a quarter of the variance buys nothing per update, and
per hand it does what the control does. Gradient noise is not what holds
the plateau.

**Card tracking at 0.5** (`zero2-c1e4-belief5`, finished 2026-11-25): no
gain, and the auxiliary itself does not move.

| belief5 - ppo, fair bots | win | levels | points |
| --- | --- | --- | --- |
| step 5250 / 5500 / 5750 / 6000, points | | | -0.16 / +0.81 / -1.42 / -0.11 |
| pooled | -0.005 +/- 0.014 | -0.003 +/- 0.023 | -0.22 +/- 0.84 |
| v. live (one-hot), pooled | -0.010 +/- 0.014 | -0.026 +/- 0.027 | -1.02 +/- 0.96 |

`ppo/belief_loss` over each 250 steps was 0.744 / 0.743 / 0.740 / 0.737
against the control's 0.739 / 0.737 / 0.737 / 0.739. Five times the
weight leaves the head where it was, so it sits at what the shared trunk
can tell it (or at the cards' own uncertainty), and the weight is not
what limits card tracking.

**Adaptive labels** (`zero2-c1e4-adapt`, soft targets at tau 2 with
search widening up to 24 worlds, finished 2026-11-25): the largest gain
of any arm, and a second soft-target run that clears the control.

| adapt, fair bots, pooled | win | levels | points |
| --- | --- | --- | --- |
| adapt - ppo | **+0.018 +/- 0.014** | **+0.052 +/- 0.024** | **+1.94 +/- 0.89** |
| adapt - live (one-hot) | +0.013 +/- 0.014 | +0.029 +/- 0.025 | +1.14 +/- 0.92 |
| adapt - soft | +0.001 +/- 0.011 | +0.011 +/- 0.020 | +0.50 +/- 0.71 |

| adapt | step 5250 | step 5500 | step 5750 | step 6000 |
| --- | --- | --- | --- | --- |
| win / levels / points | 0.581 / +0.209 / +8.6 | 0.592 / +0.220 / +8.7 | 0.590 / +0.226 / +9.4 | 0.576 / +0.212 / +8.5 |
| minus ppo, points | +1.90 +/- 1.51 | +2.52 +/- 1.42 | +1.88 +/- 1.54 | +1.48 +/- 1.51 |

Soft and adapt are separate runs from the same step 5000 with different
label searches, and both clear the control at every milestone. That is
some guard against the run-to-run noise that one run could not rule
out. The wider search is not separable from plain soft targets, and it
cost more: three 32-core followers for ~6.5 h (~630 core-hours) against
soft's two for ~6.2 h (~390).

**Past checkpoints as opponents** (`zero2-c1e4-league`, finished
2026-11-25): no gain.

| league - ppo, fair bots | win | levels | points |
| --- | --- | --- | --- |
| step 5250 / 5500 / 5750 / 6000, points | | | -0.88 / -0.75 / -0.62 / +1.06 |
| pooled | -0.007 +/- 0.013 | -0.000 +/- 0.022 | -0.30 +/- 0.82 |
| v. live (one-hot), pooled | -0.012 +/- 0.014 | -0.023 +/- 0.025 | -1.10 +/- 0.94 |

Its defending win rate (0.486-0.538 across the milestones) is where the
control's is, so meeting the older strategies did not mend the weak side
either.

**Two critics** (`zero2-c1e4-blend`, finished 2026-11-25): a better
critic, the same policy. The blend's `ppo/explained_variance` climbed
the whole way (0.578 over 5001-5050, 0.647 over 5951-6000) while the
control's sat at 0.56-0.58, and the card critic never collapsed as it did
under replay. The play did not follow:

| blend - ppo, fair bots | win | levels | points |
| --- | --- | --- | --- |
| step 5250 / 5500 / 5750 / 6000, points | | | -0.08 / +0.67 / -0.49 / +0.17 |
| pooled | -0.002 +/- 0.013 | -0.000 +/- 0.023 | +0.07 +/- 0.83 |
| v. live (one-hot), pooled | -0.007 +/- 0.015 | -0.023 +/- 0.027 | -0.74 +/- 1.01 |

With b4, this says the advantage's noise is not what holds the policy
back: neither a quarter of the gradient variance nor a baseline that
explains 0.07 more of the target moved it.

**Summary of the branches.** Only the label targets moved play. Soft
targets cleared the control twice (+1.44 and +1.94 points); bigger
batches, a stronger card-tracking auxiliary, past checkpoints as
opponents and a better critic all landed within +/- 0.3 points of it.

**After review (2026-11-25).** Soft targets at tau 2 are now `cluster
train`'s default (`--distill-target choice` gives one-hot labels, as
every run before). Two more measurements, results below:

- **A card cross-attention branch inside the flat critic**
  (`--arch v5-xattn`, `nn.model.CrossCritic`, the user's design). The
  flat critic's hidden vector -- pooled history beside the privileged
  branch, what its head reads -- is projected to a query over the 54
  card-type tokens (each card's static features in this trump context,
  its count in the four hands, the kitty and each seat's play to the
  current trick, a learned type embedding), in two pre-norm
  cross-attention layers (`v5-xattn1`: one). The attended summary is
  added to the hidden vector through a projection initialised to zero,
  and the one value head reads the sum. The branch is registered after
  the flat critic, so a v5 checkpoint loads whole, keys and optimiser
  slots as they were, and the critic computes the checkpoint's values
  exactly until the branch moves (`critic_warmup.add_card_critic`).
  `zero2-c1e4-xattn` repeats the blend's protocol: from step 5000 to
  6000, branch at lr 3e-5, 40 warm-up rounds fitting the branch alone.
- **Is pre-play converged?** Within a pre-play block the play network
  is frozen, so the declarations' target (the critic at play start) and
  the burials' (the start played out) hold still. The per-step logs
  show their returns flat inside every block from 5100 to 5900, but in
  self-play that return is near zero-sum and need not rise as the
  policies improve. `scripts/preplay_more.py` continues the control's
  step-6000 pre-play phase for 600 steps on its frozen play network and
  measures the policies against the step-6000 ones head to head: same
  deals both ways round, greedy as evaluation plays, scored by the
  critic and by play-out. The policies at 200 and 600 steps are then
  evaluated against the fair bots with the step-6000 play network,
  paired with `zero2-c1e4-ppo` 6000's own records.

**Pre-play is converged.** Head to head on 8,192 deals (play-out on
the first 2,048), points per hand less the step-0 row's offset (the
checkpoint against itself: critic +0.74 +/- 0.13, play-out -0.42 +/-
0.80), records in `runs/preplay/ppo6000.jsonl` on scratch:

| pre-play | critic | play-out | same trump both ways |
| --- | --- | --- | --- |
| 25 more steps | -0.01 | +0.08 | 0.966 |
| 50 | -0.03 | +0.38 | 0.953 |
| 100 | -0.16 | -0.18 | 0.933 |
| 200 | +0.06 | -0.11 | 0.929 |
| 400 | -0.02 | +0.15 | 0.907 |
| 600 | +0.11 | -0.36 | 0.917 |
| step 5000's | +0.29 | +1.17 | 0.909 |

The rows' own intervals are +/- 0.13-0.16 (critic) and +/- 0.8-1.1
(play-out). 600 steps is more pre-play than the run's last 1,000 steps
held (five blocks of 100). By step 600 the declarations choose a
different trump on 8% of deals, yet the critic values the result
within -0.16 to +0.11 points of where it began, with no trend: the
policy wanders along a flat ridge of its target. The declaration
return held at 0.40-0.55 and its entropy at 0.11-0.16 throughout;
burial entropy rose a little (1.61 to 1.73) with its return flat.
Play-out at 2,048 deals cannot resolve the burials below about a
point, so the eval against the fair bots is their test:

| pre-play - ppo 6000, fair bots | win | levels | points |
| --- | --- | --- | --- |
| 200 more steps | +0.004 +/- 0.014 | +0.002 +/- 0.024 | -0.05 +/- 0.79 |
| 600 more steps | +0.002 +/- 0.015 | +0.009 +/- 0.025 | +0.66 +/- 0.91 |
| pooled | +0.003 +/- 0.013 | +0.005 +/- 0.021 | +0.30 +/- 0.72 |

Both inside the control's seed-to-seed gap (+0.65 +/- 0.81). More
steps against the same targets buy nothing measurable; what pre-play
can still gain must come through its targets -- a critic that values
play starts better, or a stronger play policy to play them out.

**The cross critic does not move play either.** Its 40 warm-up rounds
left MC EV a little lower (0.580 first, 0.557 over the last ten), and
in training its EV against the lambda-target sat about 0.02 above the
control's and stayed there, where the blend's climbed:

| ppo/explained_variance | control | xattn | blend |
| --- | --- | --- | --- |
| 5001-5050 | 0.568 | 0.574 | 0.578 |
| 5451-5500 | 0.568 | 0.584 | 0.611 |
| 5751-5800 | 0.570 | 0.597 | 0.638 |
| 5951-6000 | 0.572 | 0.590 | 0.646 |

| xattn - ..., fair bots | win | levels | points |
| --- | --- | --- | --- |
| ppo, step 5250 / 5500 / 5750 / 6000, points | | | -0.16 / +0.08 / -2.49 / +0.04 |
| ppo, pooled | -0.009 +/- 0.013 | -0.013 +/- 0.023 | -0.63 +/- 0.85 |
| blend, pooled | -0.008 +/- 0.012 | -0.012 +/- 0.023 | -0.70 +/- 0.87 |
| live (one-hot), pooled | -0.015 +/- 0.014 | -0.036 +/- 0.026 | -1.44 +/- 0.92 |
| soft, pooled | -0.026 +/- 0.013 | -0.054 +/- 0.024 | -2.07 +/- 0.88 |

Against the control it is inside the seed-to-seed gap, the one low
milestone (5750) aside. One query reading the card tokens gains less
EV than the blend's separate card critic, but neither gain reached
play: with b4, three ways of cleaning the advantage (a quarter of the
gradient variance, +0.02 and +0.07 EV) leave the policy where it was.

### Labels and search (2026-11-26)

Only the search labels have moved play, so four measurements of where
their headroom is, all on `zero2-c1e4-soft` step 6000 (records in
`evals/2026-11-25/`, fair bots, paired by deal).

**1. Search at play on a soft checkpoint.** Search at 8 worlds, top 3,
confident 0.99, extra_tricks 0 (the site's `rl-zero-search` settings):

| fair bots, step 6000 | win | levels | points |
| --- | --- | --- | --- |
| search on ppo | +0.029 +/- 0.022 | +0.075 +/- 0.038 | +2.32 +/- 1.37 |
| search on soft | +0.003 +/- 0.024 | +0.038 +/- 0.043 | +1.84 +/- 1.55 |
| soft - ppo, both searched | +0.002 +/- 0.025 | +0.002 +/- 0.045 | +0.95 +/- 1.67 |
| soft + search - ppo plain | +0.031 +/- 0.026 | +0.077 +/- 0.045 | +3.27 +/- 1.64 |

In points the two mostly add; in wins they do not -- soft alone, search
alone and both together all win 0.59 (ppo 0.563). Distillation took up
the part of the search that decides hands; what search still adds is
margin. Defending rises from 0.519 to 0.541 (soft) and ~0.548
(either searched).

**2. Worlds tilted toward the belief head** (`SearchConfig.world_prior
= "belief"`, eval `--search-world-prior belief`, gen/follow
`--world-prior`; default "uniform", unchanged). `sample_world` keeps
every constraint and multiplies each card's room share by how much
likelier the acting seat's belief head (its own observation only)
finds it there, with 0.1 of the room share mixed back in.
`scripts/belief_check.py`, 3,046 decisions, mean log-likelihood of each
unseen card's true place (top-1 accuracy):

| forecast | all | late | landlord | partner | attackers |
| --- | --- | --- | --- | --- | --- |
| uniform sampler | -1.239 (.341) | -0.981 (.518) | -1.066 | -1.282 | -1.287 |
| belief head | -1.126 (.409) | -0.813 (.617) | -1.054 | -1.136 | -1.151 |
| belief-tilted sampler | -1.142 (.403) | -0.816 (.625) | -1.059 | -1.155 | -1.169 |

The head knows more than the sampler (+0.11 nats a card), but search
with the tilted worlds plays no better: belief - uniform -0.000 +/-
0.021 win, -0.11 +/- 1.35 points (the three bots +0.01, -0.24, -0.11).

**3. Why distillation stalls** (`scripts/label_draws.py`,
`scripts/distill_fit.py`). A fixed label set from soft 6000, measured
only: 6,400 hands, 241,720 positions, each searched twice with
independent worlds (~20 core-hours, `runs/dfit/soft6000/`), split 80/20
by deal.

| KL, nats | |
| --- | --- |
| label - the policy that made it (training's shift) | 0.261 |
| draw A - draw B, same positions | 0.223 |
| 8 worlds - 16 worlds | 0.055 |

Two 8-world searches agree on the top move 73% of the time; a move's
value carries ~9.6 points of world noise against a median 1.8-point
gap between the best two. The floor for any policy on new positions is
~0.05-0.11. Fitting the frozen actor (AdamW, minibatch 512, 6,000
steps = ~16 passes):

| arm | train KL | held-out KL, 0 / 1000 / 6000 |
| --- | --- | --- |
| 8-world target, lr 1e-4 | 0.264 -> 0.229 | 0.262 / 0.239 / 0.237 |
| 8-world target, lr 3e-4 | 0.264 -> 0.225 | 0.262 / 0.244 / 0.249 |
| 16-world target, lr 1e-4 | 0.238 -> 0.206 | 0.262 / 0.240 / 0.236 |

With 25 / 50 / 100% of the training deals the best held-out KL is
0.245 / 0.243 / 0.241. The actor closes ~0.025 of the 0.26 nats,
nearly all in the first 1,000 steps (about what a run's distillation
already gives), and stops far above the floor; cleaner labels or more
of them do not help.

It is neither capacity nor a timid optimiser. Fits at lr 3e-4 unless
noted (`runs/dfit/cap-*.jsonl`; this held-out sample starts at 0.265):

| fit | train KL | held-out KL |
| --- | --- | --- |
| 1% of deals (1,889 positions), 6,000 steps (~1,600 passes) | 0.244 -> 0.024 | 0.265 -> 0.658 |
| 10% (19,142), 6,000 steps (~160 passes) | 0.259 -> 0.092 | best 0.255 (step 250) -> 0.408 |
| 10%, lr 1e-3 | 0.259 -> 0.069 | -> 0.433 |
| all, 24,000 steps (~64 passes) | 0.260 -> 0.180 | best 0.245 (steps 1,000-3,000) -> 0.273 |
| all, lr 1e-3, 6,000 steps | 0.260 -> 0.228 | -> 0.267, never below 0.260 |
| all, lr 3e-3, 6,000 steps | unstable, -> 0.275 | -> 0.309 |

The actor memorises a small set almost exactly, and on the full set its
training KL keeps falling for as long as it runs. Everything past the
first few passes is particular to the positions it saw: held-out KL
turns up after ~3 passes. Against one 8-world draw the floor is ~0.11
(half the draw-to-draw KL). Of the ~0.15 nats between the policy and
that floor, the actor carries ~0.02 to new positions. A run sees each
label once, so it gets only that part, which matches the runs' flat
distill KL. Where it cannot tell which move search will prefer, it
hedges: held-out policy entropy rises from 0.81 to ~0.90, against the
targets' 0.68. So a bigger network is not the indicated step. This one
has room to spare; what it lacks is a way to see, from its own
observation, why search prefers a move. The 16-world target fitting no
better than the 8-world one points the same way.

**Fewer worlds.** Scores are kept per world, so a target of `wN` in
`distill_fit.py` uses only the first N of draw A's worlds on the same
positions (`runs/dfit/worlds-*.jsonl`, lr 1e-4, 6,000 steps).
Held-out KL is against the 16-world target, the cleanest reference
(0.2392 at step 0). Label time is for one CPU thread at x0
(`runs/search-cost/w*.json`, one job, 64 hands per count):

| target | s per label | held-out KL, step 1,000 / best / 6,000 | share of the 8-world gain |
| --- | --- | --- | --- |
| 1 world | | 0.2328 / 0.2295 / 0.2314 | 35-45% |
| 2 worlds | 0.103 (0.55x) | 0.2265 / 0.2215 / 0.2237 | 70-80% |
| 4 worlds | 0.131 (0.70x) | 0.2202 / 0.2195 / 0.2207 | 85-90% |
| 8 worlds | 0.187 | 0.2201 / 0.2171 / 0.2171 | 100% |
| 16 worlds | | 0.2190 / 0.2170 / 0.2173 | 100% |

A label costs ~0.075 s fixed plus ~0.014 s a world, so halving the
worlds saves 30%, not half. At 1,000 steps (~3 passes) 4 worlds
matches 8; with more passes 8 pulls ahead by ~0.004 while 4 stalls.
Fewer worlds give individually sharper targets (entropy 0.63 at one
world, 0.68 at eight) whose average is flatter, and the policy fitted
to them hedges more (held-out entropy 1.01 at one world, 0.93 at four,
0.90 at eight). Top-move agreement on held-out positions is 0.75 for
every arm.

**4. Deeper search** (`--search-extra-tricks`; `scripts/search_cost.py`
for cost on one CPU thread, as the followers run):

| fair bots, soft 6000 | win | levels | points |
| --- | --- | --- | --- |
| x1 - x0 search | +0.002 +/- 0.024 | +0.033 +/- 0.043 | +1.44 +/- 1.53 |
| x1 - plain | +0.005 +/- 0.024 | +0.071 +/- 0.045 | +3.28 +/- 1.61 |
| x2 - x0 search | +0.010 +/- 0.025 | +0.040 +/- 0.044 | +0.88 +/- 1.57 |
| x2 - plain | +0.013 +/- 0.025 | +0.078 +/- 0.044 | +2.72 +/- 1.62 |

A second extra trick buys nothing over the first, at 4.3x the cost of
x0 (eval minutes per bot: plain 5.9, x0 39.4, x1 61.8, x2 134.6).

| depth | s per label | soft run's labels at this depth |
| --- | --- | --- |
| x0 | 0.220 | ~390 core-hours |
| x1 | 0.583 (2.65x) | ~1,030 |
| x2 | 0.946 (4.30x) | ~1,680 |

The followers'
logs also show searched decisions rising from 25% to 61% of all
decisions over the soft run, as the policy's entropy rose (0.14 ->
0.48): label cost per hand grew ~2.5x across those 1,000 steps.

**Reading the four together.** The search has headroom at play --
another trick of depth is worth about as much again as search itself
-- but the actor carries only a small, quickly learned part of what the
labels hold to new positions, and its size is not the limit. Better
worlds or deeper labels are unlikely to reach the trained policy. For
strength now, the lever is search at play with depth. For training,
4-world labels keep 85-90% of what the actor takes from 8-world ones,
for 70% of the label time; whether play notices the difference would
take a run to tell.

### Tighter evals (2026-11-27, Bouchet)

Where a milestone comparison's interval comes from, and what narrows it
(`scripts/eval_variance.py`):
- **The deal is the only chance event.** The bots seed their sampling
  from the game state, pre-play draws come from the deal seed and the
  policy plays greedily, so repeat evals of one checkpoint on one seed
  agree on 767-770 of 770 deals.
- **Pairing removes only part of the spread.** A's and B's per-deal
  points correlate +0.42 (win +0.26); the rest is the two policies
  playing the deal differently, which is the effect being measured.
- **On shared deals the three bots are one opponent.** B - A on a deal
  correlates +0.91 to +0.95 between bots, so pooling them gives
  +/-1.60 points against +/-1.64 for one bot alone.
- **Control variates (AIVAT) cannot help.** With deterministic play
  there is no in-deal luck to correct, and any baseline of the dealt
  position is the same for A and B and cancels in B - A.

| setup | points | win | levels | minutes (L40S) |
| --- | --- | --- | --- | --- |
| 770 deals, shared seed (old default) | +/-1.60 | +/-0.025 | +/-0.046 | ~18 |
| 770 deals, `--seed-per-bot` | +/-0.95 (projected) | +/-0.014 | +/-0.026 | ~18 |
| **1540 deals, `--seed-per-bot`** | **+/-0.65 (measured)** | **+/-0.010** | **+/-0.018** | **~35** |
| 3080 deals, `--seed-per-bot` | +/-0.46 (projected) | +/-0.007 | +/-0.013 | ~70 |

Measured on `zero2-c1e4-adapt` - `-ppo` at step 6000: +1.48 +/- 1.51
points on the old setup, +1.43 +/- 0.65 on the new (4,620 distinct
deals; the projection was +/-0.650).

- **`cluster eval` now defaults to `--deals 1540 --seed-per-bot`.**
  `--deals 770 --no-seed-per-bot` reproduces the old setup.
- **`tab_evals.py --paired` pairs records of different lengths on their
  shared first deals.** smart-v18 keeps the base seed, so a new record
  pairs with an old one on its first 770 smart-v18 deals; a bot whose
  two records are on different seeds is reported as not paired and left
  out of the pool.
- **Searched evals stay on the old setup**, at about 2 h each, so they
  pair with plain shared-seed records.

### Continuing soft to 10000 (2026-11-27 to 28, Bouchet)

`zero2-c1e4-soft-long` continued `zero2-c1e4-soft` from step 6000 to
10000 with the same recipe, except that its followers searched 4 worlds
rather than 8 (4 worlds keep 85-90% of the fit gain for 70% of the label
time, above). It survived a group scratch-quota failure at 6700 (resumed
from the last checkpoint) and moved from an A40 to an L40S at 7950.

Against the fair bots, on the tighter evals (1540 deals, each bot on its
own deals):

| step | 6000 | 6500 | 7000 | 7500 | 8000 | 8500 | 8750 | 9000 | 9250 | 9500 | 9750 | 10000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| points | 6.96 | 7.22 | 8.62 | 7.48 | 6.72 | 7.50 | 8.03 | 7.78 | 7.74 | 8.32 | 8.20 | 8.50 |
| win | .571 | .562 | .573 | .565 | .554 | .566 | .570 | .564 | .564 | .570 | .567 | .576 |

| success test | old evals (pre-registered) | tighter evals |
| --- | --- | --- |
| points slope per 1000 steps, deal-clustered | +0.12 +/- 0.35 | +0.25 +/- 0.14 |
| win slope per 1000 steps | -0.003 +/- 0.005 | +0.000 +/- 0.002 |
| 9250-10000 pooled - 6000, points | +0.57 +/- 1.44 | +1.23 +/- 0.60 |
| 9250-10000 pooled - 6000, win | -0.015 +/- 0.021 | -0.002 +/- 0.009 |

- **The pre-registered test is inconclusive;** the old evals' intervals
  are too wide to see a gain of this size.
- **On the tighter evals, points rise slowly and win rate is flat:**
  about +1.2 points over 4,000 steps, with a dip at 8000 (the lowest
  milestone on both setups) and the best milestone at 10000.
- **The harm rule never fired.** Step 8000's win was below 6000 on the
  tighter evals (-0.017 +/- 0.011), but the run recovered.
- **Entropy kept rising,** from 0.51 at 6000-6099 to 0.93 by 7800, above
  the ~0.8 where the one-hot live runs levelled off. Evals are greedy, so
  this does not add noise to them.

**Search at play, at 10000** (8 worlds, top 3, c 0.99, x0; old evals, 770
shared deals):

| comparison | win | levels | points |
| --- | --- | --- | --- |
| soft 6000: search - plain | +0.003 +/- 0.024 | +0.038 +/- 0.043 | +1.84 +/- 1.55 |
| soft-long 10000: search - plain | +0.040 +/- 0.024 | +0.036 +/- 0.044 | +1.47 +/- 1.58 |
| searched: 10000 - 6000 | +0.022 +/- 0.025 | +0.040 +/- 0.043 | +1.04 +/- 1.62 |
| searched 10000 - plain 6000 | +0.025 +/- 0.025 | +0.078 +/- 0.046 | +2.89 +/- 1.68 |

Search is still ahead of the policy at 10000: the points gap has not
shrunk measurably, and the win gap has grown. So the teacher is not
exhausted, and the bottleneck is carrying what search knows into the
policy. That is what the distill-harder branch tests; the stronger
teacher (x1 labels) stays parked.

### Three branches from soft 6000 (2026-11-27 to 28, Bouchet)

Each runs soft 6000 to 8000 with one change from soft-long, and is paired
with soft-long at the same steps on the tighter evals:
- **`zero2-c1e4-soft-tau1`:** sharper targets, `--distill-tau 1` (tau is
  in points; soft-long's is 2).
- **`zero2-c1e4-soft-dh`, distill harder:** `--distill-lr 3e-4
  --distill-steps 32` (soft-long's: 1e-4, 8). The offline fits had shown
  the in-run fit under-trained: each label is reused about 3 times, while
  held-out regret kept falling to about 48 passes, and faster at 3e-4.
- **`zero2-c1e4-soft-w8`:** followers search 8 worlds, as soft did, where
  soft-long searched 4.

The rule, fixed before the last milestones: adopt a change if its
6500-8000 pooled difference from soft-long has a points interval above
zero.

| branch - soft-long, 6500-8000 pooled | win | levels | points | adopt |
| --- | --- | --- | --- | --- |
| tau 1 | -0.006 +/- 0.005 | -0.020 +/- 0.010 | -0.67 +/- 0.36 | no |
| distill harder | +0.012 +/- 0.006 | +0.021 +/- 0.010 | +0.76 +/- 0.39 | yes |
| 8 worlds | +0.007 +/- 0.005 | +0.020 +/- 0.009 | +0.60 +/- 0.35 | yes |

| points against soft 6000 | 6500 | 7000 | 7500 | 8000 |
| --- | --- | --- | --- | --- |
| soft-long | +0.26 | +1.66 | +0.52 | -0.24 |
| tau 1 | +0.31 | +0.00 | -0.54 | -0.27 |
| distill harder | +0.29 | +2.07 | +0.80 | +2.09 |
| 8 worlds | +0.49 | +1.24 | +1.48 | +1.41 |

- **Sharper targets hurt.** tau 1's policy grew flatter, not sharper
  (entropy about 1.03 against 0.92), and agreed less with the labels:
  sharp targets on noisy 4-world values point different ways from label
  to label.
- **Distilling harder gives the first win-rate gain.** At 8000 it beats
  soft 6000 by +0.016 +/- 0.010 win and +2.09 +/- 0.68 points, and
  soft-long's last four milestones (9250-10000) by +0.018 +/- 0.009 win
  and +0.87 +/- 0.59 points, 2,000 steps sooner. Its steps are about 13%
  slower (32 distillation minibatches a step), and its policy is the
  flattest (entropy 0.97 at 7000-7999).
- **Eight worlds help too, and sharpen the policy** (entropy 0.81 against
  soft-long's 0.90), for about 1.4x the label time.
- **Both margins lean on step 8000, soft-long's dip.** Over 6500-7500
  alone, distill harder leads soft-long by +0.24 +/- 0.43 points and 8
  worlds by +0.26 +/- 0.38.
- **Distill harder and 8 worlds are level with each other** (8 worlds -
  distill harder, pooled: -0.005 +/- 0.006 win, -0.16 +/- 0.39 points);
  at 8000 distill harder leads by +0.017 +/- 0.010 win. Together they are
  untested.

**Two more, 2026-11-28 to 29:** distilling even harder
(`zero2-c1e4-soft-dh96`, `--distill-steps 96` at lr 3e-4; each label the
trainer loads is read about 6 times against distill harder's 2, see
"How often a label is read" below) and the pair
(`zero2-c1e4-soft-dhw8`, distill harder with 8 worlds). Both evaluated
their own milestones from the training job (ycrc/README.md, 4d).

| 6500-8000 pooled | win | levels | points |
| --- | --- | --- | --- |
| even harder - distill harder | +0.012 +/- 0.005 | +0.021 +/- 0.010 | +0.76 +/- 0.35 |
| even harder - soft-long | +0.025 +/- 0.006 | +0.041 +/- 0.011 | +1.52 +/- 0.40 |
| the pair - distill harder | +0.002 +/- 0.005 | -0.001 +/- 0.009 | -0.06 +/- 0.34 |
| the pair - 8 worlds | +0.007 +/- 0.006 | -0.000 +/- 0.010 | +0.10 +/- 0.38 |
| the pair - even harder | -0.011 +/- 0.005 | -0.022 +/- 0.010 | -0.81 +/- 0.35 |

| | 6500 | 7000 | 7500 | 8000 |
| --- | --- | --- | --- | --- |
| even harder, points against soft 6000 | +0.65 | +1.48 | +2.64 | +3.51 |
| even harder, win | 0.577 | 0.577 | 0.594 | 0.604 |
| even harder, trainer GPU-hours / label core-hours | 3.4 / 217 | 7.4 / 472 | 11.0 / 701 | 15.0 / 960 |

- **Distilling even harder is the best recipe yet.** It climbs at every
  milestone, and at 8000 beats soft 6000 by +0.032 +/- 0.011 win and
  +3.51 +/- 0.71 points, and soft-long's last four milestones
  (9250-10000), which took twice the steps, by +0.035 +/- 0.009 win and
  +2.28 +/- 0.61 points.
- **Each step up in distillation has paid about the same:** 8 to 32
  minibatches +0.76 +/- 0.39 points pooled, 32 to 96 +0.76 +/- 0.35.
  It costs trainer time, not labels: 18.7 s a step against 14.0 for 32
  and 12.9 for 8; 15.0 GPU-hours for the 2,000 steps against the pair's
  12.2.
- **Eight worlds add nothing on top of distilling harder.** The pair is
  level with each of its halves, and loses to even harder.
- **Fitting even harder sharpened the policy rather than flattening it**
  (entropy 0.88 at 7000-7999, against distill harder's 0.97), and it
  agrees most with the labels (0.70).

### Distilling harder still (2026-11-29 to 30)

Each step up in distillation minibatches had paid about the same (8 to
32 to 96: +0.76 points each), so two more branches from soft 6000 looked
for where it stops: **288 minibatches** at lr 3e-4
(`zero2-c1e4-soft-dh288`) and at 5e-4 (`zero2-c1e4-soft-dh288lr5`), 4
worlds, else as `dh96`, to 8000 with in-job milestone evals every 500
(train 35077900 and 35077902, followers 35077901 and 35077903; started
2026-11-29 15:58 and 16:02 EST, done 2026-11-30 about 12:30-13:00).

| 6500-8000 pooled | win | levels | points |
| --- | --- | --- | --- |
| 288 - 96 (`dh96`) | -0.000 +/- 0.005 | -0.000 +/- 0.010 | +0.02 +/- 0.37 |
| 288 at lr 5e-4 - 96 | -0.010 +/- 0.006 | -0.013 +/- 0.010 | -0.46 +/- 0.37 |
| 288 at lr 5e-4 - 288 | -0.009 +/- 0.005 | -0.013 +/- 0.010 | -0.47 +/- 0.35 |
| 288 - 32 (distill harder) | +0.012 +/- 0.006 | +0.020 +/- 0.010 | +0.77 +/- 0.39 |

| points against | 6500 | 7000 | 7500 | 8000 |
| --- | --- | --- | --- | --- |
| 288, against 96 | +0.96 | +0.58 | +0.15 | -1.62 |
| 288 at lr 5e-4, against 96 | +0.34 | +0.56 | -1.14 | -1.59 |
| 96, against soft 6000 | +0.65 | +1.48 | +2.64 | +3.51 |
| 288, against soft 6000 | +1.61 | +2.06 | +2.79 | +1.88 |
| 288 at lr 5e-4, against soft 6000 | +1.00 | +2.04 | +1.50 | +1.92 |

| against 96, 6500-8000 pooled, by bot | win | points |
| --- | --- | --- |
| 288, smart-v18 | +0.010 +/- 0.010 | +0.31 +/- 0.65 |
| 288, smart-v28 | -0.007 +/- 0.009 | -0.30 +/- 0.64 |
| 288, smart-v34 | -0.003 +/- 0.010 | +0.04 +/- 0.63 |
| 288 at lr 5e-4, smart-v18 | -0.002 +/- 0.010 | +0.05 +/- 0.65 |
| 288 at lr 5e-4, smart-v28 | -0.015 +/- 0.010 | -0.66 +/- 0.63 |
| 288 at lr 5e-4, smart-v34 | -0.012 +/- 0.010 | -0.75 +/- 0.64 |

(Deal-clustered 95% intervals, as everywhere here. Records in
`evals/2026-11-30/`.)

- **Distillation stops paying at 96 minibatches.** 288 at lr 3e-4 is
  level with 96 pooled. It leads early (+0.96 +/- 0.65 points at 6500),
  then falls behind: at 8000 it loses by -0.021 +/- 0.010 win and
  -1.62 +/- 0.69 points. 96 keeps climbing to 8000; 288 peaks at 7500.
- **A higher learning rate hurts.** lr 5e-4 is behind both 96 and 288 at
  3e-4 by about half a point, pooled.
- **288 fits the labels harder and plays no better.** Agreement with the
  labels is higher (0.76 at 3e-4 and 0.79 at 5e-4 over 7500-7999, against
  96's 0.70) and the policy sharper (entropy 0.64 and 0.58 against 0.88).
  With each label it loads read about 18 times (below), the extra fitting
  most likely goes into the noise of 4-world values.
- **It costs 38% more trainer time.** A step takes 40 s against 29
  (distill span 18.0 s against 6.3 s), about 21 GPU-hours for the 2,000
  steps against 15.0.
- **The main run keeps `dh96`'s recipe:** `--distill-lr 3e-4
  --distill-steps 96`, 4 worlds.

**How often a label is read** (corrected 2026-11-30; earlier figures here
assumed a label stays in the window for `--distill-max-age` 150 steps).
The 64 follower workers each write a shard of about 620 labels every 70 s
(`dh96`'s follower logs: about 48,000 shards, some 31M labels, over its
2,000 steps), so about 15,000 labels a step. The trainer reloads the
newest 200,000 (`--distill-window-rows`) every 25 steps
(`--distill-reload-every`), and reads `--distill-steps` x 512 a step from
that window:

| distill minibatches a step | reads of each loaded label | share of labels ever loaded |
| --- | --- | --- |
| 8 | 0.5 | about all |
| 32 | 2.0 | about all |
| 96 | 6.1 | about half |
| 288 | 18.4 | about a third (40 s steps) |

So "distill harder" has meant reading each loaded label more often; and
at 96 and above, the window and reload settings leave much of the label
compute unused. Reloading every 10-12 steps (or a window of about
400,000) would load every label, at about 3 reads each with 96
minibatches. Untested.

### smart-v36, a harder benchmark still (2026-11-29, Bouchet)

The best agents now beat smart-v18 / v28 / v34 at about 0.60, and
`zero2-dst3` step 6000 already beat smart-v35 (0.531), so v35 is
running out of room too. `smart-v36` (`packages/engine/src/bot.ts`) is
v35's search with a **stronger player inside its rollouts** and **four
times the budget**. Evaluation only, like v35: not in
`VISIBLE_BOT_TYPES`, `LADDER` or `cluster.py`'s `FAIR`. Since 2026-11-30
`cluster eval` and the milestone evals play it and v35 by default beside
the fair three (`EVAL_BOTS`, `TRACTOR_EVAL_BOTS`), and results are reported
bot by bot (`tab_evals.py`; `--fair-mean` for the old pooled summary).
`eval/bots.py` gives it deal slot 4.

**The rollout player.** v35 plays every rollout seat with v1, which
knows its own hand and the trick in front of it. v36's player counts
cards from public play (copies of each card still out, suits each seat
has shown void) and differs from v1 only where that was measured to pay.
It was built by playing it alone against v1 (8,000 duplicate deals,
random pre-play, seed 20261129, a few seconds a run) and handing each
part back to v1 in turn
(`evals/2026-11-29/v36-dev/player-ablations.txt`):

| the rollout player alone against v1 | points a deal |
| --- | --- |
| first version (all of the card counting below and more) | -6.82 +/- 0.53 |
| ... holding back for a sure winner when an opponent leads replaced by v1's smallest card that beats | +5.9 better |
| ... its own low lead replaced by v1's (pairs before small singles) | +3.9 better |
| ... trump drawing dropped | +0.3 better |
| ... (against that: skipping the sure pair and single leads) | 7.9 worse |
| fixed version | **+2.51 +/- 0.38** |
| + "safe" judged by probability (0.35) rather than possibility, partner-void leads dropped | +3.29 +/- 0.25 |
| + ruff any trick worth 5 with the smallest trump that beats (not only sure ruffs of big tricks) | +7.69 +/- 0.25 |
| + ruff tricks worth nothing too | +9.04 +/- 0.28 |
| + ruff a led pair or tractor with a trump pair or tractor (+1.39 +/- 0.16) | **about +10.4** |

Measured and dropped on the way: smallest sure ruff (-1.8), securing a
partner's unsafe trick with a sure trump (-0.1), sure singles before
sure pairs (-0.4), v1's discard (-0.3), other safety thresholds (0.2,
0.5: nothing).

**The search.** On 1024 duplicate deals against smart-v35 (random
pre-play, seed 20261129, paired; `evals/2026-11-29/v36-dev/search-arms.txt`):

| v36 against smart-v35 | win | points | v36 / v35 time |
| --- | --- | --- | --- |
| first player (worse than v1 alone), v35's budget | 0.484 +/- 0.015 | -2.21 +/- 1.26 | 1.2x |
| final player, v35's budget, no smart-v3 first trick | 0.522 +/- 0.015 | +2.14 +/- 1.20 | 1.2x |
| ... twice the budget (cap 96 worlds) | 0.526 +/- 0.014 | +3.97 +/- 1.30 | 2.4x |
| ... four times the budget, cap 192 worlds (**the default**) | **0.552 +/- 0.014** | **+5.42 +/- 1.24** | 4.7x |
| ... four times, cap held at 48 | 0.514 +/- 0.015 | +2.84 +/- 1.32 | 1.7x |
| an earlier player, four times the budget | 0.554 +/- 0.015 | +6.39 +/- 1.28 | 4.8x |
| an earlier player, searching the true deal (never fair; a bound) | 0.543 +/- 0.015 | +6.81 +/- 1.43 | - |

- **The rollout player matters, though less inside the search than
  alone.** A player 6.8 points worse than v1 made the search lose to v35;
  one 9 points better than v1 made it win by about 2. More worlds then
  paid where v35's development found they did not (4x: +0.7 +/- 6.9 on
  64 deals): four times the budget gained +3.3 +/- 1.7 points (final
  player) and +4.7 +/- 1.8 (an earlier one). Holding the cap at 48 worlds
  kept little of it, so the late tricks need the worlds too.
- **smart-v3 for each rollout's first trick (v35's lookahead) no longer
  pays** once the player beats v1: dropping it was +1.8 +/- 1.9 at equal
  budget, so its share buys worlds.
- **Reading the opponents' cards has a low ceiling.** Searching the true
  deal instead of sampled worlds gained +5.1 +/- 1.9 points: a bound on
  what weighting worlds by how the opponents have played could add, so
  it was not built.
- **Pre-play: no gain.** With each team declaring and burying with its
  own bot (seed 20261130), choosing the declaration by playouts (each
  option on 32 deals, the others declaring as v1) changed nothing (-0.35
  +/- 0.93 points), nor did six more keep-score burials in the burial
  choice (+0.01 +/- 0.58; a quarter of the deals played differently). v36
  declares as v1 and buries by v35's two-way choice, played out by its
  own player.

**At benchmark size.** smart-v36 against smart-v35 through
`src/botMatch.ts` (the registered bots), 770 deals, the two seeds v35's
benchmark used (new to v36):

| pre-play | seed | v36 win | levels | points | v36 / v35 time |
| --- | --- | --- | --- | --- | --- |
| each team its own bot | 20260923 | **0.568 +/- 0.020** | **+0.164 +/- 0.035** | **+6.96 +/- 1.27** | 3.96 / 1.03 s a hand (3.8x) |
| each team its own bot | 20261114 | **0.566 +/- 0.020** | **+0.156 +/- 0.035** | **+6.52 +/- 1.28** | 5.41 / 1.41 s a hand (3.8x) |
| random | 20260923 | **0.551 +/- 0.016** | **+0.131 +/- 0.036** | **+5.29 +/- 1.47** | 6.09 / 1.38 s a hand (4.4x) |
| random | 20261114 | **0.550 +/- 0.016** | **+0.135 +/- 0.035** | **+5.22 +/- 1.47** | 10.02 / 2.24 s a hand (4.5x) |

v36 beats v35 on both seeds and in both modes, by more when each team
does its own pre-play (the way checkpoints are evaluated): about 0.567
win and +6.7 points a deal, against v35's 0.60 and +10 over v34. The
times are each bot's own decisions in the same processes (the nodes
differed between runs).

v36 costs about four times v35 a hand, about what v34 costs (v34's 4.1
to 4.5 s against v35's 1.2 to 1.3 at v35's benchmark). Records: `evals/2026-11-29/bench-v36-vs-v35-*.jsonl`, each with its
summary as `.txt`. `test/smart-v36.test.ts` checks it is registered but
not offered, legal on every move, and fair (re-dealing every card its
seat cannot see changes neither its move nor its rollout player's);
smart-v18 / v28 / v34 / v35 are unchanged (`fair-bots-unchanged`,
`smart-v35` tests). The development copy of v36 reproduced the recorded
arms deal for deal after its switches were removed (`rep1-3` in
`search-arms.txt`).

```bash
# from the repo root (Bouchet: research/scripts/v36dev/match.sbatch runs arms)
npx tsx research/src/botMatch.ts --a smart-v36 --b smart-v35 --deals 770 \
  --seed 20260923 --pre-play bot --procs 32 --out v36-v35.jsonl
npx tsx research/scripts/v36dev/match.ts --a '{"budget":12000,"maxWorlds":48}' \
  --b smart-v35 --deals 64 --out arm.jsonl     # a v36 with knobs changed
python research/scripts/v36dev/paired.py arm.jsonl other-arm.jsonl
# a checkpoint against it (from research/py)
python -m tractor.cluster eval --checkpoint CKPT --bots smart-v36 --out RECORDS.jsonl
```

## Next steps

1. **Longer training**, then evaluate against the real opponents. Budget
   matters: `smart-v18`/`v34` cost ~70 s/hand to play against (~50
   hands/hour/worker), so a 200-pair match is an ~8 worker-hour job.
   `smart-v13` at 12 s/hand is the affordable middle rung.
2. **Faster featurisation / GPU path**. `--device cuda` is wired but
   untested; featurisation would need to move onto the device with it.
3. **A population of 8** independently initialised agents, one per seat
   at two tables, reseated at intervals, in place of pure self-play.
   Learned pre-play (above) was the prerequisite.
4. **Bot adapter** so a trained checkpoint can fill a seat in the web app.
