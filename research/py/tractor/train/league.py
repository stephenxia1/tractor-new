"""Past checkpoints at the table (2026-11-25).

The clean lineage's steps 3000 to 6000 are equally strong at card play
(``scripts/head_to_head.py``), yet step 3000 and step 6000 choose a
different move on about a quarter of their decisions
(``scripts/move_agreement.py``): the policy kept moving without getting
better. Self-play then only ever meets its current self. This seats
frozen past checkpoints as the opposing team in a share of each round's
hands, so the learner also meets the strategies it moved away from --
the usual remedy when self-play drifts or cycles.

* ``frac`` of the hands, the first ones of the round, have a past
  checkpoint on one team: the opponents' seats are (1, 3) in even hands
  and (0, 2) in odd ones, and the checkpoints take the hands in turn.
* The learner plays every other seat, its partner included, and the
  update reads only its own rows (``PPOLearner.update(rows=...)``). Each
  seat's rows are valued by its own network's critic, and GAE groups by
  hand and seat, so the frozen seats' rows touch nothing of the
  learner's.
* Declarations and burials stay the learner's at every seat (the round's
  starts are made as before): this varies card play, where the plateau
  is.

The past checkpoints are the lineage's own, so the compute behind them
is already the lineage's (README, "in-run labels").
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..nn.model import ActorCritic, ModelConfig, load_model

__all__ = ["League"]


class League:
    def __init__(self, paths: list[str], frac: float, device: Any,
                 model_cfg: ModelConfig | None = None) -> None:
        if not paths:
            raise ValueError("a league needs at least one past checkpoint")
        if not 0.0 < float(frac) <= 1.0:
            raise ValueError("league frac is in (0, 1]")
        self.frac = float(frac)
        self.paths = list(paths)
        self.nets: list[ActorCritic] = []
        for path in self.paths:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            cfg = ModelConfig(**blob["model_config"])
            if model_cfg is not None and cfg.critic_kind != model_cfg.critic_kind:
                raise ValueError(f"{path}: a {cfg.critic_kind} critic beside a "
                                 f"{model_cfg.critic_kind} learner")
            net = ActorCritic(cfg)
            load_model(net, blob["model"])
            net = net.to(device).eval()
            for p in net.parameters():
                p.requires_grad_(False)
            self.nets.append(net)

    def seating(self, n_hands: int) -> np.ndarray:
        """int64[n_hands, 4]: 0 for the learner, k for past checkpoint k."""
        table = np.zeros((n_hands, 4), dtype=np.int64)
        league = int(round(self.frac * n_hands))
        for h in range(league):
            k = 1 + (h // 2) % len(self.nets)
            seats = (1, 3) if h % 2 == 0 else (0, 2)
            table[h, list(seats)] = k
        return table

    def learner_rows(self, buffer: Any, table: np.ndarray) -> np.ndarray:
        """The filled rows the learner played."""
        n = len(buffer)
        episode = np.asarray(buffer.episode[:n], dtype=np.int64)
        seat = np.asarray(buffer.seat[:n], dtype=np.int64)
        if n and int(episode.max()) >= len(table):
            raise ValueError("a row's hand is outside the round's seating")
        return np.nonzero(table[episode, seat] == 0)[0]

    def stats(self, buffer: Any, table: np.ndarray, rows: np.ndarray) -> dict[str, float]:
        """How the learner's seats did against the past: each learner seat's
        whole-hand reward (summed over its rows, gamma 1), averaged over the
        hands with a past checkpoint across the table. Against itself the
        same mean is zero by symmetry, so this one reads as an edge."""
        n = len(buffer)
        episode = np.asarray(buffer.episode[:n], dtype=np.int64)[rows]
        seat = np.asarray(buffer.seat[:n], dtype=np.int64)[rows]
        reward = np.asarray(buffer.reward[:n], dtype=np.float64)[rows]
        key = episode * 4 + seat
        keys, inverse = np.unique(key, return_inverse=True)
        total = np.zeros(len(keys))
        np.add.at(total, inverse, reward)
        past = (table[keys // 4] > 0).any(axis=1)
        out = {"league/learner_rows_frac": len(rows) / max(n, 1)}
        if past.any():
            out["league/reward_vs_past"] = float(total[past].mean())
        return out
