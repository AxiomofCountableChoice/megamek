"""
Zero-Transition Prioritized Level Replay (PLR — Jiang et al., ICML 2021) for
Antithetic Paired-Mirror BattleTech Self-Play (`ARCHITECTURE.md §4.2`).

Design properties:
  - **Zero Transition Storage (~32 bytes / level):** Stores only deterministic `u64`
    `pair_seed` identifiers + scalar regret score + staleness counter. Replayed levels
    reproduce the exact board (including stitched 2-sheet pairs), exact Free-Form BV2
    rosters, and exact pilot skills while rolling fresh on-policy/1-lag IMPALA trajectories
    with fresh combat dice.
  - **Antithetic Pair-Averaged Positive Value Loss (PVL):** Averages
    `PVL_i = mean_t max(0, v_{i,t} - V_omega(g_{i,t}))` across both sides `(2k, 2k+1)`
    sharing the same `pair_seed`, canceling single-side luck and roster asymmetry.
  - **Rank-Based Score + Staleness Mixture:** Combines rank-prioritized score weights
    `P_S(l) ~ rank(score_l)^(-1 / score_temp)` with linear staleness
    `P_C(l) ~ (step - last_seen_l)` under `P = (1 - rho) P_S + rho P_C`, with a mandatory
    `1 - replay_prob` fresh-level stream (default `50%` fresh / `50%` replay).
  - **Exact JSON Persistence:** Serializes cleanly into `league_state.json` for seamless resume.
"""

from __future__ import annotations

import random
import threading
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


class PLRLevelStore:
    """Thread-safe zero-transition Prioritized Level Replay buffer keyed by `pair_seed`."""

    def __init__(
        self,
        capacity: int = 2048,
        replay_prob: float = 0.50,
        score_temp: float = 0.30,
        staleness_coef: float = 0.25,
        ewma_alpha: float = 0.50,
        min_fill: int = 64,
        seed: int = 2501,
    ) -> None:
        self.capacity = max(16, int(capacity))
        self.replay_prob = max(0.0, min(1.0, float(replay_prob)))
        self.score_temp = max(1e-3, float(score_temp))
        self.staleness_coef = max(0.0, min(1.0, float(staleness_coef)))
        self.ewma_alpha = max(1e-3, min(1.0, float(ewma_alpha)))
        self.min_fill = max(1, int(min_fill))
        self.seed = int(seed)

        self._lock = threading.Lock()
        self._rng = random.Random(self.seed)
        # pair_seed (int) -> {"score": float, "last_seen": int, "plays": int}
        self.levels: Dict[int, Dict[str, Any]] = {}
        self.total_draws: int = 0
        self.total_replays: int = 0
        self.step_counter: int = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self.levels)

    def _compute_distribution_locked(self, step: int) -> tuple[List[int], np.ndarray]:
        seeds = list(self.levels.keys())
        m = len(seeds)
        if m == 0:
            return [], np.zeros((0,), dtype=np.float64)

        scores = np.array([float(self.levels[s]["score"]) for s in seeds], dtype=np.float64)
        # Descending rank 1..M (1 = highest PVL); break ties deterministically by older last_seen
        last_seen = np.array([int(self.levels[s]["last_seen"]) for s in seeds], dtype=np.int64)
        order = np.lexsort((last_seen, -scores))
        ranks = np.empty(m, dtype=np.float64)
        ranks[order] = np.arange(1, m + 1, dtype=np.float64)

        w_score = np.power(ranks, -1.0 / self.score_temp)
        p_score = w_score / max(float(w_score.sum()), 1e-15)

        ages = np.maximum(0.0, float(step) - last_seen.astype(np.float64))
        age_sum = float(ages.sum())
        if age_sum > 0.0:
            p_stale = ages / age_sum
        else:
            p_stale = np.full(m, 1.0 / float(m), dtype=np.float64)

        probs = (1.0 - self.staleness_coef) * p_score + self.staleness_coef * p_stale
        probs = np.maximum(probs, 0.0)
        p_sum = float(probs.sum())
        if p_sum > 0.0:
            probs /= p_sum
        else:
            probs = np.full(m, 1.0 / float(m), dtype=np.float64)
        return seeds, probs

    def sample_pair_seed(self, step: Optional[int] = None) -> Optional[int]:
        """
        Return either `None` (draw fresh Free-Form/asymmetric setup) or a prioritized
        historical `pair_seed` from the replay store.
        """
        with self._lock:
            cur_step = self.step_counter if step is None else int(step)
            self.total_draws += 1
            if self.replay_prob <= 0.0 or len(self.levels) < self.min_fill:
                return None
            if self._rng.random() >= self.replay_prob:
                return None
            seeds, probs = self._compute_distribution_locked(cur_step)
            if not seeds:
                return None
            # Cumulative draw using self._rng for deterministic reproducibility
            u = self._rng.random()
            cdf = np.cumsum(probs)
            idx = int(np.searchsorted(cdf, u, side="right"))
            idx = min(max(idx, 0), len(seeds) - 1)
            picked = int(seeds[idx])
            self.levels[picked]["last_seen"] = cur_step
            self.total_replays += 1
            return picked

    def update_pair_scores(
        self,
        pair_seeds: Sequence[int],
        env_pvls: Sequence[float],
        step: Optional[int] = None,
    ) -> None:
        """
        Update level scores using antithetic pair-averaged Positive Value Loss (PVL).
        All entries sharing the same `pair_seed` (e.g. `(2k, 2k+1)` opposite sides) are
        averaged together before the EWMA score update so side imbalance cancels cleanly.
        """
        if not pair_seeds or not env_pvls:
            return
        grouped: Dict[int, List[float]] = {}
        for ps, pvl in zip(pair_seeds, env_pvls):
            ps_i = int(ps)
            if ps_i == 0:
                continue
            val = float(pvl)
            if not np.isfinite(val):
                continue
            grouped.setdefault(ps_i, []).append(max(0.0, val))

        if not grouped:
            return

        with self._lock:
            if step is None:
                self.step_counter += 1
                cur_step = self.step_counter
            else:
                cur_step = int(step)
                self.step_counter = max(self.step_counter, cur_step)

            for ps_i, vals in grouped.items():
                mean_pvl = float(sum(vals) / len(vals))
                entry = self.levels.get(ps_i)
                if entry is not None:
                    old_s = float(entry["score"])
                    entry["score"] = (1.0 - self.ewma_alpha) * old_s + self.ewma_alpha * mean_pvl
                    entry["last_seen"] = cur_step
                    entry["plays"] = int(entry["plays"]) + 1
                else:
                    if len(self.levels) >= self.capacity:
                        # Evict lowest-regret level (breaking ties by oldest last_seen)
                        evict_k = min(
                            self.levels.items(),
                            key=lambda kv: (float(kv[1]["score"]), int(kv[1]["last_seen"])),
                        )[0]
                        self.levels.pop(evict_k, None)
                    self.levels[ps_i] = {
                        "score": mean_pvl,
                        "last_seen": cur_step,
                        "plays": 1,
                    }

    def stats(self) -> Dict[str, float]:
        with self._lock:
            n = len(self.levels)
            if n > 0:
                scores = [float(v["score"]) for v in self.levels.values()]
                mean_pvl = float(sum(scores) / n)
                max_pvl = float(max(scores))
            else:
                mean_pvl = 0.0
                max_pvl = 0.0
            return {
                "plr_size": float(n),
                "plr_replay_frac": float(self.total_replays) / float(max(self.total_draws, 1)),
                "plr_mean_pvl": mean_pvl,
                "plr_max_pvl": max_pvl,
                "plr_total_draws": float(self.total_draws),
                "plr_total_replays": float(self.total_replays),
            }

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "capacity": self.capacity,
                "replay_prob": self.replay_prob,
                "score_temp": self.score_temp,
                "staleness_coef": self.staleness_coef,
                "ewma_alpha": self.ewma_alpha,
                "min_fill": self.min_fill,
                "seed": self.seed,
                "total_draws": self.total_draws,
                "total_replays": self.total_replays,
                "step_counter": self.step_counter,
                "levels": {
                    str(k): {
                        "score": round(float(v["score"]), 6),
                        "last_seen": int(v["last_seen"]),
                        "plays": int(v["plays"]),
                    }
                    for k, v in self.levels.items()
                },
            }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PLRLevelStore":
        store = cls(
            capacity=int(data.get("capacity", 2048)),
            replay_prob=float(data.get("replay_prob", 0.50)),
            score_temp=float(data.get("score_temp", 0.30)),
            staleness_coef=float(data.get("staleness_coef", 0.25)),
            ewma_alpha=float(data.get("ewma_alpha", 0.50)),
            min_fill=int(data.get("min_fill", 64)),
            seed=int(data.get("seed", 2501)),
        )
        store.total_draws = int(data.get("total_draws", 0))
        store.total_replays = int(data.get("total_replays", 0))
        store.step_counter = int(data.get("step_counter", 0))
        raw_levels = data.get("levels") or {}
        for k_str, v in raw_levels.items():
            try:
                k_int = int(k_str)
            except Exception:
                continue
            store.levels[k_int] = {
                "score": float(v.get("score", 0.0)),
                "last_seen": int(v.get("last_seen", 0)),
                "plays": int(v.get("plays", 1)),
            }
        return store
