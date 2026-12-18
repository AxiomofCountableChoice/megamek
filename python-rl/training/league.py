"""
AlphaStar-Style 3-Role Nash Self-Play League & Empirical PayoffMatrix Solver
(`ARCHITECTURE.md §4.2`).

Roles (all trained via Pure 1-Pass Macro-Level IMPALA + Prefix Radon–Nikodym Entropy):
  1. `main`: 35% live mirror / 40% PFSP over all frozen snapshots (past main + graduated
     exploiters) / 25% PFSP over diverse Rust Princess anchors (`princess_varied`,
     `hard_tactical`).
  2. `main_exploiter`: adversarial red-team playing 80% live `main` + 20% recent `main`
     snapshots; freezes a permanent counter-strategy checkpoint into the League pool and
     resets to `exploiter_prior` once rolling WR > threshold (or after `max_exploiter_updates`).
  3. `league_exploiter`: systemic red-team playing 100% PFSP over the entire frozen pool +
     anchors; graduates & resets to break shared League blind spots.

Logs full longitudinal telemetry to `league_history.jsonl`, persists resumable `league_state.json`
+ frozen snapshot `.pt` checkpoints, and solves the exact symmetric zero-sum Empirical Nash
Equilibrium (`NashExploitability`) via Regret Matching+.
"""

from __future__ import annotations

import copy
import json
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.agent import MegaMekAgent
from training.backends import EpisodeOutcome, RustSimBackend
from training.common import (
    compute_annealed_weight,
    evaluate_vs_rust_bot,
    save_checkpoint_atomic,
)
from training.impala_engine import (
    AsyncActorPool,
    ImpalaActorWorker,
    ImpalaEngine,
    OpponentAssignment,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


# ---------------------------------------------------------------------------
# Exact Symmetric Zero-Sum Empirical Nash Solver (Regret Matching+)
# ---------------------------------------------------------------------------


def solve_symmetric_nash(
    payoff_matrix: np.ndarray,
    iterations: int = 4000,
) -> Tuple[np.ndarray, float]:
    """
    Solve the symmetric two-player zero-sum game with antisymmetric payoff matrix
    `M` (`M[i, j] = 2 * P(i beats j) - 1`, `M == -M.T`) via Regret Matching+ with
    linearly weighted strategy averaging.

    Returns:
      - `sigma`: `(K,)` probability vector over strategies approximating Nash Equilibrium.
      - `exploitability`: `max_j (M^T @ sigma)_j >= 0` (0.0 at exact Nash Equilibrium).
    """
    m = np.asarray(payoff_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Expected square payoff matrix, got {m.shape}")
    k = m.shape[0]
    if k == 0:
        return np.zeros((0,), dtype=np.float64), 0.0
    if k == 1:
        return np.ones((1,), dtype=np.float64), 0.0

    # Enforce exact skew-symmetry for numerical cleanliness
    m_skew = 0.5 * (m - m.T)
    regrets = np.zeros(k, dtype=np.float64)
    sigma = np.full(k, 1.0 / k, dtype=np.float64)
    sigma_sum = np.zeros(k, dtype=np.float64)
    weight_sum = 0.0

    for it in range(1, iterations + 1):
        # Immediate payoff of each pure action against current sigma
        u = m_skew @ sigma
        v = float(np.dot(sigma, u))
        regrets = np.maximum(0.0, regrets + (u - v))
        r_tot = float(regrets.sum())
        if r_tot > 1e-15:
            sigma = regrets / r_tot
        else:
            sigma = np.full(k, 1.0 / k, dtype=np.float64)
        w = float(it)
        sigma_sum += w * sigma
        weight_sum += w

    nash = sigma_sum / max(weight_sum, 1.0)
    nash = np.maximum(0.0, nash)
    nash /= max(float(nash.sum()), 1e-15)
    # Best-response exploitability against `nash`: max_j E_{i~nash}[M[j, i]] = max_j (M @ nash)_j
    exploitability = float(max(0.0, np.max(m_skew @ nash)))
    return nash, exploitability


# ---------------------------------------------------------------------------
# League Member & Persistent Empirical PayoffMatrix
# ---------------------------------------------------------------------------


@dataclass
class LeagueMember:
    name: str
    kind: str = "main_snap"  # "anchor" | "main_snap" | "main_exploiter_snap" | "league_exploiter_snap"
    elo: float = 1200.0
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    is_rust_bot: bool = False
    bot_profile: str = "princess_varied"
    games: int = 0
    created_update: int = 0
    nash_weight: float = 0.0
    checkpoint_path: Optional[str] = None


class PayoffMatrix:
    """
    Tracks pairwise `(wins, losses, draws)` across all active roles, frozen League snapshots,
    and Rust Princess anchors, computing PFSP weights, Elo ratings, and exact Empirical Nash
    Equilibrium / `NashExploitability` diagnostics.
    """

    def __init__(self, k_factor: float = 24.0) -> None:
        self.k_factor = float(k_factor)
        # records[a][b] = [wins_a, losses_a, draws]
        self.records: Dict[str, Dict[str, List[int]]] = {}
        self.elos: Dict[str, float] = {
            "main": 1200.0,
            "main_exploiter": 1200.0,
            "league_exploiter": 1200.0,
        }
        self._fixed_elo_names: set[str] = set()

    def register_entity(self, name: str, initial_elo: float = 1200.0, fixed_elo: bool = False) -> None:
        self.records.setdefault(name, {})
        if name not in self.elos:
            self.elos[name] = float(initial_elo)
        if fixed_elo:
            self._fixed_elo_names.add(name)

    def record_outcome(self, player_a: str, player_b: str, score_a: float) -> None:
        """Record one match result (`score_a` in `{1.0, 0.5, 0.0}`) symmetrically."""
        self.register_entity(player_a)
        self.register_entity(player_b)
        rec_ab = self.records[player_a].setdefault(player_b, [0, 0, 0])
        rec_ba = self.records[player_b].setdefault(player_a, [0, 0, 0])
        if score_a > 0.75:
            rec_ab[0] += 1
            rec_ba[1] += 1
        elif score_a < 0.25:
            rec_ab[1] += 1
            rec_ba[0] += 1
        else:
            rec_ab[2] += 1
            rec_ba[2] += 1

        if player_a != player_b:
            ea = self.elos[player_a]
            eb = self.elos[player_b]
            expected_a = 1.0 / (1.0 + 10.0 ** ((eb - ea) / 400.0))
            delta = self.k_factor * (score_a - expected_a)
            if player_a not in self._fixed_elo_names:
                self.elos[player_a] = ea + delta
            if player_b not in self._fixed_elo_names:
                self.elos[player_b] = eb - delta

    def games_between(self, player_a: str, player_b: str) -> int:
        rec = self.records.get(player_a, {}).get(player_b)
        return int(rec[0] + rec[1] + rec[2]) if rec is not None else 0

    def win_prob(self, player_a: str, player_b: str) -> float:
        """Laplace-smoothed win rate `P(player_a beats player_b) in (0, 1)`."""
        if player_a == player_b:
            return 0.5
        rec = self.records.get(player_a, {}).get(player_b)
        if rec is None:
            return 0.5
        w, l, d = rec
        n = w + l + d
        if n <= 0:
            return 0.5
        return float(w + 0.5 * d + 0.5) / float(n + 1.0)

    def pfsp_weights(
        self,
        player_id: str,
        candidate_names: Sequence[str],
        p_exp: float = 2.0,
        min_weight: float = 0.10,
    ) -> List[float]:
        """Prioritized Fictitious Self-Play weights `f(p) = (1 - p)^p_exp + min_weight`."""
        weights: List[float] = []
        for opp in candidate_names:
            p = self.win_prob(player_id, opp)
            weights.append(max(min_weight, (1.0 - p) ** p_exp + min_weight))
        return weights

    def sample_pfsp(
        self,
        player_id: str,
        candidates: Sequence[LeagueMember],
        rng: random.Random,
        p_exp: float = 2.0,
        min_weight: float = 0.10,
    ) -> LeagueMember:
        if len(candidates) == 1:
            return candidates[0]
        w = self.pfsp_weights(player_id, [c.name for c in candidates], p_exp=p_exp, min_weight=min_weight)
        return rng.choices(list(candidates), weights=w, k=1)[0]

    def compute_pool_nash(
        self,
        entity_names: Sequence[str],
        iterations: int = 4000,
    ) -> Tuple[Dict[str, float], float]:
        names = list(entity_names)
        k = len(names)
        if k == 0:
            return {}, 0.0
        mat = np.zeros((k, k), dtype=np.float64)
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                if i == j:
                    continue
                mat[i, j] = 2.0 * self.win_prob(ni, nj) - 1.0
        sigma, expl = solve_symmetric_nash(mat, iterations=iterations)
        return {names[i]: float(sigma[i]) for i in range(k)}, expl

    def main_exploitability(
        self,
        main_id: str,
        opponent_names: Sequence[str],
        min_games: int = 4,
    ) -> Tuple[float, str]:
        """
        Worst-case win-rate deficit of `main_id` against all evaluated opponents:
          `max_j (0.5 - P(main_id, j))` (<= 0.0 means >= 50% against every opponent in pool).
        Returns `(exploitability, hardest_opponent_name)`.
        """
        worst_deficit = -0.5
        hardest_opp = "none"
        any_eval = False
        for opp in opponent_names:
            if opp == main_id:
                continue
            if self.games_between(main_id, opp) < min_games:
                continue
            any_eval = True
            deficit = 0.5 - self.win_prob(main_id, opp)
            if deficit > worst_deficit:
                worst_deficit = deficit
                hardest_opp = opp
        if not any_eval:
            return 0.0, "none"
        return float(worst_deficit), hardest_opp

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k_factor": self.k_factor,
            "records": self.records,
            "elos": self.elos,
            "fixed_elo_names": sorted(self._fixed_elo_names),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PayoffMatrix":
        pm = cls(k_factor=float(data.get("k_factor", 24.0)))
        pm.records = {
            str(a): {str(b): [int(v) for v in cnts] for b, cnts in inner.items()}
            for a, inner in (data.get("records") or {}).items()
        }
        pm.elos = {str(k): float(v) for k, v in (data.get("elos") or {}).items()}
        pm._fixed_elo_names = set(data.get("fixed_elo_names") or [])
        return pm


# ---------------------------------------------------------------------------
# EloLeague (Preserved Back-Compatible Lightweight Wrapper Over PayoffMatrix)
# ---------------------------------------------------------------------------


class EloLeague:
    """Elo + PayoffMatrix tracked League maintaining frozen historical snapshots + Rust bot anchors."""

    def __init__(
        self,
        k_factor: float = 24.0,
        bot_profile: str = "princess_varied",
        include_legacy_anchor: bool = False,
        include_hard_tactical_anchor: bool = True,
        max_snapshots: int = 24,
    ) -> None:
        self.k_factor = float(k_factor)
        self.max_snapshots = max(4, int(max_snapshots))
        self.payoff = PayoffMatrix(k_factor=k_factor)
        self.members: List[LeagueMember] = []

        self._add_anchor(f"rust_{bot_profile}_bot", bot_profile, initial_elo=1200.0)
        if include_hard_tactical_anchor and bot_profile != "hard_tactical":
            self._add_anchor("rust_hard_tactical_bot", "hard_tactical", initial_elo=1220.0)
        if include_legacy_anchor and bot_profile != "legacy":
            self._add_anchor("rust_legacy_bot", "legacy", initial_elo=1170.0)

    def _add_anchor(self, name: str, bot_profile: str, initial_elo: float = 1200.0) -> None:
        self.members.append(
            LeagueMember(
                name=name,
                kind="anchor",
                elo=initial_elo,
                is_rust_bot=True,
                bot_profile=bot_profile,
            )
        )
        self.payoff.register_entity(name, initial_elo=initial_elo, fixed_elo=True)

    @property
    def main_elo(self) -> float:
        return self.payoff.elos.get("main", 1200.0)

    @main_elo.setter
    def main_elo(self, val: float) -> None:
        self.payoff.elos["main"] = float(val)

    def anchors(self) -> List[LeagueMember]:
        return [m for m in self.members if m.is_rust_bot]

    def snapshots(self, kinds: Optional[Sequence[str]] = None) -> List[LeagueMember]:
        if kinds is None:
            return [m for m in self.members if not m.is_rust_bot]
        kset = set(kinds)
        return [m for m in self.members if not m.is_rust_bot and m.kind in kset]

    def add_snapshot(
        self,
        name: str,
        agent: MegaMekAgent,
        kind: str = "main_snap",
        created_update: int = 0,
        snapshot_dir: Optional[Path] = None,
    ) -> LeagueMember:
        sd = {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
        init_elo = self.payoff.elos.get(
            "main" if kind == "main_snap" else kind.replace("_snap", ""),
            self.main_elo,
        )
        ckpt_path_str: Optional[str] = None
        if snapshot_dir is not None:
            ckpt_path = snapshot_dir / f"{name}.pt"
            save_checkpoint_atomic(
                ckpt_path,
                agent,
                optimizer=None,
                meta={"name": name, "kind": kind, "created_update": created_update, "elo": init_elo},
            )
            ckpt_path_str = str(ckpt_path)

        member = LeagueMember(
            name=name,
            kind=kind,
            elo=init_elo,
            state_dict=sd,
            is_rust_bot=False,
            created_update=created_update,
            checkpoint_path=ckpt_path_str,
        )
        self.members.append(member)
        self.payoff.register_entity(name, initial_elo=init_elo, fixed_elo=False)
        self._prune_snapshots()
        return member

    def _prune_snapshots(self) -> None:
        """
        Keep up to `max_snapshots` frozen checkpoints in CPU RAM: always preserve the newest 4
        snapshots and highest-Nash-weight / hardest opponents against `main`.
        """
        snaps = [m for m in self.members if not m.is_rust_bot]
        if len(snaps) <= self.max_snapshots:
            return
        pool_names = ["main"] + [m.name for m in self.members]
        nash_w, _ = self.payoff.compute_pool_nash(pool_names, iterations=1500)
        for m in self.members:
            m.nash_weight = nash_w.get(m.name, 0.0)

        # Protect the 4 most recent snapshots; among older ones drop easiest / lowest Nash weight
        protected_names = {m.name for m in snaps[-4:]}
        removable = [m for m in snaps if m.name not in protected_names]
        while len(snaps) > self.max_snapshots and removable:
            removable.sort(
                key=lambda m: (
                    m.nash_weight,
                    1.0 - self.payoff.win_prob("main", m.name),
                    m.created_update,
                )
            )
            drop_m = removable.pop(0)
            self.members = [m for m in self.members if m.name != drop_m.name]
            snaps = [m for m in self.members if not m.is_rust_bot]

    def sample_opponent(
        self,
        rng: random.Random,
        anchor_prob: float = 0.0,
        player_id: str = "main",
    ) -> LeagueMember:
        anc = self.anchors()
        snaps = self.snapshots()
        pool = self.members
        if anchor_prob > 0.0 and anc and snaps:
            pool = anc if rng.random() < anchor_prob else snaps
        return self.payoff.sample_pfsp(player_id, pool, rng, p_exp=2.0, min_weight=0.10)

    def record_result(self, opp: LeagueMember, main_score: float, player_id: str = "main") -> None:
        self.payoff.record_outcome(player_id, opp.name, main_score)
        opp.elo = self.payoff.elos.get(opp.name, opp.elo)
        opp.games += 1


# ---------------------------------------------------------------------------
# 3-Role AlphaStar Nash Self-Play League Coordinator
# ---------------------------------------------------------------------------


@dataclass
class _RoleTracker:
    role: str
    engine: ImpalaEngine
    backend: RustSimBackend
    worker: ImpalaActorWorker
    pool: Optional[AsyncActorPool] = None
    updates_done: int = 0
    gen_idx: int = 1
    gen_updates: int = 0
    gen_start_main_upd: int = 0
    rolling_scores: Deque[float] = field(default_factory=lambda: deque(maxlen=48))
    peak_rolling_wr: float = 0.0


class NashLeagueCoordinator:
    """
    Orchestrates the AlphaStar-style 3-Role Nash Self-Play League (`main`, `main_exploiter`,
    `league_exploiter`) over the unified Sync/Async `ImpalaEngine`:
      - Each active role owns an independent `ImpalaEngine` (`policy_version` isolated so
        other roles' updates never inflate lag!) and a GIL-free `RustSimBackend(mode="two_player")`.
      - When `max_lag >= 1`, each role runs a dedicated background `AsyncActorPool` overlapping
        CPU simulation with round-robin single-GPU learner steps (`2 Main : 1 MainExp : 1 LeagueExp`).
      - Persists frozen snapshots (`snapshots/*.pt`), resumable `league_state.json`, and
        longitudinal `league_history.jsonl` for empirical threshold tuning.
    """

    def __init__(
        self,
        main_agent: MegaMekAgent,
        board_paths: Sequence[str],
        mech_paths: Sequence[str],
        device: torch.device,
        roles: Sequence[str] = ("main", "main_exploiter", "league_exploiter"),
        role_weights: Optional[Dict[str, int]] = None,
        exploiter_prior_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        team_size: int = 4,
        team_sizes: Optional[Sequence[int]] = None,
        num_envs: int = 48,
        unroll_length: int = 32,
        envs_per_step: int = 8,
        microbatch_size: int = 128,
        accum_chunks: bool = True,
        max_lag: int = 1,
        lr: float = 3.0e-5,
        exploiter_lr: Optional[float] = None,
        gamma: float = 0.996,
        trace_lambda: float = 0.95,
        entropy_coef: float = 0.0003,
        entropy_coef_final: Optional[float] = None,
        critic_coef: float = 1.0,
        normalize_adv: bool = True,
        bv_weight_init: float = 0.0,
        bv_weight_final: float = 0.0,
        kill_weight_init: float = 0.0,
        kill_weight_final: float = 0.0,
        psi_prob: float = 0.25,
        bot_profile: str = "princess_varied",
        include_legacy_anchor: bool = False,
        anchor_prob: float = 0.25,
        mirror_prob: float = 0.35,
        snapshot_every: int = 12,
        min_exploiter_updates: int = 20,
        max_exploiter_updates: int = 60,
        main_exploiter_win_threshold: float = 0.60,
        league_exploiter_win_threshold: float = 0.65,
        max_snapshots: int = 24,
        league_dir: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        resume_opt_state: Optional[Dict[str, Any]] = None,
        const_lr: bool = False,
        log_dir: Optional[Path] = None,
        seed: int = 42,
        max_rounds: int = 30,
    ) -> None:
        self.board_paths = list(board_paths)
        self.mech_paths = list(mech_paths)
        self.device = device
        self.roles = tuple(roles)
        if "main" not in self.roles:
            raise ValueError("NashLeagueCoordinator requires 'main' in roles")
        self.role_weights = dict(
            role_weights
            if role_weights is not None
            else {"main": 2, "main_exploiter": 1, "league_exploiter": 1}
        )
        self.team_size = int(team_size)
        self.team_sizes = list(team_sizes) if team_sizes else None
        self.num_envs = int(num_envs)
        self.unroll_length = int(unroll_length)
        self.max_lag = int(max_lag)
        self.lr = float(lr)
        self.exploiter_lr = float(exploiter_lr if exploiter_lr is not None else max(lr * 1.5, 4.5e-5))
        self.entropy_coef = float(entropy_coef)
        self.entropy_coef_final = (
            float(entropy_coef) if entropy_coef_final is None else float(entropy_coef_final)
        )
        self.bv_weight_init = float(bv_weight_init)
        self.bv_weight_final = float(bv_weight_final)
        self.kill_weight_init = float(kill_weight_init)
        self.kill_weight_final = float(kill_weight_final)
        self.bot_profile = bot_profile
        self.anchor_prob = float(anchor_prob)
        self.mirror_prob = float(mirror_prob)
        self.snapshot_every = max(1, int(snapshot_every))
        self.min_exploiter_updates = max(1, int(min_exploiter_updates))
        self.max_exploiter_updates = max(self.min_exploiter_updates, int(max_exploiter_updates))
        self.main_exploiter_win_threshold = float(main_exploiter_win_threshold)
        self.league_exploiter_win_threshold = float(league_exploiter_win_threshold)
        self.checkpoint_path = checkpoint_path
        self.const_lr = bool(const_lr)
        self.seed = int(seed)
        self.max_rounds = int(max_rounds)

        self.league_dir = league_dir
        self.snapshot_dir: Optional[Path] = None
        self.history_jsonl: Optional[Path] = None
        if self.league_dir is not None:
            self.league_dir.mkdir(parents=True, exist_ok=True)
            self.snapshot_dir = self.league_dir / "snapshots"
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            self.history_jsonl = self.league_dir / "league_history.jsonl"

        self.writer = SummaryWriter(log_dir=str(log_dir)) if (log_dir and SummaryWriter) else None
        self._league_lock = threading.Lock()
        self._shared_infer_lock = threading.Lock()
        self._shaping_lock = threading.Lock()
        self._cur_shaping = (self.bv_weight_init, self.kill_weight_init)
        self.rng = random.Random(seed)

        # Exploiter reset prior (CPU RAM copy of clean Stage 1 / initial Main weights)
        if exploiter_prior_state_dict is not None:
            self.exploiter_prior_sd = {k: v.detach().cpu().clone() for k, v in exploiter_prior_state_dict.items()}
        else:
            self.exploiter_prior_sd = {k: v.detach().cpu().clone() for k, v in main_agent.state_dict().items()}

        self.league = EloLeague(
            k_factor=24.0,
            bot_profile=bot_profile,
            include_legacy_anchor=include_legacy_anchor,
            include_hard_tactical_anchor=True,
            max_snapshots=max_snapshots,
        )

        # Optional resume of existing league_state.json + snapshots
        self._main_snap_counter = 0
        self._resumed_role_meta: Dict[str, Dict[str, Any]] = {}
        if self.league_dir is not None and (self.league_dir / "league_state.json").is_file():
            self._load_league_state()

        # Seed initial Main snapshot if pool has no snapshots yet
        if not self.league.snapshots():
            self.league.add_snapshot(
                "main_snap_000",
                main_agent,
                kind="main_snap",
                created_update=0,
                snapshot_dir=self.snapshot_dir,
            )

        # Construct per-role ImpalaEngine + RustSimBackend + ImpalaActorWorker
        self.trackers: Dict[str, _RoleTracker] = {}
        for r_idx, role in enumerate(self.roles):
            rmeta = self._resumed_role_meta.get(role) or {}
            if role == "main":
                r_agent = main_agent
                r_lr = self.lr
                r_opt = resume_opt_state
            else:
                r_agent = copy.deepcopy(main_agent).to(device)
                active_ckpt = (
                    self.league_dir / f"active_{role}.pt"
                    if self.league_dir is not None
                    else None
                )
                if active_ckpt is not None and active_ckpt.is_file():
                    ck = torch.load(active_ckpt, map_location=device, weights_only=False)
                    r_agent.load_state_dict(ck["model_state_dict"])
                    r_opt = ck.get("optimizer_state_dict")
                    print(
                        f"[NashLeague] Resumed active {role} (gen={rmeta.get('gen_idx', 1)}, "
                        f"gen_upd={rmeta.get('gen_updates', 0)}) from {active_ckpt}",
                        flush=True,
                    )
                else:
                    r_agent.load_state_dict({k: v.to(device) for k, v in self.exploiter_prior_sd.items()})
                    r_opt = None
                r_lr = self.exploiter_lr

            engine = ImpalaEngine(
                agent=r_agent,
                device=device,
                lr=r_lr,
                max_lag=self.max_lag,
                gamma=gamma,
                trace_lambda=trace_lambda,
                entropy_coef=self.entropy_coef,
                critic_coef=critic_coef,
                normalize_adv=normalize_adv,
                envs_per_step=envs_per_step,
                microbatch_size=microbatch_size,
                accum_chunks=accum_chunks,
                resume_opt_state=r_opt,
                shared_infer_lock=self._shared_infer_lock,
                role_name=role,
                seed=self.seed + r_idx * 101,
            )
            engine.total_env_steps = int(rmeta.get("total_env_steps", 0))
            backend = RustSimBackend(
                num_envs=self.num_envs,
                board_paths=self.board_paths,
                mech_paths=self.mech_paths,
                team_size=self.team_size,
                team_sizes=self.team_sizes,
                mode="two_player",
                bot_profile=self.bot_profile,
                bv_weight=self.bv_weight_init,
                kill_weight=self.kill_weight_init,
                psi_prob=psi_prob,
                psi_max_pool=64,
                seed=self.seed + 1000 + r_idx * 313,
                max_rounds=self.max_rounds,
            )
            worker = ImpalaActorWorker(
                worker_id=r_idx,
                role_name=role,
                backend=backend,
                replica=engine.replica,
                unroll_length=self.unroll_length,
                rollout_temperature=1.0,
                two_player=True,
                opponent_selector=self._make_opponent_selector(role),
                shaping_provider=self._get_shaping_weights,
                opp_agent_template=main_agent,
                device=device,
            )
            self.trackers[role] = _RoleTracker(
                role=role,
                engine=engine,
                backend=backend,
                worker=worker,
                updates_done=int(rmeta.get("updates_done", 0)),
                gen_idx=int(rmeta.get("gen_idx", 1)),
                gen_updates=int(rmeta.get("gen_updates", 0)),
                rolling_scores=deque((float(x) for x in (rmeta.get("rolling_scores") or [])), maxlen=48),
                peak_rolling_wr=float(rmeta.get("peak_rolling_wr", 0.0)),
            )

    def _get_shaping_weights(self) -> Tuple[float, float]:
        with self._shaping_lock:
            return self._cur_shaping

    def _set_shaping_weights(self, bv_w: float, kill_w: float) -> None:
        with self._shaping_lock:
            self._cur_shaping = (float(bv_w), float(kill_w))

    def _make_opponent_selector(self, role: str):
        local_rng = random.Random(self.seed + hash(role) % 10000)

        def _select() -> OpponentAssignment:
            with self._league_lock:
                anchors = self.league.anchors()
                all_snaps = self.league.snapshots()
                main_snaps = self.league.snapshots(["main_snap"])
                main_replica = self.trackers["main"].engine.replica

                if role == "main":
                    u = local_rng.random()
                    # 35% live mirror, 25% PFSP anchors, 40% PFSP all snapshots (past main + exploiters)
                    if u < self.mirror_prob:
                        return OpponentAssignment(name="main_live", live_replica=main_replica)
                    if u < self.mirror_prob + self.anchor_prob and anchors:
                        m = self.league.payoff.sample_pfsp("main", anchors, local_rng)
                        return OpponentAssignment(name=m.name, is_rust_bot=True, bot_profile=m.bot_profile)
                    if all_snaps:
                        m = self.league.payoff.sample_pfsp("main", all_snaps, local_rng)
                        return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)
                    return OpponentAssignment(name="main_live", live_replica=main_replica)

                if role == "main_exploiter":
                    # 80% strictly vs current live Main, 20% PFSP vs recent Main snapshots
                    if local_rng.random() < 0.80 or not main_snaps:
                        return OpponentAssignment(name="main", live_replica=main_replica)
                    recent_main = main_snaps[-6:]
                    m = self.league.payoff.sample_pfsp("main_exploiter", recent_main, local_rng)
                    return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)

                # league_exploiter: 100% PFSP over all frozen snapshots + bot anchors
                pool = all_snaps + anchors
                if not pool:
                    return OpponentAssignment(name="main", live_replica=main_replica)
                m = self.league.payoff.sample_pfsp("league_exploiter", pool, local_rng)
                if m.is_rust_bot:
                    return OpponentAssignment(name=m.name, is_rust_bot=True, bot_profile=m.bot_profile)
                return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)

        return _select

    def _append_history_event(self, event: Dict[str, Any]) -> None:
        if self.history_jsonl is None:
            return
        with open(self.history_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def save_league_state(self) -> None:
        if self.league_dir is None:
            return
        with self._league_lock:
            state = {
                "main_snap_counter": self._main_snap_counter,
                "payoff": self.league.payoff.to_dict(),
                "roles": {
                    r: {
                        "updates_done": tr.updates_done,
                        "total_env_steps": tr.engine.total_env_steps,
                        "gen_idx": tr.gen_idx,
                        "gen_updates": tr.gen_updates,
                        "peak_rolling_wr": tr.peak_rolling_wr,
                        "rolling_scores": list(tr.rolling_scores),
                    }
                    for r, tr in self.trackers.items()
                },
                "members": [
                    {
                        "name": m.name,
                        "kind": m.kind,
                        "elo": m.elo,
                        "is_rust_bot": m.is_rust_bot,
                        "bot_profile": m.bot_profile,
                        "games": m.games,
                        "created_update": m.created_update,
                        "nash_weight": m.nash_weight,
                        "checkpoint_path": m.checkpoint_path,
                    }
                    for m in self.league.members
                ],
            }
        tmp = self.league_dir / "league_state.json.tmp"
        dst = self.league_dir / "league_state.json"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(dst)
        # Persist active in-progress Exploiter weights + optimizer state across chunks
        for r, tr in self.trackers.items():
            if r != "main":
                save_checkpoint_atomic(
                    self.league_dir / f"active_{r}.pt",
                    tr.engine.learner_agent,
                    tr.engine.optimizer,
                    meta={"role": r, "gen_idx": tr.gen_idx, "gen_updates": tr.gen_updates},
                )

    def _load_league_state(self) -> None:
        assert self.league_dir is not None
        path = self.league_dir / "league_state.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self._main_snap_counter = int(data.get("main_snap_counter", 0))
        self._resumed_role_meta = dict(data.get("roles") or {})
        self.league.payoff = PayoffMatrix.from_dict(data.get("payoff") or {})

        loaded_members: List[LeagueMember] = []
        for md in data.get("members") or []:
            if md.get("is_rust_bot"):
                loaded_members.append(
                    LeagueMember(
                        name=str(md["name"]),
                        kind=str(md.get("kind", "anchor")),
                        elo=float(md.get("elo", 1200.0)),
                        is_rust_bot=True,
                        bot_profile=str(md.get("bot_profile", self.bot_profile)),
                        games=int(md.get("games", 0)),
                        nash_weight=float(md.get("nash_weight", 0.0)),
                    )
                )
            else:
                cp = md.get("checkpoint_path")
                if cp and Path(cp).is_file():
                    ckpt = torch.load(cp, map_location="cpu", weights_only=False)
                    sd = ckpt["model_state_dict"]
                    loaded_members.append(
                        LeagueMember(
                            name=str(md["name"]),
                            kind=str(md.get("kind", "main_snap")),
                            elo=float(md.get("elo", 1200.0)),
                            state_dict=sd,
                            is_rust_bot=False,
                            games=int(md.get("games", 0)),
                            created_update=int(md.get("created_update", 0)),
                            nash_weight=float(md.get("nash_weight", 0.0)),
                            checkpoint_path=str(cp),
                        )
                    )
        if loaded_members:
            self.league.members = loaded_members
            print(
                f"[NashLeague] Resumed {len(self.league.members)} pool members from {path} "
                f"(MainElo={self.league.main_elo:.1f})",
                flush=True,
            )

    def _record_chunk_outcomes(self, role: str, outcomes: Sequence[EpisodeOutcome]) -> None:
        if not outcomes:
            return
        tr = self.trackers[role]
        with self._league_lock:
            member_by_name = {m.name: m for m in self.league.members}
            for oc in outcomes:
                score = 1.0 if oc.won is True else (0.5 if oc.won is None else 0.0)
                opp_name = "main" if oc.opponent_name == "main_live" else oc.opponent_name
                if opp_name in member_by_name:
                    self.league.record_result(member_by_name[opp_name], score, player_id=role)
                else:
                    self.league.payoff.record_outcome(role, opp_name, score)
                # Track rolling win rate for Exploiter graduation trigger
                if role == "main_exploiter":
                    if opp_name == "main" or opp_name.startswith("main_snap"):
                        tr.rolling_scores.append(score)
                elif role == "league_exploiter":
                    tr.rolling_scores.append(score)

    def _maybe_graduate_exploiter(self, role: str, main_upd: int, t_start: float) -> Optional[Dict[str, Any]]:
        if role == "main":
            return None
        tr = self.trackers[role]
        if tr.gen_updates < self.min_exploiter_updates:
            return None

        rolling_wr = float(sum(tr.rolling_scores) / max(len(tr.rolling_scores), 1)) if tr.rolling_scores else 0.0
        tr.peak_rolling_wr = max(tr.peak_rolling_wr, rolling_wr)
        thresh = (
            self.main_exploiter_win_threshold
            if role == "main_exploiter"
            else self.league_exploiter_win_threshold
        )

        trigger: Optional[str] = None
        if len(tr.rolling_scores) >= 16 and rolling_wr >= thresh:
            trigger = "threshold"
        elif tr.gen_updates >= self.max_exploiter_updates:
            trigger = "max_updates"
        if trigger is None:
            return None

        snap_name = f"{role}_gen{tr.gen_idx:02d}"
        snap_kind = f"{role}_snap"
        with self._league_lock:
            self.league.add_snapshot(
                snap_name,
                tr.engine.learner_agent,
                kind=snap_kind,
                created_update=main_upd,
                snapshot_dir=self.snapshot_dir,
            )
            pool_names = ["main"] + [m.name for m in self.league.members]
            nash_w, _ = self.league.payoff.compute_pool_nash(pool_names, iterations=2000)
            expl, hardest = self.league.payoff.main_exploitability("main", [m.name for m in self.league.members])

        event = {
            "event": "exploiter_graduation",
            "role": role,
            "generation": tr.gen_idx,
            "snapshot_name": snap_name,
            "trigger": trigger,
            "main_update": main_upd,
            "exploiter_updates": tr.gen_updates,
            "rolling_wr": round(rolling_wr, 4),
            "peak_rolling_wr": round(tr.peak_rolling_wr, 4),
            "threshold": thresh,
            "pool_size": len(self.league.members),
            "main_elo": round(self.league.main_elo, 1),
            "nash_exploitability": round(expl, 4),
            "hardest_opponent": hardest,
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        }
        self._append_history_event(event)
        print(
            f"  *** [{role.upper()} GRADUATED -> {snap_name}] trigger={trigger} "
            f"upd={tr.gen_updates} rollWR={rolling_wr:.1%} (peak={tr.peak_rolling_wr:.1%}) | "
            f"pool={len(self.league.members)} MainElo={self.league.main_elo:.1f} ***",
            flush=True,
        )

        # Reset Exploiter back to clean prior with fresh AdamW + seed
        tr.gen_idx += 1
        tr.gen_updates = 0
        tr.gen_start_main_upd = main_upd
        tr.rolling_scores.clear()
        tr.peak_rolling_wr = 0.0
        tr.engine.reset_weights(
            self.exploiter_prior_sd,
            lr=self.exploiter_lr,
            new_seed=self.seed + tr.gen_idx * 997,
        )
        return event

    def run(
        self,
        total_main_updates: int = 120,
        critic_warmup_updates: int = 0,
        eval_every: int = 20,
        eval_matches: int = 64,
        eval_zero_shot_4v4: bool = False,
        eval_5v5: bool = False,
    ) -> Dict[str, Any]:
        """
        Run `total_main_updates` updates of the `main` agent (with interleaving Exploiter
        updates according to `role_weights`), returning complete League metrics & history.
        """
        t_start = time.perf_counter()
        main_tr = self.trackers["main"]
        initial_steps_all = sum(t.engine.total_env_steps for t in self.trackers.values())

        # Build smoothly interleaved round-robin schedule (e.g. [main, main_exploiter, main, league_exploiter])
        # so every role's async actor thread overlaps with other roles' GPU backward passes.
        rem_w = {role: max(1, int(self.role_weights.get(role, 1))) for role in self.roles}
        total_w = sum(rem_w.values())
        cycle: List[str] = []
        acc = {role: 0 for role in self.roles}
        for _ in range(total_w):
            for role in self.roles:
                acc[role] += rem_w[role]
            pick = max(self.roles, key=lambda r: acc[r])
            cycle.append(pick)
            acc[pick] -= total_w

        # Cosine LR scheduler for Main (unless --const-lr)
        if self.const_lr:
            main_sched = torch.optim.lr_scheduler.LambdaLR(main_tr.engine.optimizer, lr_lambda=lambda _e: 1.0)
        else:
            main_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                main_tr.engine.optimizer,
                T_max=max(1, total_main_updates),
                eta_min=self.lr * 0.25,
            )

        # Start async actor pools if max_lag >= 1
        if self.max_lag >= 1:
            for tr in self.trackers.values():
                tr.pool = AsyncActorPool([tr.worker], max_lag=self.max_lag)
                tr.pool.start()

        best_win_rate = -1.0
        history: List[Dict[str, Any]] = []
        graduations: List[Dict[str, Any]] = []
        main_upd = 0
        cycle_idx = 0

        try:
            while main_upd < total_main_updates:
                role = cycle[cycle_idx % len(cycle)]
                cycle_idx += 1
                tr = self.trackers[role]

                # Anneal shaping + Prefix-RN entropy smoothly with Main progress
                decay_u = max(1, total_main_updates - 1)
                cur_bv = compute_annealed_weight(main_upd, self.bv_weight_init, self.bv_weight_final, 0, decay_u, "linear")
                cur_kill = compute_annealed_weight(main_upd, self.kill_weight_init, self.kill_weight_final, 0, decay_u, "linear")
                cur_ent = compute_annealed_weight(main_upd, self.entropy_coef, self.entropy_coef_final, 0, decay_u, "cosine")
                self._set_shaping_weights(cur_bv, cur_kill)

                # Pull next non-stale RolloutChunk for `role`
                while True:
                    chunk = tr.pool.get_chunk() if tr.pool is not None else tr.worker.collect_chunk()
                    in_warmup = (role == "main") and (main_upd < critic_warmup_updates)
                    res = tr.engine.learn_from_chunk(
                        chunk,
                        entropy_coef=cur_ent,
                        in_critic_warmup=in_warmup,
                    )
                    self._record_chunk_outcomes(role, res["outcomes"])
                    if not res["dropped"]:
                        break

                tr.updates_done += 1
                tr.gen_updates += 1

                if role != "main":
                    grad_ev = self._maybe_graduate_exploiter(role, main_tr.updates_done, t_start)
                    if grad_ev is not None:
                        graduations.append(grad_ev)
                    continue

                # Main update bookkeeping
                main_upd += 1
                cum_main_upd = main_tr.updates_done
                if main_upd > critic_warmup_updates:
                    main_sched.step()

                if main_upd % self.snapshot_every == 0:
                    self._main_snap_counter += 1
                    snap_name = f"main_snap_{self._main_snap_counter:03d}"
                    with self._league_lock:
                        self.league.add_snapshot(
                            snap_name,
                            main_tr.engine.learner_agent,
                            kind="main_snap",
                            created_update=cum_main_upd,
                            snapshot_dir=self.snapshot_dir,
                        )

                elapsed = max(time.perf_counter() - t_start, 1e-6)
                tot_steps_all = sum(t.engine.total_env_steps for t in self.trackers.values())
                sps = (tot_steps_all - initial_steps_all) / elapsed
                with self._league_lock:
                    member_names = [m.name for m in self.league.members]
                    nash_expl, hardest_opp = self.league.payoff.main_exploitability("main", member_names)
                    main_elo = self.league.main_elo
                    pool_size = len(self.league.members)

                metrics: Dict[str, Any] = {
                    "update": float(main_upd),
                    "env_steps": float(tot_steps_all),
                    "main_env_steps": float(main_tr.engine.total_env_steps),
                    "sps": sps,
                    "bv_w": cur_bv,
                    "kill_w": cur_kill,
                    "main_elo": main_elo,
                    "nash_exploitability": nash_expl,
                    "hardest_opp": hardest_opp,
                    "pool_size": float(pool_size),
                    "opp": str(res["opponent_name"]),
                    "actor_loss": float(res["actor_loss"]),
                    "critic_loss": float(res["critic_loss"]),
                    "entropy": float(res["entropy"]),
                    "rho_mean": float(res["rho_mean"]),
                    "rho_p10": float(res["rho_p10"]),
                    "approx_kl": float(res["approx_kl"]),
                    "policy_lag": float(res["policy_lag"]),
                    "dropped_stale": float(res["dropped_stale_total"]),
                    "weight_norm": float(res["weight_norm"]),
                    "hold_fire_rate": float(res["hold_fire_rate"]),
                    "wpn_per_fire": float(res["wpn_per_fire"]),
                    "collect_ms": float(res["collect_ms"]),
                    "learn_ms": float(res["learn_ms"]),
                    "roll_win_rate": float(res["roll_win_rate"]),
                }

                if self.writer is not None:
                    self.writer.add_scalar("League/MainElo", main_elo, main_upd)
                    self.writer.add_scalar("League/NashExploitability", nash_expl, main_upd)
                    self.writer.add_scalar("League/PoolSize", pool_size, main_upd)
                    self.writer.add_scalar("VTrace/Rho_Mean", metrics["rho_mean"], main_upd)
                    self.writer.add_scalar("VTrace/Rho_P10", metrics["rho_p10"], main_upd)
                    self.writer.add_scalar("VTrace/PolicyLag", metrics["policy_lag"], main_upd)
                    self.writer.add_scalar("Policy/PrefixEntropy_Nats", metrics["entropy"], main_upd)
                    self.writer.add_scalar("Policy/HoldFire_Rate", metrics["hold_fire_rate"], main_upd)
                    self.writer.add_scalar("Policy/WpnPerFire", metrics["wpn_per_fire"], main_upd)
                    self.writer.add_scalar("Model/WeightNorm", metrics["weight_norm"], main_upd)
                    self.writer.add_scalar("Perf/EnvStepsPerSec", sps, main_upd)

                if main_upd == 1 or main_upd % max(1, eval_every // 2) == 0 or main_upd == total_main_updates:
                    exp_info = ""
                    if "main_exploiter" in self.trackers:
                        me = self.trackers["main_exploiter"]
                        me_wr = sum(me.rolling_scores) / max(len(me.rolling_scores), 1) if me.rolling_scores else 0.0
                        exp_info += f" | MExp(g{me.gen_idx},u{me.gen_updates})={me_wr:.0%}"
                    if "league_exploiter" in self.trackers:
                        le = self.trackers["league_exploiter"]
                        le_wr = sum(le.rolling_scores) / max(len(le.rolling_scores), 1) if le.rolling_scores else 0.0
                        exp_info += f" LExp(g{le.gen_idx},u{le.gen_updates})={le_wr:.0%}"
                    print(
                        f"[NashLeague upd {main_upd:4d}/{total_main_updates}] steps={tot_steps_all:7d} ({sps:5.0f} sps) "
                        f"MainElo={main_elo:6.1f} expl={nash_expl:+.2f}({hardest_opp}) | "
                        f"H={metrics['entropy']:.2f} hold={metrics['hold_fire_rate']:.1%} wpn={metrics['wpn_per_fire']:.2f} "
                        f"rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f},lag={int(metrics['policy_lag'])}) "
                        f"||w||={metrics['weight_norm']:.1f}{exp_info}",
                        flush=True,
                    )

                if eval_every > 0 and (main_upd % eval_every == 0 or main_upd == total_main_updates):
                    ev = evaluate_vs_rust_bot(
                        main_tr.engine.learner_agent,
                        self.board_paths,
                        self.mech_paths,
                        num_matches=eval_matches,
                        team_size=self.team_size,
                        team_sizes=self.team_sizes,
                        device=self.device,
                        deterministic=True,
                        bot_profile=self.bot_profile,
                        seed=9999 + main_upd,
                        max_rounds=self.max_rounds,
                    )
                    metrics["eval_win_rate"] = ev["win_rate"]
                    metrics["eval_score_rate"] = ev["score_rate"]
                    extra_str = ""
                    if eval_zero_shot_4v4:
                        ev4 = evaluate_vs_rust_bot(
                            main_tr.engine.learner_agent,
                            self.board_paths,
                            self.mech_paths,
                            num_matches=eval_matches,
                            team_size=4,
                            team_sizes=[4],
                            device=self.device,
                            deterministic=True,
                            bot_profile="princess",
                            seed=14444 + main_upd,
                            max_rounds=self.max_rounds,
                        )
                        metrics["eval_4v4_def"] = ev4["win_rate"]
                        extra_str += f" | [4v4-DEF={ev4['win_rate']:.1%}]"
                    if eval_5v5:
                        ev5 = evaluate_vs_rust_bot(
                            main_tr.engine.learner_agent,
                            self.board_paths,
                            self.mech_paths,
                            num_matches=eval_matches,
                            team_size=5,
                            team_sizes=[5],
                            device=self.device,
                            deterministic=True,
                            bot_profile="hard_tactical",
                            seed=15555 + main_upd,
                            max_rounds=self.max_rounds,
                        )
                        metrics["eval_5v5_hard"] = ev5["win_rate"]
                        extra_str += f" | [5v5-HARD={ev5['win_rate']:.1%}]"

                    with self._league_lock:
                        pool_names = ["main"] + [m.name for m in self.league.members]
                        nash_w, pool_eq_expl = self.league.payoff.compute_pool_nash(pool_names, iterations=2000)

                    print(
                        f"  >>> NASH LEAGUE EVAL ({int(ev['matches'])}m vs {self.bot_profile}): "
                        f"W={int(ev['wins'])} L={int(ev['losses'])} D={int(ev['draws'])} "
                        f"WR={ev['win_rate']:.1%} (Score={ev['score_rate']:.1%}){extra_str} | "
                        f"MainElo={main_elo:.1f} NashExpl={nash_expl:+.2f} (MainNashW={nash_w.get('main', 0.0):.2f})",
                        flush=True,
                    )

                    self._append_history_event(
                        {
                            "event": "eval_checkpoint",
                            "main_update": cum_main_upd,
                            "chunk_main_update": main_upd,
                            "env_steps": tot_steps_all,
                            "main_elo": round(main_elo, 1),
                            "nash_exploitability": round(nash_expl, 4),
                            "hardest_opponent": hardest_opp,
                            "pool_eq_expl": round(pool_eq_expl, 5),
                            "main_nash_weight": round(nash_w.get("main", 0.0), 4),
                            "eval_win_rate": round(ev["win_rate"], 4),
                            "eval_4v4_def": round(metrics.get("eval_4v4_def", -1.0), 4),
                            "eval_5v5_hard": round(metrics.get("eval_5v5_hard", -1.0), 4),
                            "hold_fire_rate": round(metrics["hold_fire_rate"], 4),
                            "wpn_per_fire": round(metrics["wpn_per_fire"], 3),
                            "rho_p10": round(metrics["rho_p10"], 4),
                            "pool_size": pool_size,
                            "elapsed_s": round(elapsed, 1),
                        }
                    )

                    if self.checkpoint_path is not None:
                        latest_path = self.checkpoint_path.with_name(
                            self.checkpoint_path.stem + "_latest" + self.checkpoint_path.suffix
                        )
                        save_checkpoint_atomic(
                            latest_path, main_tr.engine.learner_agent, main_tr.engine.optimizer, meta=metrics
                        )
                        if ev["win_rate"] >= best_win_rate:
                            best_win_rate = ev["win_rate"]
                            save_checkpoint_atomic(
                                self.checkpoint_path, main_tr.engine.learner_agent, main_tr.engine.optimizer, meta=metrics
                            )
                    self.save_league_state()

                history.append(metrics)
        finally:
            for tr in self.trackers.values():
                if tr.pool is not None:
                    tr.pool.stop(close_backends=True)
                else:
                    tr.backend.close()
            if self.writer is not None:
                self.writer.close()

        with self._league_lock:
            pool_names = ["main"] + [m.name for m in self.league.members]
            final_nash, _ = self.league.payoff.compute_pool_nash(pool_names, iterations=3000)
            final_expl, final_hardest = self.league.payoff.main_exploitability(
                "main", [m.name for m in self.league.members]
            )
            members_summary = [(m.name, m.kind, round(m.elo, 1), m.games, round(final_nash.get(m.name, 0.0), 3)) for m in self.league.members]

        return {
            "main_elo": self.league.main_elo,
            "best_win_rate": best_win_rate,
            "league_size": len(self.league.members),
            "nash_exploitability": final_expl,
            "hardest_opponent": final_hardest,
            "nash_weights": final_nash,
            "graduations": graduations,
            "members": members_summary,
            "history": history,
        }
