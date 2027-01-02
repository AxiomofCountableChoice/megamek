"""
AlphaStar-Style 3-Role Nash Self-Play League & Empirical PayoffMatrix Solver
(`ARCHITECTURE.md §4.2`).

Roles (all trained via Pure 1-Pass Macro-Level IMPALA + Prefix Radon–Nikodym Entropy, gamma=1.0):
  1. `main`: 15% live mirror / 25% f_hard-PFSP over all 5 Rust tactical archetype anchors
     (`princess_varied`, `hard_tactical`, `aggressive_swarm`, `ruthless_flanker`,
     `cautious_sniper`) / 15% f_hard-PFSP focused on graduated Exploiters & forgotten opponents /
     45% f_hard-PFSP over all frozen snapshots.
  2. `main_exploiter`: AlphaStar BC-reset red-team with early per-gen PBRS warmup (`0..15`),
     15% self-mirror (excluded from graduation window) + 85% live `main` / f_var peer-curriculum
     `main_snap`s; graduates at >= 60% rolling WR over 64 games (`min=24, max=60`).
  3. `league_exploiter`: AlphaStar BC-reset systemic red-team with early per-gen PBRS warmup,
     15% self-mirror + 85% f_hard-PFSP over the full frozen pool + 5 archetype anchors;
     graduates at >= 65% rolling WR over 64 games (`min=24, max=60`).

Logs full longitudinal telemetry to `league_history.jsonl`, persists resumable `league_state.json`
+ frozen snapshot `.pt` checkpoints, and solves the exact symmetric zero-sum Empirical Nash
Equilibrium (`NashExploitability`) via Regret Matching+.
"""

from __future__ import annotations

import copy
import json
import math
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
from training.behavioral_diversity import (
    OccupancyRingBuffer,
    RFFOccupancyModel,
    RandomHeteroGraphKernel,
)
from training.meta_utility import (
    PURE_MINIMAX,
    CaraRiskUtility,
    ExploiterRiskMetaSampler,
)
from training.plr import PLRLevelStore
from training.common import (
    compute_annealed_weight,
    enforce_gpu_thermal_guard,
    evaluate_vs_rust_bot,
    save_checkpoint_atomic,
)
from training.impala_engine import (
    AsyncActorPool,
    ImpalaActorWorker,
    ImpalaEngine,
    OpponentAssignment,
    SnapshotGPUCache,
    TacticalTelemetry,
    extract_tactical_telemetry,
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
# Anchored Bradley–Terry Logistic Fixed-Effects GLM + Fisher-Information 95% CIs
# ---------------------------------------------------------------------------

ELO_SCALE = 400.0 / math.log(10.0)


def compute_bradley_terry_elos(
    payoff: "PayoffMatrix",
    entity_names: Sequence[str],
    anchor_name: Optional[str] = None,
    anchor_elo: float = 1200.0,
    prior_strength: float = 0.25,
    max_iter: int = 1000,
    tol: float = 1e-7,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Exact Maximum Likelihood Estimator of the Bradley–Terry Logistic Fixed-Effects GLM
    (`logit P(i beats j) = beta_i - beta_j`, Hunter 2004 MM fixed-point iteration) plus exact
    Observed (= Expected) Fisher-Information Graph-Laplacian asymptotic standard errors:

      I_ii = sum_{j != i} N_ij * p_ij * (1 - p_ij)
      I_ij = -N_ij * p_ij * (1 - p_ij)   (i != j)
      SE(R_i) = (400 / ln 10) * sqrt([I_{-anchor}^{-1}]_{ii})

    Adding a weak symmetric tie prior `prior_strength` (default 0.25 virtual wins + 0.25 virtual
    losses between every entity and `anchor_name`) guarantees strict concavity and finite MLEs
    even on sparse early-League graphs.

    Returns `(elos_by_name, se_by_name)` where `elos_by_name[anchor] == anchor_elo` and
    `se_by_name[anchor] == 0.0`.
    """
    names = list(dict.fromkeys(entity_names))
    k = len(names)
    if k == 0:
        return {}, {}
    if k == 1:
        return {names[0]: float(anchor_elo)}, {names[0]: 0.0}

    if anchor_name is not None and anchor_name in names:
        anchor_idx = names.index(anchor_name)
    else:
        anchor_idx = 0

    W = np.zeros((k, k), dtype=np.float64)
    for i, ni in enumerate(names):
        inner = payoff.records.get(ni)
        if not inner:
            continue
        for j, nj in enumerate(names):
            if i == j:
                continue
            rec = inner.get(nj)
            if rec is None:
                continue
            W[i, j] = float(rec[0]) + 0.5 * float(rec[2])

    # Weak symmetric tie prior to anchor guarantees strict connectivity & concavity
    eps = max(float(prior_strength), 1e-6)
    for i in range(k):
        if i == anchor_idx:
            continue
        W[i, anchor_idx] += eps
        W[anchor_idx, i] += eps

    N = W + W.T
    wins_tot = W.sum(axis=1)
    gamma = np.ones(k, dtype=np.float64)

    for _ in range(max_iter):
        # denom_i = sum_{j != i} N_ij / (gamma_i + gamma_j)
        denom_mat = N / np.maximum(gamma[:, None] + gamma[None, :], 1e-30)
        np.fill_diagonal(denom_mat, 0.0)
        denom = denom_mat.sum(axis=1)
        new_gamma = np.where(denom > 1e-30, wins_tot / np.maximum(denom, 1e-30), gamma)
        new_gamma = np.maximum(new_gamma, 1e-12)
        new_gamma /= new_gamma[anchor_idx]
        max_elo_delta = float(np.max(np.abs(ELO_SCALE * np.log(new_gamma / np.maximum(gamma, 1e-30)))))
        gamma = new_gamma
        if max_elo_delta < tol:
            break

    elos_arr = float(anchor_elo) + ELO_SCALE * np.log(gamma)

    # Exact Fisher Information Graph Laplacian on log-odds scale beta_i = ln(gamma_i)
    p_mat = gamma[:, None] / np.maximum(gamma[:, None] + gamma[None, :], 1e-30)
    var_mat = N * p_mat * (1.0 - p_mat)
    np.fill_diagonal(var_mat, 0.0)
    lap = np.diag(var_mat.sum(axis=1)) - var_mat

    keep = [i for i in range(k) if i != anchor_idx]
    lap_red = lap[np.ix_(keep, keep)] + 1e-12 * np.eye(len(keep), dtype=np.float64)
    try:
        cov_red = np.linalg.inv(lap_red)
    except np.linalg.LinAlgError:
        cov_red = np.linalg.pinv(lap_red)

    ses_arr = np.zeros(k, dtype=np.float64)
    for pos, idx in enumerate(keep):
        ses_arr[idx] = ELO_SCALE * math.sqrt(max(0.0, float(cov_red[pos, pos])))

    return (
        {names[i]: float(elos_arr[i]) for i in range(k)},
        {names[i]: float(ses_arr[i]) for i in range(k)},
    )


# ---------------------------------------------------------------------------
# League Member & Persistent Dual-Layer Empirical PayoffMatrix
# ---------------------------------------------------------------------------


@dataclass
class LeagueMember:
    name: str
    kind: str = "main_snap"  # "anchor" | "main_snap" | "main_exploiter_snap" | "league_exploiter_snap"
    elo: float = 1200.0
    elo_se: float = 0.0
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
    and Rust Princess anchors, supporting:
      - Exponentially discounted effective counts (`online_decay` in `(0, 1]`) strictly on pairs
        involving non-stationary active learners (`main`, `main_exploiter`, `league_exploiter`),
        keeping stationary frozen-vs-frozen pairs exact and unweighted.
      - Exact Anchored Bradley–Terry Logistic Fixed-Effects GLM + Fisher-Information 95% CIs
        (`compute_bradley_terry`), eliminating online K-factor random-walk drift.
      - PFSP priority distributions (`pfsp_distribution`), Regret Matching+ Empirical Nash
        Equilibrium (`compute_pool_nash`), and worst-case `main_exploitability`.
    """

    def __init__(
        self,
        k_factor: float = 24.0,
        online_decay: float = 0.98,
        non_stationary_entities: Sequence[str] = ("main", "main_exploiter", "league_exploiter"),
    ) -> None:
        self.k_factor = float(k_factor)
        self.online_decay = float(online_decay)
        self.non_stationary_entities: set[str] = set(non_stationary_entities)
        # records[a][b] = [w_eff, l_eff, d_eff] (discounted for active learners; exact for stationary pairs)
        self.records: Dict[str, Dict[str, List[float]]] = {}
        # raw_records[a][b] = [w_raw, l_raw, d_raw] (exact integer lifetime counts)
        self.raw_records: Dict[str, Dict[str, List[int]]] = {}
        self.elos: Dict[str, float] = {
            "main": 1200.0,
            "main_exploiter": 1200.0,
            "league_exploiter": 1200.0,
        }
        self.elo_ses: Dict[str, float] = {}
        self._fixed_elo_names: set[str] = set()

    def register_entity(self, name: str, initial_elo: float = 1200.0, fixed_elo: bool = False) -> None:
        self.records.setdefault(name, {})
        self.raw_records.setdefault(name, {})
        if name not in self.elos:
            self.elos[name] = float(initial_elo)
        if fixed_elo:
            self._fixed_elo_names.add(name)

    def clear_entity_records(self, name: str) -> None:
        """Clear all pairwise records touching `name` (used to refresh stationary `main` tournament row)."""
        self.records[name] = {}
        self.raw_records[name] = {}
        for other, inner in self.records.items():
            if other != name:
                inner.pop(name, None)
        for other, inner in self.raw_records.items():
            if other != name:
                inner.pop(name, None)

    def set_pair_counts(self, player_a: str, player_b: str, wins_a: float, losses_a: float, draws: float = 0.0) -> None:
        """Directly write exact stationary pair counts symmetrically (used by deterministic tournaments)."""
        self.register_entity(player_a)
        self.register_entity(player_b)
        self.records[player_a][player_b] = [float(wins_a), float(losses_a), float(draws)]
        self.records[player_b][player_a] = [float(losses_a), float(wins_a), float(draws)]
        self.raw_records[player_a][player_b] = [int(round(wins_a)), int(round(losses_a)), int(round(draws))]
        self.raw_records[player_b][player_a] = [int(round(losses_a)), int(round(wins_a)), int(round(draws))]

    def record_outcome(self, player_a: str, player_b: str, score_a: float) -> None:
        """Record one match result (`score_a` in `{1.0, 0.5, 0.0}`) symmetrically."""
        self.register_entity(player_a)
        self.register_entity(player_b)
        rec_ab = self.records[player_a].setdefault(player_b, [0.0, 0.0, 0.0])
        rec_ba = self.records[player_b].setdefault(player_a, [0.0, 0.0, 0.0])
        raw_ab = self.raw_records[player_a].setdefault(player_b, [0, 0, 0])
        raw_ba = self.raw_records[player_b].setdefault(player_a, [0, 0, 0])

        # Apply EWMA discount strictly to pairs involving a moving (non-stationary) learner
        apply_decay = (
            self.online_decay < 1.0
            and player_a != player_b
            and (player_a in self.non_stationary_entities or player_b in self.non_stationary_entities)
        )
        if apply_decay:
            lam = self.online_decay
            rec_ab[0] *= lam
            rec_ab[1] *= lam
            rec_ab[2] *= lam
            rec_ba[0] *= lam
            rec_ba[1] *= lam
            rec_ba[2] *= lam

        if player_a == player_b:
            # Fix B7: self-mirror (`rec_ab is rec_ba`) must increment only once per match.
            if score_a > 0.75:
                rec_ab[0] += 1.0
                raw_ab[0] += 1
            elif score_a < 0.25:
                rec_ab[1] += 1.0
                raw_ab[1] += 1
            else:
                rec_ab[2] += 1.0
                raw_ab[2] += 1
        elif score_a > 0.75:
            rec_ab[0] += 1.0
            rec_ba[1] += 1.0
            raw_ab[0] += 1
            raw_ba[1] += 1
        elif score_a < 0.25:
            rec_ab[1] += 1.0
            rec_ba[0] += 1.0
            raw_ab[1] += 1
            raw_ba[0] += 1
        else:
            rec_ab[2] += 1.0
            rec_ba[2] += 1.0
            raw_ab[2] += 1
            raw_ba[2] += 1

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
        raw = self.raw_records.get(player_a, {}).get(player_b)
        if raw is not None:
            return int(raw[0] + raw[1] + raw[2])
        rec = self.records.get(player_a, {}).get(player_b)
        return int(round(rec[0] + rec[1] + rec[2])) if rec is not None else 0

    def eff_games_between(self, player_a: str, player_b: str) -> float:
        rec = self.records.get(player_a, {}).get(player_b)
        return float(rec[0] + rec[1] + rec[2]) if rec is not None else 0.0

    def win_prob(self, player_a: str, player_b: str) -> float:
        """Laplace-smoothed win rate `P(player_a beats player_b) in (0, 1)`."""
        if player_a == player_b:
            return 0.5
        rec = self.records.get(player_a, {}).get(player_b)
        if rec is None:
            return 0.5
        w, l, d = rec
        n = float(w + l + d)
        if n <= 1e-9:
            return 0.5
        return float(w + 0.5 * d + 0.5) / float(n + 1.0)

    def compute_bradley_terry(
        self,
        entity_names: Sequence[str],
        anchor_name: Optional[str] = None,
        anchor_elo: float = 1200.0,
        prior_strength: float = 0.25,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Solve global Bradley–Terry GLM + Fisher 95% CIs and refresh `self.elos`/`self.elo_ses`."""
        elos, ses = compute_bradley_terry_elos(
            self,
            entity_names=entity_names,
            anchor_name=anchor_name,
            anchor_elo=anchor_elo,
            prior_strength=prior_strength,
        )
        self.elos.update(elos)
        self.elo_ses.update(ses)
        return elos, ses

    def blended_win_prob(
        self,
        player_a: str,
        player_b: str,
        eval_payoff: Optional["PayoffMatrix"] = None,
        eval_weight: float = 0.65,
    ) -> float:
        """
        Blend stationary CRN `eval_payoff` with recency-weighted online `self` win_prob
        (Fix B2): prevents stochastic T=1.0 rollout noise from masking decisive T=0 deficits
        while still reacting smoothly to online progress between tournaments.
        """
        if player_a == player_b:
            return 0.5
        has_eval = eval_payoff is not None and eval_payoff.games_between(player_a, player_b) > 0
        has_onl = self.games_between(player_a, player_b) > 0
        if has_eval and has_onl:
            assert eval_payoff is not None
            ew = max(0.0, min(1.0, float(eval_weight)))
            return float(ew * eval_payoff.win_prob(player_a, player_b) + (1.0 - ew) * self.win_prob(player_a, player_b))
        if has_eval:
            assert eval_payoff is not None
            return eval_payoff.win_prob(player_a, player_b)
        return self.win_prob(player_a, player_b)

    def pfsp_weights(
        self,
        player_id: str,
        candidate_names: Sequence[str],
        p_exp: float = 2.0,
        min_weight: float = 0.10,
        mode: str = "hard",
        eval_payoff: Optional["PayoffMatrix"] = None,
    ) -> List[float]:
        """
        Prioritized Fictitious Self-Play opponent sampling weights (AlphaStar, Nature 2019):
          - `mode="hard"` (`f_hard(p) = (1 - p)^p_exp + min_weight`): focuses on hardest opponents.
          - `mode="var"`  (`f_var(p)  = 4 * p * (1 - p) + min_weight`): focuses on 50/50 peer curriculum.
        Does NOT enter or affect Bradley–Terry MLE scoring (`eval_payoff`).
        """
        m = str(mode or "hard").lower()
        weights: List[float] = []
        for opp in candidate_names:
            p = self.blended_win_prob(player_id, opp, eval_payoff=eval_payoff)
            if m == "var":
                w = 4.0 * p * (1.0 - p) + min_weight
            else:
                w = (1.0 - p) ** p_exp + min_weight
            weights.append(max(min_weight, float(w)))
        return weights

    def pfsp_distribution(
        self,
        player_id: str,
        candidate_names: Sequence[str],
        p_exp: float = 2.0,
        min_weight: float = 0.10,
        mode: str = "hard",
        eval_payoff: Optional["PayoffMatrix"] = None,
    ) -> Dict[str, float]:
        """Normalized PFSP opponent sampling probability vector `p_PFSP(j | player_id)`."""
        names = list(candidate_names)
        if not names:
            return {}
        ws = self.pfsp_weights(
            player_id, names, p_exp=p_exp, min_weight=min_weight, mode=mode, eval_payoff=eval_payoff
        )
        tot = max(sum(ws), 1e-12)
        return {n: float(w / tot) for n, w in zip(names, ws)}

    def sample_pfsp(
        self,
        player_id: str,
        candidates: Sequence[LeagueMember],
        rng: random.Random,
        p_exp: float = 2.0,
        min_weight: float = 0.10,
        mode: str = "hard",
        eval_payoff: Optional["PayoffMatrix"] = None,
    ) -> LeagueMember:
        if len(candidates) == 1:
            return candidates[0]
        w = self.pfsp_weights(
            player_id,
            [c.name for c in candidates],
            p_exp=p_exp,
            min_weight=min_weight,
            mode=mode,
            eval_payoff=eval_payoff,
        )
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

    def gamescape_metrics(self, entities: Sequence[str]) -> Dict[str, float]:
        """
        Empirical Gamescape diversity metrics over stationary antisymmetric payoff matrix `A`
        (Liu et al., NeurIPS 2021, `arXiv:2106.04958` Def. 2):
          - `gamescape_nuclear_norm`: ||A||_* = sum_i sigma_i(A)
          - `gamescape_eff_rank`:     exp(-sum_i p_i log p_i), p_i = sigma_i / sum_j sigma_j
        """
        names = list(dict.fromkeys(entities))
        k = len(names)
        if k < 2:
            return {"gamescape_nuclear_norm": 0.0, "gamescape_eff_rank": 0.0}
        mat = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                if self.games_between(names[i], names[j]) > 0:
                    val = float(self.win_prob(names[i], names[j]) - 0.5)
                    mat[i, j] = val
                    mat[j, i] = -val
        sigmas = np.linalg.svd(mat, compute_uv=False)
        nuc = float(np.sum(sigmas))
        if nuc <= 1e-12:
            return {"gamescape_nuclear_norm": 0.0, "gamescape_eff_rank": 0.0}
        probs = sigmas / nuc
        ent = -sum(float(p) * math.log(float(p)) for p in probs if p > 1e-12)
        return {
            "gamescape_nuclear_norm": nuc,
            "gamescape_eff_rank": float(math.exp(ent)),
        }

    @staticmethod
    def _project_simplex(v: np.ndarray) -> np.ndarray:
        """Exact Euclidean projection onto the probability simplex `{b >= 0, sum(b) = 1}` (Duchi 2008)."""
        n = int(v.shape[0])
        if n <= 1:
            return np.ones((n,), dtype=np.float64)
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, n + 1, dtype=np.float64)
        cond = u - cssv / ind > 0.0
        if not np.any(cond):
            return np.full((n,), 1.0 / n, dtype=np.float64)
        rho = int(np.nonzero(cond)[0][-1])
        theta = cssv[rho] / float(rho + 1)
        return np.maximum(v - theta, 0.0)

    @classmethod
    def pareto_convex_hull_excess(
        cls,
        cand_vec: np.ndarray,
        pool_mat: np.ndarray,
        iterations: int = 120,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Exact Pareto-undominated Convex-Hull Enlargement (dominance-aware Liu et al. Eq. 6):
            d_CH^+(a, A) = min_{beta in Delta^M} || max(0, a - A^T beta) ||_2^2
        By Farkas' Lemma, `d_CH^+(a, A) == 0` iff some mixed strategy `beta` of existing rows
        of `A` weakly dominates `a` against EVERY opponent; `d_CH^+ > 0` iff `a` strictly
        enlarges the Pareto frontier of the Empirical Gamescape.
        Solved to machine precision via FISTA with adaptive restart (`< 0.15 ms` for M, N <= 30).
        """
        a = np.asarray(cand_vec, dtype=np.float64).reshape(-1)
        A = np.asarray(pool_mat, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] == 0 or A.shape[1] == 0:
            excess = np.maximum(a, 0.0)
            return float(np.dot(excess, excess)), np.zeros((0,), dtype=np.float64), excess
        M, _N = A.shape
        if M == 1:
            beta = np.ones((1,), dtype=np.float64)
            excess = np.maximum(a - A[0], 0.0)
            return float(np.dot(excess, excess)), beta, excess

        # Smooth convex objective f(beta) = 0.5 * ||max(0, a - A^T beta)||_2^2
        # Lipschitz constant L = sigma_max(A)^2 <= ||A||_F^2
        s_vals = np.linalg.svd(A, compute_uv=False)
        lip = float(s_vals[0] ** 2) if s_vals.size > 0 else 1.0
        step = 1.0 / max(lip, 1e-8)

        beta = np.full((M,), 1.0 / M, dtype=np.float64)
        y = beta.copy()
        t = 1.0
        for _ in range(max(1, int(iterations))):
            resid = np.maximum(a - (A.T @ y), 0.0)
            if float(np.dot(resid, resid)) <= 1e-14:
                beta = y
                break
            grad = -(A @ resid)
            beta_next = cls._project_simplex(y - step * grad)
            # Adaptive restart (O'Donoghue & Candes 2015) prevents momentum overshoot
            if float(np.dot(y - beta_next, beta_next - beta)) > 0.0:
                t = 1.0
                y = beta_next.copy()
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
                y = beta_next + ((t - 1.0) / t_next) * (beta_next - beta)
                t = t_next
            if float(np.max(np.abs(beta_next - beta))) < 1e-9:
                beta = beta_next
                break
            beta = beta_next

        excess = np.maximum(a - (A.T @ beta), 0.0)
        return float(np.dot(excess, excess)), beta, excess

    def entity_pareto_hull_excess(
        self,
        candidate: str,
        existing_rows: Sequence[str],
        opponents: Sequence[str],
        min_games_cand: int = 1,
    ) -> float:
        """
        Compute scale-invariant RMS Pareto Convex-Hull Excess `sqrt(d_CH^+ / N_obs) in [0, 2]`
        of `candidate` relative to `existing_rows` across played `opponents` (using antisymmetric
        payoffs `2 * win_prob - 1 in [-1, 1]`).
        """
        rows = [r for r in dict.fromkeys(existing_rows) if r != candidate]
        opps = [
            o
            for o in dict.fromkeys(opponents)
            if self.games_between(candidate, o) >= min_games_cand
        ]
        if not rows or not opps:
            return 0.0
        cand_vec = np.array(
            [2.0 * self.win_prob(candidate, o) - 1.0 for o in opps], dtype=np.float64
        )
        pool_mat = np.zeros((len(rows), len(opps)), dtype=np.float64)
        for i, r in enumerate(rows):
            for j, o in enumerate(opps):
                pool_mat[i, j] = 0.0 if r == o else (2.0 * self.win_prob(r, o) - 1.0)
        d_sq, _, _ = self.pareto_convex_hull_excess(cand_vec, pool_mat)
        return float(math.sqrt(max(d_sq, 0.0) / float(len(opps))))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "k_factor": self.k_factor,
            "online_decay": self.online_decay,
            "non_stationary_entities": sorted(self.non_stationary_entities),
            "records": {
                a: {b: [float(x) for x in cnts] for b, cnts in inner.items()}
                for a, inner in self.records.items()
            },
            "raw_records": self.raw_records,
            "elos": {k: float(v) for k, v in self.elos.items()},
            "elo_ses": {k: float(v) for k, v in self.elo_ses.items()},
            "fixed_elo_names": sorted(self._fixed_elo_names),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PayoffMatrix":
        pm = cls(
            k_factor=float(data.get("k_factor", 24.0)),
            online_decay=float(data.get("online_decay", 0.98)),
            non_stationary_entities=data.get(
                "non_stationary_entities", ("main", "main_exploiter", "league_exploiter")
            ),
        )
        pm.records = {
            str(a): {str(b): [float(v) for v in cnts] for b, cnts in inner.items()}
            for a, inner in (data.get("records") or {}).items()
        }
        raw_d = data.get("raw_records")
        if raw_d:
            pm.raw_records = {
                str(a): {str(b): [int(v) for v in cnts] for b, cnts in inner.items()}
                for a, inner in raw_d.items()
            }
        else:
            pm.raw_records = {
                a: {b: [int(round(v)) for v in cnts] for b, cnts in inner.items()}
                for a, inner in pm.records.items()
            }
        pm.elos = {str(k): float(v) for k, v in (data.get("elos") or {}).items()}
        pm.elo_ses = {str(k): float(v) for k, v in (data.get("elo_ses") or {}).items()}
        pm._fixed_elo_names = set(data.get("fixed_elo_names") or [])
        return pm


# ---------------------------------------------------------------------------
# Clean Deterministic Head-to-Head Evaluator (Rust Bot OR Frozen Snapshot)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_head_to_head_rust(
    agent_a: MegaMekAgent,
    opponent: LeagueMember,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    num_matches: int = 16,
    team_size: int = 4,
    team_sizes: Optional[Sequence[int]] = None,
    device: torch.device = torch.device("cuda"),
    seed: int = 19999,
    max_rounds: int = 30,
    snapshot_cache: Optional[SnapshotGPUCache] = None,
    infer_lock: Optional[threading.Lock] = None,
    use_deployment: bool = False,
    force_mix: str = "uniform",
    skill_diversity: bool = False,
    paired_mirror: bool = True,
    stitch_prob: float = 0.0,
    asymmetric_prob: float = 0.0,
    freeform_bv_prob: float = 0.0,
) -> Dict[str, Any]:
    """
    Deterministic (`temp=0.0`), 50/50 mirrored head-to-head evaluation in `rust-sim` of
    `agent_a` against either a Rust bot anchor or a frozen neural `LeagueMember`, returning
    exact `(wins, losses, draws, win_rate, tactical)` with zero extra forward passes.
    """
    was_train = agent_a.training
    agent_a.eval()
    use_amp = device.type == "cuda"
    num_envs = min(max(2, int(num_matches)), 64)
    tac = TacticalTelemetry()
    wins = losses = draws = 0
    completed = 0

    def _run_infer(model: MegaMekAgent, obs_sub: Sequence[Any], collate_fn):
        cpu_b = collate_fn(obs_sub, device=None)
        if infer_lock is not None:
            with infer_lock:
                b = cpu_b.to(device, non_blocking=use_amp)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    paths, _, _ = model.act_batch(b, deterministic=True)
                return paths
        b = cpu_b.to(device, non_blocking=use_amp)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            paths, _, _ = model.act_batch(b, deterministic=True)
        return paths

    try:
        if opponent.is_rust_bot:
            be = RustSimBackend(
                num_envs=num_envs,
                board_paths=board_paths,
                mech_paths=mech_paths,
                team_size=team_size,
                team_sizes=team_sizes,
                mode="vs_bot",
                bot_profile=opponent.bot_profile,
                bot_temperature=0.0,
                bv_weight=0.0,
                kill_weight=0.0,
                psi_prob=0.0,
                seed=seed,
                max_rounds=max_rounds,
                use_deployment=use_deployment,
                force_mix=force_mix,
                skill_diversity=skill_diversity,
                paired_mirror=paired_mirror,
                stitch_prob=stitch_prob,
                asymmetric_prob=asymmetric_prob,
                freeform_bv_prob=freeform_bv_prob,
            )
            obs_list = be.reset()
            while completed < num_matches:
                wave_target = min(num_envs, num_matches - completed)
                wave_done = [i >= wave_target for i in range(num_envs)]
                while not all(wave_done):
                    active_i = [i for i in range(wave_target) if not wave_done[i]]
                    paths = (
                        be.bot_action_paths(0.0, "princess")
                        if len(active_i) < num_envs
                        else [[] for _ in range(num_envs)]
                    )
                    if active_i:
                        act_obs = [obs_list[i] for i in active_i]
                        p_sub = _run_infer(agent_a, act_obs, be.collate_obs)
                        tac.add_inplace(extract_tactical_telemetry(act_obs, p_sub))
                        for k_i, ei in enumerate(active_i):
                            paths[ei] = p_sub[k_i]
                    res = be.step(paths)
                    obs_list = res.obs_list
                    for oc in res.outcomes:
                        if oc.env_idx < wave_target and not wave_done[oc.env_idx]:
                            wave_done[oc.env_idx] = True
                            completed += 1
                            if oc.won is True:
                                wins += 1
                            elif oc.won is False:
                                losses += 1
                            else:
                                draws += 1
                if completed < num_matches:
                    obs_list = be.reset()
            be.close()
        else:
            assert opponent.state_dict is not None, f"Opponent {opponent.name} missing state_dict"
            local_opp: Optional[MegaMekAgent] = None
            if snapshot_cache is None:
                local_opp = copy.deepcopy(agent_a).to(device)
                local_opp.load_state_dict({k: v.to(device) for k, v in opponent.state_dict.items()})
                local_opp.eval()
            be = RustSimBackend(
                num_envs=num_envs,
                board_paths=board_paths,
                mech_paths=mech_paths,
                team_size=team_size,
                team_sizes=team_sizes,
                mode="two_player",
                bv_weight=0.0,
                kill_weight=0.0,
                psi_prob=0.0,
                seed=seed,
                max_rounds=max_rounds,
                use_deployment=use_deployment,
                force_mix=force_mix,
                skill_diversity=skill_diversity,
                paired_mirror=paired_mirror,
                stitch_prob=stitch_prob,
                asymmetric_prob=asymmetric_prob,
                freeform_bv_prob=freeform_bv_prob,
            )
            sides = [i % 2 for i in range(num_envs)]
            obs_list = be.reset()
            while completed < num_matches:
                wave_target = min(num_envs, num_matches - completed)
                wave_done = [i >= wave_target for i in range(num_envs)]
                while not all(wave_done):
                    players = be.active_players()
                    a_idx = [i for i in range(wave_target) if not wave_done[i] and players[i] == sides[i]]
                    b_idx = [i for i in range(wave_target) if not wave_done[i] and players[i] != sides[i]]
                    paths = (
                        be.bot_action_paths(0.0, "princess")
                        if (len(a_idx) + len(b_idx)) < num_envs
                        else [[] for _ in range(num_envs)]
                    )
                    if a_idx:
                        a_obs = [obs_list[i] for i in a_idx]
                        p_a = _run_infer(agent_a, a_obs, be.collate_obs)
                        tac.add_inplace(extract_tactical_telemetry(a_obs, p_a))
                        for k_i, ei in enumerate(a_idx):
                            paths[ei] = p_a[k_i]
                    if b_idx:
                        b_obs = [obs_list[i] for i in b_idx]
                        if snapshot_cache is not None:
                            p_b = snapshot_cache.act_batch_obs(
                                opponent.name,
                                opponent.state_dict,
                                b_obs,
                                collate_fn=be.collate_obs,
                                deterministic=True,
                            )
                        else:
                            assert local_opp is not None
                            p_b = _run_infer(local_opp, b_obs, be.collate_obs)
                        for k_i, ei in enumerate(b_idx):
                            paths[ei] = p_b[k_i]
                    res = be.step_two_player(paths)
                    obs_list = res.obs_list
                    for i in range(wave_target):
                        if not wave_done[i] and bool(res.dones[i]):
                            wave_done[i] = True
                            completed += 1
                            w = res.winners[i]
                            if w is None or int(w) not in (0, 1):
                                draws += 1
                            elif int(w) == sides[i]:
                                wins += 1
                            else:
                                losses += 1
                if completed < num_matches:
                    obs_list = be.reset()
            be.close()
    finally:
        agent_a.train(was_train)

    return {
        "matches": completed,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(completed, 1),
        "score_rate": (wins + 0.5 * draws) / max(completed, 1),
        "tactical": tac,
    }


def evaluate_bot_vs_bot_rust(
    bot_a: LeagueMember,
    bot_b: LeagueMember,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    num_matches: int = 32,
    team_size: int = 4,
    team_sizes: Optional[Sequence[int]] = None,
    seed: int = 19999,
    max_rounds: int = 30,
    use_deployment: bool = False,
    force_mix: str = "uniform",
    skill_diversity: bool = False,
    paired_mirror: bool = True,
    stitch_prob: float = 0.0,
    asymmetric_prob: float = 0.0,
    freeform_bv_prob: float = 0.0,
) -> Dict[str, Any]:
    """
    Pure-CPU deterministic (`temp=0.0`), 50/50 mirrored CRN evaluation of two Rust bot anchors
    (Fix B8: fills the missing anchor-vs-anchor submatrix in ~5s total with zero GPU usage so
    `eval_payoff` achieves 100% crossplay coverage and exact Nash weights from Update 1).
    """
    num_envs = min(max(2, int(num_matches)), 32)
    be = RustSimBackend(
        num_envs=num_envs,
        board_paths=board_paths,
        mech_paths=mech_paths,
        team_size=team_size,
        team_sizes=team_sizes,
        mode="two_player",
        bot_profile=bot_a.bot_profile,
        bot_temperature=0.0,
        bv_weight=0.0,
        kill_weight=0.0,
        psi_prob=0.0,
        seed=seed,
        max_rounds=max_rounds,
        use_deployment=use_deployment,
        force_mix=force_mix,
        skill_diversity=skill_diversity,
        paired_mirror=paired_mirror,
        stitch_prob=stitch_prob,
        asymmetric_prob=asymmetric_prob,
        freeform_bv_prob=freeform_bv_prob,
    )
    sides = [i % 2 for i in range(num_envs)]
    wins = losses = draws = completed = 0
    try:
        be.reset()
        while completed < num_matches:
            wave_target = min(num_envs, num_matches - completed)
            wave_done = [i >= wave_target for i in range(num_envs)]
            while not all(wave_done):
                players = be.active_players()
                a_idx = [i for i in range(wave_target) if not wave_done[i] and players[i] == sides[i]]
                b_idx = [i for i in range(wave_target) if not wave_done[i] and players[i] != sides[i]]
                paths: List[List[int]] = [[] for _ in range(num_envs)]
                if a_idx:
                    p_a = be.bot_action_paths(0.0, bot_a.bot_profile)
                    for ei in a_idx:
                        paths[ei] = p_a[ei]
                if b_idx:
                    p_b = be.bot_action_paths(0.0, bot_b.bot_profile)
                    for ei in b_idx:
                        paths[ei] = p_b[ei]
                res = be.step_two_player(paths)
                for i in range(wave_target):
                    if not wave_done[i] and bool(res.dones[i]):
                        wave_done[i] = True
                        completed += 1
                        w = res.winners[i]
                        if w is None or int(w) not in (0, 1):
                            draws += 1
                        elif int(w) == sides[i]:
                            wins += 1
                        else:
                            losses += 1
            if completed < num_matches:
                be.reset()
    finally:
        be.close()

    return {
        "matches": completed,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / max(completed, 1),
        "score_rate": (wins + 0.5 * draws) / max(completed, 1),
    }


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
        use_archetype_anchors: bool = True,
        max_snapshots: int = 24,
        online_decay: float = 0.98,
    ) -> None:
        self.k_factor = float(k_factor)
        self.max_snapshots = max(4, int(max_snapshots))
        self.anchor_name = f"rust_{bot_profile}_bot"
        self.payoff = PayoffMatrix(k_factor=k_factor, online_decay=online_decay)
        self.members: List[LeagueMember] = []

        self._add_anchor(self.anchor_name, bot_profile, initial_elo=1200.0)
        if include_hard_tactical_anchor and bot_profile != "hard_tactical":
            self._add_anchor("rust_hard_tactical_bot", "hard_tactical", initial_elo=1220.0)
        if use_archetype_anchors:
            for a_prof, a_name, a_elo in (
                ("caspar", "rust_caspar_bot", 1215.0),
                ("aggressive_swarm", "rust_aggressive_swarm_bot", 1200.0),
                ("ruthless_flanker", "rust_ruthless_flanker_bot", 1210.0),
                ("cautious_sniper", "rust_cautious_sniper_bot", 1190.0),
            ):
                if bot_profile != a_prof and all(m.name != a_name for m in self.members):
                    self._add_anchor(a_name, a_prof, initial_elo=a_elo)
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
        eval_payoff: Optional[PayoffMatrix] = None,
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
        self._prune_snapshots(eval_payoff=eval_payoff)
        return member

    def _prune_snapshots(self, eval_payoff: Optional[PayoffMatrix] = None) -> None:
        """
        Keep up to `max_snapshots` frozen checkpoints in CPU RAM: always preserve the newest 4
        snapshots and highest-Nash-weight / hardest opponents against `main` using stationary
        cross-played `eval_payoff` whenever available (avoiding star-graph phantom Nash weights).
        """
        snaps = [m for m in self.members if not m.is_rust_bot]
        if len(snaps) <= self.max_snapshots:
            return
        nash_src = eval_payoff if (eval_payoff is not None and eval_payoff.records) else self.payoff
        pool_names = ["main"] + [m.name for m in self.members]
        nash_w, _ = nash_src.compute_pool_nash(pool_names, iterations=2000)
        for m in self.members:
            m.nash_weight = nash_w.get(m.name, 0.0)

        # Protect the 4 most recent snapshots; among older ones drop lowest Nash weight,
        # breaking ties by smallest leave-one-out Pareto Convex-Hull Excess (dropping interior /
        # dominated snapshots first while preserving extreme-point Gamescape specialists).
        protected_names = {m.name for m in snaps[-4:]}
        removable = [m for m in snaps if m.name not in protected_names]
        all_opp_names = ["main"] + [m.name for m in self.members]
        while len(snaps) > self.max_snapshots and removable:
            snap_names_now = [m.name for m in snaps]
            loo_excess = {
                m.name: nash_src.entity_pareto_hull_excess(
                    m.name, snap_names_now, all_opp_names, min_games_cand=1
                )
                for m in removable
            }
            removable.sort(
                key=lambda m: (
                    m.nash_weight,
                    loo_excess.get(m.name, 0.0),
                    1.0 - nash_src.win_prob("main", m.name),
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
    win_steps: Deque[int] = field(default_factory=lambda: deque(maxlen=256))
    loss_steps: Deque[int] = field(default_factory=lambda: deque(maxlen=256))
    psi_outcomes_filtered: int = 0
    div_synced_gen: int = 0
    last_delta_z: Optional[torch.Tensor] = None
    last_div_h2: float = 0.0
    last_div_rff: float = 0.0
    active_risk_util: CaraRiskUtility = field(default_factory=lambda: PURE_MINIMAX)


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
        chunks_per_update: int = 1,
        max_lag: int = 1,
        lr: float = 3.0e-5,
        exploiter_lr: Optional[float] = None,
        gamma: float = 1.0,
        trace_lambda: float = 0.95,
        clip_rho_threshold: float = 1.0,
        clip_c_threshold: float = 1.0,
        max_grad_norm: float = 1.0,
        entropy_coef: float = 0.0003,
        entropy_coef_final: Optional[float] = None,
        exploiter_entropy_coef: Optional[float] = None,
        critic_coef: float = 1.0,
        normalize_adv: bool = True,
        bv_weight_init: float = 0.0,
        bv_weight_final: float = 0.0,
        kill_weight_init: float = 0.0,
        kill_weight_final: float = 0.0,
        psi_prob: float = 0.0,
        bot_profile: str = "princess_varied",
        include_legacy_anchor: bool = False,
        use_archetype_anchors: bool = True,
        anchor_prob: float = 0.25,
        mirror_prob: float = 0.15,
        nash_br_prob: float = 0.0,
        pfsp_p_exp: float = 2.0,
        pfsp_min_weight: float = 0.10,
        bootstrap_anchor_eval_matches: int = 0,
        exploiter_focus_prob: float = 0.15,
        exploiter_mirror_prob: float = 0.15,
        exploiter_pbrs_warmup_updates: int = 15,
        exploiter_pbrs_bv: float = 0.08,
        exploiter_pbrs_kill: float = 0.25,
        snapshot_every: int = 12,
        min_exploiter_updates: int = 24,
        max_exploiter_updates: int = 60,
        rolling_window: int = 64,
        main_exploiter_win_threshold: float = 0.60,
        league_exploiter_win_threshold: float = 0.65,
        max_snapshots: int = 24,
        online_payoff_decay: float = 0.98,
        tournament_matches: int = 32,
        tournament_top_k: int = 5,
        crossplay_matches: int = 32,
        dashboard_path: Optional[Path] = None,
        league_dir: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        resume_opt_state: Optional[Dict[str, Any]] = None,
        const_lr: bool = False,
        log_dir: Optional[Path] = None,
        seed: int = 42,
        max_rounds: int = 30,
        max_rounds_2sheet: Optional[int] = None,
        use_deployment: bool = False,
        force_mix: str = "uniform",
        skill_diversity: bool = False,
        max_gpu_temp: int = 54,
        critic_lr_mult: float = 2.5,
        kl_coef: float = 0.0,
        exploiter_kl_coef: Optional[float] = None,
        ref_ema_alpha: float = 0.015,
        exploiter_ref_ema_alpha: float = 0.05,
        paired_mirror_train: bool = False,
        stitch_prob: float = 0.0,
        asymmetric_prob: float = 0.0,
        freeform_bv_prob: float = 0.0,
        center_control_weight: float = 0.0,
        plr_replay_prob: float = 0.0,
        plr_capacity: int = 2048,
        plr_staleness_coef: float = 0.25,
        weight_decay: float = 1e-4,
        exploiter_div_h2_coef: float = 0.0,
        exploiter_div_rff_coef: float = 0.0,
        exploiter_div_anneal_frac: float = 0.65,
        div_buffer_size: int = 16384,
        exploiter_meta_mode: str = "off",
        exploiter_meta_gamma: float = 0.85,
        exploiter_meta_ucb_beta: float = 1.5,
    ) -> None:
        self.board_paths = list(board_paths)
        self.mech_paths = list(mech_paths)
        self.use_deployment = bool(use_deployment)
        self.force_mix = str(force_mix)
        self.skill_diversity = bool(skill_diversity)
        self.max_gpu_temp = int(max_gpu_temp)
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
        self.chunks_per_update = max(1, int(chunks_per_update))
        self.max_lag = int(max_lag)
        self.lr = float(lr)
        self.exploiter_lr = float(exploiter_lr if exploiter_lr is not None else max(lr * 1.5, 3.0e-5))
        self.entropy_coef = float(entropy_coef)
        self.entropy_coef_final = (
            float(entropy_coef) if entropy_coef_final is None else float(entropy_coef_final)
        )
        self.exploiter_entropy_coef = (
            float(exploiter_entropy_coef) if exploiter_entropy_coef is not None else None
        )
        self.bv_weight_init = float(bv_weight_init)
        self.bv_weight_final = float(bv_weight_final)
        self.kill_weight_init = float(kill_weight_init)
        self.kill_weight_final = float(kill_weight_final)
        self.bot_profile = bot_profile
        self.use_archetype_anchors = bool(use_archetype_anchors)
        self.anchor_prob = float(anchor_prob)
        self.mirror_prob = float(mirror_prob)
        self.nash_br_prob = max(0.0, min(1.0, float(nash_br_prob)))
        self.pfsp_p_exp = max(0.5, float(pfsp_p_exp))
        self.pfsp_min_weight = max(1e-4, float(pfsp_min_weight))
        self.bootstrap_anchor_eval_matches = max(0, int(bootstrap_anchor_eval_matches))
        self.exploiter_focus_prob = max(0.0, float(exploiter_focus_prob))
        self.exploiter_mirror_prob = max(0.0, min(0.5, float(exploiter_mirror_prob)))
        self.exploiter_pbrs_warmup_updates = max(0, int(exploiter_pbrs_warmup_updates))
        self.exploiter_pbrs_bv = max(0.0, float(exploiter_pbrs_bv))
        self.exploiter_pbrs_kill = max(0.0, float(exploiter_pbrs_kill))
        self.snapshot_every = max(1, int(snapshot_every))
        self.min_exploiter_updates = max(1, int(min_exploiter_updates))
        self.max_exploiter_updates = max(self.min_exploiter_updates, int(max_exploiter_updates))
        self.rolling_window = max(16, int(rolling_window))
        self.main_exploiter_win_threshold = float(main_exploiter_win_threshold)
        self.league_exploiter_win_threshold = float(league_exploiter_win_threshold)
        self.online_payoff_decay = float(online_payoff_decay)
        self.tournament_matches = max(0, int(tournament_matches))
        self.tournament_top_k = max(1, int(tournament_top_k))
        self.crossplay_matches = max(0, int(crossplay_matches))
        self.dashboard_path = dashboard_path
        self.checkpoint_path = checkpoint_path
        self.const_lr = bool(const_lr)
        self.critic_lr_mult = float(critic_lr_mult)
        self.clip_rho_threshold = float(clip_rho_threshold)
        self.clip_c_threshold = float(clip_c_threshold)
        self.max_grad_norm = float(max_grad_norm)
        self.weight_decay = float(weight_decay)
        self.kl_coef = float(kl_coef)
        self.exploiter_kl_coef = (
            float(exploiter_kl_coef) if exploiter_kl_coef is not None else float(kl_coef) * 0.5
        )
        self.ref_ema_alpha = float(ref_ema_alpha)
        self.exploiter_ref_ema_alpha = float(exploiter_ref_ema_alpha)
        self.paired_mirror_train = bool(paired_mirror_train)
        self.stitch_prob = float(stitch_prob)
        self.asymmetric_prob = float(asymmetric_prob)
        self.freeform_bv_prob = float(freeform_bv_prob)
        self.center_control_weight = float(center_control_weight)
        self.plr_replay_prob = max(0.0, min(1.0, float(plr_replay_prob)))
        self.plr_capacity = max(16, int(plr_capacity))
        self.plr_staleness_coef = max(0.0, min(1.0, float(plr_staleness_coef)))
        # Fix B5: Independent per-role PLRLevelStores so cold-reset CARA Exploiters never
        # overwrite Main's regret scores or advance Main's staleness clock.
        self.plr_stores: Dict[str, PLRLevelStore] = {}
        if self.plr_replay_prob > 0.0:
            for r_i, r_name in enumerate(self.roles):
                self.plr_stores[r_name] = PLRLevelStore(
                    capacity=self.plr_capacity,
                    replay_prob=self.plr_replay_prob,
                    staleness_coef=self.plr_staleness_coef,
                    seed=int(seed) + 2501 + r_i * 17,
                )
        self._resumed_plr_store: Optional[Dict[str, Any]] = None
        self._resumed_plr_stores: Dict[str, Dict[str, Any]] = {}
        self.seed = int(seed)
        self.max_rounds = int(max_rounds)
        self.max_rounds_2sheet = None if max_rounds_2sheet is None else int(max_rounds_2sheet)
        # Keep deterministic CRN tournament / anchor evaluations strictly at standard 30/45 rules
        # for real training runs (`max_rounds >= 15`), while honoring explicit tiny `max_rounds` in smoke tests.
        self.eval_max_rounds = max(int(max_rounds), 30) if int(max_rounds) >= 15 else int(max_rounds)
        self.exploiter_div_h2_coef = max(0.0, float(exploiter_div_h2_coef))
        self.exploiter_div_rff_coef = max(0.0, float(exploiter_div_rff_coef))
        self.exploiter_div_anneal_frac = max(0.0, min(1.0, float(exploiter_div_anneal_frac)))
        self.div_buffer_size = max(512, int(div_buffer_size))
        self.exploiter_meta_mode = str(exploiter_meta_mode or "off").strip().lower()
        self.exploiter_meta_gamma = float(exploiter_meta_gamma)
        self.exploiter_meta_ucb_beta = float(exploiter_meta_ucb_beta)
        self.meta_samplers: Dict[str, ExploiterRiskMetaSampler] = {}
        self._resumed_meta_samplers: Dict[str, Dict[str, Any]] = {}

        self.graph_kernel: Optional[RandomHeteroGraphKernel] = None
        self.main_occ_buffer: Optional[OccupancyRingBuffer] = None
        self.league_occ_buffer: Optional[OccupancyRingBuffer] = None
        if self.exploiter_div_rff_coef > 0.0:
            self.graph_kernel = RandomHeteroGraphKernel(
                hidden_dim=32,
                out_dim=128,
                num_layers=2,
                seed=202623,
                feature_dims=dict(main_agent.encoder.feature_dims),
                context_dim=int(main_agent.encoder.context_dim),
                action_dim=int(main_agent.action_feature_dim),
                edge_attr_dims=dict(main_agent.encoder.edge_attr_dims),
            ).to(device)
            self.main_occ_buffer = OccupancyRingBuffer(capacity=self.div_buffer_size, dim=128)
            self.league_occ_buffer = OccupancyRingBuffer(capacity=self.div_buffer_size, dim=128)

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
        self._role_shaping: Dict[str, Tuple[float, float]] = {
            r: (
                (self.bv_weight_init, self.kill_weight_init)
                if r == "main"
                else (
                    (self.exploiter_pbrs_bv, self.exploiter_pbrs_kill)
                    if self.exploiter_pbrs_warmup_updates > 0
                    else (self.bv_weight_init, self.kill_weight_init)
                )
            )
            for r in self.roles
        }
        self.rng = random.Random(seed)
        self.snapshot_cache = SnapshotGPUCache(
            main_agent,
            device=device,
            max_cached=28,
            shared_lock=self._shared_infer_lock,
        )

        # Exploiter reset prior (CPU RAM copy of clean Stage 0 BC or Stage 1 prior weights)
        if exploiter_prior_state_dict is not None:
            self.exploiter_prior_sd = {k: v.detach().cpu().clone() for k, v in exploiter_prior_state_dict.items()}
        else:
            self.exploiter_prior_sd = {k: v.detach().cpu().clone() for k, v in main_agent.state_dict().items()}

        self.league = EloLeague(
            k_factor=24.0,
            bot_profile=bot_profile,
            include_legacy_anchor=include_legacy_anchor,
            include_hard_tactical_anchor=True,
            use_archetype_anchors=self.use_archetype_anchors,
            max_snapshots=max_snapshots,
            online_decay=self.online_payoff_decay,
        )
        # Separate stationary deterministic tournament payoff matrix (zero discounting, exact BT MLE)
        self.eval_payoff = PayoffMatrix(
            k_factor=24.0,
            online_decay=1.0,
            non_stationary_entities=(),
        )
        for anc in self.league.anchors():
            self.eval_payoff.register_entity(anc.name, initial_elo=anc.elo, fixed_elo=True)

        # Optional resume of existing league_state.json + snapshots
        self._main_snap_counter = 0
        self._resumed_role_meta: Dict[str, Dict[str, Any]] = {}
        self._prev_pfsp_dist: Dict[str, float] = {}
        self._non_active_role_steps: int = 0
        self._eval_scratch_agent: Optional[MegaMekAgent] = None
        if self.league_dir is not None and (self.league_dir / "league_state.json").is_file():
            self._load_league_state()
        if self.plr_stores:
            for r_name in list(self.plr_stores.keys()):
                src_dict = self._resumed_plr_stores.get(r_name)
                if src_dict is None and r_name == "main" and self._resumed_plr_store is not None:
                    src_dict = self._resumed_plr_store
                if src_dict is not None:
                    restored = PLRLevelStore.from_dict(src_dict)
                    restored.capacity = self.plr_capacity
                    restored.replay_prob = self.plr_replay_prob
                    restored.staleness_coef = self.plr_staleness_coef
                    self.plr_stores[r_name] = restored
            if any(len(s) > 0 for s in self.plr_stores.values()):
                summary = ", ".join(f"{r}={len(s)}" for r, s in self.plr_stores.items())
                print(
                    f"[NashLeague] Resumed per-role PLRLevelStores ({summary}, "
                    f"replay_prob={self.plr_replay_prob:.2f})",
                    flush=True,
                )
        for r_name, r_meta in self._resumed_role_meta.items():
            if r_name not in self.roles:
                self._non_active_role_steps += int(r_meta.get("total_env_steps", 0))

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

            role_rff_model: Optional[RFFOccupancyModel] = None
            if role != "main" and self.exploiter_div_rff_coef > 0.0:
                role_rff_model = RFFOccupancyModel(
                    in_dim=128,
                    rff_dim=512,
                    lam=0.05,
                    seed=202624 + r_idx,
                    device=device,
                )
            engine = ImpalaEngine(
                agent=r_agent,
                device=device,
                lr=r_lr,
                max_lag=self.max_lag,
                gamma=gamma,
                trace_lambda=trace_lambda,
                clip_rho_threshold=self.clip_rho_threshold,
                clip_c_threshold=self.clip_c_threshold,
                entropy_coef=(
                    self.entropy_coef
                    if (role == "main" or self.exploiter_entropy_coef is None)
                    else self.exploiter_entropy_coef
                ),
                critic_coef=critic_coef,
                normalize_adv=normalize_adv,
                envs_per_step=envs_per_step,
                microbatch_size=microbatch_size,
                accum_chunks=accum_chunks,
                max_grad_norm=self.max_grad_norm,
                weight_decay=self.weight_decay,
                resume_opt_state=r_opt,
                shared_infer_lock=self._shared_infer_lock,
                role_name=role,
                seed=self.seed + r_idx * 101,
                critic_lr_mult=self.critic_lr_mult,
                kl_coef=self.kl_coef if role == "main" else self.exploiter_kl_coef,
                ref_ema_alpha=self.ref_ema_alpha if role == "main" else self.exploiter_ref_ema_alpha,
                max_gpu_temp=self.max_gpu_temp,
                div_h2_coef=0.0 if role == "main" else self.exploiter_div_h2_coef,
                div_rff_coef=0.0 if role == "main" else self.exploiter_div_rff_coef,
                rff_model=role_rff_model,
            )
            engine.total_env_steps = int(rmeta.get("total_env_steps", 0))
            init_bv, init_kill = self._role_shaping[role]
            backend = RustSimBackend(
                num_envs=self.num_envs,
                board_paths=self.board_paths,
                mech_paths=self.mech_paths,
                team_size=self.team_size,
                team_sizes=self.team_sizes,
                mode="two_player",
                bot_profile=self.bot_profile,
                bv_weight=init_bv,
                kill_weight=init_kill,
                gamma=gamma,
                psi_prob=psi_prob,
                psi_max_pool=64,
                seed=self.seed + 1000 + r_idx * 313,
                max_rounds=self.max_rounds,
                max_rounds_2sheet=self.max_rounds_2sheet,
                use_deployment=self.use_deployment,
                force_mix=self.force_mix,
                skill_diversity=self.skill_diversity,
                paired_mirror=self.paired_mirror_train,
                stitch_prob=self.stitch_prob,
                asymmetric_prob=self.asymmetric_prob,
                freeform_bv_prob=self.freeform_bv_prob,
                center_control_weight=self.center_control_weight,
            )
            # Initialize per-role outer-loop 1D CARA risk meta-sampler (strictly Exploiter-only!)
            init_risk_util = PURE_MINIMAX
            if role != "main" and self.exploiter_meta_mode != "off":
                if role in self._resumed_meta_samplers:
                    sampler = ExploiterRiskMetaSampler.from_dict(self._resumed_meta_samplers[role])
                    sampler.mode = self.exploiter_meta_mode
                    sampler.gamma_meta = self.exploiter_meta_gamma
                    sampler.beta_ucb = self.exploiter_meta_ucb_beta
                else:
                    sampler = ExploiterRiskMetaSampler(
                        role=role,
                        mode=self.exploiter_meta_mode,
                        gamma_meta=self.exploiter_meta_gamma,
                        beta_ucb=self.exploiter_meta_ucb_beta,
                        seed=self.seed + 7000 + r_idx * 137,
                    )
                self.meta_samplers[role] = sampler
                if rmeta.get("active_risk_util"):
                    init_risk_util = CaraRiskUtility.from_dict(rmeta["active_risk_util"])
                else:
                    init_risk_util = sampler.sample_next()
                print(
                    f"[NashLeague] Outer-loop CARA risk ({role}, mode={self.exploiter_meta_mode}): "
                    f"gen={int(rmeta.get('gen_idx', 1))} -> {init_risk_util.label} "
                    f"(eta={init_risk_util.eta:+.2f}, draw={init_risk_util.draw_payoff:+.3f}, "
                    f"p*={init_risk_util.breach_threshold:.1%}, src={init_risk_util.source})",
                    flush=True,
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
                shaping_provider=self._make_shaping_provider(role),
                draw_payoff_provider=self._make_draw_payoff_provider(role),
                opp_agent_template=main_agent,
                snapshot_cache=self.snapshot_cache,
                device=device,
                graph_kernel=self.graph_kernel,
                plr_store=self.plr_stores.get(role),
                paired_mirror=self.paired_mirror_train,
            )
            self.trackers[role] = _RoleTracker(
                role=role,
                engine=engine,
                backend=backend,
                worker=worker,
                updates_done=int(rmeta.get("updates_done", 0)),
                gen_idx=int(rmeta.get("gen_idx", 1)),
                gen_updates=int(rmeta.get("gen_updates", 0)),
                rolling_scores=deque(
                    (float(x) for x in (rmeta.get("rolling_scores") or [])),
                    maxlen=self.rolling_window,
                ),
                peak_rolling_wr=float(rmeta.get("peak_rolling_wr", 0.0)),
                div_synced_gen=int(rmeta.get("div_synced_gen", 0)),
                active_risk_util=init_risk_util,
            )

        # Restore persisted RFF occupancy buffers & stationary Exploiter diversity snapshots if resuming
        if self.league_dir is not None and (self.league_dir / "rff_state.pt").is_file():
            self._load_rff_state()

    @property
    def plr_store(self) -> Optional[PLRLevelStore]:
        """Primary `main` role PLR store (backward-compatible accessor over `self.plr_stores`)."""
        return self.plr_stores.get("main")

    def _refresh_member_nash_weights(self, use_online_aug: bool = True) -> Dict[str, float]:
        """
        Compute live Empirical Nash weights over `["main"] + league.members` and write them
        onto `m.nash_weight` (Fix B3). Uses exact stationary `eval_payoff` whenever available,
        smoothly blending recency-weighted online `league.payoff` for moving `"main"` (when
        `use_online_aug=True` and online games >= 8) and newly created snapshots/exploiters so
        `m.nash_weight` stays accurate between full tournaments.
        """
        with self._league_lock:
            members = list(self.league.members)
            names = ["main"] + [m.name for m in members]
            k = len(names)
            if k <= 1:
                return {}
            mat = np.zeros((k, k), dtype=np.float64)
            for i in range(k):
                ni = names[i]
                for j in range(i + 1, k):
                    nj = names[j]
                    has_ev = self.eval_payoff.games_between(ni, nj) > 0
                    onl_g = self.league.payoff.games_between(ni, nj)
                    if has_ev:
                        p = self.eval_payoff.win_prob(ni, nj)
                        if use_online_aug and (ni == "main" or nj == "main") and onl_g >= 8:
                            p = 0.60 * p + 0.40 * self.league.payoff.win_prob(ni, nj)
                    elif onl_g >= 4:
                        p = self.league.payoff.win_prob(ni, nj)
                    else:
                        p = 0.5
                    val = 2.0 * float(p) - 1.0
                    mat[i, j] = val
                    mat[j, i] = -val
            sigma, _ = solve_symmetric_nash(mat, iterations=2000)
            nash_w = {names[i]: float(sigma[i]) for i in range(k)}
            for m in members:
                m.nash_weight = nash_w.get(m.name, 0.0)
            return nash_w

    def _populate_anchor_crossplay_eval(self, seed: int = 19999, matches: Optional[int] = None) -> int:
        """
        Fill all missing Rust anchor-vs-anchor pairs in `self.eval_payoff` via pure-CPU
        deterministic CRN evaluation (Fix B8, ~5s total once forever, lifting XPlay -> 100%).
        """
        n_m = self.crossplay_matches if matches is None else max(0, int(matches))
        if n_m <= 0:
            return 0
        with self._league_lock:
            anchors = list(self.league.anchors())
        pairs_done = 0
        for i in range(len(anchors)):
            for j in range(i + 1, len(anchors)):
                a, b = anchors[i], anchors[j]
                if self.eval_payoff.games_between(a.name, b.name) >= n_m:
                    continue
                res_ab = evaluate_bot_vs_bot_rust(
                    a,
                    b,
                    self.board_paths,
                    self.mech_paths,
                    num_matches=n_m,
                    team_size=self.team_size,
                    team_sizes=self.team_sizes,
                    seed=seed + 21000 + i * 101 + j * 19,
                    max_rounds=self.eval_max_rounds,
                    use_deployment=self.use_deployment,
                    force_mix=self.force_mix,
                    skill_diversity=self.skill_diversity,
                    paired_mirror=True,
                    stitch_prob=self.stitch_prob,
                    asymmetric_prob=self.asymmetric_prob,
                    freeform_bv_prob=self.freeform_bv_prob,
                )
                self.eval_payoff.set_pair_counts(
                    a.name, b.name, res_ab["wins"], res_ab["losses"], res_ab["draws"]
                )
                pairs_done += 1
        if pairs_done > 0 and self.league_dir is not None:
            self.save_league_state(save_exploiters=False)
        return pairs_done

    def bootstrap_initial_nash_eval(self, seed: int = 19999) -> None:
        """
        Fast u=0 stationary CRN seeding pass (Fixes B3 & B8): populates the pure-CPU 6x6
        Rust anchor submatrix (~5s) + `bootstrap_anchor_eval_matches` of `main` vs each
        Rust anchor (~60-90s) so `eval_payoff`, anchored BT Elos, and dense `m.nash_weight`
        are 100% live BEFORE Update 1. Skipped automatically on resume if already seeded.
        """
        if self.bootstrap_anchor_eval_matches <= 0:
            return
        with self._league_lock:
            anchors = list(self.league.anchors())
            main_tr = self.trackers["main"]
            already_seeded = all(
                self.eval_payoff.games_between("main", a.name) > 0 for a in anchors
            )
            has_snap0 = any(m.name == "main_snap_000" for m in self.league.members)
            is_fresh_main = main_tr.updates_done == 0
        if already_seeded:
            self._populate_anchor_crossplay_eval(
                seed=seed, matches=max(self.bootstrap_anchor_eval_matches, self.crossplay_matches)
            )
            self._refresh_member_nash_weights(use_online_aug=False)
            return

        t0 = time.perf_counter()
        anc_m = max(self.bootstrap_anchor_eval_matches, self.crossplay_matches)
        anc_pairs = self._populate_anchor_crossplay_eval(seed=seed, matches=anc_m)
        t_anc = time.perf_counter() - t0

        main_agent = main_tr.engine.learner_agent
        wr_str_parts: List[str] = []
        for idx, anc in enumerate(anchors):
            h2h = evaluate_head_to_head_rust(
                main_agent,
                anc,
                self.board_paths,
                self.mech_paths,
                num_matches=self.bootstrap_anchor_eval_matches,
                team_size=self.team_size,
                team_sizes=self.team_sizes,
                device=self.device,
                seed=seed + 31000 + idx * 131,
                max_rounds=self.eval_max_rounds,
                snapshot_cache=None,
                infer_lock=self._shared_infer_lock,
                use_deployment=self.use_deployment,
                force_mix=self.force_mix,
                skill_diversity=self.skill_diversity,
                paired_mirror=True,
                stitch_prob=self.stitch_prob,
                asymmetric_prob=self.asymmetric_prob,
                freeform_bv_prob=self.freeform_bv_prob,
            )
            self.eval_payoff.set_pair_counts("main", anc.name, h2h["wins"], h2h["losses"], h2h["draws"])
            if has_snap0 and is_fresh_main and self.eval_payoff.games_between("main_snap_000", anc.name) == 0:
                # At u=0, main_snap_000 has bit-identical weights to main — reuse exact anchor row!
                self.eval_payoff.set_pair_counts("main_snap_000", anc.name, h2h["wins"], h2h["losses"], h2h["draws"])
            wr_str_parts.append(f"{anc.bot_profile}={h2h['score_rate']:.0%}")
            if self.max_gpu_temp > 0:
                enforce_gpu_thermal_guard(self.max_gpu_temp)

        with self._league_lock:
            eval_entities = ["main"] + [m.name for m in self.league.members if self.eval_payoff.records.get(m.name)]
            det_elos, _ = self.eval_payoff.compute_bradley_terry(
                eval_entities, anchor_name=self.league.anchor_name, anchor_elo=1200.0, prior_strength=0.25
            )
            for m in self.league.members:
                if m.name in det_elos:
                    m.elo = det_elos[m.name]
        nash_w = self._refresh_member_nash_weights(use_online_aug=False)
        top_nash = sorted([(k, v) for k, v in nash_w.items() if v > 0.01], key=lambda x: -x[1])
        nash_desc = ", ".join(f"{k}={v:.0%}" for k, v in top_nash[:5]) or "uniform"
        dt = time.perf_counter() - t0
        print(
            f"[NashLeague u=0 Seed] {anc_pairs} CPU anchor pairs ({t_anc:.1f}s) + "
            f"{self.bootstrap_anchor_eval_matches}m x {len(anchors)} main-vs-anchor ({dt:.1f}s total) | "
            f"MainDetElo={det_elos.get('main', 1200.0):.1f} | "
            f"WR({', '.join(wr_str_parts)}) | NashSupport=[{nash_desc}]",
            flush=True,
        )
        if self.league_dir is not None:
            self.save_league_state(save_exploiters=False)

    def _build_rl_diversity_mixture(
        self, role: str, max_k: int = 4
    ) -> List[Tuple[Dict[str, torch.Tensor], float]]:
        """
        Build the RL-only population mixture `pi_div_ref = sum_j w_j pi^(j)` (strictly excluding
        non-RL Rust bot anchors, matching Liu et al. Eq. 2):
          - `main_exploiter`: `Main` in Gen-1; `0.70 Main + 0.30 latest ME snap` in Gen-2+ so
            new ME generations must find novel exploits rather than repeating Gen-1.
          - `league_exploiter`: up to `max_k` distinct RL policies (`Main`, latest `ME` snap or
            live `ME`, latest prior `LE` snap, highest-Nash `main_snap`), weighted by
            `0.5 * w_Nash^RL + 0.5 / K` so `LE` is pushed strictly orthogonal to the entire RL pool.
        """
        main_sd = self.trackers["main"].engine.learner_agent.state_dict()
        with self._league_lock:
            me_snaps = [m for m in self.league.snapshots(["main_exploiter_snap"]) if m.state_dict is not None]
            le_snaps = [m for m in self.league.snapshots(["league_exploiter_snap"]) if m.state_dict is not None]
            main_snaps = [m for m in self.league.snapshots(["main_snap"]) if m.state_dict is not None]
            nash_src = self.eval_payoff if self.eval_payoff.records else self.league.payoff
            pool_names = ["main"] + [m.name for m in self.league.members]
            nash_w, _ = nash_src.compute_pool_nash(pool_names, iterations=1000)

        if role == "main_exploiter":
            if me_snaps:
                return [(main_sd, 0.70), (me_snaps[-1].state_dict, 0.30)]  # type: ignore[list-item]
            return [(main_sd, 1.0)]

        # league_exploiter: RL-only population mixture across distinct league roles
        named_sds: List[Tuple[str, Dict[str, torch.Tensor]]] = [("main", main_sd)]
        if me_snaps:
            named_sds.append((me_snaps[-1].name, me_snaps[-1].state_dict))  # type: ignore[arg-type]
        elif "main_exploiter" in self.trackers and self.trackers["main_exploiter"].updates_done >= 4:
            named_sds.append(
                ("main_exploiter", self.trackers["main_exploiter"].engine.learner_agent.state_dict())
            )
        if le_snaps:
            named_sds.append((le_snaps[-1].name, le_snaps[-1].state_dict))  # type: ignore[arg-type]
        if len(named_sds) < max_k and main_snaps:
            # Prefer highest-Nash historical main_snap (skipping main_snap_000 if newer snaps exist)
            cand_ms = main_snaps[1:] if len(main_snaps) > 1 else main_snaps
            best_ms = max(cand_ms, key=lambda m: (nash_w.get(m.name, 0.0), m.created_update))
            named_sds.append((best_ms.name, best_ms.state_dict))  # type: ignore[arg-type]

        named_sds = named_sds[:max_k]
        k = len(named_sds)
        raw_nw = [max(0.0, float(nash_w.get(name, 0.0))) for name, _ in named_sds]
        sum_nw = sum(raw_nw)
        if sum_nw > 1e-8:
            rl_nw = [w / sum_nw for w in raw_nw]
            weights = [0.5 * wn + 0.5 / float(k) for wn in rl_nw]
        else:
            weights = [1.0 / float(k) for _ in range(k)]
        tot = sum(weights)
        return [(sd, w / max(tot, 1e-12)) for (_, sd), w in zip(named_sds, weights)]

    def _refresh_exploiter_diversity(self, role: str) -> None:
        """
        Freeze a stationary generation RL population mixture (Bonus 1 Squared Hellinger reference)
        and refit ONE exact closed-form Cholesky RFF GP posterior factor (Bonus 2) strictly ONCE
        per Exploiter generation (`< 5 ms` GPU, zero SGD, zero mid-generation drift).
        """
        if role == "main" or role not in self.trackers:
            return
        if self.exploiter_div_h2_coef <= 0.0 and self.exploiter_div_rff_coef <= 0.0:
            return
        tr = self.trackers[role]
        ref_mix = self._build_rl_diversity_mixture(role) if self.exploiter_div_h2_coef > 0.0 else None
        with self._shared_infer_lock:
            tr.engine.set_diversity_snapshot(ref_mixture=ref_mix)
            if self.exploiter_div_rff_coef > 0.0 and tr.engine.rff_model is not None:
                buf = (
                    self.main_occ_buffer
                    if role == "main_exploiter"
                    else self.league_occ_buffer
                )
                if buf is not None and len(buf) >= 256:
                    ok = tr.engine.rff_model.fit_snapshot(buf.get_all(), min_samples=256)
                    if ok:
                        tr.div_synced_gen = tr.gen_idx
                elif self.exploiter_div_h2_coef > 0.0:
                    # Sync H2 immediately even before buffer reaches 256 samples; RFF refits once ready
                    pass
            elif self.exploiter_div_h2_coef > 0.0:
                tr.div_synced_gen = tr.gen_idx

    def _save_rff_state(self) -> None:
        if self.league_dir is None:
            return
        if self.exploiter_div_h2_coef <= 0.0 and self.exploiter_div_rff_coef <= 0.0:
            return
        payload: Dict[str, Any] = {
            "main_occ_buffer": None if self.main_occ_buffer is None else self.main_occ_buffer.state_dict(),
            "league_occ_buffer": None if self.league_occ_buffer is None else self.league_occ_buffer.state_dict(),
            "roles": {},
        }
        for r, tr in self.trackers.items():
            if r == "main":
                continue
            mix_saved = [
                ({k: v.detach().cpu() for k, v in m.state_dict().items()}, float(w))
                for m, w in zip(tr.engine.div_ref_agents, tr.engine.div_ref_weights)
            ]
            payload["roles"][r] = {
                "div_synced_gen": int(tr.div_synced_gen),
                "rff_model": None if tr.engine.rff_model is None else tr.engine.rff_model.state_dict(),
                "div_ref_mixture": mix_saved if mix_saved else None,
            }
        tmp = self.league_dir / "rff_state.pt.tmp"
        dst = self.league_dir / "rff_state.pt"
        torch.save(payload, tmp)
        tmp.replace(dst)

    def _load_rff_state(self) -> None:
        assert self.league_dir is not None
        path = self.league_dir / "rff_state.pt"
        if not path.is_file():
            return
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if self.main_occ_buffer is not None and payload.get("main_occ_buffer"):
                self.main_occ_buffer.load_state_dict(payload["main_occ_buffer"])
            if self.league_occ_buffer is not None and payload.get("league_occ_buffer"):
                self.league_occ_buffer.load_state_dict(payload["league_occ_buffer"])
            for r, r_st in (payload.get("roles") or {}).items():
                if r not in self.trackers:
                    continue
                tr = self.trackers[r]
                tr.div_synced_gen = int(r_st.get("div_synced_gen", tr.div_synced_gen))
                if tr.engine.rff_model is not None and r_st.get("rff_model"):
                    tr.engine.rff_model.load_state_dict(r_st["rff_model"])
                if r_st.get("div_ref_mixture"):
                    tr.engine.set_diversity_snapshot(ref_mixture=r_st["div_ref_mixture"])
                elif r_st.get("div_ref_sd") is not None:
                    tr.engine.set_diversity_snapshot(main_state_dict=r_st["div_ref_sd"])
        except Exception as exc:
            print(f"[NashLeague] Warning: could not restore {path} ({exc}); will refit cleanly.", flush=True)

    def _make_shaping_provider(self, role: str):
        def _provide() -> Tuple[float, float]:
            with self._shaping_lock:
                return self._role_shaping.get(role, (self.bv_weight_init, self.kill_weight_init))
        return _provide

    def _make_draw_payoff_provider(self, role: str):
        if role == "main" or self.exploiter_meta_mode == "off":
            return None

        def _provide() -> float:
            with self._shaping_lock:
                tr = self.trackers.get(role)
                return float(tr.active_risk_util.draw_payoff) if tr is not None else 0.0

        return _provide

    def _set_role_shaping(self, role: str, bv_w: float, kill_w: float) -> None:
        with self._shaping_lock:
            self._role_shaping[role] = (float(bv_w), float(kill_w))

    def _make_opponent_selector(self, role: str):
        local_rng = random.Random(self.seed + hash(role) % 10000)
        # Stratified PFSP snapshot palette (K=3 i.i.d. PFSP draws refreshed every 16 episode assignments):
        # preserves exact marginal P(J = j) == p_PFSP(j) and strict episode-bound locking while keeping
        # concurrent frozen-snapshot GPU batches fused (~6 envs/batch instead of 15 batch=1 launches).
        palette_states: Dict[str, Dict[str, Any]] = {}

        def _pick_snapshot(pool_snaps: List[LeagueMember], mode: str = "hard", key: str = "all") -> LeagueMember:
            p_exp = self.pfsp_p_exp if mode == "hard" else 2.0
            min_w = self.pfsp_min_weight if mode == "hard" else 0.10
            ev_pf = self.eval_payoff if (role == "main" and mode == "hard") else None
            if len(pool_snaps) <= 3:
                return self.league.payoff.sample_pfsp(
                    role, pool_snaps, local_rng, p_exp=p_exp, min_weight=min_w, mode=mode, eval_payoff=ev_pf
                )
            ps = palette_states.setdefault(f"{key}:{mode}", {"snaps": [], "draws_left": 0})
            cur_names = {m.name for m in pool_snaps}
            if ps["draws_left"] <= 0 or not all(m.name in cur_names for m in ps["snaps"]):
                ps["snaps"] = [
                    self.league.payoff.sample_pfsp(
                        role, pool_snaps, local_rng, p_exp=p_exp, min_weight=min_w, mode=mode, eval_payoff=ev_pf
                    )
                    for _ in range(3)
                ]
                ps["draws_left"] = 16
            ps["draws_left"] -= 1
            return local_rng.choice(ps["snaps"])

        def _member_to_assignment(m: LeagueMember) -> OpponentAssignment:
            if m.is_rust_bot:
                return OpponentAssignment(name=m.name, is_rust_bot=True, bot_profile=m.bot_profile)
            return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)

        def _select() -> OpponentAssignment:
            with self._league_lock:
                anchors = self.league.anchors()
                all_snaps = self.league.snapshots()
                main_snaps = self.league.snapshots(["main_snap"])
                exploiter_snaps = [m for m in all_snaps if m.kind != "main_snap"]
                main_replica = self.trackers["main"].engine.replica

                if role == "main":
                    u = local_rng.random()
                    if u < self.mirror_prob:
                        return OpponentAssignment(name="main_live", live_replica=main_replica)
                    # Fixes B1 & B2: Unified PSRO Empirical Nash Best-Response + Sharp Unified-Pool PFSP
                    # (zero hard-coded 35% anchor cap or NN-only wall!).
                    if self.nash_br_prob > 0.0:
                        all_opps = anchors + all_snaps
                        if not all_opps:
                            return OpponentAssignment(name="main_live", live_replica=main_replica)
                        if u < self.mirror_prob + self.nash_br_prob:
                            nash_cands = [m for m in all_opps if m.nash_weight > 1e-4]
                            if nash_cands:
                                pick = local_rng.choices(
                                    nash_cands, weights=[m.nash_weight for m in nash_cands], k=1
                                )[0]
                                return _member_to_assignment(pick)
                        # Sharp unified-pool f_hard PFSP (exact marginal across anchors U all_snaps,
                        # preserving GPU batch fusion via `_pick_snapshot` when drawing a snapshot).
                        anc_w = (
                            sum(
                                self.league.payoff.pfsp_weights(
                                    "main",
                                    [a.name for a in anchors],
                                    p_exp=self.pfsp_p_exp,
                                    min_weight=self.pfsp_min_weight,
                                    mode="hard",
                                    eval_payoff=self.eval_payoff,
                                )
                            )
                            if anchors
                            else 0.0
                        )
                        snp_w = (
                            sum(
                                self.league.payoff.pfsp_weights(
                                    "main",
                                    [s.name for s in all_snaps],
                                    p_exp=self.pfsp_p_exp,
                                    min_weight=self.pfsp_min_weight,
                                    mode="hard",
                                    eval_payoff=self.eval_payoff,
                                )
                            )
                            if all_snaps
                            else 0.0
                        )
                        if anchors and (not all_snaps or local_rng.random() < anc_w / max(anc_w + snp_w, 1e-12)):
                            m = self.league.payoff.sample_pfsp(
                                "main",
                                anchors,
                                local_rng,
                                p_exp=self.pfsp_p_exp,
                                min_weight=self.pfsp_min_weight,
                                mode="hard",
                                eval_payoff=self.eval_payoff,
                            )
                            return _member_to_assignment(m)
                        if all_snaps:
                            m = _pick_snapshot(all_snaps, mode="hard", key="all")
                            return _member_to_assignment(m)
                        return OpponentAssignment(name="main_live", live_replica=main_replica)

                    # Legacy bucketed mixture (preserved when nash_br_prob == 0.0 for B2.1-B2.4 configs)
                    if u < self.mirror_prob + self.anchor_prob and anchors:
                        m = self.league.payoff.sample_pfsp(
                            "main",
                            anchors,
                            local_rng,
                            p_exp=self.pfsp_p_exp,
                            min_weight=self.pfsp_min_weight,
                            mode="hard",
                            eval_payoff=self.eval_payoff,
                        )
                        return OpponentAssignment(name=m.name, is_rust_bot=True, bot_profile=m.bot_profile)
                    if u < self.mirror_prob + self.anchor_prob + self.exploiter_focus_prob and all_snaps:
                        forgotten = [
                            m for m in main_snaps if self.league.payoff.win_prob("main", m.name) < 0.50
                        ]
                        focus_pool = list({m.name: m for m in (exploiter_snaps + forgotten)}.values())
                        if focus_pool:
                            m = _pick_snapshot(focus_pool, mode="hard", key="focus")
                            return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)
                    if all_snaps:
                        m = _pick_snapshot(all_snaps, mode="hard", key="all")
                        return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)
                    return OpponentAssignment(name="main_live", live_replica=main_replica)

                if role == "main_exploiter":
                    # Optional self-mirror (15%) for early BC-reset gradient flow + consolidation
                    if self.exploiter_mirror_prob > 0.0 and local_rng.random() < self.exploiter_mirror_prob:
                        return OpponentAssignment(
                            name="main_exploiter_live",
                            live_replica=self.trackers["main_exploiter"].engine.replica,
                        )
                    # AlphaStar adaptive f_var curriculum: if live Main crushes freshly reset ME (<25% WR),
                    # split 50/50 between live Main and f_var(MainSnaps); otherwise 80% live Main + 20% f_var.
                    p_vs_main = self.league.payoff.win_prob("main_exploiter", "main")
                    live_prob = 0.50 if (p_vs_main < 0.25 and main_snaps) else 0.80
                    if local_rng.random() < live_prob or not main_snaps:
                        return OpponentAssignment(name="main", live_replica=main_replica)
                    cand_main = main_snaps if p_vs_main < 0.25 else main_snaps[-6:]
                    m = _pick_snapshot(cand_main, mode="var", key="me_var")
                    return OpponentAssignment(name=m.name, frozen_state_dict=m.state_dict)

                # league_exploiter: 15% self-mirror + 30% Unexploited-Member Nash Focus (targeting
                # whichever pool member — graduated ME, prior LE, MainSnap, or Anchor — currently
                # holds stationary Nash weight!) + sharp unified f_hard PFSP.
                if self.exploiter_mirror_prob > 0.0 and local_rng.random() < self.exploiter_mirror_prob:
                    return OpponentAssignment(
                        name="league_exploiter_live",
                        live_replica=self.trackers["league_exploiter"].engine.replica,
                    )
                pool = all_snaps + anchors
                if not pool:
                    return OpponentAssignment(name="main", live_replica=main_replica)
                nash_cands = [m for m in pool if m.nash_weight > 1e-4]
                if nash_cands and local_rng.random() < 0.30:
                    m = local_rng.choices(
                        nash_cands, weights=[m.nash_weight for m in nash_cands], k=1
                    )[0]
                    return _member_to_assignment(m)
                anc_w = (
                    sum(
                        self.league.payoff.pfsp_weights(
                            "league_exploiter",
                            [a.name for a in anchors],
                            p_exp=self.pfsp_p_exp,
                            min_weight=self.pfsp_min_weight,
                            mode="hard",
                        )
                    )
                    if anchors
                    else 0.0
                )
                snp_w = (
                    sum(
                        self.league.payoff.pfsp_weights(
                            "league_exploiter",
                            [s.name for s in all_snaps],
                            p_exp=self.pfsp_p_exp,
                            min_weight=self.pfsp_min_weight,
                            mode="hard",
                        )
                    )
                    if all_snaps
                    else 0.0
                )
                if anchors and (not all_snaps or local_rng.random() < anc_w / max(anc_w + snp_w, 1e-12)):
                    m = self.league.payoff.sample_pfsp(
                        "league_exploiter",
                        anchors,
                        local_rng,
                        p_exp=self.pfsp_p_exp,
                        min_weight=self.pfsp_min_weight,
                        mode="hard",
                    )
                    return _member_to_assignment(m)
                m = _pick_snapshot(all_snaps, mode="hard", key="le_all")
                return _member_to_assignment(m)

        return _select

    def _append_history_event(self, event: Dict[str, Any]) -> None:
        if self.history_jsonl is None:
            return
        with open(self.history_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

    def save_league_state(self, save_exploiters: bool = True) -> None:
        if self.league_dir is None:
            return
        with self._league_lock:
            merged_roles: Dict[str, Any] = {
                r: dict(v) for r, v in self._resumed_role_meta.items() if r not in self.trackers
            }
            for r, tr in self.trackers.items():
                merged_roles[r] = {
                    "updates_done": tr.updates_done,
                    "total_env_steps": tr.engine.total_env_steps,
                    "gen_idx": tr.gen_idx,
                    "gen_updates": tr.gen_updates,
                    "peak_rolling_wr": tr.peak_rolling_wr,
                    "rolling_scores": list(tr.rolling_scores),
                    "div_synced_gen": tr.div_synced_gen,
                    "active_risk_util": tr.active_risk_util.to_dict(),
                }
            state = {
                "anchor_name": self.league.anchor_name,
                "main_snap_counter": self._main_snap_counter,
                "online_payoff_decay": self.online_payoff_decay,
                "payoff": self.league.payoff.to_dict(),
                "eval_payoff": self.eval_payoff.to_dict(),
                "prev_pfsp_dist": {k: round(float(v), 5) for k, v in self._prev_pfsp_dist.items()},
                "roles": merged_roles,
                "meta_samplers": {r: s.to_dict() for r, s in self.meta_samplers.items()},
                "plr_store": None if self.plr_store is None else self.plr_store.to_dict(),
                "plr_stores": {r: s.to_dict() for r, s in self.plr_stores.items()},
                "members": [
                    {
                        "name": m.name,
                        "kind": m.kind,
                        "elo": round(float(self.eval_payoff.elos.get(m.name, m.elo)), 3),
                        "det_elo": round(float(self.eval_payoff.elos.get(m.name, m.elo)), 3),
                        "det_elo_se": round(float(self.eval_payoff.elo_ses.get(m.name, 0.0)), 3),
                        "online_elo": round(float(self.league.payoff.elos.get(m.name, m.elo)), 3),
                        "online_elo_se": round(float(self.league.payoff.elo_ses.get(m.name, 0.0)), 3),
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
        if save_exploiters:
            for r, tr in self.trackers.items():
                if r != "main":
                    save_checkpoint_atomic(
                        self.league_dir / f"active_{r}.pt",
                        tr.engine.learner_agent,
                        tr.engine.optimizer,
                        meta={"role": r, "gen_idx": tr.gen_idx, "gen_updates": tr.gen_updates},
                    )
            self._save_rff_state()

    def _load_league_state(self) -> None:
        assert self.league_dir is not None
        path = self.league_dir / "league_state.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self._main_snap_counter = int(data.get("main_snap_counter", 0))
        self._resumed_role_meta = dict(data.get("roles") or {})
        self._resumed_meta_samplers = dict(data.get("meta_samplers") or {})
        self._resumed_plr_store = data.get("plr_store")
        self._resumed_plr_stores = dict(data.get("plr_stores") or {})
        self._prev_pfsp_dist = {str(k): float(v) for k, v in (data.get("prev_pfsp_dist") or {}).items()}
        self.league.payoff = PayoffMatrix.from_dict(data.get("payoff") or {})
        self.league.payoff.online_decay = self.online_payoff_decay
        if data.get("eval_payoff"):
            self.eval_payoff = PayoffMatrix.from_dict(data["eval_payoff"])
            self.eval_payoff.online_decay = 1.0
            self.eval_payoff.non_stationary_entities = set()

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
            det_main = self.eval_payoff.elos.get("main", self.league.main_elo)
            print(
                f"[NashLeague] Resumed {len(self.league.members)} pool members from {path} "
                f"(DetElo={det_main:.1f}, OnlineElo={self.league.main_elo:.1f})",
                flush=True,
            )

    def evaluate_league_tournament(
        self,
        cum_main_upd: int,
        seed: int = 19999,
        precomputed_anchor_ev: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run a clean, deterministic (`temp=0.0`), 50/50 mirrored round-robin tournament
        for live `main` against anchors, graduated Exploiters, and top-K historical
        `main_snap`s, updating the stationary `self.eval_payoff` matrix, solving exact
        Anchored Bradley–Terry GLM + Fisher 95% CIs on both `eval_payoff` and online
        `league.payoff`, and computing EWMA bias–variance diagnostics (`pfsp_lag_mae`,
        `pfsp_weight_tv`) plus deterministic tactical behavior telemetry.
        """
        t0 = time.perf_counter()
        main_agent = self.trackers["main"].engine.learner_agent
        anchor_name = self.league.anchor_name

        with self._league_lock:
            all_members = list(self.league.members)
            anchors = [m for m in all_members if m.is_rust_bot]
            exploiters = [
                m for m in all_members if not m.is_rust_bot and m.kind != "main_snap"
            ]
            main_snaps_all = [
                m for m in all_members if not m.is_rust_bot and m.kind == "main_snap"
            ]
            # Exclude same-update exact clones (`created_update == cum_main_upd`, when `cum_main_upd > 0`)
            # from live `main`'s H2H roster so `main` never wastes tournament games playing its own identical weights!
            main_snaps_for_main = [
                m for m in main_snaps_all if not (cum_main_upd > 0 and m.created_update == cum_main_upd)
            ]
            # Always include anchors, up to 6 most recent graduated exploiters, main_snap_000,
            # newest non-clone main_snap, and hardest/highest-Nash-weight main_snaps up to top_k.
            selected_snaps: List[LeagueMember] = []
            seen_names: set[str] = set()
            for m in anchors + exploiters[-6:]:
                if m.name not in seen_names:
                    selected_snaps.append(m)
                    seen_names.add(m.name)
            if main_snaps_for_main:
                for cand in (main_snaps_for_main[0], main_snaps_for_main[-1]):
                    if cand.name not in seen_names:
                        selected_snaps.append(cand)
                        seen_names.add(cand.name)
                ranked_rest = sorted(
                    [m for m in main_snaps_for_main if m.name not in seen_names],
                    key=lambda m: (
                        self.league.payoff.win_prob("main", m.name),
                        -m.created_update,
                    ),
                )
                for cand in ranked_rest[: max(0, self.tournament_top_k - 2)]:
                    selected_snaps.append(cand)
                    seen_names.add(cand.name)
            roster = selected_snaps
            # Include any freshly created same-update snapshot in stationary crossplay (against other snapshots/anchors)
            crossplay_roster = list(roster)
            for m in main_snaps_all:
                if m.name not in seen_names and m.created_update == cum_main_upd:
                    crossplay_roster.append(m)
            primary_anchor = next((a for a in anchors if a.name == anchor_name), anchors[0] if anchors else None)

        det_tac = TacticalTelemetry()
        det_wr_by_opp: Dict[str, float] = {}
        det_wr_vs_exploiters: Dict[str, float] = {}

        is_full_tournament = self.tournament_matches > 0
        if is_full_tournament:
            self.eval_payoff.clear_entity_records("main")
            for idx, opp in enumerate(roster):
                if opp.name == anchor_name and precomputed_anchor_ev is not None:
                    w = float(precomputed_anchor_ev["wins"])
                    l = float(precomputed_anchor_ev["losses"])
                    d = float(precomputed_anchor_ev["draws"])
                    score_rate = float(precomputed_anchor_ev["score_rate"])
                    self.eval_payoff.set_pair_counts("main", opp.name, w, l, d)
                    det_wr_by_opp[opp.name] = round(score_rate, 4)
                    continue
                h2h = evaluate_head_to_head_rust(
                    main_agent,
                    opp,
                    self.board_paths,
                    self.mech_paths,
                    num_matches=self.tournament_matches,
                    team_size=self.team_size,
                    team_sizes=self.team_sizes,
                    device=self.device,
                    seed=seed + idx * 131,
                    max_rounds=self.eval_max_rounds,
                    snapshot_cache=self.snapshot_cache,
                    infer_lock=self._shared_infer_lock,
                    use_deployment=self.use_deployment,
                    force_mix=self.force_mix,
                    skill_diversity=self.skill_diversity,
                    paired_mirror=True,
                    stitch_prob=self.stitch_prob,
                    asymmetric_prob=self.asymmetric_prob,
                    freeform_bv_prob=self.freeform_bv_prob,
                )
                self.eval_payoff.set_pair_counts("main", opp.name, h2h["wins"], h2h["losses"], h2h["draws"])
                det_tac.add_inplace(h2h["tactical"])
                det_wr_by_opp[opp.name] = round(float(h2h["score_rate"]), 4)
                if not opp.is_rust_bot and opp.kind != "main_snap":
                    det_wr_vs_exploiters[opp.name] = round(float(h2h["score_rate"]), 4)
                if self.max_gpu_temp > 0:
                    enforce_gpu_thermal_guard(self.max_gpu_temp)

            # Anchor every stationary frozen snapshot against primary_anchor ONCE using Common Random Numbers
            # so the Bradley–Terry Graph Laplacian is well-connected across generations.
            if primary_anchor is not None:
                for idx, opp in enumerate(crossplay_roster):
                    if opp.is_rust_bot or opp.state_dict is None:
                        continue
                    if self.eval_payoff.games_between(opp.name, primary_anchor.name) >= self.tournament_matches:
                        continue
                    if self._eval_scratch_agent is None:
                        self._eval_scratch_agent = copy.deepcopy(main_agent).to(self.device)
                        self._eval_scratch_agent.eval()
                    self._eval_scratch_agent.load_state_dict(
                        {k: v.to(self.device) for k, v in opp.state_dict.items()}
                    )
                    base_h2h = evaluate_head_to_head_rust(
                        self._eval_scratch_agent,
                        primary_anchor,
                        self.board_paths,
                        self.mech_paths,
                        num_matches=self.tournament_matches,
                        team_size=self.team_size,
                        team_sizes=self.team_sizes,
                        device=self.device,
                        seed=seed + 5000 + idx * 173,
                        max_rounds=self.eval_max_rounds,
                        snapshot_cache=None,
                        infer_lock=self._shared_infer_lock,
                        use_deployment=self.use_deployment,
                        force_mix=self.force_mix,
                        skill_diversity=self.skill_diversity,
                        paired_mirror=True,
                        stitch_prob=self.stitch_prob,
                        asymmetric_prob=self.asymmetric_prob,
                        freeform_bv_prob=self.freeform_bv_prob,
                    )
                    self.eval_payoff.set_pair_counts(
                        opp.name,
                        primary_anchor.name,
                        base_h2h["wins"],
                        base_h2h["losses"],
                        base_h2h["draws"],
                    )
                    if self.league_dir is not None:
                        self.save_league_state(save_exploiters=False)
                    if self.max_gpu_temp > 0:
                        enforce_gpu_thermal_guard(self.max_gpu_temp)

            # Cached one-time stationary cross-play between frozen snapshots (and non-primary anchors)
            # PLUS pure-CPU anchor-vs-anchor submatrix (Fix B8) so Regret Matching+ Empirical Nash
            # operates on a 100% dense antisymmetric payoff matrix!
            if self.crossplay_matches > 0:
                self._populate_anchor_crossplay_eval(seed=seed, matches=self.crossplay_matches)
                frozen_snaps = [m for m in crossplay_roster if not m.is_rust_bot and m.state_dict is not None]
                non_prim_anchors = [
                    m
                    for m in crossplay_roster
                    if m.is_rust_bot and (primary_anchor is None or m.name != primary_anchor.name)
                ]
                for s_i, snap in enumerate(frozen_snaps):
                    loaded_snap = False
                    for a_i, anc in enumerate(non_prim_anchors):
                        if self.eval_payoff.games_between(snap.name, anc.name) >= self.crossplay_matches:
                            continue
                        if self._eval_scratch_agent is None:
                            self._eval_scratch_agent = copy.deepcopy(main_agent).to(self.device)
                            self._eval_scratch_agent.eval()
                        if not loaded_snap:
                            self._eval_scratch_agent.load_state_dict(
                                {k: v.to(self.device) for k, v in snap.state_dict.items()}
                            )
                            loaded_snap = True
                        cp_h2h = evaluate_head_to_head_rust(
                            self._eval_scratch_agent,
                            anc,
                            self.board_paths,
                            self.mech_paths,
                            num_matches=self.crossplay_matches,
                            team_size=self.team_size,
                            team_sizes=self.team_sizes,
                            device=self.device,
                            seed=seed + 9000 + s_i * 97 + a_i * 31,
                            max_rounds=self.eval_max_rounds,
                            snapshot_cache=None,
                            infer_lock=self._shared_infer_lock,
                            use_deployment=self.use_deployment,
                            force_mix=self.force_mix,
                            skill_diversity=self.skill_diversity,
                            paired_mirror=True,
                            stitch_prob=self.stitch_prob,
                            asymmetric_prob=self.asymmetric_prob,
                            freeform_bv_prob=self.freeform_bv_prob,
                        )
                        self.eval_payoff.set_pair_counts(
                            snap.name, anc.name, cp_h2h["wins"], cp_h2h["losses"], cp_h2h["draws"]
                        )
                        if self.league_dir is not None:
                            self.save_league_state(save_exploiters=False)
                        if self.max_gpu_temp > 0:
                            enforce_gpu_thermal_guard(self.max_gpu_temp)

                for a_i in range(len(frozen_snaps)):
                    snap_a = frozen_snaps[a_i]
                    loaded_a = False
                    for b_i in range(a_i + 1, len(frozen_snaps)):
                        snap_b = frozen_snaps[b_i]
                        if self.eval_payoff.games_between(snap_a.name, snap_b.name) >= self.crossplay_matches:
                            continue
                        if self._eval_scratch_agent is None:
                            self._eval_scratch_agent = copy.deepcopy(main_agent).to(self.device)
                            self._eval_scratch_agent.eval()
                        if not loaded_a:
                            self._eval_scratch_agent.load_state_dict(
                                {k: v.to(self.device) for k, v in snap_a.state_dict.items()}
                            )
                            loaded_a = True
                        cp_h2h = evaluate_head_to_head_rust(
                            self._eval_scratch_agent,
                            snap_b,
                            self.board_paths,
                            self.mech_paths,
                            num_matches=self.crossplay_matches,
                            team_size=self.team_size,
                            team_sizes=self.team_sizes,
                            device=self.device,
                            seed=seed + 12000 + a_i * 193 + b_i * 37,
                            max_rounds=self.eval_max_rounds,
                            snapshot_cache=self.snapshot_cache,
                            infer_lock=self._shared_infer_lock,
                            use_deployment=self.use_deployment,
                            force_mix=self.force_mix,
                            skill_diversity=self.skill_diversity,
                            paired_mirror=True,
                            stitch_prob=self.stitch_prob,
                            asymmetric_prob=self.asymmetric_prob,
                            freeform_bv_prob=self.freeform_bv_prob,
                        )
                        self.eval_payoff.set_pair_counts(
                            snap_a.name, snap_b.name, cp_h2h["wins"], cp_h2h["losses"], cp_h2h["draws"]
                        )
                        if self.league_dir is not None:
                            self.save_league_state(save_exploiters=False)
                        if self.max_gpu_temp > 0:
                            enforce_gpu_thermal_guard(self.max_gpu_temp)

        with self._league_lock:
            all_member_names = [m.name for m in self.league.members]
            online_entities = ["main"] + [r for r in self.roles if r != "main"] + all_member_names
            online_elos, online_ses = self.league.payoff.compute_bradley_terry(
                online_entities,
                anchor_name=anchor_name,
                anchor_elo=1200.0,
                prior_strength=0.25,
            )

            eval_entity_set = {"main"} | {m.name for m in roster} | set(self.eval_payoff.records.keys())
            eval_entities = ["main"] + sorted(n for n in eval_entity_set if n != "main")
            det_elos, det_ses = self.eval_payoff.compute_bradley_terry(
                eval_entities,
                anchor_name=anchor_name,
                anchor_elo=1200.0,
                prior_strength=0.25,
            )

            # Sync member display Elos to stationary deterministic BT when evaluated
            for m in self.league.members:
                if m.name in det_elos and self.eval_payoff.records.get(m.name):
                    m.elo = det_elos[m.name]
                elif m.name in online_elos:
                    m.elo = online_elos[m.name]

            # EWMA bias diagnostic: MAE between discounted online win_prob and deterministic ground truth
            lag_diffs: List[float] = []
            for opp in roster:
                if (
                    self.eval_payoff.games_between("main", opp.name) > 0
                    and self.league.payoff.games_between("main", opp.name) > 0
                ):
                    p_online = self.league.payoff.win_prob("main", opp.name)
                    p_det = self.eval_payoff.win_prob("main", opp.name)
                    lag_diffs.append(abs(p_online - p_det))
            pfsp_lag_mae = float(sum(lag_diffs) / len(lag_diffs)) if lag_diffs else 0.0

            # EWMA variance / turnover diagnostic: TV distance of Main's PFSP distribution
            cur_pfsp = self.league.payoff.pfsp_distribution(
                "main",
                all_member_names,
                p_exp=self.pfsp_p_exp,
                min_weight=self.pfsp_min_weight,
                eval_payoff=self.eval_payoff,
            )
            if self._prev_pfsp_dist:
                union_k = set(cur_pfsp.keys()) | set(self._prev_pfsp_dist.keys())
                pfsp_weight_tv = 0.5 * sum(
                    abs(cur_pfsp.get(k, 0.0) - self._prev_pfsp_dist.get(k, 0.0)) for k in union_k
                )
            else:
                pfsp_weight_tv = 0.0
            self._prev_pfsp_dist = cur_pfsp

            roster_names = [m.name for m in roster]
            nash_entities = ["main"] + roster_names
            total_pairs = len(nash_entities) * (len(nash_entities) - 1) // 2
            played_pairs = 0
            for i_e in range(len(nash_entities)):
                for j_e in range(i_e + 1, len(nash_entities)):
                    if self.eval_payoff.games_between(nash_entities[i_e], nash_entities[j_e]) > 0:
                        played_pairs += 1
            crossplay_coverage = played_pairs / max(total_pairs, 1)

            det_nash_w, det_pool_eq_expl = self.eval_payoff.compute_pool_nash(
                nash_entities, iterations=2000
            )
            gamescape_m = self.eval_payoff.gamescape_metrics(nash_entities)
            det_nash_expl, det_hardest_opp = self.eval_payoff.main_exploitability(
                "main", roster_names, min_games=1
            )
            for m in self.league.members:
                if m.name in det_nash_w:
                    m.nash_weight = det_nash_w[m.name]
                    if not m.is_rust_bot and m.kind != "main_snap":
                        for sampler in self.meta_samplers.values():
                            sampler.update_stationary_nash_bonus(m.name, m.nash_weight)

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "det_main_elo": float(det_elos.get("main", 1200.0)),
            "det_main_elo_se": float(det_ses.get("main", 0.0)),
            "online_main_elo": float(online_elos.get("main", 1200.0)),
            "online_main_elo_se": float(online_ses.get("main", 0.0)),
            "det_elos": det_elos,
            "det_ses": det_ses,
            "online_elos": online_elos,
            "online_ses": online_ses,
            "pfsp_lag_mae": pfsp_lag_mae,
            "pfsp_weight_tv": float(pfsp_weight_tv),
            "det_nash_expl": float(det_nash_expl),
            "det_hardest_opp": det_hardest_opp,
            "det_pool_eq_expl": float(det_pool_eq_expl),
            "det_main_nash_weight": float(det_nash_w.get("main", 0.0)),
            "det_nash_weights": det_nash_w,
            "crossplay_coverage": float(crossplay_coverage),
            "gamescape_nuclear_norm": float(gamescape_m["gamescape_nuclear_norm"]),
            "gamescape_eff_rank": float(gamescape_m["gamescape_eff_rank"]),
            "det_wr_by_opp": det_wr_by_opp,
            "det_wr_vs_exploiters": det_wr_vs_exploiters,
            "det_tactical": det_tac.to_metrics(),
            "is_full_tournament": bool(is_full_tournament),
            "roster_size": len(roster),
            "tournament_s": round(time.perf_counter() - t0, 2),
        }

    def run_tournament_checkpoint(
        self,
        eval_matches: int = 64,
        eval_zero_shot_4v4: bool = True,
        eval_5v5: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute a standalone deterministic evaluation + round-robin Bradley–Terry tournament
        pass using Common Random Numbers (CRN, fixed held-out benchmark seeds) without running
        any training updates, updating `eval_payoff`, `league_state.json`, `league_history.jsonl`,
        and optional `dashboard_path`.
        """
        t_start = time.perf_counter()
        main_tr = self.trackers["main"]
        cum_main_upd = main_tr.updates_done
        tot_steps_all = self._non_active_role_steps + sum(
            t.engine.total_env_steps for t in self.trackers.values()
        )
        try:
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
                seed=9999,
                max_rounds=self.eval_max_rounds,
                use_deployment=self.use_deployment,
                force_mix=self.force_mix,
                skill_diversity=self.skill_diversity,
                paired_mirror=True,
                stitch_prob=self.stitch_prob,
                asymmetric_prob=self.asymmetric_prob,
                freeform_bv_prob=self.freeform_bv_prob,
            )
            ev4_wr = -1.0
            ev5_wr = -1.0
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
                    seed=14444,
                    max_rounds=self.eval_max_rounds,
                    use_deployment=self.use_deployment,
                    force_mix=self.force_mix,
                    skill_diversity=self.skill_diversity,
                    paired_mirror=True,
                    stitch_prob=self.stitch_prob,
                )
                ev4_wr = float(ev4["win_rate"])
                extra_str += f" | [4v4-DEF={ev4_wr:.1%}]"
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
                    seed=15555,
                    max_rounds=self.eval_max_rounds,
                    use_deployment=self.use_deployment,
                    force_mix=self.force_mix,
                    skill_diversity=self.skill_diversity,
                    paired_mirror=True,
                    stitch_prob=self.stitch_prob,
                )
                ev5_wr = float(ev5["win_rate"])
                extra_str += f" | [5v5-HARD={ev5_wr:.1%}]"

            tourn = self.evaluate_league_tournament(
                cum_main_upd=cum_main_upd,
                seed=19999,
                precomputed_anchor_ev=ev,
            )
            det_elo = tourn["det_main_elo"]
            det_se = tourn["det_main_elo_se"]
            onl_elo = tourn["online_main_elo"]
            onl_se = tourn["online_main_elo_se"]
            det_expl = tourn["det_nash_expl"]
            det_hard = tourn["det_hardest_opp"]
            det_tac = tourn["det_tactical"]
            with self._league_lock:
                nash_expl, hardest_opp = self.league.payoff.main_exploitability(
                    "main", [m.name for m in self.league.members]
                )
                pool_size = len(self.league.members)

            elapsed = time.perf_counter() - t_start
            print(
                f"  >>> STANDALONE TOURNAMENT (u={cum_main_upd}, {int(ev['matches'])}m vs {self.bot_profile}): "
                f"W={int(ev['wins'])} L={int(ev['losses'])} D={int(ev['draws'])} "
                f"WR={ev['win_rate']:.1%}{extra_str} | "
                f"DetElo={det_elo:.1f}±{1.96 * det_se:.1f} (Onl={onl_elo:.1f}±{1.96 * onl_se:.1f}) | "
                f"DetExpl={det_expl:+.2f}({det_hard}) MainNashW={tourn['det_main_nash_weight']:.2f} | "
                f"LagMAE={tourn['pfsp_lag_mae']:.3f} TV={tourn['pfsp_weight_tv']:.3f} | "
                f"cov={det_tac['cover_rate']:.0%} foc={det_tac['focus_fire_rate']:.0%} tmm={det_tac['mean_tmm']:.2f} "
                f"hold={det_tac['hold_fire_rate']:.1%} wpn={det_tac['wpn_per_fire']:.2f} [{elapsed:.1f}s]",
                flush=True,
            )

            self._append_history_event(
                {
                    "event": "eval_checkpoint",
                    "main_update": cum_main_upd,
                    "chunk_main_update": 0,
                    "gamescape_nuclear_norm": round(float(tourn.get("gamescape_nuclear_norm", 0.0)), 4),
                    "gamescape_eff_rank": round(float(tourn.get("gamescape_eff_rank", 0.0)), 3),
                    "is_full_tournament": bool(tourn.get("is_full_tournament", False)),
                    "env_steps": tot_steps_all,
                    "main_elo": round(onl_elo, 1),
                    "online_main_elo": round(onl_elo, 1),
                    "online_main_elo_se": round(onl_se, 2),
                    "det_main_elo": round(det_elo, 1),
                    "det_main_elo_se": round(det_se, 2),
                    "nash_exploitability": round(nash_expl, 4),
                    "hardest_opponent": hardest_opp,
                    "det_nash_exploitability": round(det_expl, 4),
                    "det_hardest_opponent": det_hard,
                    "pool_eq_expl": round(tourn["det_pool_eq_expl"], 5),
                    "main_nash_weight": round(tourn["det_main_nash_weight"], 4),
                    "pfsp_lag_mae": round(tourn["pfsp_lag_mae"], 4),
                    "pfsp_weight_tv": round(tourn["pfsp_weight_tv"], 4),
                    "det_wr_by_opp": tourn.get("det_wr_by_opp", {}),
                    "det_wr_vs_exploiters": tourn["det_wr_vs_exploiters"],
                    "eval_win_rate": round(float(ev["win_rate"]), 4),
                    "eval_4v4_def": round(ev4_wr, 4),
                    "eval_5v5_hard": round(ev5_wr, 4),
                    "hold_fire_rate": round(float(det_tac["hold_fire_rate"]), 4),
                    "wpn_per_fire": round(float(det_tac["wpn_per_fire"]), 3),
                    "cover_rate": round(float(det_tac["cover_rate"]), 4),
                    "woods_rate": round(float(det_tac["woods_rate"]), 4),
                    "focus_fire_rate": round(float(det_tac["focus_fire_rate"]), 4),
                    "mean_tmm": round(float(det_tac["mean_tmm"]), 3),
                    "rho_p10": 0.98,
                    "pool_size": pool_size,
                    "elapsed_s": round(elapsed, 1),
                }
            )
            self.save_league_state()
            if self.dashboard_path is not None and self.league_dir is not None:
                try:
                    from render_league_dashboard import render_league_dashboard

                    render_league_dashboard(self.league_dir, self.dashboard_path)
                except Exception as dash_err:
                    print(f"[NashLeague] Dashboard auto-render skipped: {dash_err}", flush=True)
            return {
                "main_elo": onl_elo,
                "det_main_elo": det_elo,
                "det_main_elo_se": det_se,
                "best_win_rate": float(ev["win_rate"]),
                "league_size": pool_size,
                "nash_exploitability": nash_expl,
                "hardest_opponent": hardest_opp,
                "det_nash_exploitability": det_expl,
                "det_hardest_opponent": det_hard,
                "nash_weights": tourn["det_nash_weights"],
                "graduations": [],
                "members": [(m.name, m.kind, round(m.elo, 1), m.games, round(m.nash_weight, 3)) for m in self.league.members],
                "history": [],
            }
        finally:
            for tr in self.trackers.values():
                tr.backend.close()
            if self.writer is not None:
                self.writer.close()

    def _record_chunk_outcomes(self, role: str, outcomes: Sequence[EpisodeOutcome]) -> None:
        if not outcomes:
            return
        tr = self.trackers[role]
        with self._league_lock:
            member_by_name = {m.name: m for m in self.league.members}
            for oc in outcomes:
                # Decision 2: Never pollute PayoffMatrix, PFSP, or Exploiter graduation with PSI episodes
                if oc.from_psi:
                    tr.psi_outcomes_filtered += 1
                    continue
                if oc.policy_steps > 0:
                    if oc.won is True:
                        tr.win_steps.append(int(oc.policy_steps))
                    elif oc.won is False:
                        tr.loss_steps.append(int(oc.policy_steps))
                score = 1.0 if oc.won is True else (0.5 if oc.won is None else 0.0)
                if oc.opponent_name == "main_live":
                    opp_name = "main"
                elif oc.opponent_name == "main_exploiter_live":
                    opp_name = "main_exploiter"
                elif oc.opponent_name == "league_exploiter_live":
                    opp_name = "league_exploiter"
                else:
                    opp_name = oc.opponent_name
                if opp_name in member_by_name:
                    self.league.record_result(member_by_name[opp_name], score, player_id=role)
                else:
                    self.league.payoff.record_outcome(role, opp_name, score)
                # Track rolling win rate for Exploiter graduation trigger (never count self-mirror!)
                if role == "main_exploiter":
                    if opp_name == "main" or opp_name.startswith("main_snap"):
                        tr.rolling_scores.append(score)
                elif role == "league_exploiter":
                    if opp_name != "league_exploiter":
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
            existing_rl_rows = ["main"] + [m.name for m in self.league.snapshots()]
            all_opps = ["main"] + [m.name for m in self.league.members]
            played_opps = [o for o in all_opps if self.league.payoff.games_between(role, o) >= 4]
            pareto_excess = self.league.payoff.entity_pareto_hull_excess(
                role, existing_rl_rows, played_opps, min_games_cand=4
            )
            # Constructive Pareto Convex-Hull Graduation Gate (Liu et al. Eq. 6 dominance-aware):
            # When hitting `max_updates` without crossing `threshold`, admit into the frozen pool
            # ONLY if the candidate is competitive (`rolling_wr >= 0.48`) OR enlarges the Pareto
            # frontier (`pareto_excess >= 0.025`). Reject strictly dominated runs cleanly instead
            # of polluting the pool (skipped in tiny smoke tests with < 16 completed games).
            reject_dominated = (
                trigger == "max_updates"
                and len(tr.rolling_scores) >= 16
                and len(existing_rl_rows) >= 2
                and len(played_opps) >= 2
                and rolling_wr < 0.48
                and pareto_excess < 0.025
            )
            if not reject_dominated:
                self.league.add_snapshot(
                    snap_name,
                    tr.engine.learner_agent,
                    kind=snap_kind,
                    created_update=main_upd,
                    snapshot_dir=self.snapshot_dir,
                    eval_payoff=self.eval_payoff,
                )
            pool_names = ["main"] + [m.name for m in self.league.members]
            nash_w, _ = self.league.payoff.compute_pool_nash(pool_names, iterations=2000)
            expl, hardest = self.league.payoff.main_exploitability("main", [m.name for m in self.league.members])

        cur_util = tr.active_risk_util
        meta_fitness = 0.0
        sampler = self.meta_samplers.get(role)
        if sampler is not None:
            meta_fitness = sampler.record_generation_outcome(
                gen_id=tr.gen_idx,
                util=cur_util,
                rolling_wr=rolling_wr,
                pareto_excess=pareto_excess,
                rejected=reject_dominated,
                snap_name=None if reject_dominated else snap_name,
            )

        event = {
            "event": "exploiter_rejected" if reject_dominated else "exploiter_graduation",
            "role": role,
            "generation": tr.gen_idx,
            "snapshot_name": None if reject_dominated else snap_name,
            "trigger": "pareto_dominated" if reject_dominated else trigger,
            "main_update": main_upd,
            "exploiter_updates": tr.gen_updates,
            "rolling_wr": round(rolling_wr, 4),
            "peak_rolling_wr": round(tr.peak_rolling_wr, 4),
            "pareto_hull_excess": round(pareto_excess, 4),
            "risk_eta": round(float(cur_util.eta), 4),
            "risk_draw_payoff": round(float(cur_util.draw_payoff), 4),
            "risk_breach_p": round(float(cur_util.breach_threshold), 4),
            "risk_label": str(cur_util.label),
            "risk_source": str(cur_util.source),
            "meta_fitness": round(float(meta_fitness), 4),
            "threshold": thresh,
            "pool_size": len(self.league.members),
            "main_elo": round(self.league.main_elo, 1),
            "det_main_elo": round(float(self.eval_payoff.elos.get("main", self.league.main_elo)), 1),
            "nash_exploitability": round(expl, 4),
            "hardest_opponent": hardest,
            "elapsed_s": round(time.perf_counter() - t_start, 1),
        }
        self._append_history_event(event)
        risk_tag = (
            f" | CARA {cur_util.label}(eta={cur_util.eta:+.2f}, p*={cur_util.breach_threshold:.1%}, fit={meta_fitness:.3f})"
            if sampler is not None
            else ""
        )
        if reject_dominated:
            print(
                f"  --- [{role.upper()} REJECTED (Pareto-dominated) g{tr.gen_idx:02d}] "
                f"upd={tr.gen_updates} rollWR={rolling_wr:.1%} dCH+={pareto_excess:.3f} < 0.025{risk_tag} | "
                f"resetting cleanly (pool={len(self.league.members)}) ---",
                flush=True,
            )
            tr.last_delta_z = None
        else:
            print(
                f"  *** [{role.upper()} GRADUATED -> {snap_name}] trigger={trigger} "
                f"upd={tr.gen_updates} rollWR={rolling_wr:.1%} (peak={tr.peak_rolling_wr:.1%}) "
                f"dCH+={pareto_excess:.3f}{risk_tag} | pool={len(self.league.members)} MainElo={self.league.main_elo:.1f} ***",
                flush=True,
            )
            # Record graduated Exploiter's final occupancy into LeagueOccupancyBuffer before reset
            if self.league_occ_buffer is not None and tr.last_delta_z is not None:
                self.league_occ_buffer.push(tr.last_delta_z)
                tr.last_delta_z = None

        # Reset Exploiter back to clean prior with fresh AdamW, seed, and online PFSP slate
        with self._league_lock:
            self.league.payoff.clear_entity_records(role)
        tr.gen_idx += 1
        tr.gen_updates = 0
        tr.gen_start_main_upd = main_upd
        tr.rolling_scores.clear()
        tr.peak_rolling_wr = 0.0
        if sampler is not None:
            next_util = sampler.sample_next()
            with self._shaping_lock:
                tr.active_risk_util = next_util
            print(
                f"  [OuterLoop {role.upper()} -> Gen {tr.gen_idx:02d}] "
                f"{next_util.label} (eta={next_util.eta:+.2f}, draw={next_util.draw_payoff:+.3f}, "
                f"p*={next_util.breach_threshold:.1%}, src={next_util.source})",
                flush=True,
            )
        tr.engine.reset_weights(
            self.exploiter_prior_sd,
            lr=self.exploiter_lr,
            new_seed=self.seed + tr.gen_idx * 997,
        )
        # Snap stationary RL population reference & refit closed-form RFF Cholesky ONCE for Generation (g+1)
        self._refresh_exploiter_diversity(role)
        if self.exploiter_pbrs_warmup_updates > 0:
            self._set_role_shaping(role, self.exploiter_pbrs_bv, self.exploiter_pbrs_kill)
        else:
            self._set_role_shaping(role, self.bv_weight_init, self.kill_weight_init)
        # Fix 3A + Fix B5: Flush prefetched Gen-g async chunk, clear PSI pool, reset this Exploiter's
        # isolated PLR store for its new generation CARA eta, and reset all envs cleanly to Round 0.
        was_async = tr.pool is not None
        if tr.pool is not None:
            tr.pool.stop(close_backends=False)
            tr.pool = None
        if role in self.plr_stores:
            self.plr_stores[role] = PLRLevelStore(
                capacity=self.plr_capacity,
                replay_prob=self.plr_replay_prob,
                staleness_coef=self.plr_staleness_coef,
                seed=self.seed + 2501 + tr.gen_idx * 997 + (hash(role) % 97),
            )
            tr.worker.plr_store = self.plr_stores[role]
        tr.backend.clear_psi_pool()
        tr.worker.reset_backend()
        tr.win_steps.clear()
        tr.loss_steps.clear()
        if was_async and self.max_lag >= 1:
            tr.pool = AsyncActorPool([tr.worker], max_lag=self.max_lag)
            tr.pool.start()
        return None if reject_dominated else event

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
        initial_steps_all = self._non_active_role_steps + sum(
            t.engine.total_env_steps for t in self.trackers.values()
        )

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

        # Fast u=0 dense stationary seeding pass (Fixes B3 & B8) BEFORE launching async actors
        if self.bootstrap_anchor_eval_matches > 0:
            self.bootstrap_initial_nash_eval(seed=19999)

        # Start async actor pools if max_lag >= 1
        if self.max_lag >= 1:
            for tr in self.trackers.values():
                tr.pool = AsyncActorPool([tr.worker], max_lag=self.max_lag)
                tr.pool.start()

        best_win_rate = -1.0
        best_det_elo = -1e9
        history: List[Dict[str, Any]] = []
        graduations: List[Dict[str, Any]] = []
        main_upd = 0
        cycle_idx = 0

        try:
            while main_upd < total_main_updates:
                role = cycle[cycle_idx % len(cycle)]
                cycle_idx += 1
                tr = self.trackers[role]

                # Anneal shaping (per-role: Main stays pure sparse while BC-reset Exploiters can
                # anneal brief early PBRS warmup -> 0.0) + Prefix-RN entropy smoothly.
                decay_u = max(1, total_main_updates - 1)
                cur_bv = compute_annealed_weight(main_upd, self.bv_weight_init, self.bv_weight_final, 0, decay_u, "linear")
                cur_kill = compute_annealed_weight(main_upd, self.kill_weight_init, self.kill_weight_final, 0, decay_u, "linear")
                cur_ent = compute_annealed_weight(main_upd, self.entropy_coef, self.entropy_coef_final, 0, decay_u, "cosine")
                if role == "main":
                    self._set_role_shaping("main", cur_bv, cur_kill)
                elif self.exploiter_pbrs_warmup_updates > 0:
                    exp_bv = compute_annealed_weight(
                        tr.gen_updates, self.exploiter_pbrs_bv, 0.0, 0, self.exploiter_pbrs_warmup_updates, "linear"
                    )
                    exp_kill = compute_annealed_weight(
                        tr.gen_updates, self.exploiter_pbrs_kill, 0.0, 0, self.exploiter_pbrs_warmup_updates, "linear"
                    )
                    self._set_role_shaping(role, exp_bv, exp_kill)
                else:
                    self._set_role_shaping(role, cur_bv, cur_kill)

                # Pull `chunks_per_update` non-stale RolloutChunks for `role` into one high-SNR step
                fresh_chunks = []
                while len(fresh_chunks) < self.chunks_per_update:
                    chunk = tr.pool.get_chunk() if tr.pool is not None else tr.worker.collect_chunk()
                    if chunk is None:
                        continue
                    if tr.engine.is_chunk_stale(chunk):
                        tr.engine.dropped_stale_chunks += 1
                        self._record_chunk_outcomes(role, chunk.outcomes)
                        continue
                    fresh_chunks.append(chunk)
                in_warmup = (role == "main") and (main_upd < critic_warmup_updates)
                role_ent = (
                    cur_ent
                    if (role == "main" or self.exploiter_entropy_coef is None)
                    else self.exploiter_entropy_coef
                )
                # Strictly Exploiter-only annealed Dual-Diversity (Main ALWAYS stays 100% pure zero-sum!)
                cur_div_h2 = 0.0
                cur_div_rff = 0.0
                if role != "main" and (self.exploiter_div_h2_coef > 0.0 or self.exploiter_div_rff_coef > 0.0):
                    if tr.div_synced_gen < tr.gen_idx:
                        self._refresh_exploiter_diversity(role)
                    ann_end = max(1, int(round(self.exploiter_div_anneal_frac * self.max_exploiter_updates)))
                    div_frac = max(0.0, 1.0 - float(tr.gen_updates) / float(ann_end))
                    cur_div_h2 = self.exploiter_div_h2_coef * div_frac
                    cur_div_rff = self.exploiter_div_rff_coef * div_frac

                res = tr.engine.learn_from_chunks(
                    fresh_chunks,
                    entropy_coef=role_ent,
                    in_critic_warmup=in_warmup,
                    div_h2_coef=cur_div_h2,
                    div_rff_coef=cur_div_rff,
                )
                self._record_chunk_outcomes(role, res["outcomes"])
                role_plr = self.plr_stores.get(role)
                if role_plr is not None:
                    for ch_seeds, ch_pvls in res.get("chunk_pvl_records") or []:
                        role_plr.update_pair_scores(ch_seeds, ch_pvls)

                # Passively stream full-graph Delta_z occupancy into FIFO ring buffers
                if self.exploiter_div_rff_coef > 0.0:
                    dz_parts = [c.delta_z for c in fresh_chunks if c.delta_z is not None]
                    if dz_parts:
                        dz_cat = torch.cat([d.reshape(-1, d.size(-1)) for d in dz_parts], dim=0)
                        if role == "main":
                            if self.main_occ_buffer is not None:
                                self.main_occ_buffer.push(dz_cat)
                            if self.league_occ_buffer is not None:
                                self.league_occ_buffer.push(dz_cat)
                        else:
                            tr.last_delta_z = dz_cat
                            # Stream active MainExploiter occupancy into LeagueOccupancyBuffer too
                            # so LeagueExploiter stays orthogonal to ME even before Gen-1 graduates!
                            if role == "main_exploiter" and self.league_occ_buffer is not None:
                                self.league_occ_buffer.push(dz_cat)
                if role != "main":
                    tr.last_div_h2 = float(res.get("div_h2", 0.0))
                    tr.last_div_rff = float(res.get("div_rff", 0.0))

                tr.updates_done += 1
                tr.gen_updates += 1
                enforce_gpu_thermal_guard(max_core_temp_c=self.max_gpu_temp)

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
                # Fix B3: keep `m.nash_weight` smoothly refreshed between full tournaments (< 1 ms CPU)
                if cum_main_upd % 4 == 0:
                    self._refresh_member_nash_weights(use_online_aug=True)

                if cum_main_upd % self.snapshot_every == 0:
                    self._main_snap_counter += 1
                    snap_name = f"main_snap_{self._main_snap_counter:03d}"
                    with self._league_lock:
                        self.league.add_snapshot(
                            snap_name,
                            main_tr.engine.learner_agent,
                            kind="main_snap",
                            created_update=cum_main_upd,
                            snapshot_dir=self.snapshot_dir,
                            eval_payoff=self.eval_payoff,
                        )

                elapsed = max(time.perf_counter() - t_start, 1e-6)
                tot_steps_all = self._non_active_role_steps + sum(
                    t.engine.total_env_steps for t in self.trackers.values()
                )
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
                    "kl_ref": float(res.get("kl_ref", 0.0)),
                    "rho_mean": float(res["rho_mean"]),
                    "rho_p10": float(res["rho_p10"]),
                    "approx_kl": float(res["approx_kl"]),
                    "policy_lag": float(res["policy_lag"]),
                    "dropped_stale": float(res["dropped_stale_total"]),
                    "weight_norm": float(res["weight_norm"]),
                    "hold_fire_rate": float(res["hold_fire_rate"]),
                    "wpn_per_fire": float(res["wpn_per_fire"]),
                    "cover_rate": float(res.get("cover_rate", 0.0)),
                    "woods_rate": float(res.get("woods_rate", 0.0)),
                    "focus_fire_rate": float(res.get("focus_fire_rate", 0.0)),
                    "mean_tmm": float(res.get("mean_tmm", 0.0)),
                    "collect_ms": float(res["collect_ms"]),
                    "learn_ms": float(res["learn_ms"]),
                    "roll_win_rate": float(res["roll_win_rate"]),
                }
                if self.plr_store is not None:
                    plr_s = self.plr_store.stats()
                    metrics["plr_size"] = plr_s["plr_size"]
                    metrics["plr_replay_frac"] = plr_s["plr_replay_frac"]
                    metrics["plr_mean_pvl"] = plr_s["plr_mean_pvl"]
                else:
                    metrics["plr_size"] = 0.0
                    metrics["plr_replay_frac"] = 0.0
                    metrics["plr_mean_pvl"] = 0.0

                if self.writer is not None:
                    self.writer.add_scalar("League/MainElo", main_elo, cum_main_upd)
                    self.writer.add_scalar("League/NashExploitability", nash_expl, cum_main_upd)
                    self.writer.add_scalar("League/PoolSize", pool_size, cum_main_upd)
                    if self.plr_store is not None:
                        self.writer.add_scalar("PLR/PoolSize", metrics["plr_size"], cum_main_upd)
                        self.writer.add_scalar("PLR/ReplayFrac", metrics["plr_replay_frac"], cum_main_upd)
                        self.writer.add_scalar("PLR/MeanPVL", metrics["plr_mean_pvl"], cum_main_upd)
                    self.writer.add_scalar("VTrace/Rho_Mean", metrics["rho_mean"], cum_main_upd)
                    self.writer.add_scalar("VTrace/Rho_P10", metrics["rho_p10"], cum_main_upd)
                    self.writer.add_scalar("VTrace/PolicyLag", metrics["policy_lag"], cum_main_upd)
                    self.writer.add_scalar("Policy/PrefixEntropy_Nats", metrics["entropy"], cum_main_upd)
                    self.writer.add_scalar("Policy/HoldFire_Rate", metrics["hold_fire_rate"], cum_main_upd)
                    self.writer.add_scalar("Policy/WpnPerFire", metrics["wpn_per_fire"], cum_main_upd)
                    self.writer.add_scalar("Tactics/CoverRate", metrics["cover_rate"], cum_main_upd)
                    self.writer.add_scalar("Tactics/WoodsRate", metrics["woods_rate"], cum_main_upd)
                    self.writer.add_scalar("Tactics/FocusFireRate", metrics["focus_fire_rate"], cum_main_upd)
                    self.writer.add_scalar("Tactics/MeanTMM", metrics["mean_tmm"], cum_main_upd)
                    self.writer.add_scalar("Model/WeightNorm", metrics["weight_norm"], cum_main_upd)
                    self.writer.add_scalar("Perf/EnvStepsPerSec", sps, cum_main_upd)

                if main_upd == 1 or main_upd % max(1, eval_every // 2) == 0 or main_upd == total_main_updates:
                    exp_info = ""
                    if "main_exploiter" in self.trackers:
                        me = self.trackers["main_exploiter"]
                        me_wr = sum(me.rolling_scores) / max(len(me.rolling_scores), 1) if me.rolling_scores else 0.0
                        div_s = (
                            f"[H2={me.last_div_h2:.2f},RFF={me.last_div_rff:.2f}]"
                            if (self.exploiter_div_h2_coef > 0.0 or self.exploiter_div_rff_coef > 0.0)
                            else ""
                        )
                        exp_info += f" | MExp(g{me.gen_idx},u{me.gen_updates})={me_wr:.0%}{div_s}"
                    if "league_exploiter" in self.trackers:
                        le = self.trackers["league_exploiter"]
                        le_wr = sum(le.rolling_scores) / max(len(le.rolling_scores), 1) if le.rolling_scores else 0.0
                        div_s = (
                            f"[H2={le.last_div_h2:.2f},RFF={le.last_div_rff:.2f}]"
                            if (self.exploiter_div_h2_coef > 0.0 or self.exploiter_div_rff_coef > 0.0)
                            else ""
                        )
                        exp_info += f" LExp(g{le.gen_idx},u{le.gen_updates})={le_wr:.0%}{div_s}"
                    kl_s = f" KL={metrics['kl_ref']:.4f}" if self.kl_coef > 0.0 else ""
                    plr_s_str = (
                        f" PLR={int(metrics['plr_size'])}(rep={metrics['plr_replay_frac']:.0%},pvl={metrics['plr_mean_pvl']:.3f})"
                        if self.plr_store is not None
                        else ""
                    )
                    print(
                        f"[NashLeague upd {main_upd:4d}/{total_main_updates}] steps={tot_steps_all:7d} ({sps:5.0f} sps) "
                        f"MainElo={main_elo:6.1f} expl={nash_expl:+.2f}({hardest_opp}) | "
                        f"H={metrics['entropy']:.2f}{kl_s}{plr_s_str} hold={metrics['hold_fire_rate']:.1%} wpn={metrics['wpn_per_fire']:.2f} "
                        f"cov={metrics['cover_rate']:.0%} foc={metrics['focus_fire_rate']:.0%} tmm={metrics['mean_tmm']:.2f} "
                        f"rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f},lag={int(metrics['policy_lag'])}) "
                        f"||w||={metrics['weight_norm']:.1f}{exp_info}",
                        flush=True,
                    )

                # On the final update of a run: stop async actor threads cleanly WITHOUT closing
                # Rust backends yet, drain all remaining started in-flight matches to completion
                # (Decision 1: 0.0% online tail censoring), log their final outcomes, THEN close
                # backends so 100% of GPU & CPU Rayon cores are freed for the final CRN tournament.
                if main_upd == total_main_updates:
                    for tr_stop in self.trackers.values():
                        if tr_stop.pool is not None:
                            tr_stop.pool.stop(close_backends=False)
                            tr_stop.pool = None
                    drain_counts: Dict[str, int] = {}
                    for r_name, tr_d in self.trackers.items():
                        drained = tr_d.worker.drain_in_flight_episodes(only_started=True)
                        self._record_chunk_outcomes(r_name, drained)
                        drain_counts[r_name] = len(drained)
                        tr_d.backend.close()
                    if sum(drain_counts.values()) > 0:
                        print(
                            f"  [NashLeague] Drained {sum(drain_counts.values())} in-flight matches on shutdown "
                            f"({', '.join(f'{k}={v}' for k, v in drain_counts.items())}) for 0.0% online tail censoring.",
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
                        seed=9999,
                        max_rounds=self.eval_max_rounds,
                        use_deployment=self.use_deployment,
                        force_mix=self.force_mix,
                        skill_diversity=self.skill_diversity,
                        paired_mirror=True,
                        stitch_prob=self.stitch_prob,
                        asymmetric_prob=self.asymmetric_prob,
                        freeform_bv_prob=self.freeform_bv_prob,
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
                            seed=14444,
                            max_rounds=self.eval_max_rounds,
                            use_deployment=self.use_deployment,
                            force_mix=self.force_mix,
                            skill_diversity=self.skill_diversity,
                            paired_mirror=True,
                            stitch_prob=self.stitch_prob,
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
                            seed=15555,
                            max_rounds=self.eval_max_rounds,
                            use_deployment=self.use_deployment,
                            force_mix=self.force_mix,
                            skill_diversity=self.skill_diversity,
                            paired_mirror=True,
                            stitch_prob=self.stitch_prob,
                        )
                        metrics["eval_5v5_hard"] = ev5["win_rate"]
                        extra_str += f" | [5v5-HARD={ev5['win_rate']:.1%}]"

                    tourn = self.evaluate_league_tournament(
                        cum_main_upd=cum_main_upd,
                        seed=19999,
                        precomputed_anchor_ev=ev,
                    )
                    det_elo = tourn["det_main_elo"]
                    det_se = tourn["det_main_elo_se"]
                    onl_elo = tourn["online_main_elo"]
                    onl_se = tourn["online_main_elo_se"]
                    det_expl = tourn["det_nash_expl"]
                    det_hard = tourn["det_hardest_opp"]
                    det_tac = tourn["det_tactical"]
                    metrics["det_main_elo"] = det_elo
                    metrics["det_main_elo_se"] = det_se
                    metrics["online_main_elo"] = onl_elo
                    metrics["online_main_elo_se"] = onl_se
                    metrics["pfsp_lag_mae"] = tourn["pfsp_lag_mae"]
                    metrics["pfsp_weight_tv"] = tourn["pfsp_weight_tv"]
                    metrics["det_nash_expl"] = det_expl

                    if self.writer is not None:
                        self.writer.add_scalar("League/DetMainElo", det_elo, cum_main_upd)
                        self.writer.add_scalar("League/DetMainEloSE", det_se, cum_main_upd)
                        self.writer.add_scalar("League/OnlineMainElo", onl_elo, cum_main_upd)
                        self.writer.add_scalar("League/OnlineMainEloSE", onl_se, cum_main_upd)
                        self.writer.add_scalar("League/DetNashExploitability", det_expl, cum_main_upd)
                        self.writer.add_scalar("League/GamescapeNuclearNorm", tourn.get("gamescape_nuclear_norm", 0.0), cum_main_upd)
                        self.writer.add_scalar("League/GamescapeEffRank", tourn.get("gamescape_eff_rank", 0.0), cum_main_upd)
                        self.writer.add_scalar("League/PFSPLagMAE", tourn["pfsp_lag_mae"], cum_main_upd)
                        self.writer.add_scalar("League/PFSPWeightTV", tourn["pfsp_weight_tv"], cum_main_upd)

                    mean_win_steps = (
                        float(sum(main_tr.win_steps) / len(main_tr.win_steps)) if main_tr.win_steps else 0.0
                    )
                    mean_loss_steps = (
                        float(sum(main_tr.loss_steps) / len(main_tr.loss_steps)) if main_tr.loss_steps else 0.0
                    )
                    metrics["mean_win_steps"] = mean_win_steps
                    metrics["mean_loss_steps"] = mean_loss_steps
                    metrics["psi_outcomes_filtered"] = float(main_tr.psi_outcomes_filtered)
                    metrics["gamescape_nuclear_norm"] = float(tourn.get("gamescape_nuclear_norm", 0.0))
                    metrics["gamescape_eff_rank"] = float(tourn.get("gamescape_eff_rank", 0.0))

                    with self._league_lock:
                        raw_main = self.league.payoff.raw_records.get("main", {})
                        anchor_set = {a.name for a in self.league.anchors()}
                        tot_mg = sum(sum(v) for v in raw_main.values())
                        anc_mg = sum(sum(v) for k, v in raw_main.items() if k in anchor_set)
                        main_opp_share = {
                            k: round(float(sum(v)) / float(max(tot_mg, 1)), 4)
                            for k, v in sorted(raw_main.items(), key=lambda kv: -sum(kv[1]))
                        }
                        top2_s = ", ".join(f"{k}={v:.0%}" for k, v in list(main_opp_share.items())[:2])
                        anc_share_s = f" | MainMix(anc={anc_mg / max(tot_mg, 1):.0%}, top=[{top2_s}])" if tot_mg > 0 else ""

                    print(
                        f"  >>> NASH LEAGUE EVAL ({int(ev['matches'])}m vs {self.bot_profile}): "
                        f"W={int(ev['wins'])} L={int(ev['losses'])} D={int(ev['draws'])} "
                        f"WR={ev['win_rate']:.1%} (Score={ev['score_rate']:.1%}){extra_str} | "
                        f"DetElo={det_elo:.1f}±{1.96 * det_se:.1f} (Onl={onl_elo:.1f}±{1.96 * onl_se:.1f}) | "
                        f"DetExpl={det_expl:+.2f}({det_hard}) MainNashW={tourn['det_main_nash_weight']:.2f} "
                        f"XPlay={tourn.get('crossplay_coverage', 0.0):.0%} "
                        f"GS={tourn.get('gamescape_nuclear_norm', 0.0):.2f}(r={tourn.get('gamescape_eff_rank', 0.0):.1f}) | "
                        f"EpLen(W/L)={mean_win_steps:.1f}/{mean_loss_steps:.1f} "
                        f"LagMAE={tourn['pfsp_lag_mae']:.3f} TV={tourn['pfsp_weight_tv']:.3f}{anc_share_s} "
                        f"[{tourn['tournament_s']:.1f}s]",
                        flush=True,
                    )

                    self._append_history_event(
                        {
                            "event": "eval_checkpoint",
                            "main_update": cum_main_upd,
                            "chunk_main_update": main_upd,
                            "is_full_tournament": bool(tourn.get("is_full_tournament", False)),
                            "crossplay_coverage": round(float(tourn.get("crossplay_coverage", 0.0)), 4),
                            "gamescape_nuclear_norm": round(float(tourn.get("gamescape_nuclear_norm", 0.0)), 4),
                            "gamescape_eff_rank": round(float(tourn.get("gamescape_eff_rank", 0.0)), 3),
                            "env_steps": tot_steps_all,
                            "main_elo": round(onl_elo, 1),
                            "online_main_elo": round(onl_elo, 1),
                            "online_main_elo_se": round(onl_se, 2),
                            "det_main_elo": round(det_elo, 1),
                            "det_main_elo_se": round(det_se, 2),
                            "nash_exploitability": round(nash_expl, 4),
                            "hardest_opponent": hardest_opp,
                            "det_nash_exploitability": round(det_expl, 4),
                            "det_hardest_opponent": det_hard,
                            "pool_eq_expl": round(tourn["det_pool_eq_expl"], 5),
                            "main_nash_weight": round(tourn["det_main_nash_weight"], 4),
                            "pfsp_lag_mae": round(tourn["pfsp_lag_mae"], 4),
                            "pfsp_weight_tv": round(tourn["pfsp_weight_tv"], 4),
                            "mean_win_steps": round(mean_win_steps, 1),
                            "mean_loss_steps": round(mean_loss_steps, 1),
                            "psi_outcomes_filtered": int(main_tr.psi_outcomes_filtered),
                            "det_wr_by_opp": tourn.get("det_wr_by_opp", {}),
                            "det_wr_vs_exploiters": tourn["det_wr_vs_exploiters"],
                            "eval_win_rate": round(ev["win_rate"], 4),
                            "eval_4v4_def": round(metrics.get("eval_4v4_def", -1.0), 4),
                            "eval_5v5_hard": round(metrics.get("eval_5v5_hard", -1.0), 4),
                            "hold_fire_rate": round(metrics["hold_fire_rate"], 4),
                            "wpn_per_fire": round(metrics["wpn_per_fire"], 3),
                            "cover_rate": round(
                                det_tac["cover_rate"] if det_tac["cover_avail"] > 0 else metrics["cover_rate"], 4
                            ),
                            "woods_rate": round(
                                det_tac["woods_rate"] if det_tac["woods_avail"] > 0 else metrics["woods_rate"], 4
                            ),
                            "focus_fire_rate": round(
                                det_tac["focus_fire_rate"]
                                if det_tac["focus_elig"] > 0
                                else metrics["focus_fire_rate"],
                                4,
                            ),
                            "mean_tmm": round(
                                det_tac["mean_tmm"] if det_tac["move_turns"] > 0 else metrics["mean_tmm"], 3
                            ),
                            "roll_cover_rate": round(metrics["cover_rate"], 4),
                            "roll_focus_fire_rate": round(metrics["focus_fire_rate"], 4),
                            "roll_mean_tmm": round(metrics["mean_tmm"], 3),
                            "rho_p10": round(metrics["rho_p10"], 4),
                            "pool_size": pool_size,
                            "plr_size": int(metrics["plr_size"]),
                            "plr_replay_frac": round(float(metrics["plr_replay_frac"]), 4),
                            "plr_mean_pvl": round(float(metrics["plr_mean_pvl"]), 5),
                            "main_opp_share": main_opp_share,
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
                        if tourn.get("is_full_tournament", False):
                            if det_elo >= best_det_elo:
                                best_det_elo = det_elo
                                save_checkpoint_atomic(
                                    self.checkpoint_path, main_tr.engine.learner_agent, main_tr.engine.optimizer, meta=metrics
                                )
                        elif ev["win_rate"] >= best_win_rate:
                            save_checkpoint_atomic(
                                self.checkpoint_path, main_tr.engine.learner_agent, main_tr.engine.optimizer, meta=metrics
                            )
                        if ev["win_rate"] >= best_win_rate:
                            best_win_rate = ev["win_rate"]
                    self.save_league_state()
                    if self.dashboard_path is not None and self.league_dir is not None:
                        try:
                            from render_league_dashboard import render_league_dashboard

                            render_league_dashboard(self.league_dir, self.dashboard_path)
                        except Exception as dash_err:
                            print(f"[NashLeague] Dashboard auto-render skipped: {dash_err}", flush=True)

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
            det_main_elo = float(self.eval_payoff.elos.get("main", self.league.main_elo))
            det_main_se = float(self.eval_payoff.elo_ses.get("main", 0.0))
            det_expl, det_hardest = self.eval_payoff.main_exploitability(
                "main", [m.name for m in self.league.members], min_games=1
            )
            members_summary = [
                (m.name, m.kind, round(m.elo, 1), m.games, round(final_nash.get(m.name, 0.0), 3))
                for m in self.league.members
            ]

        return {
            "main_elo": self.league.main_elo,
            "det_main_elo": det_main_elo,
            "det_main_elo_se": det_main_se,
            "best_win_rate": best_win_rate,
            "league_size": len(self.league.members),
            "nash_exploitability": final_expl,
            "hardest_opponent": final_hardest,
            "det_nash_exploitability": det_expl,
            "det_hardest_opponent": det_hardest,
            "nash_weights": final_nash,
            "graduations": graduations,
            "members": members_summary,
            "history": history,
        }
