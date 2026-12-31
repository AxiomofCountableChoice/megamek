"""
100% Domain-Agnostic 1D CARA Risk-Attitude Outer-Loop Meta-Controller (Track B2.4).

Parameterizes Exploiter-only risk attitude on the universal 3-outcome zero-sum space
`z in {-1, 0, +1}` via affine-normalized Constant Absolute Risk Aversion (CARA) utility:

    U_eta(+1) = +1.0,
    U_eta( 0) = -tanh(eta / 2),
    U_eta(-1) = -1.0,

with `eta in [-1.0, +3.5]`.

Decision-Theoretic Invariant (Logistic Breach Threshold):
    Breaching with win probability `p` (loss probability `1 - p`) strictly dominates a
    guaranteed Draw (`z = 0`) if and only if:
        2p - 1 > -tanh(eta / 2)   <==>   p > sigma(-eta) = 1 / (1 + exp(eta)).

    - `eta =  0.0` -> `draw =  0.000`, `p* = 50.0%` (Pure Minimax)
    - `eta = +1.5` -> `draw = -0.635`, `p* = 18.2%` (Skirmisher)
    - `eta = +3.5` -> `draw = -0.941`, `p* =  2.9%` (Breacher / Near-Armageddon)
    - `eta = -0.8` -> `draw = +0.380`, `p* = 69.0%` (FortressCounter vs. over-aggression)

Strict Main & Gamescape Purity:
    `Main`, `PayoffMatrix`, `eval_payoff`, and our exact FISTA Simplex-QP Pareto Convex-Hull
    gate remain 100% pure zero-sum (`+1 / 0 / -1`). The outer-loop non-stationary 1D RBF
    GP-UCB (`gamma_meta = 0.85`) judges every Exploiter generation strictly on pure zero-sum
    Gamescape fitness (`rollWR`, Pareto `dCH+`, and retroactive stationary CRN Nash weight).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


ETA_MIN: float = -1.0
ETA_MAX: float = 3.5


def clamp_eta(eta: float) -> float:
    return float(max(ETA_MIN, min(ETA_MAX, float(eta))))


def cara_draw_payoff(eta: float) -> float:
    """Exact affine-normalized CARA utility at Draw (`z = 0`): `-tanh(eta / 2)`."""
    return float(-math.tanh(0.5 * float(eta)))


def logistic_breach_threshold(eta: float) -> float:
    """Exact win-probability threshold `p*(eta) = 1 / (1 + exp(eta))` where breaching beats drawing."""
    e = float(eta)
    if e >= 0.0:
        z = math.exp(-e)
        return float(z / (1.0 + z))
    z = math.exp(e)
    return float(1.0 / (1.0 + z))


def _label_for_eta(eta: float) -> str:
    e = float(eta)
    if abs(e) <= 0.15:
        return "PureMinimax"
    if e >= 2.6:
        return "Breacher"
    if e >= 0.8:
        return "Skirmisher"
    if e > 0.15:
        return "Proactive"
    if e <= -0.5:
        return "FortressCounter"
    return "Cautious"


@dataclass(frozen=True)
class CaraRiskUtility:
    """Immutable 1D CARA risk-attitude specification for an Exploiter generation."""

    eta: float = 0.0
    label: str = "PureMinimax"
    source: str = "default"  # warmstart | gp_ucb | discrete_ucb | anchor_minimax | uniform_floor | off

    def __post_init__(self) -> None:
        clamped = clamp_eta(self.eta)
        object.__setattr__(self, "eta", clamped)
        if not self.label:
            object.__setattr__(self, "label", _label_for_eta(clamped))

    @property
    def draw_payoff(self) -> float:
        return cara_draw_payoff(self.eta)

    @property
    def breach_threshold(self) -> float:
        return logistic_breach_threshold(self.eta)

    def terminal_payoff(self, won: Optional[bool]) -> float:
        if won is True:
            return 1.0
        if won is False:
            return -1.0
        return self.draw_payoff

    def to_dict(self) -> Dict[str, Any]:
        return {
            "eta": round(float(self.eta), 4),
            "draw_payoff": round(float(self.draw_payoff), 4),
            "breach_threshold": round(float(self.breach_threshold), 4),
            "label": str(self.label),
            "source": str(self.source),
        }

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "CaraRiskUtility":
        if not d:
            return PURE_MINIMAX
        eta = float(d.get("eta", 0.0))
        return cls(
            eta=eta,
            label=str(d.get("label") or _label_for_eta(eta)),
            source=str(d.get("source", "restored")),
        )


PURE_MINIMAX = CaraRiskUtility(eta=0.0, label="PureMinimax", source="off")

# 3-point risk-axis warm-start for 1D RBF GP-UCB (spans p* = 2.9% .. 50.0% .. 69.0%)
WARMSTART_PORTFOLIO: Tuple[CaraRiskUtility, ...] = (
    CaraRiskUtility(eta=3.5, label="Breacher", source="warmstart"),
    CaraRiskUtility(eta=0.0, label="PureMinimax", source="warmstart"),
    CaraRiskUtility(eta=-0.8, label="FortressCounter", source="warmstart"),
)

# 4-arm discrete portfolio for optional `discrete_ucb` mode
DISCRETE_PORTFOLIO: Tuple[CaraRiskUtility, ...] = (
    CaraRiskUtility(eta=3.5, label="Breacher", source="discrete_ucb"),
    CaraRiskUtility(eta=1.5, label="Skirmisher", source="discrete_ucb"),
    CaraRiskUtility(eta=0.0, label="PureMinimax", source="discrete_ucb"),
    CaraRiskUtility(eta=-0.8, label="FortressCounter", source="discrete_ucb"),
)


def compute_pure_gamescape_fitness(
    rolling_wr: float,
    pareto_excess: float,
    stationary_nash_weight: float = 0.0,
) -> float:
    """
    Strictly pure zero-sum Gamescape fitness in `[0, 1]` judging an Exploiter generation:
      - `0.50 * rolling_wr`: pure zero-sum win/score rate vs. target opponents
      - `0.25 * min(1, dCH+ / 0.10)`: exact Pareto Convex-Hull enlargement (Liu et al. Eq. 6)
      - `0.25 * w_Nash^det`: retroactive stationary CRN Nash weight earned in `eval_payoff`
    """
    wr_term = max(0.0, min(1.0, float(rolling_wr)))
    hull_term = max(0.0, min(1.0, float(pareto_excess) / 0.10))
    nash_term = max(0.0, min(1.0, float(stationary_nash_weight)))
    return float(max(0.0, min(1.0, 0.50 * wr_term + 0.25 * hull_term + 0.25 * nash_term)))


class ExploiterRiskMetaSampler:
    """
    Per-role non-stationary outer-loop meta-controller selecting Exploiter CARA risk
    attitude `eta in [-1.0, +3.5]` to maximize pure zero-sum Gamescape fitness.

    Modes:
      - `"gp_ucb"` (recommended): 3-point warm-start (`Breacher`, `PureMinimax`,
        `FortressCounter`) -> time-discounted 1D RBF GP-UCB (`gamma_meta = 0.85`,
        `lengthscale = 0.30`, `noise_var = 0.04`, `beta_ucb = 1.5`) with mandatory
        `10%` pure-minimax anchor and `15%` uniform exploration floor.
      - `"discrete_ucb"`: 4-arm discounted UCB over `{+3.5, +1.5, 0.0, -0.8}` with
        `gamma_meta` exponential forgetting.
      - `"off"`: always returns exact `PURE_MINIMAX` (`eta = 0.0`).
    """

    def __init__(
        self,
        role: str,
        mode: str = "gp_ucb",
        gamma_meta: float = 0.85,
        beta_ucb: float = 1.5,
        lengthscale: float = 0.35,
        signal_var: float = 0.09,
        noise_var: float = 0.005,
        minimax_anchor_prob: float = 0.10,
        uniform_floor_prob: float = 0.15,
        seed: int = 202624,
    ) -> None:
        m = str(mode or "off").strip().lower()
        if m not in ("off", "gp_ucb", "discrete_ucb"):
            raise ValueError(f"Unknown exploiter_meta_mode '{mode}'; expected 'off', 'gp_ucb', or 'discrete_ucb'")
        self.role = str(role)
        self.mode = m
        self.gamma_meta = float(max(0.1, min(1.0, gamma_meta)))
        self.beta_ucb = float(max(0.0, beta_ucb))
        self.lengthscale = float(max(0.05, lengthscale))
        self.signal_var = float(max(1e-4, signal_var))
        self.noise_var = float(max(1e-5, noise_var))
        self.minimax_anchor_prob = float(max(0.0, min(0.5, minimax_anchor_prob)))
        self.uniform_floor_prob = float(max(0.0, min(0.5, uniform_floor_prob)))
        self.seed = int(seed)
        self._rng = random.Random(self.seed)
        self._draw_count: int = 0
        # Chronological list of generation outcome records:
        # {gen_id, eta, label, source, rolling_wr, pareto_excess, rejected, snap_name,
        #  nash_weight, fitness}
        self.history: List[Dict[str, Any]] = []

    @staticmethod
    def _norm_eta(eta: float) -> float:
        return float((clamp_eta(eta) - ETA_MIN) / (ETA_MAX - ETA_MIN))

    @staticmethod
    def _denorm_u(u: float) -> float:
        return float(clamp_eta(ETA_MIN + float(u) * (ETA_MAX - ETA_MIN)))

    def gp_posterior(
        self, candidate_etas: Sequence[float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute exact time-discounted 1D RBF GP posterior `(mean, std)` at `candidate_etas`.

        Observation `i` from age `age_i = (t - 1) - i` receives discounted observation noise
        `noise_var * gamma_meta^(-age_i)` (Bogunovic et al. 2016), so old scores smoothly
        fade AND posterior uncertainty re-inflates over stale regions as `Main` evolves.
        """
        cand_u = np.array([self._norm_eta(e) for e in candidate_etas], dtype=np.float64)
        prior_mean = 0.50
        if not self.history:
            return (
                np.full(len(cand_u), prior_mean, dtype=np.float64),
                np.full(len(cand_u), math.sqrt(self.signal_var), dtype=np.float64),
            )

        t = len(self.history)
        obs_u = np.array([self._norm_eta(r["eta"]) for r in self.history], dtype=np.float64)
        obs_y = np.array([float(r["fitness"]) for r in self.history], dtype=np.float64)

        ell2 = self.lengthscale * self.lengthscale
        diff_oo = obs_u[:, None] - obs_u[None, :]
        K = self.signal_var * np.exp(-0.5 * (diff_oo * diff_oo) / ell2)

        ages = np.arange(t - 1, -1, -1, dtype=np.float64)
        inv_weights = np.power(self.gamma_meta, -ages)
        K_eff = K + np.diag(self.noise_var * inv_weights + 1e-6)

        L = np.linalg.cholesky(K_eff)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, obs_y - prior_mean))

        diff_co = cand_u[:, None] - obs_u[None, :]
        K_star = self.signal_var * np.exp(-0.5 * (diff_co * diff_co) / ell2)

        mu = prior_mean + K_star @ alpha
        V = np.linalg.solve(L, K_star.T)
        var = np.maximum(1e-6, self.signal_var - np.sum(V * V, axis=0))
        std = np.sqrt(var)
        return mu, std

    def sample_next(self) -> CaraRiskUtility:
        """Select the next Exploiter generation's 1D CARA risk utility."""
        if self.mode == "off":
            return PURE_MINIMAX

        idx = self._draw_count
        self._draw_count += 1

        if self.mode == "discrete_ucb":
            n_arms = len(DISCRETE_PORTFOLIO)
            if idx < n_arms:
                arm = DISCRETE_PORTFOLIO[idx]
                return CaraRiskUtility(eta=arm.eta, label=arm.label, source="warmstart")
            u_rand = self._rng.random()
            if u_rand < self.minimax_anchor_prob:
                return CaraRiskUtility(eta=0.0, label="PureMinimax", source="anchor_minimax")
            if u_rand < self.minimax_anchor_prob + self.uniform_floor_prob:
                arm = self._rng.choice(DISCRETE_PORTFOLIO)
                return CaraRiskUtility(eta=arm.eta, label=arm.label, source="uniform_floor")

            t = len(self.history)
            arm_w_sum = [0.0] * n_arms
            arm_y_sum = [0.0] * n_arms
            for i, rec in enumerate(self.history):
                age = (t - 1) - i
                w = self.gamma_meta ** age
                best_a = min(range(n_arms), key=lambda a: abs(DISCRETE_PORTFOLIO[a].eta - float(rec["eta"])))
                arm_w_sum[best_a] += w
                arm_y_sum[best_a] += w * float(rec["fitness"])
            tot_w = max(sum(arm_w_sum), 1.0)
            scores = []
            for a in range(n_arms):
                if arm_w_sum[a] <= 1e-9:
                    scores.append(1e9)
                else:
                    mean_a = arm_y_sum[a] / arm_w_sum[a]
                    bonus = self.beta_ucb * math.sqrt(math.log(tot_w + 1.0) / arm_w_sum[a]) * 0.25
                    scores.append(mean_a + bonus)
            pick = int(np.argmax(scores))
            arm = DISCRETE_PORTFOLIO[pick]
            return CaraRiskUtility(eta=arm.eta, label=arm.label, source="discrete_ucb")

        # mode == "gp_ucb": 3-point risk-axis warm-start -> active 1D RBF GP-UCB from g >= 4
        if idx < len(WARMSTART_PORTFOLIO):
            return WARMSTART_PORTFOLIO[idx]

        u_rand = self._rng.random()
        if u_rand < self.minimax_anchor_prob:
            return CaraRiskUtility(eta=0.0, label="PureMinimax", source="anchor_minimax")
        if u_rand < self.minimax_anchor_prob + self.uniform_floor_prob:
            eta_u = round(self._rng.uniform(ETA_MIN, ETA_MAX), 3)
            return CaraRiskUtility(eta=eta_u, label=_label_for_eta(eta_u), source="uniform_floor")

        grid = np.linspace(ETA_MIN, ETA_MAX, 181, dtype=np.float64)
        mu, std = self.gp_posterior(grid)
        ucb = mu + self.beta_ucb * std
        # Deterministic tie-breaking with tiny jitter so symmetric initial ties explore cleanly
        jitter = np.array([self._rng.uniform(0.0, 1e-6) for _ in range(len(grid))], dtype=np.float64)
        best_idx = int(np.argmax(ucb + jitter))
        best_eta = round(float(grid[best_idx]), 3)
        return CaraRiskUtility(eta=best_eta, label=_label_for_eta(best_eta), source="gp_ucb")

    def record_generation_outcome(
        self,
        gen_id: int,
        util: CaraRiskUtility,
        rolling_wr: float,
        pareto_excess: float,
        rejected: bool,
        snap_name: Optional[str] = None,
    ) -> float:
        """Record a finished Exploiter generation's pure zero-sum Gamescape fitness."""
        fitness = compute_pure_gamescape_fitness(
            rolling_wr=rolling_wr,
            pareto_excess=pareto_excess,
            stationary_nash_weight=0.0,
        )
        self.history.append(
            {
                "gen_id": int(gen_id),
                "eta": round(float(util.eta), 4),
                "draw_payoff": round(float(util.draw_payoff), 4),
                "breach_threshold": round(float(util.breach_threshold), 4),
                "label": str(util.label),
                "source": str(util.source),
                "rolling_wr": round(float(rolling_wr), 4),
                "pareto_excess": round(float(pareto_excess), 4),
                "rejected": bool(rejected),
                "snap_name": snap_name,
                "nash_weight": 0.0,
                "fitness": round(float(fitness), 4),
            }
        )
        return fitness

    def update_stationary_nash_bonus(self, snap_name: str, nash_weight: float) -> bool:
        """
        Idempotently update a graduated Exploiter's fitness using its latest stationary CRN
        `eval_payoff` Nash weight (called right after `evaluate_league_tournament`).
        """
        if not snap_name:
            return False
        updated = False
        nw = max(0.0, min(1.0, float(nash_weight)))
        for rec in self.history:
            if rec.get("snap_name") == snap_name:
                rec["nash_weight"] = round(nw, 4)
                rec["fitness"] = round(
                    compute_pure_gamescape_fitness(
                        rolling_wr=float(rec.get("rolling_wr", 0.0)),
                        pareto_excess=float(rec.get("pareto_excess", 0.0)),
                        stationary_nash_weight=nw,
                    ),
                    4,
                )
                updated = True
        return updated

    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "mode": self.mode,
            "gamma_meta": self.gamma_meta,
            "beta_ucb": self.beta_ucb,
            "lengthscale": self.lengthscale,
            "signal_var": self.signal_var,
            "noise_var": self.noise_var,
            "minimax_anchor_prob": self.minimax_anchor_prob,
            "uniform_floor_prob": self.uniform_floor_prob,
            "seed": self.seed,
            "draw_count": int(self._draw_count),
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExploiterRiskMetaSampler":
        obj = cls(
            role=str(d.get("role", "main_exploiter")),
            mode=str(d.get("mode", "gp_ucb")),
            gamma_meta=float(d.get("gamma_meta", 0.85)),
            beta_ucb=float(d.get("beta_ucb", 1.5)),
            lengthscale=float(d.get("lengthscale", 0.35)),
            signal_var=float(d.get("signal_var", 0.09)),
            noise_var=float(d.get("noise_var", 0.005)),
            minimax_anchor_prob=float(d.get("minimax_anchor_prob", 0.10)),
            uniform_floor_prob=float(d.get("uniform_floor_prob", 0.15)),
            seed=int(d.get("seed", 202624)),
        )
        obj._draw_count = int(d.get("draw_count", len(d.get("history") or [])))
        obj.history = [dict(r) for r in (d.get("history") or [])]
        # Advance RNG deterministically to avoid repeating prior draws on resume
        for _ in range(obj._draw_count):
            obj._rng.random()
        return obj
