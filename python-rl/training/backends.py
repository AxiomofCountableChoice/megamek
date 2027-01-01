"""
Swappable Batched Environment Backends (`BatchedEnvBackend` protocol):
  - `RustSimBackend`: wraps GIL-free Rayon `rust_sim.VecBattleTechEnv` for high-throughput
    single-player (`vs_bot`) and two-player (`two_player`) RL training and evaluation.
  - `MegaMekSocketBackend`: manages a concurrent pool of headless MegaMek JVMs over TCP
    MessagePack (`MegaMekEnvironment`), translating ActionTree path indices via
    `MegaMekAgent._decode_trajectory` so the exact same IMPALA actor / evaluator code runs
    seamlessly across both Rust and live MegaMek.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData

PYTHON_RL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PYTHON_RL_DIR.parent
MEGAMEK_DIR = REPO_ROOT / "megamek"
MEGAMEK_BIN = MEGAMEK_DIR / "build" / "install" / "MegaMek" / "bin" / "megamek"

if str(PYTHON_RL_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_RL_DIR))

from env import MegaMekEnvironment
from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch
from training.common import default_training_assets


# ---------------------------------------------------------------------------
# Shared Princess Profiles, Port Allocation & JVM Process-Group Hygiene
# ---------------------------------------------------------------------------

PRINCESS_PROFILES: Tuple[str, ...] = (
    "DEFAULT",
    "RUTHLESS",
    "BERSERK",
    "CAUTIOUS_SNIPER",
    "COHESIVE_LANCE",
    "PIRATE",
)

HARD_PRINCESS_PROFILES: Tuple[str, ...] = (
    "DEFAULT",
    "DEFAULT_HARD",
    "HARD_UTILITY",
    "AGGRESSIVE_SWARM",
)

_GLOBAL_PORT_LOCK = threading.Lock()
_GLOBAL_USED_PORTS: set[int] = set()


def allocate_port_pair(
    preferred_base: int,
    used_ports: Optional[set[int]] = None,
    lock: Optional[threading.Lock] = None,
) -> Tuple[int, int]:
    """Allocate a verified-free `(server_port, rl_port = server_port + 1000)` pair."""
    u_ports = _GLOBAL_USED_PORTS if used_ports is None else used_ports
    p_lock = _GLOBAL_PORT_LOCK if lock is None else lock
    with p_lock:
        cand = preferred_base
        for _ in range(400):
            rl_cand = cand + 1000
            if cand in u_ports or rl_cand in u_ports:
                cand += 7
                continue
            s1 = s2 = None
            try:
                s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s1.bind(("127.0.0.1", cand))
                s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s2.bind(("127.0.0.1", rl_cand))
                u_ports.add(cand)
                u_ports.add(rl_cand)
                return cand, rl_cand
            except OSError:
                cand += 7
            finally:
                if s1 is not None:
                    s1.close()
                if s2 is not None:
                    s2.close()
    raise RuntimeError(f"Could not allocate free (server_port, rl_port) pair near {preferred_base}")


def terminate_proc_group(proc: Optional[subprocess.Popen]) -> None:
    """Gracefully terminate a subprocess and its entire POSIX process group."""
    if proc is None:
        return
    try:
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5.0)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Match Scheduling & Shared Backend Result Types
# ---------------------------------------------------------------------------


@dataclass
class MatchSpec:
    match_idx: int
    board_path: Optional[str]
    p1_mechs: List[str]
    p2_mechs: List[str]
    princess_profile: str = "DEFAULT"
    princess_skill: Optional[str] = None
    use_deployment: bool = False
    bot_engine: str = "princess"


@dataclass
class EpisodeOutcome:
    env_idx: int
    won: Optional[bool]  # True = policy won, False = policy lost, None = draw
    policy_side: int
    opponent_name: str
    rounds: int = 0
    final_bv_ratio_p1: float = 0.0
    final_bv_ratio_p2: float = 0.0
    from_psi: bool = False
    policy_steps: int = 0


@dataclass
class BatchStepResult:
    obs_list: List[Any]
    rewards: np.ndarray  # (N,) float32 for vs_opponent, or (N, 2) float32 for two_player
    dones: np.ndarray  # (N,) bool
    winners: List[Optional[int]]
    outcomes: List[EpisodeOutcome] = field(default_factory=list)
    infos: List[Dict[str, Any]] = field(default_factory=list)
    from_psi_flags: Optional[List[bool]] = None


def _build_dynamic_unit_pool_pairs(
    mechs: Sequence[str],
    team_size: int,
    preset: str,
    num_pairs: int = 12,
    seed: int = 202624,
) -> List[Tuple[List[str], List[str]]]:
    """Deterministically sample BV2-balanced (`<= 6%`) Combined-Arms lance pairs from any clean unit pool."""
    import random
    import rust_sim  # type: ignore

    rng = random.Random(seed + team_size * 97)
    meks: List[Tuple[str, int]] = []
    vehs: List[Tuple[str, int]] = []
    infs: List[Tuple[str, int]] = []
    all_u: List[Tuple[str, int]] = []
    for p in mechs:
        try:
            ct, _ch, bv, _nw, clean = rust_sim.inspect_clean_unit(str(p))
            if not clean:
                continue
        except Exception:
            continue
        item = (str(p), int(bv))
        all_u.append(item)
        if ct in ("biped_mek", "quad_mek"):
            meks.append(item)
        elif ct == "infantry":
            infs.append(item)
        else:
            vehs.append(item)

    if not all_u:
        return [([mechs[0]] * team_size, [mechs[min(1, len(mechs) - 1)]] * team_size)]

    def _slot_plan(pair_idx: int) -> Tuple[int, int, int]:
        if preset != "combined_arms" or team_size <= 1 or not vehs:
            return (team_size, 0, 0) if meks else (0, team_size, 0)
        if team_size == 2:
            return (1, 1, 0) if (pair_idx % 3 != 2) else (2, 0, 0)
        if team_size == 3:
            if infs and pair_idx % 2 == 0:
                return (1, 1, 1)
            return (2, 1, 0)
        if team_size == 4:
            if infs and pair_idx % 2 == 0:
                return (2, 1, 1)
            return (2, 2, 0)
        if team_size == 5:
            if infs and pair_idx % 3 != 2:
                return (2, 2, 1)
            return (3, 2, 0)
        # 6v6
        if infs:
            return (3, 2, 1)
        return (3, 3, 0)

    def _draw_force(n_m: int, n_v: int, n_i: int) -> Tuple[List[str], int]:
        chosen: List[Tuple[str, int]] = []
        used: set[str] = set()
        for cnt, pool in ((n_m, meks or all_u), (n_v, vehs or all_u), (n_i, infs or all_u)):
            for _ in range(cnt):
                cand = rng.choice(pool)
                for _retry in range(8):
                    if cand[0] not in used or len(pool) <= cnt:
                        break
                    cand = rng.choice(pool)
                chosen.append(cand)
                used.add(cand[0])
        return [c[0] for c in chosen], sum(c[1] for c in chosen)

    pairs: List[Tuple[List[str], List[str]]] = []
    for k in range(max(4, num_pairs)):
        n_m, n_v, n_i = _slot_plan(k)
        a_team, bv_a = _draw_force(n_m, n_v, n_i)
        best_b, best_rel = a_team, float("inf")
        denom = max(bv_a, 1)
        for _ in range(128):
            b_cand, bv_b = _draw_force(n_m, n_v, n_i)
            rel = abs(bv_b - bv_a) / denom
            if rel < best_rel:
                best_rel = rel
                best_b = b_cand
                if best_rel <= 0.05:
                    break
        pairs.append((a_team, best_b))
    return pairs


def build_match_schedule(
    num_matches: int,
    team_size: int,
    preset: str = "extended",
    random_map: bool = False,
    princess_profile: str = "DEFAULT",
    vary_princess: bool = False,
    princess_suite: Optional[str] = None,
    princess_skill: Optional[str] = None,
    start_match: int = 0,
    use_deployment: bool = False,
    map_size: str = "1sheet",
    map_pool: str = "core10",
    mirror_rosters: bool = False,
    unit_pool: str = "core32",
    bot_engine: str = "princess",
) -> List[MatchSpec]:
    """Build mirrored, BV-balanced official (`16x17` / `32x17`) board match schedules for `1v1..6v6` (pure-Mech or Combined Arms)."""
    boards, mechs = default_training_assets(
        preset, map_size=map_size, map_pool=map_pool, unit_pool=unit_pool
    )
    assert len(mechs) >= 2 * team_size, f"Preset '{preset}' (unit_pool='{unit_pool}') needs >= {2 * team_size} units, has {len(mechs)}"

    pairs: List[Tuple[List[str], List[str]]] = []
    if str(unit_pool or "core32").lower() != "core32":
        pairs = _build_dynamic_unit_pool_pairs(mechs, team_size, preset)
    elif preset == "combined_arms" and len(mechs) >= 32:
        # Indices: 0..11 Biped, 12..13 Quad (Goliath, Scorpion), 14..25 Vehicles, 26..31 Infantry
        if team_size == 2:
            pairs = [
                ([mechs[0], mechs[14]], [mechs[1], mechs[15]]),       # HBK+Manticore vs CN9+Demolisher
                ([mechs[12], mechs[16]], [mechs[5], mechs[21]]),      # Goliath+Bulldog vs CPLT+Hetzer
                ([mechs[13], mechs[24]], [mechs[2], mechs[25]]),      # ScorpionQuad+Pegasus vs WVR+Saladin
                ([mechs[7], mechs[26]], [mechs[9], mechs[27]]),       # WHM+FootRifle vs TDR+FootLaser
            ]
        elif team_size == 3:
            pairs = [
                ([mechs[7], mechs[14], mechs[30]], [mechs[5], mechs[15], mechs[29]]),
                ([mechs[12], mechs[16], mechs[26]], [mechs[9], mechs[21], mechs[27]]),
                ([mechs[13], mechs[24], mechs[28]], [mechs[2], mechs[25], mechs[31]]),
                ([mechs[4], mechs[19], mechs[22]], [mechs[8], mechs[20], mechs[23]]),
            ]
        elif team_size == 4:
            pairs = [
                ([mechs[7], mechs[10], mechs[14], mechs[30]], [mechs[5], mechs[2], mechs[15], mechs[29]]),
                ([mechs[12], mechs[1], mechs[16], mechs[26]], [mechs[9], mechs[13], mechs[21], mechs[27]]),
                ([mechs[4], mechs[19], mechs[25], mechs[6]], [mechs[8], mechs[20], mechs[24], mechs[11]]),
                ([mechs[9], mechs[18], mechs[22], mechs[28]], [mechs[5], mechs[14], mechs[23], mechs[31]]),
                ([mechs[12], mechs[0], mechs[15], mechs[17]], [mechs[4], mechs[3], mechs[18], mechs[17]]),
                ([mechs[13], mechs[2], mechs[25], mechs[30]], [mechs[0], mechs[3], mechs[16], mechs[28]]),
            ]
        elif team_size == 5:
            pairs = [
                ([mechs[7], mechs[10], mechs[14], mechs[24], mechs[30]], [mechs[5], mechs[2], mechs[15], mechs[25], mechs[29]]),
                ([mechs[12], mechs[1], mechs[18], mechs[16], mechs[26]], [mechs[9], mechs[13], mechs[19], mechs[21], mechs[27]]),
                ([mechs[8], mechs[0], mechs[20], mechs[22], mechs[28]], [mechs[4], mechs[3], mechs[14], mechs[23], mechs[31]]),
                ([mechs[12], mechs[6], mechs[15], mechs[24], mechs[27]], [mechs[5], mechs[11], mechs[18], mechs[25], mechs[26]]),
                ([mechs[9], mechs[13], mechs[19], mechs[16], mechs[31]], [mechs[7], mechs[1], mechs[20], mechs[21], mechs[28]]),
                ([mechs[4], mechs[2], mechs[16], mechs[23], mechs[29]], [mechs[8], mechs[11], mechs[21], mechs[22], mechs[30]]),
            ]
        else:  # 6v6 Combined Arms
            pairs = [
                ([mechs[7], mechs[10], mechs[14], mechs[24], mechs[28], mechs[30]], [mechs[5], mechs[2], mechs[15], mechs[25], mechs[29], mechs[31]]),
                ([mechs[12], mechs[1], mechs[18], mechs[16], mechs[26], mechs[30]], [mechs[9], mechs[13], mechs[19], mechs[21], mechs[27], mechs[28]]),
                ([mechs[8], mechs[0], mechs[20], mechs[22], mechs[17], mechs[26]], [mechs[4], mechs[3], mechs[14], mechs[23], mechs[17], mechs[27]]),
                ([mechs[12], mechs[6], mechs[15], mechs[19], mechs[24], mechs[31]], [mechs[5], mechs[11], mechs[18], mechs[20], mechs[25], mechs[29]]),
            ]
    elif team_size == 1:
        pairs = [
            ([mechs[0]], [mechs[1]]),
            ([mechs[2]], [mechs[3]]),
        ]
        if len(mechs) >= 8:
            pairs.append(([mechs[4]], [mechs[7]]))
            pairs.append(([mechs[5]], [mechs[2]]))
    elif team_size == 2:
        pairs = [
            ([mechs[0], mechs[2]], [mechs[1], mechs[3]]),
            ([mechs[0], mechs[3]], [mechs[1], mechs[2]]),
        ]
        if len(mechs) >= 8:
            pairs.append(([mechs[4], mechs[6]], [mechs[7], mechs[5]]))
    elif team_size == 3:
        if len(mechs) >= 12:
            pairs = [
                ([mechs[7], mechs[2], mechs[1]], [mechs[5], mechs[3], mechs[6]]),
                ([mechs[4], mechs[0], mechs[11]], [mechs[9], mechs[10], mechs[6]]),
                ([mechs[8], mechs[1], mechs[11]], [mechs[5], mechs[10], mechs[0]]),
            ]
        else:
            pairs = [
                ([mechs[4], mechs[0], mechs[6]], [mechs[5], mechs[7], mechs[1]]),
                ([mechs[7], mechs[2], mechs[1]], [mechs[5], mechs[3], mechs[6]]),
            ]
    elif team_size == 4:
        if len(mechs) >= 12:
            pairs = [
                ([mechs[7], mechs[5], mechs[2], mechs[6]], [mechs[4], mechs[0], mechs[3], mechs[1]]),
                ([mechs[8], mechs[10], mechs[0], mechs[11]], [mechs[4], mechs[9], mechs[2], mechs[1]]),
                ([mechs[5], mechs[9], mechs[3], mechs[6]], [mechs[7], mechs[10], mechs[2], mechs[1]]),
                ([mechs[8], mechs[9], mechs[1], mechs[6]], [mechs[4], mechs[5], mechs[7], mechs[11]]),
                ([mechs[10], mechs[2], mechs[0], mechs[11]], [mechs[9], mechs[3], mechs[1], mechs[6]]),
                ([mechs[4], mechs[7], mechs[3], mechs[11]], [mechs[5], mechs[10], mechs[0], mechs[2]]),
            ]
        else:
            pairs = [
                ([mechs[7], mechs[5], mechs[2], mechs[6]], [mechs[4], mechs[0], mechs[3], mechs[1]]),
                ([mechs[4], mechs[2], mechs[3], mechs[6]], [mechs[5], mechs[7], mechs[0], mechs[1]]),
            ]
    else:
        pairs = [
            ([mechs[8], mechs[7], mechs[2], mechs[0], mechs[11]], [mechs[4], mechs[5], mechs[9], mechs[1], mechs[6]]),
            ([mechs[8], mechs[5], mechs[10], mechs[1], mechs[6]], [mechs[4], mechs[9], mechs[7], mechs[2], mechs[3]]),
            ([mechs[8], mechs[9], mechs[3], mechs[0], mechs[11]], [mechs[4], mechs[5], mechs[10], mechs[1], mechs[6]]),
            ([mechs[4], mechs[7], mechs[10], mechs[1], mechs[11]], [mechs[5], mechs[9], mechs[2], mechs[3], mechs[0]]),
            ([mechs[8], mechs[10], mechs[2], mechs[1], mechs[11]], [mechs[5], mechs[9], mechs[7], mechs[3], mechs[6]]),
            ([mechs[4], mechs[9], mechs[2], mechs[0], mechs[6]], [mechs[8], mechs[7], mechs[3], mechs[1], mechs[11]]),
        ]

    active_suite: Optional[Tuple[str, ...]] = None
    if princess_suite == "hard4":
        active_suite = HARD_PRINCESS_PROFILES
    elif princess_suite == "varied6" or vary_princess:
        active_suite = PRINCESS_PROFILES

    schedule: List[MatchSpec] = []
    for offset in range(num_matches):
        i = start_match + offset
        pair_num = i // 2
        if active_suite is not None:
            profile = active_suite[pair_num % len(active_suite)]
            suite_len = len(active_suite)
        else:
            profile = princess_profile.upper()
            suite_len = len(PRINCESS_PROFILES)
        pair_idx = (pair_num + pair_num // suite_len) % len(pairs)
        board_idx = pair_num % len(boards)
        a_team, b_team = pairs[pair_idx]
        if mirror_rosters:
            # Exact mirror forces (Team A == Team B) eliminate BV 2.0 single-sheet skew completely,
            # cycling through both Roster A (even) and Roster B (odd) on each board & Princess profile.
            chosen = a_team if (i % 2 == 0) else b_team
            p1, p2 = list(chosen), list(chosen)
        elif i % 2 == 0:
            p1, p2 = list(a_team), list(b_team)
        else:
            p1, p2 = list(b_team), list(a_team)
        schedule.append(
            MatchSpec(
                match_idx=i,
                board_path=None if random_map else boards[board_idx],
                p1_mechs=p1,
                p2_mechs=p2,
                princess_profile=profile,
                princess_skill=princess_skill,
                use_deployment=bool(use_deployment),
                bot_engine=str(bot_engine or "princess").lower(),
            )
        )
    return schedule


# ---------------------------------------------------------------------------
# Unified BatchedEnvBackend Protocol
# ---------------------------------------------------------------------------


class BatchedEnvBackend(Protocol):
    num_envs: int
    backend_name: str

    def collate_obs(
        self,
        obs_list: Sequence[Any],
        y_sequences: Optional[Sequence[Sequence[int]]] = None,
        device: Optional[torch.device | str] = None,
    ) -> HeteroData: ...

    def reset(self) -> List[Any]: ...

    def step(self, paths: List[List[int]]) -> BatchStepResult: ...

    def set_shaping_weights(
        self, bv_weight: float, kill_weight: float = 0.0, gamma: float = 0.996
    ) -> None: ...

    def clear_psi_pool(self) -> None: ...

    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# RustSimBackend (GIL-Free Rayon VecBattleTechEnv)
# ---------------------------------------------------------------------------


class RustSimBackend:
    """
    High-throughput native Rust `VecBattleTechEnv` backend conforming to `BatchedEnvBackend`.
    Supports:
      - `mode="vs_bot"`: stationary MDP stepping against Rust Princess/HardTactical bots.
      - `mode="two_player"`: full two-player stepping (`active_players`, `step_two_player`,
        `bot_action_paths`) for Nash Self-Play League training.
    """

    backend_name: str = "rust"

    def __init__(
        self,
        num_envs: int,
        board_paths: Sequence[str],
        mech_paths: Sequence[str],
        team_size: int = 2,
        team_sizes: Optional[Sequence[int]] = None,
        mode: str = "vs_bot",
        bot_profile: str = "princess_varied",
        bot_temperature: float = 0.02,
        bv_weight: float = 0.0,
        kill_weight: float = 0.0,
        gamma: float = 0.996,
        psi_prob: float = 0.0,
        psi_max_pool: int = 64,
        seed: int = 42,
        max_rounds: int = 30,
        max_rounds_2sheet: Optional[int] = None,
        use_deployment: bool = False,
        force_mix: str = "uniform",
        skill_diversity: bool = False,
        paired_mirror: bool = False,
        stitch_prob: float = 0.0,
        asymmetric_prob: float = 0.0,
        asymmetric_archetype: Optional[str] = None,
        freeform_bv_prob: float = 0.0,
        center_control_weight: float = 0.0,
    ) -> None:
        import rust_sim  # type: ignore

        if mode not in ("vs_bot", "two_player"):
            raise ValueError(f"Unsupported RustSimBackend mode: {mode}")
        self.num_envs = int(num_envs)
        self.mode = mode
        self.bot_profile = bot_profile
        self.bot_temperature = float(bot_temperature)
        self.policy_sides = [i % 2 for i in range(self.num_envs)]

        self.vec = rust_sim.VecBattleTechEnv(
            self.num_envs,
            list(board_paths),
            list(mech_paths),
            team_size=int(team_size),
            seed=int(seed),
            max_rounds=int(max_rounds),
            team_sizes=list(team_sizes) if team_sizes else None,
            use_deployment=bool(use_deployment),
            force_mix=str(force_mix),
            skill_diversity=bool(skill_diversity),
            paired_mirror=bool(paired_mirror),
            stitch_prob=float(stitch_prob),
            asymmetric_prob=float(asymmetric_prob),
            asymmetric_archetype=asymmetric_archetype,
            center_control_weight=float(center_control_weight),
            max_rounds_2sheet=(
                None if max_rounds_2sheet is None else int(max_rounds_2sheet)
            ),
            freeform_bv_prob=float(freeform_bv_prob),
        )
        self.gamma = float(gamma)
        self.vec.set_bot_profile(bot_profile)
        self.vec.set_shaping_weights(float(bv_weight), float(kill_weight), self.gamma)
        if psi_prob > 0.0:
            self.vec.set_psi(float(psi_prob), int(psi_max_pool))

    def collate_obs(
        self,
        obs_list: Sequence[Any],
        y_sequences: Optional[Sequence[Sequence[int]]] = None,
        device: Optional[torch.device | str] = None,
    ) -> HeteroData:
        return collate_rust_obs_batch(obs_list, y_sequences=y_sequences, device=device)

    def set_shaping_weights(
        self, bv_weight: float, kill_weight: float = 0.0, gamma: Optional[float] = None
    ) -> None:
        g = self.gamma if gamma is None else float(gamma)
        self.gamma = g
        self.vec.set_shaping_weights(float(bv_weight), float(kill_weight), g)

    def set_center_control_weight(self, weight: float) -> None:
        self.vec.set_center_control_weight(float(weight))

    def set_asymmetric_prob(self, prob: float) -> None:
        self.vec.set_asymmetric_prob(float(prob))

    def set_freeform_bv_prob(self, prob: float) -> None:
        self.vec.set_freeform_bv_prob(float(prob))

    def current_pair_seeds(self) -> List[int]:
        return [int(s) for s in self.vec.current_pair_seeds()]

    def last_done_pair_seeds(self) -> List[int]:
        return [int(s) for s in self.vec.last_done_pair_seeds()]

    def set_next_reset_pair_seeds(self, seeds: Sequence[Optional[int]]) -> None:
        self.vec.set_next_reset_pair_seeds(
            [None if s is None else int(s) for s in seeds]
        )

    def set_psi(self, psi_prob: float, max_pool: int = 64) -> None:
        self.vec.set_psi(float(psi_prob), int(max_pool))

    def clear_psi_pool(self) -> None:
        self.vec.clear_psi_pool()

    def set_bot_profile(self, profile: str) -> None:
        self.bot_profile = profile
        self.vec.set_bot_profile(profile)

    def active_players(self) -> List[int]:
        return [int(p) for p in self.vec.active_players()]

    def bot_action_paths(
        self,
        temperature: Optional[float] = None,
        profile: Optional[str] = None,
    ) -> List[List[int]]:
        temp = self.bot_temperature if temperature is None else float(temperature)
        return self.vec.bot_action_paths(temp, profile or self.bot_profile)

    def reset(self) -> List[Any]:
        if self.mode == "vs_bot":
            return list(self.vec.reset_vs_bot(self.policy_sides, self.bot_temperature))
        return list(self.vec.reset_all())

    def step(self, paths: List[List[int]]) -> BatchStepResult:
        if self.mode != "vs_bot":
            return self.step_two_player(paths)
        next_obs, rews_np, dones_np, winners = self.vec.step_batch_vs_bot(
            paths, self.policy_sides, self.bot_temperature
        )
        dones_arr = np.asarray(dones_np, dtype=np.bool_)
        from_psi_flags = (
            [bool(x) for x in self.vec.last_done_from_psi()]
            if bool(dones_arr.any())
            else [False] * self.num_envs
        )
        outcomes: List[EpisodeOutcome] = []
        opp_name = f"rust_{self.bot_profile}_bot"
        for i in range(self.num_envs):
            if bool(dones_arr[i]):
                w = winners[i]
                w_norm = None if (w is None or int(w) not in (0, 1)) else int(w)
                won = None if w_norm is None else (w_norm == self.policy_sides[i])
                outcomes.append(
                    EpisodeOutcome(
                        env_idx=i,
                        won=won,
                        policy_side=self.policy_sides[i],
                        opponent_name=opp_name,
                        from_psi=from_psi_flags[i],
                    )
                )
        return BatchStepResult(
            obs_list=list(next_obs),
            rewards=np.asarray(rews_np, dtype=np.float32),
            dones=dones_arr,
            winners=[None if (w is None or int(w) not in (0, 1)) else int(w) for w in winners],
            outcomes=outcomes,
            from_psi_flags=from_psi_flags,
        )

    def step_two_player(self, paths: List[List[int]]) -> BatchStepResult:
        next_obs, rews_np, dones_np, winners = self.vec.step_batch(paths)
        dones_arr = np.asarray(dones_np, dtype=np.bool_)
        from_psi_flags = (
            [bool(x) for x in self.vec.last_done_from_psi()]
            if bool(dones_arr.any())
            else [False] * self.num_envs
        )
        return BatchStepResult(
            obs_list=list(next_obs),
            rewards=np.asarray(rews_np, dtype=np.float32),
            dones=dones_arr,
            winners=[None if (w is None or int(w) not in (0, 1)) else int(w) for w in winners],
            from_psi_flags=from_psi_flags,
        )

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# MegaMekSocketBackend (Concurrent Headless MegaMek JVM Pool)
# ---------------------------------------------------------------------------


@dataclass
class _MegaMekSlot:
    slot_idx: int
    proc: Optional[subprocess.Popen] = None
    env: Optional[MegaMekEnvironment] = None
    server_port: int = 0
    rl_port: int = 0
    spec: Optional[MatchSpec] = None
    cur_graph: Optional[HeteroData] = None
    cur_mask: Any = None
    cur_payload: Optional[Dict[str, Any]] = None
    done: bool = False
    rounds_played: int = 0
    last_rewards: Dict[str, Any] = field(default_factory=dict)


class MegaMekSocketBackend:
    """
    Concurrent headless MegaMek JVM pool conforming to `BatchedEnvBackend`.
    Runs `num_envs` live MegaMek instances over TCP MessagePack (`MegaMekEnvironment`),
    decoding ActionTree path indices via `MegaMekAgent._decode_trajectory` so the exact same
    `ImpalaEngine` actor/evaluator code can train or evaluate directly against MegaMek.
    """

    backend_name: str = "megamek"

    def __init__(
        self,
        schedule: Sequence[MatchSpec],
        num_envs: int = 2,
        base_port: int = 26000,
        max_rounds: int = 30,
        timeout_s: float = 220.0,
        auto_reset: bool = True,
        bv_weight: float = 0.0,
        kill_weight: float = 0.0,
        vp_weight: float = 1.0,
        verify_parity: bool = False,
    ) -> None:
        if not MEGAMEK_BIN.is_file():
            raise FileNotFoundError(
                f"MegaMek dist binary missing at {MEGAMEK_BIN}; run ./gradlew :megamek:installDist"
            )
        if not schedule:
            raise ValueError("MegaMekSocketBackend requires a non-empty MatchSpec schedule")

        self.schedule = list(schedule)
        self.num_envs = int(num_envs)
        self.base_port = int(base_port)
        self.max_rounds = int(max_rounds)
        self.timeout_s = float(timeout_s)
        self.auto_reset = bool(auto_reset)
        self.bv_weight = float(bv_weight)
        self.kill_weight = float(kill_weight)
        self.vp_weight = float(vp_weight)
        self.verify_parity = bool(verify_parity)

        self._spec_cursor = 0
        self._cursor_lock = threading.Lock()
        self._closed = False
        self._slots: List[_MegaMekSlot] = [_MegaMekSlot(slot_idx=i) for i in range(self.num_envs)]
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.num_envs, thread_name_prefix="megamek_slot"
        )
        atexit.register(self.close)

    def _next_spec(self) -> MatchSpec:
        with self._cursor_lock:
            spec = self.schedule[self._spec_cursor % len(self.schedule)]
            self._spec_cursor += 1
            return spec

    def _teardown_slot(self, slot: _MegaMekSlot) -> None:
        if slot.env is not None:
            try:
                slot.env.close()
            except Exception:
                pass
            slot.env = None
        terminate_proc_group(slot.proc)
        slot.proc = None
        if slot.server_port > 0 or slot.rl_port > 0:
            with _GLOBAL_PORT_LOCK:
                _GLOBAL_USED_PORTS.discard(slot.server_port)
                _GLOBAL_USED_PORTS.discard(slot.rl_port)
            slot.server_port = 0
            slot.rl_port = 0

    def _launch_slot(self, slot: _MegaMekSlot) -> HeteroData:
        self._teardown_slot(slot)
        spec = self._next_spec()
        slot.spec = spec
        slot.done = False
        slot.rounds_played = 0
        slot.last_rewards = {}

        server_port, rl_port = allocate_port_pair(self.base_port + slot.slot_idx * 37)
        slot.server_port = server_port
        slot.rl_port = rl_port

        env_vars = os.environ.copy()
        env_vars["RL_SERVER_PORT"] = str(server_port)
        env_vars["MEGAMEK_OPTS"] = "-Djava.awt.headless=true -Xmx2G"
        env_vars["RL_DEBUG_SYNC"] = "false"
        env_vars["RL_SILENT"] = "true"
        if self.verify_parity:
            env_vars["RL_INCLUDE_PARITY_STATE"] = "true"

        cmd = [
            str(MEGAMEK_BIN),
            "-rlexport",
            "-autogen",
            "-p1meks",
            ",".join(spec.p1_mechs),
            "-p2meks",
            ",".join(spec.p2_mechs),
            "-princessProfile",
            spec.princess_profile,
            "-botEngine",
            str(spec.bot_engine or "princess").lower(),
            "-maxRounds",
            str(self.max_rounds),
        ]
        if spec.princess_skill:
            cmd.extend(["-p2Skill", spec.princess_skill])
        if spec.use_deployment:
            cmd.append("-useDeployment")
        if spec.board_path:
            cmd.extend(["-board", spec.board_path])
        else:
            cmd.append("-randomMap")

        proc = subprocess.Popen(
            cmd,
            cwd=str(MEGAMEK_DIR),
            env=env_vars,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        slot.proc = proc

        # Direct single connect (never probe-and-close!)
        connect_deadline = time.time() + min(45.0, self.timeout_s)
        last_err: Optional[Exception] = None
        connected_sock: Optional[socket.socket] = None
        while time.time() < connect_deadline:
            if proc.poll() is not None:
                _, err_b = proc.communicate(timeout=5.0)
                raise RuntimeError(
                    f"MegaMek slot {slot.slot_idx} JVM exited early (rc={proc.returncode}): "
                    f"{err_b.decode(errors='replace')[-400:]}"
                )
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.settimeout(1.0)
                s.connect(("127.0.0.1", rl_port))
                s.settimeout(max(120.0, self.timeout_s))
                connected_sock = s
                break
            except OSError as exc:
                s.close()
                last_err = exc
                time.sleep(0.3)
        if connected_sock is None:
            self._teardown_slot(slot)
            raise TimeoutError(
                f"MegaMek slot {slot.slot_idx} could not connect to RL port {rl_port}: {last_err}"
            )

        mm_env = MegaMekEnvironment(
            host="127.0.0.1",
            port=rl_port,
            device=None,
            connect_on_init=False,
            beta_bv=self.bv_weight,
            beta_kill=self.kill_weight,
            beta_vp=self.vp_weight,
        )
        mm_env.network.sock = connected_sock
        mm_env.network.connected = True
        slot.env = mm_env

        graph, mask, payload = mm_env.reset()
        slot.cur_graph = graph.cpu()
        slot.cur_mask = mask
        slot.cur_payload = payload
        if isinstance(payload, dict) and isinstance(payload.get("rewards"), dict):
            slot.last_rewards = dict(payload["rewards"])
        return slot.cur_graph

    @staticmethod
    def _clone_graph_with_seq(g: HeteroData, seq: Optional[Sequence[int]]) -> HeteroData:
        g_copy = g.clone()
        if seq is not None:
            g_copy.y_sequence = torch.tensor(list(seq), dtype=torch.long)
            g_copy.y_len = torch.tensor([len(seq)], dtype=torch.long)
        return g_copy

    def collate_obs(
        self,
        obs_list: Sequence[Any],
        y_sequences: Optional[Sequence[Sequence[int]]] = None,
        device: Optional[torch.device | str] = None,
    ) -> HeteroData:
        if y_sequences is not None:
            graphs = [self._clone_graph_with_seq(g, seq) for g, seq in zip(obs_list, y_sequences)]
        else:
            graphs = [g for g in obs_list]
        batch = Batch.from_data_list(graphs)
        if device is not None:
            dev = torch.device(device)
            batch = batch.to(dev, non_blocking=(dev.type == "cuda"))
        return batch

    def set_shaping_weights(
        self, bv_weight: float, kill_weight: float = 0.0, gamma: Optional[float] = None
    ) -> None:
        self.bv_weight = float(bv_weight)
        self.kill_weight = float(kill_weight)
        for slot in self._slots:
            if slot.env is not None:
                slot.env.reward_calculator.beta_bv = self.bv_weight
                slot.env.reward_calculator.beta_kill = self.kill_weight

    def reset(self) -> List[HeteroData]:
        futs = [self._pool.submit(self._launch_slot, slot) for slot in self._slots]
        return [f.result() for f in futs]

    def _step_slot(
        self, slot: _MegaMekSlot, path: List[int]
    ) -> Tuple[HeteroData, float, bool, Optional[int], Optional[EpisodeOutcome], Dict[str, Any]]:
        if slot.done and not self.auto_reset:
            assert slot.cur_graph is not None
            return slot.cur_graph, 0.0, False, None, None, {}
        if slot.env is None or slot.cur_graph is None:
            g = self._launch_slot(slot)
            return g, 0.0, False, None, None, {"payload": slot.cur_payload}

        action_dict = MegaMekAgent._decode_trajectory(slot.cur_graph, path)
        next_g, next_mask, done, next_payload = slot.env.step(action_dict)

        reward = 0.0
        if isinstance(next_payload, dict):
            reward = float(next_payload.get("reward", 0.0))
            st = next_payload.get("state") or {}
            slot.rounds_played = max(slot.rounds_played, int(st.get("round_number", 0)))
            if isinstance(next_payload.get("rewards"), dict):
                slot.last_rewards = dict(next_payload["rewards"])

        if not done and next_g is not None:
            slot.cur_graph = next_g.cpu()
            slot.cur_mask = next_mask
            slot.cur_payload = next_payload
            return (
                slot.cur_graph,
                reward,
                False,
                None,
                None,
                {"payload": next_payload, "action_dict": action_dict},
            )

        # Episode terminated
        slot.done = True
        raw_win = bool(next_payload.get("win", False)) if isinstance(next_payload, dict) else False
        bv1 = float(slot.last_rewards.get("bv1", 0.0))
        bv2 = float(slot.last_rewards.get("bv2", 0.0))
        init_bv1 = max(1.0, float(slot.last_rewards.get("initial_bv1", 1.0)))
        init_bv2 = max(1.0, float(slot.last_rewards.get("initial_bv2", 1.0)))
        r_p1, r_p2 = bv1 / init_bv1, bv2 / init_bv2
        if raw_win or (bv2 <= 0.0 and bv1 > 0.0):
            won: Optional[bool] = True
            winner: Optional[int] = 0
        elif bv1 <= 0.0 and bv2 > 0.0:
            won = False
            winner = 1
        elif abs(r_p1 - r_p2) < 1e-4:
            won = None
            winner = None
        else:
            won = r_p1 > r_p2
            winner = 0 if won else 1

        profile = slot.spec.princess_profile if slot.spec is not None else "DEFAULT"
        engine = (slot.spec.bot_engine if slot.spec is not None else "princess") or "princess"
        outcome = EpisodeOutcome(
            env_idx=slot.slot_idx,
            won=won,
            policy_side=0,
            opponent_name=f"megamek_{engine.lower()}_{profile}",
            rounds=slot.rounds_played,
            final_bv_ratio_p1=r_p1,
            final_bv_ratio_p2=r_p2,
        )
        info = {"payload": next_payload, "action_dict": action_dict, "spec": slot.spec}
        if self.auto_reset:
            new_graph = self._launch_slot(slot)
            return new_graph, reward, True, winner, outcome, info
        self._teardown_slot(slot)
        return slot.cur_graph, reward, True, winner, outcome, info

    def step(self, paths: List[List[int]]) -> BatchStepResult:
        if len(paths) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} paths, got {len(paths)}")
        futs = [
            self._pool.submit(self._step_slot, slot, paths[i])
            for i, slot in enumerate(self._slots)
        ]
        obs_list: List[HeteroData] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=np.bool_)
        winners: List[Optional[int]] = []
        outcomes: List[EpisodeOutcome] = []
        infos: List[Dict[str, Any]] = []
        for i, f in enumerate(futs):
            g, r, d, w, oc, inf = f.result()
            obs_list.append(g)
            rewards[i] = r
            dones[i] = d
            winners.append(w)
            if oc is not None:
                outcomes.append(oc)
            infos.append(inf)
        return BatchStepResult(
            obs_list=obs_list,
            rewards=rewards,
            dones=dones,
            winners=winners,
            outcomes=outcomes,
            infos=infos,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for slot in self._slots:
            self._teardown_slot(slot)
        self._pool.shutdown(wait=False, cancel_futures=True)
