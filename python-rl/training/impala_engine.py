"""
Unified Sync/Async In-Memory Macro-Level IMPALA Engine (ARCHITECTURE.md §3.1–3.4).

Unifies:
  - `max_lag == 0`: exact synchronous on-policy training (`k - k_beh == 0`, `rho_t == 1.0`).
  - `max_lag >= 1`: asynchronous multi-worker IMPALA with pinned host-RAM `RolloutChunk` queues
    (zero disk I/O, zero persistent VRAM), dual-stream `< 0.1 ms` atomic GPU-to-GPU actor replica
    sync, and strict staleness guarding (`0 <= k - k_beh <= max_lag`).
  - Backend-agnostic operation over any `BatchedEnvBackend` (`RustSimBackend` or
    `MegaMekSocketBackend`) and full `mu_step_log_probs` propagation for exact Prefix
    Radon–Nikodym Macro-Action Entropy.
"""

from __future__ import annotations

import copy
import math
import queue
import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.agent import MegaMekAgent
from state_parser import StateParser
from training.backends import BatchedEnvBackend, EpisodeOutcome, RustSimBackend
from training.bc import BCSample
from training.common import compute_weight_norm, enforce_gpu_thermal_guard
from training.vtrace import compute_macro_vtrace


# ---------------------------------------------------------------------------
# Pinned Host-RAM Trajectory Container
# ---------------------------------------------------------------------------


def _to_pinned_cpu(tensor: torch.Tensor, pin: bool) -> torch.Tensor:
    t = tensor.detach().float().cpu()
    if pin:
        try:
            t = t.pin_memory()
        except Exception:
            pass
    return t


@dataclass
class TacticalTelemetry:
    """Zero-overhead tactical behavior counters accumulated directly from obs + chosen paths."""

    firing_turns: int = 0
    hold_fire_turns: int = 0
    weapons_fired: int = 0
    move_turns: int = 0
    tmm_sum: float = 0.0
    cover_avail: int = 0
    cover_taken: int = 0
    woods_avail: int = 0
    woods_taken: int = 0
    focus_elig: int = 0
    focus_hits: int = 0

    def add_inplace(self, other: "TacticalTelemetry") -> None:
        self.firing_turns += other.firing_turns
        self.hold_fire_turns += other.hold_fire_turns
        self.weapons_fired += other.weapons_fired
        self.move_turns += other.move_turns
        self.tmm_sum += other.tmm_sum
        self.cover_avail += other.cover_avail
        self.cover_taken += other.cover_taken
        self.woods_avail += other.woods_avail
        self.woods_taken += other.woods_taken
        self.focus_elig += other.focus_elig
        self.focus_hits += other.focus_hits

    @property
    def hold_fire_rate(self) -> float:
        return self.hold_fire_turns / max(self.firing_turns, 1)

    @property
    def wpn_per_fire(self) -> float:
        return self.weapons_fired / max(self.firing_turns - self.hold_fire_turns, 1)

    @property
    def mean_tmm(self) -> float:
        return self.tmm_sum / max(self.move_turns, 1)

    @property
    def cover_rate(self) -> float:
        return self.cover_taken / max(self.cover_avail, 1)

    @property
    def woods_rate(self) -> float:
        return self.woods_taken / max(self.woods_avail, 1)

    @property
    def focus_fire_rate(self) -> float:
        return self.focus_hits / max(self.focus_elig, 1)

    def to_metrics(self) -> Dict[str, float]:
        return {
            "hold_fire_rate": self.hold_fire_rate,
            "wpn_per_fire": self.wpn_per_fire,
            "mean_tmm": self.mean_tmm,
            "cover_rate": self.cover_rate,
            "woods_rate": self.woods_rate,
            "focus_fire_rate": self.focus_fire_rate,
            "cover_avail": float(self.cover_avail),
            "woods_avail": float(self.woods_avail),
            "focus_elig": float(self.focus_elig),
            "move_turns": float(self.move_turns),
            "firing_turns": float(self.firing_turns),
        }


@dataclass
class RolloutChunk:
    """
    In-memory version-tagged macro-unroll chunk staged in pinned host RAM (zero disk I/O,
    zero persistent VRAM). Carries per-micro-step behavior log-probs `mu_step_log_probs`
    for exact Prefix Radon–Nikodym Macro-Action Entropy.
    """

    worker_id: int
    role_name: str
    policy_version: int  # k_beh (exact integer learner version at rollout start)
    num_envs: int
    unroll_length: int
    obs_per_step: List[List[Any]]  # [T][N] (Rust obs dicts or CPU HeteroData)
    boot_obs: List[Any]  # [N] bootstrap states g_T
    paths: List[List[List[int]]]  # [T][N] chosen ActionTree paths
    mu_log_probs: torch.Tensor  # (T, N) float32 CPU (pinned if CUDA)
    mu_step_log_probs: List[List[List[float]]]  # [T][N][L_t]
    v_roll_preds: torch.Tensor  # (T, N) float32 CPU (pinned if CUDA)
    v_boot_preds: torch.Tensor  # (N,) float32 CPU (pinned if CUDA)
    rewards: torch.Tensor  # (T, N) float32 CPU (pinned if CUDA)
    dones: torch.Tensor  # (T, N) float32 CPU (pinned if CUDA)
    collate_fn: Callable[..., Any]
    outcomes: List[EpisodeOutcome] = field(default_factory=list)
    opponent_name: str = ""
    opponent_mix: Dict[str, int] = field(default_factory=dict)
    collect_ms: float = 0.0
    firing_turns: int = 0
    hold_fire_turns: int = 0
    weapons_fired: int = 0
    tactical: TacticalTelemetry = field(default_factory=TacticalTelemetry)
    delta_z: Optional[torch.Tensor] = None  # (T, N, d_emb) full-graph R_180-sym Round-0 displacement (CPU)
    pair_seeds: List[int] = field(default_factory=list)  # [N] dominant deterministic pair_seed per env (0 if PSI)
    pair_seeds_tn: Optional[List[List[int]]] = None  # [T][N] exact per-step deterministic pair_seed (N3)


# ---------------------------------------------------------------------------
# Dual-Stream Atomic Actor Weight Replica
# ---------------------------------------------------------------------------


class ModelReplicaSync:
    """
    Holds a double-buffered inference-only replica (`actor_agent` + `staging_agent`, ~60 MB each
    at d=256) synced GPU-to-GPU from `learner_agent` (`< 0.1 ms` on RTX 5090):
      - `sync_from_learner` always writes into `staging_agent` without mutating `actor_agent`
        while an actor worker is mid-unroll, guaranteeing every step `0..T-1` inside a
        `RolloutChunk` is generated by ONE exact frozen behavior policy `mu^(w) = pi_{theta_{k_beh}}`
        (ARCHITECTURE.md §3.2).
      - `begin_unroll()` / `end_unroll()` atomically swap `actor_agent <-> staging_agent` strictly
        at chunk boundaries.
      - CUDA forward/backward ops are serialized on the single default stream via `_lock` (zero
        CUDACachingAllocator cross-stream sync stalls) while GIL-free Rust `step_batch*` and CPU
        batch pre-collation overlap concurrently on CPU threads.
    """

    def __init__(
        self,
        learner_agent: MegaMekAgent,
        device: torch.device,
        initial_version: int = 0,
        shared_infer_lock: Optional[threading.Lock] = None,
    ) -> None:
        self.device = device
        self.use_amp = device.type == "cuda"
        self.actor_agent: MegaMekAgent = copy.deepcopy(learner_agent).to(device)
        if hasattr(self.actor_agent, "set_grad_checkpoint"):
            self.actor_agent.set_grad_checkpoint(False)
        self.actor_agent.eval()
        self._staging_agent: MegaMekAgent = copy.deepcopy(learner_agent).to(device)
        if hasattr(self._staging_agent, "set_grad_checkpoint"):
            self._staging_agent.set_grad_checkpoint(False)
        self._staging_agent.eval()
        for p in self.actor_agent.parameters():
            p.requires_grad_(False)
        for p in self._staging_agent.parameters():
            p.requires_grad_(False)
        self.actor_version: int = int(initial_version)
        self._staging_version: int = int(initial_version)
        self._pending_sync: bool = False
        self._active_unrolls: int = 0
        self._lock = shared_infer_lock if shared_infer_lock is not None else threading.Lock()

    def _commit_if_idle_locked(self) -> None:
        if self._pending_sync and self._active_unrolls == 0:
            self.actor_agent, self._staging_agent = self._staging_agent, self.actor_agent
            self.actor_version = self._staging_version
            self._pending_sync = False

    def begin_unroll(self) -> int:
        """Mark chunk start: commit any staged weights if idle, then pin `actor_agent` for the unroll."""
        with self._lock:
            self._commit_if_idle_locked()
            self._active_unrolls += 1
            return self.actor_version

    def end_unroll(self) -> None:
        """Mark chunk end: release pin and immediately publish any staged weights waiting on this chunk."""
        with self._lock:
            self._active_unrolls = max(0, self._active_unrolls - 1)
            self._commit_if_idle_locked()

    @torch.no_grad()
    def sync_from_learner(self, learner_agent: MegaMekAgent, new_version: int) -> None:
        with self._lock:
            for p_s, p_l in zip(self._staging_agent.parameters(), learner_agent.parameters()):
                p_s.copy_(p_l, non_blocking=(self.device.type == "cuda"))
            for b_s, b_l in zip(self._staging_agent.buffers(), learner_agent.buffers()):
                b_s.copy_(b_l, non_blocking=(self.device.type == "cuda"))
            self._staging_version = int(new_version)
            self._pending_sync = True
            self._commit_if_idle_locked()

    @torch.no_grad()
    def act_batch_obs(
        self,
        obs_list: Sequence[Any],
        collate_fn: Callable[..., Any],
        deterministic: bool = False,
        temperature: float = 1.0,
        return_step_log_probs: bool = True,
        infer_microbatch_size: int = 64,
    ) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor, List[List[float]], int]:
        n_obs = len(obs_list)
        if n_obs == 0:
            empty = torch.empty(0, dtype=torch.float32)
            with self._lock:
                version = self.actor_version
            return [], empty, empty, [], version

        mb_sz = max(1, int(infer_microbatch_size))
        non_blocking = self.device.type == "cuda"
        # Collate microbatches on CPU outside GPU lock so CPU graph packing overlaps with learner GPU ops
        cpu_batches = [
            collate_fn(obs_list[s : s + mb_sz], device=None)
            for s in range(0, n_obs, mb_sz)
        ]

        all_paths: List[List[int]] = []
        all_lps: List[torch.Tensor] = []
        all_vp: List[torch.Tensor] = []
        all_step_lps: List[List[float]] = []
        version = 0

        for idx_mb, cpu_batch in enumerate(cpu_batches):
            with self._lock:
                if idx_mb == 0:
                    version = self.actor_version
                batch = cpu_batch.to(self.device, non_blocking=non_blocking)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    out = self.actor_agent.act_batch(
                        batch,
                        deterministic=deterministic,
                        temperature=temperature,
                        return_step_log_probs=return_step_log_probs,
                    )
                if return_step_log_probs:
                    paths, lps, v_pred, step_lps = out
                else:
                    paths, lps, v_pred = out
                    step_lps = [[] for _ in paths]
                all_paths.extend(paths)
                all_lps.append(lps.detach().float().cpu())
                all_vp.append(v_pred.detach().float().cpu())
                all_step_lps.extend(step_lps)

        return (
            all_paths,
            torch.cat(all_lps, dim=0),
            torch.cat(all_vp, dim=0),
            all_step_lps,
            version,
        )

    @torch.no_grad()
    def predict_values_obs(
        self,
        obs_list: Sequence[Any],
        collate_fn: Callable[..., Any],
        infer_microbatch_size: int = 64,
    ) -> torch.Tensor:
        n_obs = len(obs_list)
        if n_obs == 0:
            return torch.empty(0, dtype=torch.float32)
        mb_sz = max(1, int(infer_microbatch_size))
        non_blocking = self.device.type == "cuda"
        cpu_batches = [
            collate_fn(obs_list[s : s + mb_sz], device=None)
            for s in range(0, n_obs, mb_sz)
        ]
        parts: List[torch.Tensor] = []
        for cpu_batch in cpu_batches:
            with self._lock:
                batch = cpu_batch.to(self.device, non_blocking=non_blocking)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    mem, _ = self.actor_agent.encoder(batch)
                    vp = self.actor_agent.compute_values(mem).squeeze(-1)
                parts.append(vp.detach().float().cpu())
        return torch.cat(parts, dim=0)


# ---------------------------------------------------------------------------
# Zero-Overhead Tactical Behavior Telemetry Helper (No Extra Forward Passes)
# ---------------------------------------------------------------------------


def extract_tactical_telemetry(
    obs_list: Sequence[Any], paths: Sequence[Sequence[int]]
) -> TacticalTelemetry:
    """
    Extract exact tactical telemetry directly from existing obs dicts / HeteroData and chosen paths:
      - Voluntary Firing Hold-Fire % (conditioned on `ACTION_DECLARE_FIRE` legal) & Weapons/Fire
      - Movement Mean TMM (`MOVE_PATH` `action_x[:, 15] * 5.0`)
      - Conditioned Cover & Woods Usage (`MOVE_HEX` `has_woods = action_x[:, 13]`,
        `cover_flag = action_x[:, 15]`, conditioned on >=1 reachable cover/woods hex for the chosen unit)
      - Focus-Fire Concentration (on `SELECT_PRIMARY_TARGET` turns with >=2 legal enemy targets,
        whether the chosen target is already declared on by a friendly weapon this round OR tied
        within 0.02 for lowest remaining `armor_ratio + internal_ratio`).
    """
    tel = TacticalTelemetry()
    mv_hex_id = StateParser.ACTION_MOVE_HEX
    mv_path_id = StateParser.ACTION_MOVE_PATH
    pri_tgt_id = StateParser.ACTION_SELECT_PRIMARY_TARGET
    dec_id = StateParser.ACTION_DECLARE_FIRE
    wpn_id = StateParser.ACTION_WEAPON_ASSIGN_TARGET

    for obs, path in zip(obs_list, paths):
        if not path:
            continue
        if isinstance(obs, dict):
            phase = int(obs.get("phase", -1))
            atypes = obs.get("action_type")
            if atypes is None or len(atypes) == 0:
                continue
            act_x = obs.get("action_x")
            parents = obs.get("parent_idx")

            if phase == 1:
                # Movement phase: TMM + conditioned Cover/Woods utilization
                chosen_hex_node = -1
                chosen_path_node = -1
                for idx in path:
                    at = int(atypes[idx])
                    if at == mv_hex_id:
                        chosen_hex_node = int(idx)
                    elif at == mv_path_id:
                        chosen_path_node = int(idx)
                if chosen_path_node >= 0 and act_x is not None:
                    tel.move_turns += 1
                    tel.tmm_sum += float(act_x[chosen_path_node, 15]) * 5.0
                if chosen_hex_node >= 0 and act_x is not None and parents is not None:
                    p_u = int(parents[chosen_hex_node])
                    sib_mask = (atypes == mv_hex_id) & (parents == p_u)
                    if bool(np.any(sib_mask)):
                        sib_woods = act_x[sib_mask, 13] > 0.5
                        sib_cover = sib_woods | (act_x[sib_mask, 15] > 0.5)
                        if bool(np.any(sib_woods)):
                            tel.woods_avail += 1
                            if float(act_x[chosen_hex_node, 13]) > 0.5:
                                tel.woods_taken += 1
                        if bool(np.any(sib_cover)):
                            tel.cover_avail += 1
                            if (float(act_x[chosen_hex_node, 13]) > 0.5) or (
                                float(act_x[chosen_hex_node, 15]) > 0.5
                            ):
                                tel.cover_taken += 1

            elif phase == 2:
                # Condition strictly on the *chosen* unit having a legal DECLARE_FIRE child,
                # so smart BattleTech initiative sinks (activating an out-of-range unit first
                # while another friendly unit can still shoot) are not miscounted as Hold-Fire.
                u_node = int(path[0])
                if parents is not None:
                    has_chosen_declare = bool(np.any((atypes == dec_id) & (parents == u_node)))
                else:
                    has_chosen_declare = bool(np.any(atypes == dec_id))
                if not has_chosen_declare:
                    continue
                tel.firing_turns += 1
                fired_any = False
                chosen_pt_node = -1
                for idx in path:
                    at = int(atypes[idx])
                    if at == wpn_id:
                        tel.weapons_fired += 1
                        fired_any = True
                    elif at == pri_tgt_id:
                        chosen_pt_node = int(idx)
                if not fired_any:
                    tel.hold_fire_turns += 1
                elif chosen_pt_node >= 0 and parents is not None:
                    tgt_nodes = obs.get("target_node_idx")
                    unit_x = obs.get("unit_x")
                    if tgt_nodes is not None and unit_x is not None:
                        p_tw = int(parents[chosen_pt_node])
                        sib_idx = np.flatnonzero((atypes == pri_tgt_id) & (parents == p_tw))
                        if sib_idx.size >= 2:
                            chosen_u = int(tgt_nodes[chosen_pt_node])
                            sib_units = [int(tgt_nodes[s]) for s in sib_idx]
                            n_u = int(unit_x.shape[0])
                            valid_sibs = [u for u in sib_units if 0 <= u < n_u]
                            if len(valid_sibs) >= 2 and 0 <= chosen_u < n_u:
                                tel.focus_elig += 1
                                # Already targeted by an earlier friendly declaration this round
                                already_tgts = set()
                                edges = obs.get("edges") or {}
                                wt_edge = edges.get("weapon__targeted__unit")
                                if wt_edge is not None and getattr(wt_edge, "size", 0) > 0:
                                    for tu in wt_edge[1]:
                                        tu_i = int(tu)
                                        if 0 <= tu_i < n_u and float(unit_x[tu_i, 0]) < 0.5:
                                            already_tgts.add(tu_i)
                                if chosen_u in already_tgts:
                                    tel.focus_hits += 1
                                else:
                                    # Otherwise check whether chosen target is most-damaged legal target
                                    hp_vals = [
                                        float(unit_x[u, 9]) + float(unit_x[u, 10])
                                        for u in valid_sibs
                                    ]
                                    min_hp = min(hp_vals)
                                    chosen_hp = float(unit_x[chosen_u, 9]) + float(unit_x[chosen_u, 10])
                                    if chosen_hp <= min_hp + 0.02:
                                        tel.focus_hits += 1
        else:
            gc = getattr(obs, "global_context", None)
            if gc is None:
                continue
            phase = int(round(float(gc[0, 2].item()) * 3.0))
            atypes = obs["action"].action_type_id
            u_node = int(path[0])
            parents_t = getattr(obs["action"], "parent_idx", None)
            if parents_t is not None:
                has_chosen_declare = bool(((atypes == dec_id) & (parents_t == u_node)).any().item())
            else:
                has_chosen_declare = bool((atypes == dec_id).any().item())
            if phase == 2 and has_chosen_declare:
                tel.firing_turns += 1
                fired_any = False
                for idx in path:
                    if int(atypes[idx].item()) == wpn_id:
                        tel.weapons_fired += 1
                        fired_any = True
                if not fired_any:
                    tel.hold_fire_turns += 1
    return tel


def _count_firing_telemetry(obs_list: Sequence[Any], paths: Sequence[Sequence[int]]) -> Tuple[int, int, int]:
    """Count voluntary `(firing_turns_with_declare, voluntary_hold_turns, weapons_fired)`."""
    tel = extract_tactical_telemetry(obs_list, paths)
    return tel.firing_turns, tel.hold_fire_turns, tel.weapons_fired


# ---------------------------------------------------------------------------
# Thread-Safe LRU GPU Cache for Frozen League Opponents
# ---------------------------------------------------------------------------


class SnapshotGPUCache:
    """
    Holds up to `max_cached` read-only `.eval()` frozen opponent models in GPU VRAM
    (`~60 MB` each at `d=256`, `~720 MB` for 12 models), enabling per-env episode-bound
    opponent mixtures across 48 parallel games without CPU->GPU weight thrashing.
    """

    def __init__(
        self,
        template_agent: MegaMekAgent,
        device: torch.device,
        max_cached: int = 12,
        shared_lock: Optional[threading.Lock] = None,
    ) -> None:
        self._template_kwargs = {
            "hidden_dim": template_agent.hidden_dim,
            "action_feature_dim": template_agent.action_feature_dim,
            "num_latent_queries": template_agent.encoder.num_latent_queries,
            "hgt_stages": tuple(int(s) for s in template_agent.encoder.hgt_stages),
            "num_heads": int(getattr(template_agent.encoder, "num_heads", 4)),
            "num_val_queries": template_agent.num_val_queries,
            "feature_dims": dict(template_agent.encoder.feature_dims),
            "edge_attr_dims": dict(template_agent.encoder.edge_attr_dims),
            "context_dim": template_agent.encoder.context_dim,
            "schema_version": template_agent.schema_version,
            "relation_degree_norm": bool(getattr(template_agent.encoder, "relation_degree_norm", True)),
            "use_move_unit_cross_attn": bool(
                getattr(template_agent.actor_pointer, "use_move_unit_cross_attn", False)
            ),
        }
        self.device = device
        self.use_amp = device.type == "cuda"
        self.max_cached = max(1, int(max_cached))
        self._lock = shared_lock if shared_lock is not None else threading.Lock()
        self._cache: "OrderedDict[str, MegaMekAgent]" = OrderedDict()

    def _new_slot(self) -> MegaMekAgent:
        m = MegaMekAgent(**self._template_kwargs).to(self.device)
        if hasattr(m, "set_grad_checkpoint"):
            m.set_grad_checkpoint(False)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m

    @torch.no_grad()
    def act_batch_obs(
        self,
        name: str,
        frozen_state_dict: Dict[str, torch.Tensor],
        obs_sub: Sequence[Any],
        collate_fn: Callable[..., Any],
        deterministic: bool = False,
        temperature: float = 1.0,
        infer_microbatch_size: int = 64,
    ) -> List[List[int]]:
        n_obs = len(obs_sub)
        if n_obs == 0:
            return []
        mb_sz = max(1, int(infer_microbatch_size))
        non_blocking = self.device.type == "cuda"
        cpu_batches = [
            collate_fn(obs_sub[s : s + mb_sz], device=None)
            for s in range(0, n_obs, mb_sz)
        ]
        all_paths: List[List[int]] = []
        for cpu_batch in cpu_batches:
            with self._lock:
                model = self._cache.get(name)
                if model is not None:
                    self._cache.move_to_end(name)
                else:
                    if len(self._cache) >= self.max_cached:
                        _, model = self._cache.popitem(last=False)
                    else:
                        model = self._new_slot()
                    model.load_state_dict(
                        {k: v.to(self.device, non_blocking=non_blocking) for k, v in frozen_state_dict.items()}
                    )
                    model.eval()
                    self._cache[name] = model
                batch = cpu_batch.to(self.device, non_blocking=non_blocking)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    paths, _, _ = model.act_batch(
                        batch, deterministic=deterministic, temperature=temperature
                    )
                all_paths.extend(paths)
        return all_paths


# ---------------------------------------------------------------------------
# Two-Player Opponent Descriptor for League Actors
# ---------------------------------------------------------------------------


@dataclass
class OpponentAssignment:
    name: str
    is_rust_bot: bool = False
    bot_profile: str = "princess_varied"
    bot_temperature: float = 0.02
    live_replica: Optional[ModelReplicaSync] = None  # Live mirror or live Main replica
    frozen_state_dict: Optional[Dict[str, torch.Tensor]] = None  # CPU snapshot state_dict


# ---------------------------------------------------------------------------
# Unified IMPALA Actor Worker (Single-Player OR Two-Player League)
# ---------------------------------------------------------------------------


class ImpalaActorWorker:
    """
    Collects exact macro-unroll `RolloutChunk`s over any `BatchedEnvBackend` (Rust or MegaMek),
    supporting both stationary `vs_opponent` mode and two-player League self-play mode.
    """

    def __init__(
        self,
        worker_id: int,
        role_name: str,
        backend: BatchedEnvBackend,
        replica: ModelReplicaSync,
        unroll_length: int,
        rollout_temperature: float = 1.0,
        two_player: bool = False,
        opponent_selector: Optional[Callable[[], OpponentAssignment]] = None,
        shaping_provider: Optional[Callable[[], Tuple[float, float]]] = None,
        draw_payoff_provider: Optional[Callable[[], float]] = None,
        opp_agent_template: Optional[MegaMekAgent] = None,
        snapshot_cache: Optional[SnapshotGPUCache] = None,
        device: Optional[torch.device] = None,
        graph_kernel: Optional[Any] = None,
        plr_store: Optional[Any] = None,
        paired_mirror: bool = False,
    ) -> None:
        self.worker_id = int(worker_id)
        self.role_name = str(role_name)
        self.backend = backend
        self.replica = replica
        self.unroll_length = int(unroll_length)
        self.rollout_temperature = float(rollout_temperature)
        self.two_player = bool(two_player)
        self.opponent_selector = opponent_selector
        self.shaping_provider = shaping_provider
        self.draw_payoff_provider = draw_payoff_provider
        self.device = device if device is not None else replica.device
        self.pin_memory = self.device.type == "cuda"
        self.plr_store: Optional[Any] = plr_store
        self.paired_mirror: bool = bool(paired_mirror)

        self._stop_event: Optional[threading.Event] = None
        self._obs_list: Optional[List[Any]] = None
        self._main_sides = [i % 2 for i in range(backend.num_envs)]
        # Per-env episode-bound opponent assignments (fixed for entire episode duration)
        self._env_opponents: List[Optional[OpponentAssignment]] = [None] * backend.num_envs
        # Per-env policy-step counters and leading opponent-turn reward accumulator (Fixes 3B/3C & telemetry)
        self._env_ep_steps: List[int] = [0] * backend.num_envs
        self._pending_pre_step_rew: List[float] = [0.0] * backend.num_envs
        self._aborted_outcomes: List[EpisodeOutcome] = []
        # Pair-synchronized PLR next-reset seed schedule (ensures (2k, 2k+1) share exact replayed seed)
        self._env_ep_gen: List[int] = [0] * backend.num_envs
        self._pair_gen_seeds: Dict[Tuple[int, int], Optional[int]] = {}
        self._armed_next_seeds: List[Optional[int]] = [None] * backend.num_envs
        self.graph_kernel: Optional[Any] = graph_kernel
        self._env_psi0: List[Optional[torch.Tensor]] = [None] * backend.num_envs
        self.max_guard_mult: int = 48  # G_max = 48*T + 64 = 1600 at T=32 (>4x legal 6v1 ceiling)
        self._snapshot_cache: Optional[SnapshotGPUCache] = snapshot_cache
        if two_player and self._snapshot_cache is None and opp_agent_template is not None:
            self._snapshot_cache = SnapshotGPUCache(
                opp_agent_template,
                device=self.device,
                max_cached=8,
                shared_lock=replica._lock,
            )

    def _arm_plr_next_seeds(self, env_indices: Optional[Sequence[int]] = None) -> None:
        """Pre-arm deterministic pair-synchronized PLR replay seeds for upcoming auto-resets."""
        if self.plr_store is None or not hasattr(self.backend, "set_next_reset_pair_seeds"):
            return
        targets = range(self.backend.num_envs) if env_indices is None else env_indices
        for i in targets:
            next_g = self._env_ep_gen[i] + 1
            if self.paired_mirror:
                key = (i // 2, next_g)
                if key in self._pair_gen_seeds:
                    seed_opt = self._pair_gen_seeds.pop(key)
                else:
                    seed_opt = self.plr_store.sample_pair_seed()
                    self._pair_gen_seeds[key] = seed_opt
            else:
                seed_opt = self.plr_store.sample_pair_seed()
            self._armed_next_seeds[i] = seed_opt
        # Prune any leaked stale keys if an env diverged by >32 generations
        if len(self._pair_gen_seeds) > max(256, self.backend.num_envs * 8):
            min_g = min(self._env_ep_gen)
            self._pair_gen_seeds = {
                k: v for k, v in self._pair_gen_seeds.items() if k[1] >= min_g
            }
        self.backend.set_next_reset_pair_seeds(self._armed_next_seeds)

    def reset_backend(self) -> None:
        self._obs_list = self.backend.reset()
        self._env_ep_steps = [0] * self.backend.num_envs
        self._pending_pre_step_rew = [0.0] * self.backend.num_envs
        self._env_psi0 = [None] * self.backend.num_envs
        self._env_ep_gen = [0] * self.backend.num_envs
        self._pair_gen_seeds.clear()
        self._armed_next_seeds = [None] * self.backend.num_envs
        self._aborted_outcomes.clear()
        if self.two_player and self.opponent_selector is not None:
            self._env_opponents = [self.opponent_selector() for _ in range(self.backend.num_envs)]
        self._arm_plr_next_seeds()

    @torch.no_grad()
    def _compute_chunk_delta_z(
        self,
        obs_tn: List[List[Any]],
        paths_tn: List[List[List[int]]],
        done_tn: torch.Tensor,
        mb_size: int = 128,
    ) -> Optional[torch.Tensor]:
        """Compute full-graph R_180-sym Round-0 episode displacement `(T, N, d_emb)` on CPU."""
        if self.graph_kernel is None:
            return None
        T = len(obs_tn)
        N = len(obs_tn[0]) if T > 0 else 0
        if T == 0 or N == 0:
            return None
        flat_obs = [obs_tn[t][i] for t in range(T) for i in range(N)]
        flat_paths = [paths_tn[t][i] for t in range(T) for i in range(N)]
        cpu_mbs = [
            self.backend.collate_obs(
                flat_obs[s : s + mb_size],
                y_sequences=flat_paths[s : s + mb_size],
                device=None,
            )
            for s in range(0, len(flat_obs), mb_size)
        ]
        k_dev = next(self.graph_kernel.parameters()).device
        non_blocking = k_dev.type == "cuda"
        psi_parts: List[torch.Tensor] = []
        with self.replica._lock:
            for cpu_mb in cpu_mbs:
                mb = cpu_mb.to(k_dev, non_blocking=non_blocking)
                psi_parts.append(self.graph_kernel(mb).detach().cpu().float())
        psi_tn = torch.cat(psi_parts, dim=0).view(T, N, -1)
        delta_z = torch.empty_like(psi_tn)
        for i in range(N):
            psi0 = self._env_psi0[i]
            for t in range(T):
                if psi0 is None:
                    psi0 = psi_tn[t, i].clone()
                delta_z[t, i] = psi_tn[t, i] - psi0
                if float(done_tn[t, i].item()) > 0.5:
                    psi0 = None
            self._env_psi0[i] = psi0
        return delta_z

    def _apply_shaping_if_needed(self) -> None:
        if self.shaping_provider is not None:
            bv_w, kill_w = self.shaping_provider()
            self.backend.set_shaping_weights(bv_w, kill_w)

    def collect_chunk(self) -> Optional[RolloutChunk]:
        t0 = time.perf_counter()
        self._apply_shaping_if_needed()
        if self._obs_list is None:
            self.reset_backend()

        pinned_version = self.replica.begin_unroll()
        try:
            if self.two_player:
                chunk = self._collect_two_player(pinned_version)
            else:
                chunk = self._collect_vs_opponent(pinned_version)
        finally:
            self.replica.end_unroll()
        if chunk is not None:
            chunk.collect_ms = (time.perf_counter() - t0) * 1000.0
        return chunk

    def _collect_vs_opponent(self, chunk_version: int) -> Optional[RolloutChunk]:
        assert self._obs_list is not None
        obs_list = self._obs_list
        num_envs = self.backend.num_envs
        T = self.unroll_length

        traj_obs: List[List[Any]] = []
        traj_paths: List[List[List[int]]] = []
        traj_mu_lps: List[torch.Tensor] = []
        traj_mu_step_lps: List[List[List[float]]] = []
        traj_v_roll: List[torch.Tensor] = []
        traj_rewards: List[torch.Tensor] = []
        traj_dones: List[torch.Tensor] = []
        outcomes: List[EpisodeOutcome] = []
        tac_tot = TacticalTelemetry()
        has_seed_api = hasattr(self.backend, "current_pair_seeds")
        cur_seeds: List[int] = self.backend.current_pair_seeds() if has_seed_api else [0] * num_envs
        env_seed_counts: List[Dict[int, int]] = [{} for _ in range(num_envs)]
        traj_seeds_tn: List[List[int]] = []

        for _t_idx in range(T):
            if self._stop_event is not None and self._stop_event.is_set():
                self._obs_list = obs_list
                self._aborted_outcomes.extend(outcomes)
                return None
            step_seeds_row = [int(cur_seeds[i]) for i in range(num_envs)]
            traj_seeds_tn.append(step_seeds_row)
            for i, s_i in enumerate(step_seeds_row):
                if s_i != 0:
                    env_seed_counts[i][s_i] = env_seed_counts[i].get(s_i, 0) + 1
            paths, mu_lps_cpu, vp_cpu, step_lps, _step_ver = self.replica.act_batch_obs(
                obs_list,
                collate_fn=self.backend.collate_obs,
                deterministic=False,
                temperature=self.rollout_temperature,
                return_step_log_probs=True,
            )
            tac_tot.add_inplace(extract_tactical_telemetry(obs_list, paths))

            step_res = self.backend.step(paths)
            done_indices: List[int] = []
            for i in range(num_envs):
                self._env_ep_steps[i] += 1
                if bool(step_res.dones[i]):
                    done_indices.append(i)
                    self._env_ep_gen[i] += 1
            if done_indices:
                if has_seed_api:
                    cur_seeds = self.backend.current_pair_seeds()
                self._arm_plr_next_seeds(done_indices)
            for oc in step_res.outcomes:
                oc.policy_steps = int(self._env_ep_steps[oc.env_idx])
                self._env_ep_steps[oc.env_idx] = 0
            traj_obs.append(obs_list)
            traj_paths.append(paths)
            traj_mu_lps.append(mu_lps_cpu)
            traj_mu_step_lps.append(step_lps)
            traj_v_roll.append(vp_cpu)
            traj_rewards.append(torch.from_numpy(step_res.rewards.astype(np.float32, copy=True)))
            traj_dones.append(torch.from_numpy(step_res.dones.astype(np.float32, copy=True)))
            outcomes.extend(step_res.outcomes)
            obs_list = step_res.obs_list

        self._obs_list = obs_list
        # `learn_from_chunk` evaluates `boot_obs` directly under `learner_agent` (omega_k),
        # avoiding stale rollout-time V(g_T) mismatch and saving one GPU encoder pass per chunk.
        v_boot_cpu = torch.zeros(num_envs, dtype=torch.float32)
        dom_pair_seeds = [
            max(cnts.items(), key=lambda kv: kv[1])[0] if cnts else 0
            for cnts in env_seed_counts
        ]

        return RolloutChunk(
            worker_id=self.worker_id,
            role_name=self.role_name,
            policy_version=chunk_version,
            num_envs=num_envs,
            unroll_length=T,
            obs_per_step=traj_obs,
            boot_obs=list(obs_list),
            paths=traj_paths,
            mu_log_probs=_to_pinned_cpu(torch.stack(traj_mu_lps, dim=0), self.pin_memory),
            mu_step_log_probs=traj_mu_step_lps,
            v_roll_preds=_to_pinned_cpu(torch.stack(traj_v_roll, dim=0), self.pin_memory),
            v_boot_preds=_to_pinned_cpu(v_boot_cpu, self.pin_memory),
            rewards=_to_pinned_cpu(torch.stack(traj_rewards, dim=0), self.pin_memory),
            dones=_to_pinned_cpu(torch.stack(traj_dones, dim=0), self.pin_memory),
            collate_fn=self.backend.collate_obs,
            outcomes=outcomes,
            opponent_name=getattr(self.backend, "bot_profile", self.backend.backend_name),
            firing_turns=tac_tot.firing_turns,
            hold_fire_turns=tac_tot.hold_fire_turns,
            weapons_fired=tac_tot.weapons_fired,
            tactical=tac_tot,
            pair_seeds=dom_pair_seeds,
            pair_seeds_tn=traj_seeds_tn,
        )

    def _collect_two_player(self, chunk_version: int) -> Optional[RolloutChunk]:
        assert isinstance(self.backend, RustSimBackend)
        assert self.opponent_selector is not None
        assert self._obs_list is not None

        obs_list = self._obs_list
        num_envs = self.backend.num_envs
        T = self.unroll_length
        main_sides = self._main_sides

        # Ensure every env has an episode-bound opponent (assigned strictly on reset/done)
        for i in range(num_envs):
            if self._env_opponents[i] is None:
                self._env_opponents[i] = self.opponent_selector()

        opp_mix: Dict[str, int] = {}
        for o in self._env_opponents:
            assert o is not None
            opp_mix[o.name] = opp_mix.get(o.name, 0) + 1

        per_env_obs: List[List[Any]] = [[] for _ in range(num_envs)]
        per_env_paths: List[List[List[int]]] = [[] for _ in range(num_envs)]
        per_env_lps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_step_lps: List[List[List[float]]] = [[] for _ in range(num_envs)]
        per_env_vps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_rews: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_dones: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_seeds: List[List[int]] = [[] for _ in range(num_envs)]
        boot_obs: List[Optional[Any]] = [None for _ in range(num_envs)]
        frozen: List[bool] = [False for _ in range(num_envs)]
        outcomes: List[EpisodeOutcome] = []
        tac_tot = TacticalTelemetry()
        has_seed_api = hasattr(self.backend, "current_pair_seeds")
        cur_seeds: List[int] = self.backend.current_pair_seeds() if has_seed_api else [0] * num_envs
        env_seed_counts: List[Dict[int, int]] = [{} for _ in range(num_envs)]

        max_guard = T * int(self.max_guard_mult) + 64

        for _guard in range(max_guard):
            if self._stop_event is not None and self._stop_event.is_set():
                self._obs_list = obs_list
                self._aborted_outcomes.extend(outcomes)
                return None
            players = self.backend.active_players()
            for i in range(num_envs):
                if not frozen[i] and len(per_env_obs[i]) == T and players[i] == main_sides[i]:
                    boot_obs[i] = obs_list[i]
                    frozen[i] = True
            if all(frozen):
                break

            main_idx = [i for i in range(num_envs) if not frozen[i] and players[i] == main_sides[i]]
            opp_idx = [i for i in range(num_envs) if not frozen[i] and players[i] != main_sides[i]]
            frozen_idx = [i for i in range(num_envs) if frozen[i]]

            chosen_paths: List[List[int]] = [[] for _ in range(num_envs)]
            chosen_lps: Dict[int, float] = {}
            chosen_slps: Dict[int, List[float]] = {}
            chosen_vps: Dict[int, float] = {}

            if main_idx:
                main_obs_sub = [obs_list[i] for i in main_idx]
                p_m, lp_m, vp_m, slp_m, _ver = self.replica.act_batch_obs(
                    main_obs_sub,
                    collate_fn=self.backend.collate_obs,
                    deterministic=False,
                    temperature=self.rollout_temperature,
                    return_step_log_probs=True,
                )
                tac_tot.add_inplace(extract_tactical_telemetry(main_obs_sub, p_m))
                for k_i, ei in enumerate(main_idx):
                    chosen_paths[ei] = p_m[k_i]
                    chosen_lps[ei] = float(lp_m[k_i].item())
                    chosen_slps[ei] = slp_m[k_i]
                    chosen_vps[ei] = float(vp_m[k_i].item())

            if opp_idx:
                # Group active opponent envs by episode-bound opponent identity for fused batching
                bot_groups: Dict[Tuple[str, float], List[int]] = {}
                replica_groups: Dict[int, Tuple[ModelReplicaSync, List[int]]] = {}
                frozen_groups: Dict[str, Tuple[Dict[str, torch.Tensor], List[int]]] = {}

                for ei in opp_idx:
                    env_opp = self._env_opponents[ei]
                    assert env_opp is not None
                    if env_opp.is_rust_bot:
                        bot_groups.setdefault((env_opp.bot_profile, env_opp.bot_temperature), []).append(ei)
                    elif env_opp.live_replica is not None:
                        rid = id(env_opp.live_replica)
                        if rid not in replica_groups:
                            replica_groups[rid] = (env_opp.live_replica, [])
                        replica_groups[rid][1].append(ei)
                    else:
                        assert env_opp.frozen_state_dict is not None
                        if env_opp.name not in frozen_groups:
                            frozen_groups[env_opp.name] = (env_opp.frozen_state_dict, [])
                        frozen_groups[env_opp.name][1].append(ei)

                for (prof, temp), e_list in bot_groups.items():
                    bot_all = self.backend.bot_action_paths(temp, prof)
                    for ei in e_list:
                        chosen_paths[ei] = bot_all[ei]

                for rep, e_list in replica_groups.values():
                    p_o, _, _, _, _ = rep.act_batch_obs(
                        [obs_list[i] for i in e_list],
                        collate_fn=self.backend.collate_obs,
                        deterministic=False,
                        temperature=1.0,
                        return_step_log_probs=False,
                    )
                    for k_i, ei in enumerate(e_list):
                        chosen_paths[ei] = p_o[k_i]

                for snap_name, (sd, e_list) in frozen_groups.items():
                    assert self._snapshot_cache is not None
                    p_o = self._snapshot_cache.act_batch_obs(
                        snap_name,
                        sd,
                        [obs_list[i] for i in e_list],
                        collate_fn=self.backend.collate_obs,
                        deterministic=False,
                        temperature=1.0,
                    )
                    for k_i, ei in enumerate(e_list):
                        chosen_paths[ei] = p_o[k_i]

            for ei in frozen_idx:
                chosen_paths[ei] = []

            step_res = self.backend.step_two_player(chosen_paths)
            next_obs = step_res.obs_list
            rews_np = step_res.rewards
            dones_np = step_res.dones
            winners = step_res.winners
            from_psi_flags = step_res.from_psi_flags or [False] * num_envs
            done_indices_tp: List[int] = []

            for i in range(num_envs):
                if frozen[i]:
                    continue
                ms = main_sides[i]
                r_main = float(rews_np[i, ms])
                is_done = bool(dones_np[i])
                # Exploiter-only 1D CARA draw payoff (-tanh(eta/2)) on non-PSI draws;
                # Main always has draw_payoff_provider=None and EpisodeOutcome.won stays strictly pure.
                if (
                    is_done
                    and self.draw_payoff_provider is not None
                    and not from_psi_flags[i]
                    and (winners[i] is None or int(winners[i]) not in (0, 1))
                ):
                    r_main += float(self.draw_payoff_provider())
                if players[i] == ms:
                    s_i = int(cur_seeds[i])
                    if s_i != 0:
                        env_seed_counts[i][s_i] = env_seed_counts[i].get(s_i, 0) + 1
                    per_env_seeds[i].append(s_i)
                    self._env_ep_steps[i] += 1
                    r_total = r_main + self._pending_pre_step_rew[i]
                    self._pending_pre_step_rew[i] = 0.0
                    per_env_obs[i].append(obs_list[i])
                    per_env_paths[i].append(chosen_paths[i])
                    per_env_lps[i].append(chosen_lps[i])
                    per_env_step_lps[i].append(chosen_slps[i])
                    per_env_vps[i].append(chosen_vps[i])
                    per_env_rews[i].append(r_total)
                    per_env_dones[i].append(1.0 if is_done else 0.0)
                    if len(per_env_obs[i]) == T and is_done:
                        boot_obs[i] = next_obs[i]
                        frozen[i] = True
                else:
                    if per_env_rews[i] and per_env_dones[i][-1] == 0.0:
                        per_env_rews[i][-1] += r_main
                        if is_done:
                            per_env_dones[i][-1] = 1.0
                            if len(per_env_obs[i]) == T:
                                boot_obs[i] = next_obs[i]
                                frozen[i] = True
                    else:
                        # Fix 3C: carry leading opponent-turn shaping reward onto step 0; clear if terminated
                        if is_done:
                            self._pending_pre_step_rew[i] = 0.0
                        else:
                            self._pending_pre_step_rew[i] += r_main

                if is_done:
                    w = winners[i]
                    won = None if (w is None or int(w) not in (0, 1)) else (int(w) == ms)
                    ep_opp = self._env_opponents[i]
                    assert ep_opp is not None
                    outcomes.append(
                        EpisodeOutcome(
                            env_idx=i,
                            won=won,
                            policy_side=ms,
                            opponent_name=ep_opp.name,
                            from_psi=bool(from_psi_flags[i]),
                            policy_steps=int(self._env_ep_steps[i]),
                        )
                    )
                    self._env_ep_steps[i] = 0
                    self._pending_pre_step_rew[i] = 0.0
                    self._env_ep_gen[i] += 1
                    done_indices_tp.append(i)
                    # Draw a fresh episode-bound opponent ONLY for the new reset episode
                    self._env_opponents[i] = self.opponent_selector()
            if done_indices_tp:
                if has_seed_api:
                    cur_seeds = self.backend.current_pair_seeds()
                self._arm_plr_next_seeds(done_indices_tp)
            obs_list = next_obs

        self._obs_list = obs_list
        if not all(frozen):
            # Fix 3B: Loud hang detector instead of silent min_t slicing (which desyncs self._obs_list!)
            stuck = [
                (
                    i,
                    len(per_env_obs[i]),
                    int(self.backend.active_players()[i]),
                    int(main_sides[i]),
                    self._env_opponents[i].name if self._env_opponents[i] is not None else "none",
                )
                for i in range(num_envs)
                if not frozen[i]
            ]
            raise RuntimeError(
                f"ImpalaActorWorker({self.role_name}) hit max_guard={max_guard} (T={T}) before all "
                f"{num_envs} envs completed their unroll — possible simulator hang! "
                f"Stuck envs (idx, len, active_p, main_side, opp): {stuck[:8]}"
            )

        final_boot = [
            boot_obs[i] if boot_obs[i] is not None else obs_list[i]
            for i in range(num_envs)
        ]
        v_boot_cpu = torch.zeros(num_envs, dtype=torch.float32)

        obs_tn = [[per_env_obs[i][t] for i in range(num_envs)] for t in range(T)]
        paths_tn = [[per_env_paths[i][t] for i in range(num_envs)] for t in range(T)]
        slps_tn = [[per_env_step_lps[i][t] for i in range(num_envs)] for t in range(T)]
        mu_tn = torch.tensor(
            [[per_env_lps[i][t] for i in range(num_envs)] for t in range(T)],
            dtype=torch.float32,
        )
        vp_tn = torch.tensor(
            [[per_env_vps[i][t] for i in range(num_envs)] for t in range(T)],
            dtype=torch.float32,
        )
        rew_tn = torch.tensor(
            [[per_env_rews[i][t] for i in range(num_envs)] for t in range(T)],
            dtype=torch.float32,
        )
        done_tn = torch.tensor(
            [[per_env_dones[i][t] for i in range(num_envs)] for t in range(T)],
            dtype=torch.float32,
        )

        dom_opp = max(opp_mix.items(), key=lambda kv: kv[1])[0] if opp_mix else "mixed"
        opp_summary = dom_opp if len(opp_mix) == 1 else f"mix({len(opp_mix)}:{dom_opp})"
        delta_z_cpu = self._compute_chunk_delta_z(obs_tn, paths_tn, done_tn)
        dom_pair_seeds = [
            max(cnts.items(), key=lambda kv: kv[1])[0] if cnts else 0
            for cnts in env_seed_counts
        ]
        seeds_tn = [[per_env_seeds[i][t] for i in range(num_envs)] for t in range(T)]

        return RolloutChunk(
            worker_id=self.worker_id,
            role_name=self.role_name,
            policy_version=chunk_version,
            num_envs=num_envs,
            unroll_length=T,
            obs_per_step=obs_tn,
            boot_obs=final_boot,
            paths=paths_tn,
            mu_log_probs=_to_pinned_cpu(mu_tn, self.pin_memory),
            mu_step_log_probs=slps_tn,
            v_roll_preds=_to_pinned_cpu(vp_tn, self.pin_memory),
            v_boot_preds=_to_pinned_cpu(v_boot_cpu, self.pin_memory),
            rewards=_to_pinned_cpu(rew_tn, self.pin_memory),
            dones=_to_pinned_cpu(done_tn, self.pin_memory),
            collate_fn=self.backend.collate_obs,
            outcomes=outcomes,
            opponent_name=opp_summary,
            opponent_mix=opp_mix,
            firing_turns=tac_tot.firing_turns,
            hold_fire_turns=tac_tot.hold_fire_turns,
            weapons_fired=tac_tot.weapons_fired,
            tactical=tac_tot,
            delta_z=delta_z_cpu,
            pair_seeds=dom_pair_seeds,
            pair_seeds_tn=seeds_tn,
        )

    @torch.no_grad()
    def drain_in_flight_episodes(
        self,
        only_started: bool = True,
        max_ticks: int = 4096,
    ) -> List[EpisodeOutcome]:
        """
        Final-shutdown episode drain (Decision 1): step all currently active in-flight
        matches to natural completion (freezing each env via no-op `[]` the instant its
        current match ends so zero new matches start) purely to record unbiased, 0%-censored
        final W/L outcomes into the online `PayoffMatrix`.
        """
        if not self.two_player or self._obs_list is None:
            return []
        assert isinstance(self.backend, RustSimBackend)
        obs_list = self._obs_list
        num_envs = self.backend.num_envs
        main_sides = self._main_sides

        outcomes: List[EpisodeOutcome] = list(self._aborted_outcomes)
        self._aborted_outcomes.clear()
        finished = [
            (only_started and self._env_ep_steps[i] <= 0) or (self._env_opponents[i] is None)
            for i in range(num_envs)
        ]
        if all(finished):
            return outcomes

        self.replica.begin_unroll()
        try:
            for _tick in range(max_ticks):
                if all(finished):
                    break
                players = self.backend.active_players()
                main_idx = [i for i in range(num_envs) if not finished[i] and players[i] == main_sides[i]]
                opp_idx = [i for i in range(num_envs) if not finished[i] and players[i] != main_sides[i]]
                chosen_paths: List[List[int]] = [[] for _ in range(num_envs)]

                if main_idx:
                    p_m, _, _, _, _ = self.replica.act_batch_obs(
                        [obs_list[i] for i in main_idx],
                        collate_fn=self.backend.collate_obs,
                        deterministic=False,
                        temperature=self.rollout_temperature,
                        return_step_log_probs=False,
                    )
                    for k_i, ei in enumerate(main_idx):
                        chosen_paths[ei] = p_m[k_i]

                if opp_idx:
                    bot_groups: Dict[Tuple[str, float], List[int]] = {}
                    replica_groups: Dict[int, Tuple[ModelReplicaSync, List[int]]] = {}
                    frozen_groups: Dict[str, Tuple[Dict[str, torch.Tensor], List[int]]] = {}
                    for ei in opp_idx:
                        env_opp = self._env_opponents[ei]
                        assert env_opp is not None
                        if env_opp.is_rust_bot:
                            bot_groups.setdefault((env_opp.bot_profile, env_opp.bot_temperature), []).append(ei)
                        elif env_opp.live_replica is not None:
                            rid = id(env_opp.live_replica)
                            if rid not in replica_groups:
                                replica_groups[rid] = (env_opp.live_replica, [])
                            replica_groups[rid][1].append(ei)
                        else:
                            assert env_opp.frozen_state_dict is not None
                            if env_opp.name not in frozen_groups:
                                frozen_groups[env_opp.name] = (env_opp.frozen_state_dict, [])
                            frozen_groups[env_opp.name][1].append(ei)
                    for (prof, temp), e_list in bot_groups.items():
                        bot_all = self.backend.bot_action_paths(temp, prof)
                        for ei in e_list:
                            chosen_paths[ei] = bot_all[ei]
                    for rep, e_list in replica_groups.values():
                        p_o, _, _, _, _ = rep.act_batch_obs(
                            [obs_list[i] for i in e_list],
                            collate_fn=self.backend.collate_obs,
                            deterministic=False,
                            temperature=1.0,
                            return_step_log_probs=False,
                        )
                        for k_i, ei in enumerate(e_list):
                            chosen_paths[ei] = p_o[k_i]
                    for snap_name, (sd, e_list) in frozen_groups.items():
                        assert self._snapshot_cache is not None
                        p_o = self._snapshot_cache.act_batch_obs(
                            snap_name,
                            sd,
                            [obs_list[i] for i in e_list],
                            collate_fn=self.backend.collate_obs,
                            deterministic=False,
                            temperature=1.0,
                        )
                        for k_i, ei in enumerate(e_list):
                            chosen_paths[ei] = p_o[k_i]

                step_res = self.backend.step_two_player(chosen_paths)
                obs_list = step_res.obs_list
                dones_np = step_res.dones
                winners = step_res.winners
                from_psi_flags = step_res.from_psi_flags or [False] * num_envs
                for i in range(num_envs):
                    if finished[i]:
                        continue
                    if players[i] == main_sides[i]:
                        self._env_ep_steps[i] += 1
                    if bool(dones_np[i]):
                        w = winners[i]
                        won = None if (w is None or int(w) not in (0, 1)) else (int(w) == main_sides[i])
                        ep_opp = self._env_opponents[i]
                        assert ep_opp is not None
                        outcomes.append(
                            EpisodeOutcome(
                                env_idx=i,
                                won=won,
                                policy_side=main_sides[i],
                                opponent_name=ep_opp.name,
                                from_psi=bool(from_psi_flags[i]),
                                policy_steps=int(self._env_ep_steps[i]),
                            )
                        )
                        self._env_ep_steps[i] = 0
                        self._pending_pre_step_rew[i] = 0.0
                        finished[i] = True
        finally:
            self.replica.end_unroll()
        self._obs_list = obs_list
        return outcomes


# ---------------------------------------------------------------------------
# Asynchronous Actor Thread Pool (Bounded Pinned-RAM FIFO Queue)
# ---------------------------------------------------------------------------


class AsyncActorPool:
    """
    Runs one or more `ImpalaActorWorker` instances in background daemon threads feeding a
    permit-paced in-RAM queue (`in_flight_permits = max_lag * len(workers)`): an actor starts
    collecting its next unroll ONLY after the learner dequeues the previous chunk, guaranteeing
    100% CPU/GPU overlap with exact `lag <= max_lag` and zero wasted stale-chunk drops.
    """

    def __init__(
        self,
        workers: Sequence[ImpalaActorWorker],
        max_lag: int = 1,
    ) -> None:
        self.workers = list(workers)
        self.max_lag = max(1, int(max_lag))
        cap = max(1, self.max_lag * len(self.workers))
        self.queue: queue.Queue[RolloutChunk] = queue.Queue(maxsize=cap)
        self._permits = threading.Semaphore(cap)
        self._stop_event = threading.Event()
        self._error: Optional[BaseException] = None
        self._error_lock = threading.Lock()
        self._threads: List[threading.Thread] = []
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for w in self.workers:
            w._stop_event = self._stop_event
            t = threading.Thread(
                target=self._worker_loop,
                args=(w,),
                name=f"impala_actor_{w.role_name}_{w.worker_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def _worker_loop(self, worker: ImpalaActorWorker) -> None:
        try:
            while not self._stop_event.is_set():
                if not self._permits.acquire(timeout=0.2):
                    continue
                if self._stop_event.is_set():
                    break
                chunk = worker.collect_chunk()
                if chunk is None or self._stop_event.is_set():
                    break
                while not self._stop_event.is_set():
                    try:
                        self.queue.put(chunk, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            with self._error_lock:
                if self._error is None:
                    self._error = exc
            self._stop_event.set()

    def get_chunk(self, timeout_s: float = 300.0) -> RolloutChunk:
        deadline = time.perf_counter() + timeout_s
        while True:
            with self._error_lock:
                if self._error is not None:
                    raise RuntimeError(f"Async actor thread failed: {self._error}") from self._error
            try:
                chunk = self.queue.get(timeout=0.2)
                self._permits.release()
                return chunk
            except queue.Empty:
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"Timed out waiting {timeout_s:.1f}s for async RolloutChunk")
                if self._stop_event.is_set():
                    with self._error_lock:
                        if self._error is not None:
                            raise RuntimeError(f"Async actor thread failed: {self._error}") from self._error
                    raise RuntimeError("AsyncActorPool stopped before producing a chunk")

    def stop(self, close_backends: bool = True) -> None:
        self._stop_event.set()
        for _ in range(len(self.workers) * (self.max_lag + 1)):
            self._permits.release()
        worker_by_id = {w.worker_id: w for w in self.workers}
        while True:
            try:
                discarded = self.queue.get_nowait()
                w_match = worker_by_id.get(discarded.worker_id)
                if w_match is not None and discarded.outcomes:
                    w_match._aborted_outcomes.extend(discarded.outcomes)
            except queue.Empty:
                break
        for t in self._threads:
            t.join(timeout=30.0)
        for w in self.workers:
            w._stop_event = None
        if close_backends:
            for w in self.workers:
                try:
                    w.backend.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Unified Master Learner (`ImpalaEngine`)
# ---------------------------------------------------------------------------


def build_impala_optimizer(
    agent: MegaMekAgent,
    lr: float,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    tag: str = "IMPALA",
    input_proj_lr_mult: float = 1.0,
    critic_lr_mult: float = 2.5,
    weight_decay: float = 1e-4,
) -> torch.optim.AdamW:
    critic_param_ids = {id(p) for p in agent.critic.parameters()}
    critic_params = list(agent.critic.parameters())
    c_mult = float(critic_lr_mult)
    if abs(float(input_proj_lr_mult) - 1.0) > 1e-6:
        proj_params = []
        base_params = []
        for name, p in agent.named_parameters():
            if id(p) in critic_param_ids:
                continue
            if name.startswith("encoder.node_proj.unit.") or (
                (".edge_att_proj." in name or ".edge_msg_proj." in name)
                and ("LOSThreat" in name or "threatenedByLOS" in name)
            ):
                proj_params.append(p)
            else:
                base_params.append(p)
        groups = [
            {"params": base_params, "lr": lr},
            {"params": critic_params, "lr": lr * c_mult},
            {"params": proj_params, "lr": lr * float(input_proj_lr_mult)},
        ]
    else:
        base_params = [p for p in agent.parameters() if id(p) not in critic_param_ids]
        groups = [
            {"params": base_params, "lr": lr},
            {"params": critic_params, "lr": lr * c_mult},
        ]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(weight_decay))
    if resume_opt_state is not None:
        try:
            optimizer.load_state_dict(resume_opt_state)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * c_mult
            if len(optimizer.param_groups) >= 3:
                optimizer.param_groups[2]["lr"] = lr * float(input_proj_lr_mult)
            print(f"[{tag}] Resumed AdamW optimizer momentum/variance state cleanly.", flush=True)
        except Exception as exc:
            print(f"[{tag}] Could not resume optimizer state ({exc}); starting fresh AdamW.", flush=True)
    return optimizer


class ImpalaEngine:
    """
    Canonical Pure 1-Pass Macro-Level IMPALA V-Trace Master Learner (`ARCHITECTURE.md §3.1–3.4`).

    Manages:
      - `learner_agent` + decoupled `AdamW` (`weight_decay=1e-4`) + integer `policy_version` (`k`)
      - Double-buffered chunk-boundary inference replica (`ModelReplicaSync`) ensuring frozen
        per-chunk `mu^(w)` with zero mid-unroll weight mutation, overlapping GIL-free Rust CPU
        stepping + CPU batch pre-collation with serialized GPU forward/backward passes
      - Strict `0 <= k - k_beh <= max_lag` staleness guard (`max_lag = 0` sync, `max_lag >= 1` async)
      - Learner-evaluated bootstrap `V_{omega_k}(g_T)`, full-unroll `(T*N)` advantage normalization,
        gradient accumulation across VRAM-sized env subchunks, unclipped Prefix Radon–Nikodym
        Macro-Action Entropy, and optional annealed BC co-training.
    """

    def __init__(
        self,
        agent: MegaMekAgent,
        device: torch.device,
        lr: float = 1.0e-4,
        max_lag: int = 1,
        gamma: float = 1.0,
        trace_lambda: float = 0.95,
        clip_rho_threshold: float = 1.0,
        clip_c_threshold: float = 1.0,
        entropy_coef: float = 0.0005,
        critic_coef: float = 1.0,
        normalize_adv: bool = True,
        envs_per_step: int = 8,
        microbatch_size: int = 128,
        accum_chunks: bool = True,
        max_grad_norm: float = 1.0,
        weight_decay: float = 1e-4,
        resume_opt_state: Optional[Dict[str, Any]] = None,
        shared_infer_lock: Optional[threading.Lock] = None,
        role_name: str = "main",
        seed: int = 42,
        input_proj_lr_mult: float = 1.0,
        critic_lr_mult: float = 2.5,
        kl_coef: float = 0.0,
        ref_ema_alpha: float = 0.03,
        max_gpu_temp: int = 0,
        div_h2_coef: float = 0.0,
        div_rff_coef: float = 0.0,
        rff_model: Optional[Any] = None,
    ) -> None:
        self.learner_agent = agent
        self.device = device
        self.use_amp = device.type == "cuda"
        self.max_lag = int(max_lag)
        self.gamma = float(gamma)
        self.trace_lambda = float(trace_lambda)
        self.clip_rho_threshold = float(clip_rho_threshold)
        self.clip_c_threshold = float(clip_c_threshold)
        self.entropy_coef = float(entropy_coef)
        self.kl_coef = float(kl_coef)
        self.ref_ema_alpha = float(ref_ema_alpha)
        self.max_gpu_temp = int(max_gpu_temp)
        self.div_h2_coef = float(div_h2_coef)
        self.div_rff_coef = float(div_rff_coef)
        self.rff_model: Optional[Any] = rff_model
        self.critic_coef = float(critic_coef)
        self.normalize_adv = bool(normalize_adv)
        self.envs_per_step = int(envs_per_step)
        self.microbatch_size = int(microbatch_size)
        self.accum_chunks = bool(accum_chunks)
        self.max_grad_norm = float(max_grad_norm)
        self.weight_decay = float(weight_decay)
        self.role_name = str(role_name)
        self.rng = random.Random(seed)
        self.input_proj_lr_mult = float(input_proj_lr_mult)
        self.critic_lr_mult = float(critic_lr_mult)

        self.optimizer = build_impala_optimizer(
            self.learner_agent,
            lr=lr,
            resume_opt_state=resume_opt_state,
            tag=role_name,
            input_proj_lr_mult=self.input_proj_lr_mult,
            critic_lr_mult=self.critic_lr_mult,
            weight_decay=self.weight_decay,
        )
        self.policy_version: int = 0
        self.dropped_stale_chunks: int = 0
        self.total_env_steps: int = 0
        self.replica = ModelReplicaSync(
            self.learner_agent,
            device=device,
            initial_version=0,
            shared_infer_lock=shared_infer_lock,
        )
        # Layer-3 Borkar MTSA Polyak-EMA Magnetic Anchor for Exact Prefix-RN Reverse KL (MDPO / R-NaD)
        self.ref_agent: Optional[MegaMekAgent] = None
        if self.kl_coef > 0.0:
            self.ref_agent = copy.deepcopy(self.learner_agent).to(device)
            if hasattr(self.ref_agent, "set_grad_checkpoint"):
                self.ref_agent.set_grad_checkpoint(False)
            self.ref_agent.eval()
            for p in self.ref_agent.parameters():
                p.requires_grad_(False)
        # Exploiter-only generation-frozen RL population mixture for Prefix-RN Squared Hellinger repulsion:
        # `MainExploiter` repels from `Main` (+ prior ME); `LeagueExploiter` repels from the RL population
        # mixture `q_bar_m = sum_j w_j q_m^(j)` (Liu et al. Eq. 2), strictly excluding non-RL bot anchors.
        self.div_ref_agents: List[MegaMekAgent] = []
        self.div_ref_weights: List[float] = []
        if self.div_h2_coef > 0.0:
            ref0 = copy.deepcopy(self.learner_agent).to(device)
            if hasattr(ref0, "set_grad_checkpoint"):
                ref0.set_grad_checkpoint(False)
            ref0.eval()
            for p in ref0.parameters():
                p.requires_grad_(False)
            self.div_ref_agents.append(ref0)
            self.div_ref_weights.append(1.0)

    @property
    def div_ref_agent(self) -> Optional[MegaMekAgent]:
        return self.div_ref_agents[0] if self.div_ref_agents else None

    @torch.no_grad()
    def set_diversity_snapshot(
        self,
        main_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        rff_model: Optional[Any] = None,
        ref_mixture: Optional[Sequence[Tuple[Dict[str, torch.Tensor], float]]] = None,
    ) -> None:
        """
        Freeze a stationary generation snapshot (single policy OR weighted RL population mixture
        `[(state_dict, weight), ...]`) + RFF posterior strictly for Exploiters.
        """
        mix_spec: Optional[List[Tuple[Dict[str, torch.Tensor], float]]] = None
        if ref_mixture is not None and len(ref_mixture) > 0:
            mix_spec = [(sd, float(w)) for sd, w in ref_mixture if float(w) > 0.0]
        elif main_state_dict is not None:
            mix_spec = [(main_state_dict, 1.0)]

        if mix_spec and (self.div_ref_agents or self.div_h2_coef > 0.0):
            tot_w = sum(w for _, w in mix_spec)
            norm_mix = [(sd, w / max(tot_w, 1e-12)) for sd, w in mix_spec]
            k = len(norm_mix)
            while len(self.div_ref_agents) < k:
                m_copy = copy.deepcopy(self.learner_agent).to(self.device)
                if hasattr(m_copy, "set_grad_checkpoint"):
                    m_copy.set_grad_checkpoint(False)
                m_copy.eval()
                for p in m_copy.parameters():
                    p.requires_grad_(False)
                self.div_ref_agents.append(m_copy)
            if len(self.div_ref_agents) > k:
                self.div_ref_agents = self.div_ref_agents[:k]
            self.div_ref_weights = []
            for idx_m, (sd, w) in enumerate(norm_mix):
                dev_sd = {key: val.to(self.device) for key, val in sd.items()}
                self.div_ref_agents[idx_m].load_state_dict(dev_sd)
                self.div_ref_agents[idx_m].eval()
                self.div_ref_weights.append(float(w))
        if rff_model is not None:
            self.rff_model = rff_model

    def set_lr(self, lr: float) -> None:
        self.optimizer.param_groups[0]["lr"] = float(lr)
        self.optimizer.param_groups[1]["lr"] = float(lr) * self.critic_lr_mult
        if len(self.optimizer.param_groups) >= 3:
            self.optimizer.param_groups[2]["lr"] = float(lr) * self.input_proj_lr_mult

    @torch.no_grad()
    def _update_ref_anchor_ema(self) -> None:
        if self.ref_agent is None or self.ref_ema_alpha <= 0.0:
            return
        a = min(1.0, max(0.0, self.ref_ema_alpha))
        for p_r, p_l in zip(self.ref_agent.parameters(), self.learner_agent.parameters()):
            p_r.lerp_(p_l, a)
        for b_r, b_l in zip(self.ref_agent.buffers(), self.learner_agent.buffers()):
            if b_r.is_floating_point():
                b_r.lerp_(b_l, a)
            else:
                b_r.copy_(b_l)

    def reset_weights(
        self,
        state_dict: Dict[str, torch.Tensor],
        lr: float,
        new_seed: Optional[int] = None,
    ) -> None:
        """Reset learner + fresh AdamW + synced actor replica + Layer-3 ref anchor (Exploiter resets)."""
        dev_sd = {k: v.to(self.device) for k, v in state_dict.items()}
        self.learner_agent.load_state_dict(dev_sd)
        if self.ref_agent is not None:
            self.ref_agent.load_state_dict(dev_sd)
            self.ref_agent.eval()
        self.optimizer = build_impala_optimizer(
            self.learner_agent,
            lr=lr,
            resume_opt_state=None,
            tag=self.role_name,
            critic_lr_mult=self.critic_lr_mult,
            weight_decay=self.weight_decay,
        )
        self.policy_version += 1
        self.replica.sync_from_learner(self.learner_agent, self.policy_version)
        if new_seed is not None:
            self.rng.seed(int(new_seed))

    def is_chunk_stale(self, chunk: RolloutChunk) -> bool:
        return self.max_lag >= 0 and (self.policy_version - chunk.policy_version) > self.max_lag

    def learn_from_chunk(
        self,
        chunk: RolloutChunk,
        bc_buffer: Optional[List[BCSample]] = None,
        lam_bc: float = 0.0,
        entropy_coef: Optional[float] = None,
        kl_coef: Optional[float] = None,
        in_critic_warmup: bool = False,
        div_h2_coef: Optional[float] = None,
        div_rff_coef: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Consume one `RolloutChunk` strictly once under Pure 1-Pass Macro-Level IMPALA V-Trace."""
        return self.learn_from_chunks(
            [chunk],
            bc_buffer=bc_buffer,
            lam_bc=lam_bc,
            entropy_coef=entropy_coef,
            kl_coef=kl_coef,
            in_critic_warmup=in_critic_warmup,
            div_h2_coef=div_h2_coef,
            div_rff_coef=div_rff_coef,
        )

    def learn_from_chunks(
        self,
        chunks: Sequence[RolloutChunk],
        bc_buffer: Optional[List[BCSample]] = None,
        lam_bc: float = 0.0,
        entropy_coef: Optional[float] = None,
        kl_coef: Optional[float] = None,
        in_critic_warmup: bool = False,
        div_h2_coef: Optional[float] = None,
        div_rff_coef: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Consume one or more `RolloutChunk`s into a single exact large-batch Pure 1-Pass
        Macro-Level IMPALA V-Trace optimizer step (`M_eff = sum_c T_c * N_c`).

        Peak backward VRAM stays strictly bounded by `envs_per_step * T` (independent of
        `num_envs` and `len(chunks)`), while gradient Monte-Carlo variance drops as `1 / M_eff`.
        """
        t0 = time.perf_counter()
        fresh_chunks: List[RolloutChunk] = []
        all_outcomes: List[EpisodeOutcome] = []
        max_seen_lag = 0
        for ch in chunks:
            lag = self.policy_version - ch.policy_version
            if self.max_lag >= 0 and lag > self.max_lag:
                self.dropped_stale_chunks += 1
                all_outcomes.extend(ch.outcomes)
                max_seen_lag = max(max_seen_lag, lag)
            else:
                fresh_chunks.append(ch)
                all_outcomes.extend(ch.outcomes)
                max_seen_lag = max(max_seen_lag, lag)

        if not fresh_chunks:
            return {
                "dropped": True,
                "policy_lag": float(max_seen_lag),
                "dropped_stale_total": float(self.dropped_stale_chunks),
                "outcomes": all_outcomes,
            }

        cur_ent_coef = self.entropy_coef if entropy_coef is None else float(entropy_coef)
        cur_kl_coef = self.kl_coef if kl_coef is None else float(kl_coef)
        cur_div_h2_coef = self.div_h2_coef if div_h2_coef is None else float(div_h2_coef)
        cur_div_rff_coef = self.div_rff_coef if div_rff_coef is None else float(div_rff_coef)
        use_ref_kl = (not in_critic_warmup) and (self.ref_agent is not None) and (cur_kl_coef > 0.0)
        use_div_h2 = (not in_critic_warmup) and bool(self.div_ref_agents) and (cur_div_h2_coef > 0.0)
        non_blocking = self.device.type == "cuda"

        # Precompute GPU tensors, current-learner V_{omega_k}(g_T) bootstrap values, and
        # exact unified global advantage statistics across ALL fresh chunks (`sum_c T_c * N_c`).
        prepared: List[Dict[str, Any]] = []
        adv_parts: List[torch.Tensor] = []
        total_transitions = 0
        div_rff_sum = 0.0
        div_rff_cnt = 0
        for ch in fresh_chunks:
            T = ch.unroll_length
            N = ch.num_envs
            total_transitions += T * N
            self.total_env_steps += T * N

            mu_lp_tn = ch.mu_log_probs.to(self.device, non_blocking=non_blocking)
            v_roll_tn = ch.v_roll_preds.to(self.device, non_blocking=non_blocking)
            rew_tn = ch.rewards.to(self.device, non_blocking=non_blocking)
            done_tn = ch.dones.to(self.device, non_blocking=non_blocking)

            # Bonus 2 (Exploiter-only): Zero-mean centered Full-Graph RFF GP Posterior Std bonus.
            # Subtracting the (T, N) chunk mean keeps E[r_rff_centered] == 0 so gamma=1.0 never
            # rewards stalling / longer episodes, while rewarding genuinely novel states (> 0)
            # over familiar already-covered states (< 0). Raw uncentered std is logged for telemetry.
            if (
                not in_critic_warmup
                and self.rff_model is not None
                and getattr(self.rff_model, "fitted", False)
                and cur_div_rff_coef > 0.0
                and ch.delta_z is not None
            ):
                with self.replica._lock, torch.no_grad():
                    r_rff_tn = self.rff_model.score(
                        ch.delta_z.to(self.device, non_blocking=non_blocking)
                    )
                r_rff_centered = r_rff_tn - r_rff_tn.mean()
                rew_tn = rew_tn + cur_div_rff_coef * r_rff_centered
                div_rff_sum += float(r_rff_tn.sum().item())
                div_rff_cnt += int(r_rff_tn.numel())

            if ch.boot_obs and len(ch.boot_obs) == N:
                boot_cpu_mbs = [
                    ch.collate_fn(ch.boot_obs[s : s + self.microbatch_size], device=None)
                    for s in range(0, N, self.microbatch_size)
                ]
                vb_parts: List[torch.Tensor] = []
                with self.replica._lock, torch.no_grad():
                    for b_cpu in boot_cpu_mbs:
                        b_dev = b_cpu.to(self.device, non_blocking=non_blocking)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                            b_mem, _ = self.learner_agent.encoder(b_dev)
                            vb_parts.append(self.learner_agent.compute_values(b_mem).squeeze(-1).float())
                v_boot_preds = torch.cat(vb_parts, dim=0)
            else:
                v_boot_preds = ch.v_boot_preds.to(self.device, non_blocking=non_blocking)

            if self.normalize_adv and (N > 1 or len(fresh_chunks) > 1):
                with torch.no_grad():
                    vt_full = compute_macro_vtrace(
                        pi_log_probs=mu_lp_tn,
                        mu_log_probs=mu_lp_tn,
                        rewards=rew_tn,
                        dones=done_tn,
                        v_preds=v_roll_tn,
                        v_boot_preds=v_boot_preds,
                        gamma=self.gamma,
                        trace_lambda=self.trace_lambda,
                        normalize_adv=False,
                    )
                    adv_parts.append(vt_full["advantages"].reshape(-1))

            prepared.append(
                {
                    "chunk": ch,
                    "T": T,
                    "N": N,
                    "mu_lp_tn": mu_lp_tn,
                    "rew_tn": rew_tn,
                    "done_tn": done_tn,
                    "v_boot_preds": v_boot_preds,
                }
            )

        global_adv_stats = None
        if adv_parts:
            adv_all = torch.cat(adv_parts, dim=0)
            global_adv_stats = (adv_all.mean(), adv_all.std(unbiased=False))

        # Optional critic warmup (freeze non-critic params cleanly)
        critic_param_ids = {id(p) for p in self.learner_agent.critic.parameters()}
        for p in self.learner_agent.parameters():
            if in_critic_warmup:
                p.requires_grad_(id(p) in critic_param_ids)
            else:
                p.requires_grad_(True)

        self.learner_agent.train()
        if self.accum_chunks:
            self.optimizer.zero_grad(set_to_none=True)

        vt_accum = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy_mean": 0.0,
            "kl_ref_mean": 0.0,
            "div_h2_mean": 0.0,
            "rho_mean": 0.0,
            "rho_p10": 0.0,
            "approx_kl": 0.0,
        }
        bc_loss_val = 0.0
        grad_norm = 0.0
        weight_sum = 0.0
        slices_done = 0
        chunk_pvl_records: List[Tuple[List[int], List[float]]] = []

        for item in prepared:
            ch = item["chunk"]
            T = item["T"]
            N = item["N"]
            mu_lp_tn = item["mu_lp_tn"]
            rew_tn = item["rew_tn"]
            done_tn = item["done_tn"]
            v_boot_preds = item["v_boot_preds"]
            chunk_pvl = [0.0] * N
            exact_pvl_seeds: List[int] = []
            exact_pvl_vals: List[float] = []
            has_exact_seeds = ch.pair_seeds_tn is not None and len(ch.pair_seeds_tn) == T

            chunk_n = N if (self.envs_per_step <= 0 or self.envs_per_step >= N) else self.envs_per_step
            env_order = list(range(N))
            if chunk_n < N:
                self.rng.shuffle(env_order)

            for e_start in range(0, N, chunk_n):
                e_ids = env_order[e_start : e_start + chunk_n]
                e_idx_t = torch.tensor(e_ids, dtype=torch.long, device=self.device)
                cn = len(e_ids)
                slice_weight = float(T * cn) / float(max(total_transitions, 1))

                c_obs = [ch.obs_per_step[t][i] for t in range(T) for i in e_ids]
                c_paths = [ch.paths[t][i] for t in range(T) for i in e_ids]
                c_mu_steps = [ch.mu_step_log_probs[t][i] for t in range(T) for i in e_ids]

                # Pre-collate microbatches on CPU outside GPU lock so actor inference slides in cleanly
                cpu_mbs = [
                    (
                        ch.collate_fn(
                            c_obs[s : s + self.microbatch_size],
                            y_sequences=c_paths[s : s + self.microbatch_size],
                            device=None,
                        ),
                        c_mu_steps[s : s + self.microbatch_size],
                    )
                    for s in range(0, len(c_obs), self.microbatch_size)
                ]

                with self.replica._lock:
                    pi_parts = []
                    ent_parts = []
                    kl_parts = []
                    div_h2_parts = []
                    vp_parts = []
                    for cpu_mb, mb_mu_s in cpu_mbs:
                        mb = cpu_mb.to(self.device, non_blocking=non_blocking)
                        ref_cand_lp = None
                        if use_ref_kl and self.ref_agent is not None:
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                                ref_out = self.ref_agent.evaluate_actions(mb, return_cand_log_probs=True)
                                ref_cand_lp = ref_out[-1][0]
                        div_ref_cand_lp = None
                        if use_div_h2 and self.div_ref_agents:
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                                if len(self.div_ref_agents) == 1:
                                    div_out = self.div_ref_agents[0].evaluate_actions(
                                        mb, return_cand_log_probs=True
                                    )
                                    div_ref_cand_lp = div_out[-1][0]
                                else:
                                    # Exact log-space population mixture:
                                    #   log q_bar_m(z) = logsumexp_j (log w_j + log q_m^(j)(z))
                                    # Preserves exact sum_z exp(log q_bar_m(z)) == 1 at every micro-step m.
                                    weighted_lps = []
                                    for ref_m, w_m in zip(self.div_ref_agents, self.div_ref_weights):
                                        if w_m <= 0.0:
                                            continue
                                        d_out = ref_m.evaluate_actions(mb, return_cand_log_probs=True)
                                        weighted_lps.append(
                                            d_out[-1][0].float() + math.log(max(w_m, 1e-12))
                                        )
                                    if weighted_lps:
                                        div_ref_cand_lp = torch.logsumexp(
                                            torch.stack(weighted_lps, dim=0), dim=0
                                        )
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                            ev_out = self.learner_agent.evaluate_actions(
                                mb,
                                mu_step_log_probs=mb_mu_s,
                                entropy_clip_rho=None,
                                ref_cand_log_probs=ref_cand_lp,
                                div_ref_cand_log_probs=div_ref_cand_lp,
                            )
                        pi_lp_m, ent_m, v_pred_m = ev_out[0], ev_out[1], ev_out[2]
                        pi_parts.append(pi_lp_m.float())
                        ent_parts.append(ent_m.float())
                        vp_parts.append(v_pred_m.float())
                        opt_idx = 5
                        if ref_cand_lp is not None:
                            kl_parts.append(ev_out[opt_idx].float())
                            opt_idx += 1
                        if div_ref_cand_lp is not None:
                            div_h2_parts.append(ev_out[opt_idx].float())
                            opt_idx += 1

                    pi_lp_tn = torch.cat(pi_parts, dim=0).view(T, cn)
                    ent_tn = torch.cat(ent_parts, dim=0).view(T, cn)
                    v_preds_tn = torch.cat(vp_parts, dim=0).view(T, cn)
                    kl_ref_tn = torch.cat(kl_parts, dim=0).view(T, cn) if kl_parts else None
                    div_h2_tn = torch.cat(div_h2_parts, dim=0).view(T, cn) if div_h2_parts else None

                    vt = compute_macro_vtrace(
                        pi_log_probs=pi_lp_tn,
                        mu_log_probs=mu_lp_tn[:, e_idx_t],
                        rewards=rew_tn[:, e_idx_t],
                        dones=done_tn[:, e_idx_t],
                        v_preds=v_preds_tn,
                        v_boot_preds=v_boot_preds[e_idx_t],
                        gamma=self.gamma,
                        clip_rho_threshold=self.clip_rho_threshold,
                        clip_c_threshold=self.clip_c_threshold,
                        trace_lambda=self.trace_lambda,
                        entropy=ent_tn,
                        entropy_coef=cur_ent_coef,
                        kl_ref=kl_ref_tn,
                        kl_coef=cur_kl_coef if use_ref_kl else 0.0,
                        div_h2=div_h2_tn,
                        div_h2_coef=cur_div_h2_coef if use_div_h2 else 0.0,
                        critic_coef=self.critic_coef,
                        normalize_adv=self.normalize_adv,
                        adv_stats=global_adv_stats,
                    )

                    total_loss = vt["critic_loss"] if in_critic_warmup else vt["total_rl_loss"]
                    if not in_critic_warmup and bc_buffer and lam_bc > 1e-5:
                        k_bc = min(len(bc_buffer), self.microbatch_size)
                        bc_picks = self.rng.sample(bc_buffer, k_bc)
                        bc_batch = ch.collate_fn(
                            [x.obs for x in bc_picks],
                            y_sequences=[x.path for x in bc_picks],
                            device=self.device,
                        )
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                            bc_lp, _, _, _, bc_steps = self.learner_agent.evaluate_actions(bc_batch)
                        bc_loss = -bc_lp.float().sum() / bc_steps.float().sum().clamp(min=1.0)
                        total_loss = total_loss + float(lam_bc) * bc_loss
                        bc_loss_val = float(bc_loss.item())

                    if self.accum_chunks:
                        (total_loss * slice_weight).backward()
                    else:
                        self.optimizer.zero_grad(set_to_none=True)
                        total_loss.backward()
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(self.learner_agent.parameters(), 0.5).item()
                        )
                        self.optimizer.step()

                    vt_accum["actor_loss"] += float(vt["actor_loss"].item()) * slice_weight
                    vt_accum["critic_loss"] += float(vt["critic_loss"].item()) * slice_weight
                    vt_accum["entropy_mean"] += float(vt["entropy_mean"].item()) * slice_weight
                    vt_accum["kl_ref_mean"] += float(vt["kl_ref_mean"].item()) * slice_weight
                    vt_accum["div_h2_mean"] += float(vt["div_h2_mean"].item()) * slice_weight
                    vt_accum["rho_mean"] += float(vt["rho_mean"].item()) * slice_weight
                    vt_accum["rho_p10"] += float(vt["rho_p10"].item()) * slice_weight
                    vt_accum["approx_kl"] += float(vt["approx_kl"].item()) * slice_weight
                    weight_sum += slice_weight
                    slices_done += 1

                    # Zero-cost per-env Positive Value Loss (PVL = max(0, v_t - V_omega(g_t))) for PLR.
                    # Fix N3: when exact per-step `pair_seeds_tn` is present, attribute PVL strictly
                    # to each step's own `pair_seed` (no cross-episode boundary spillover) while keeping
                    # equal per-(env, seed) weighting for exact antithetic pair averaging `(2k, 2k+1)`.
                    pvl_tn_cpu = (
                        torch.clamp(vt["v_targets"].detach() - v_preds_tn.detach(), min=0.0)
                        .cpu()
                        .numpy()
                    )
                    pvl_slice = pvl_tn_cpu.mean(axis=0)
                    for loc_j, eid in enumerate(e_ids):
                        chunk_pvl[eid] = float(pvl_slice[loc_j])
                        if has_exact_seeds:
                            assert ch.pair_seeds_tn is not None
                            per_s_sum: Dict[int, float] = {}
                            per_s_cnt: Dict[int, int] = {}
                            for t_i in range(T):
                                ps_ti = int(ch.pair_seeds_tn[t_i][eid])
                                if ps_ti != 0:
                                    per_s_sum[ps_ti] = per_s_sum.get(ps_ti, 0.0) + float(pvl_tn_cpu[t_i, loc_j])
                                    per_s_cnt[ps_ti] = per_s_cnt.get(ps_ti, 0) + 1
                            for ps_ti, s_val in per_s_sum.items():
                                exact_pvl_seeds.append(ps_ti)
                                exact_pvl_vals.append(s_val / float(per_s_cnt[ps_ti]))

                # Intra-update thermal guardrail outside GPU lock so large-batch M_eff >= 6,144
                # updates keep GPU core & GDDR7 memory strictly < 60C throughout backward accumulation.
                if self.max_gpu_temp > 0 and (slices_done % 12 == 0):
                    enforce_gpu_thermal_guard(max_core_temp_c=self.max_gpu_temp)

            if exact_pvl_seeds:
                chunk_pvl_records.append((exact_pvl_seeds, exact_pvl_vals))
            elif ch.pair_seeds and len(ch.pair_seeds) == N:
                chunk_pvl_records.append((list(ch.pair_seeds), chunk_pvl))

        if self.accum_chunks:
            with self.replica._lock:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.learner_agent.parameters(), self.max_grad_norm
                    ).item()
                )
                self.optimizer.step()

        # Restore grad flags, advance Layer-3 Polyak EMA anchor (outside critic warmup), & sync actor replica
        for p in self.learner_agent.parameters():
            p.requires_grad_(True)
        if not in_critic_warmup:
            self._update_ref_anchor_ema()
        self.policy_version += 1
        self.replica.sync_from_learner(self.learner_agent, self.policy_version)

        learn_ms = (time.perf_counter() - t0) * 1000.0
        inv = 1.0 / max(weight_sum, 1e-12)
        roll_eps = len(all_outcomes)
        roll_wins = sum(1 for oc in all_outcomes if oc.won is True)
        roll_draws = sum(1 for oc in all_outcomes if oc.won is None)
        tot_firing = sum(ch.firing_turns for ch in fresh_chunks)
        tot_hold = sum(ch.hold_fire_turns for ch in fresh_chunks)
        tot_wpns = sum(ch.weapons_fired for ch in fresh_chunks)
        hold_rate = tot_hold / max(tot_firing, 1)
        wpn_per_fire = tot_wpns / max(tot_firing - tot_hold, 1)
        tac_agg = TacticalTelemetry()
        opp_mix_agg: Dict[str, int] = {}
        collect_ms_tot = 0.0
        for ch in fresh_chunks:
            tac_agg.add_inplace(ch.tactical)
            collect_ms_tot += ch.collect_ms
            for k_o, v_o in ch.opponent_mix.items():
                opp_mix_agg[k_o] = opp_mix_agg.get(k_o, 0) + int(v_o)
        tac_m = tac_agg.to_metrics()
        mean_lag = float(
            sum(self.policy_version - 1 - ch.policy_version for ch in fresh_chunks)
            / max(len(fresh_chunks), 1)
        )

        return {
            "dropped": False,
            "policy_version": float(self.policy_version),
            "policy_lag": mean_lag,
            "dropped_stale_total": float(self.dropped_stale_chunks),
            "env_steps": float(self.total_env_steps),
            "batch_transitions": float(total_transitions),
            "chunks_accumulated": float(len(fresh_chunks)),
            "actor_loss": vt_accum["actor_loss"] * inv,
            "critic_loss": vt_accum["critic_loss"] * inv,
            "entropy": vt_accum["entropy_mean"] * inv,
            "kl_ref": vt_accum["kl_ref_mean"] * inv,
            "div_h2": vt_accum["div_h2_mean"] * inv,
            "div_rff": (div_rff_sum / max(div_rff_cnt, 1)) if div_rff_cnt > 0 else 0.0,
            "rho_mean": vt_accum["rho_mean"] * inv,
            "rho_p10": vt_accum["rho_p10"] * inv,
            "approx_kl": vt_accum["approx_kl"] * inv,
            "bc_loss": bc_loss_val,
            "grad_norm": grad_norm,
            "weight_norm": compute_weight_norm(self.learner_agent),
            "roll_win_rate": roll_wins / max(roll_eps, 1),
            "roll_score_rate": (roll_wins + 0.5 * roll_draws) / max(roll_eps, 1),
            "roll_eps": float(roll_eps),
            "hold_fire_rate": hold_rate,
            "wpn_per_fire": wpn_per_fire,
            "cover_rate": tac_m["cover_rate"],
            "woods_rate": tac_m["woods_rate"],
            "focus_fire_rate": tac_m["focus_fire_rate"],
            "mean_tmm": tac_m["mean_tmm"],
            "collect_ms": collect_ms_tot,
            "learn_ms": learn_ms,
            "outcomes": all_outcomes,
            "opponent_name": fresh_chunks[-1].opponent_name,
            "opponent_mix": opp_mix_agg,
            "chunk_pvl_records": chunk_pvl_records,
            "per_env_pvl": chunk_pvl_records[-1][1] if chunk_pvl_records else [],
            "pair_seeds": chunk_pvl_records[-1][0] if chunk_pvl_records else [],
        }
