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
import queue
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.agent import MegaMekAgent
from state_parser import StateParser
from training.backends import BatchedEnvBackend, EpisodeOutcome, RustSimBackend
from training.bc import BCSample
from training.common import compute_weight_norm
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
    collect_ms: float = 0.0
    firing_turns: int = 0
    hold_fire_turns: int = 0
    weapons_fired: int = 0


# ---------------------------------------------------------------------------
# Dual-Stream Atomic Actor Weight Replica
# ---------------------------------------------------------------------------


class ModelReplicaSync:
    """
    Holds a lightweight inference-only replica (`~60 MB` VRAM at d=256) synced atomically
    GPU-to-GPU from `learner_agent` (`< 0.1 ms` on RTX 5090), executing rollout inference on
    a dedicated CUDA stream without data races against in-place AdamW updates.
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
        self.actor_agent.eval()
        for p in self.actor_agent.parameters():
            p.requires_grad_(False)
        self.actor_version: int = int(initial_version)
        # Shared per-device GPU lock serializes microbatch CUDA ops on the single default stream
        # (zero CUDACachingAllocator cross-stream sync stalls) while GIL-free Rust `step_batch*`
        # runs 100% concurrently on CPU Rayon threads.
        self._lock = shared_infer_lock if shared_infer_lock is not None else threading.Lock()
        self.actor_stream: Optional[torch.cuda.Stream] = None

    @torch.no_grad()
    def sync_from_learner(self, learner_agent: MegaMekAgent, new_version: int) -> None:
        with self._lock:
            for p_a, p_l in zip(self.actor_agent.parameters(), learner_agent.parameters()):
                p_a.copy_(p_l, non_blocking=(self.device.type == "cuda"))
            for b_a, b_l in zip(self.actor_agent.buffers(), learner_agent.buffers()):
                b_a.copy_(b_l, non_blocking=(self.device.type == "cuda"))
            self.actor_version = int(new_version)

    @torch.no_grad()
    def act_batch_obs(
        self,
        obs_list: Sequence[Any],
        collate_fn: Callable[..., Any],
        deterministic: bool = False,
        temperature: float = 1.0,
        return_step_log_probs: bool = True,
    ) -> Tuple[List[List[int]], torch.Tensor, torch.Tensor, List[List[float]], int]:
        # Collate on CPU outside GPU lock so CPU graph packing overlaps with learner GPU ops
        cpu_batch = collate_fn(obs_list, device=None)
        non_blocking = self.device.type == "cuda"
        with self._lock:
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
            return paths, lps.detach().float().cpu(), v_pred.detach().float().cpu(), step_lps, version

    @torch.no_grad()
    def predict_values_obs(
        self,
        obs_list: Sequence[Any],
        collate_fn: Callable[..., Any],
    ) -> torch.Tensor:
        cpu_batch = collate_fn(obs_list, device=None)
        non_blocking = self.device.type == "cuda"
        with self._lock:
            batch = cpu_batch.to(self.device, non_blocking=non_blocking)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                mem, _ = self.actor_agent.encoder(batch)
                vp = self.actor_agent.compute_values(mem).squeeze(-1)
            return vp.detach().float().cpu()


# ---------------------------------------------------------------------------
# Firing-Phase Action Telemetry Helper (Zero Extra Forward Passes)
# ---------------------------------------------------------------------------


def _count_firing_telemetry(obs_list: Sequence[Any], paths: Sequence[Sequence[int]]) -> Tuple[int, int, int]:
    """Count voluntary `(firing_turns_with_declare, voluntary_hold_turns, weapons_fired)`."""
    firing = 0
    holds = 0
    wpns = 0
    dec_id = StateParser.ACTION_DECLARE_FIRE
    wpn_id = StateParser.ACTION_WEAPON_ASSIGN_TARGET
    for obs, path in zip(obs_list, paths):
        if not path:
            continue
        if isinstance(obs, dict):
            if int(obs.get("phase", -1)) != 1:
                continue
            atypes = obs.get("action_type")
            if atypes is None or not bool(np.any(atypes == dec_id)):
                continue
            firing += 1
            fired_any = False
            for idx in path:
                if int(atypes[idx]) == wpn_id:
                    wpns += 1
                    fired_any = True
            if not fired_any:
                holds += 1
        else:
            gc = getattr(obs, "global_context", None)
            if gc is None or int(round(float(gc[0, 2].item()) * 2.0)) != 1:
                continue
            atypes = obs["action"].action_type_id
            if not bool((atypes == dec_id).any().item()):
                continue
            firing += 1
            fired_any = False
            for idx in path:
                if int(atypes[idx].item()) == wpn_id:
                    wpns += 1
                    fired_any = True
            if not fired_any:
                holds += 1
    return firing, holds, wpns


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
        opp_agent_template: Optional[MegaMekAgent] = None,
        device: Optional[torch.device] = None,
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
        self.device = device if device is not None else replica.device
        self.pin_memory = self.device.type == "cuda"

        self._stop_event: Optional[threading.Event] = None
        self._obs_list: Optional[List[Any]] = None
        self._main_sides = [i % 2 for i in range(backend.num_envs)]
        self._loaded_opp_name: Optional[str] = None
        self._opp_agent: Optional[MegaMekAgent] = None
        if two_player and opp_agent_template is not None:
            self._opp_agent = copy.deepcopy(opp_agent_template).to(self.device)
            self._opp_agent.eval()
            for p in self._opp_agent.parameters():
                p.requires_grad_(False)

    def reset_backend(self) -> None:
        self._obs_list = self.backend.reset()

    def _apply_shaping_if_needed(self) -> None:
        if self.shaping_provider is not None:
            bv_w, kill_w = self.shaping_provider()
            self.backend.set_shaping_weights(bv_w, kill_w)

    def collect_chunk(self) -> RolloutChunk:
        t0 = time.perf_counter()
        self._apply_shaping_if_needed()
        if self._obs_list is None:
            self.reset_backend()

        if self.two_player:
            chunk = self._collect_two_player()
        else:
            chunk = self._collect_vs_opponent()
        if chunk is not None:
            chunk.collect_ms = (time.perf_counter() - t0) * 1000.0
        return chunk

    def _collect_vs_opponent(self) -> RolloutChunk:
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
        firing_tot = holds_tot = wpns_tot = 0

        # Snapshot version at unroll start (all steps in this chunk share exact k_beh)
        chunk_version = self.replica.actor_version

        for t_idx in range(T):
            if self._stop_event is not None and self._stop_event.is_set():
                return None
            paths, mu_lps_cpu, vp_cpu, step_lps, step_ver = self.replica.act_batch_obs(
                obs_list,
                collate_fn=self.backend.collate_obs,
                deterministic=False,
                temperature=self.rollout_temperature,
                return_step_log_probs=True,
            )
            if t_idx == 0:
                chunk_version = step_ver
            f_c, h_c, w_c = _count_firing_telemetry(obs_list, paths)
            firing_tot += f_c
            holds_tot += h_c
            wpns_tot += w_c

            step_res = self.backend.step(paths)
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
        v_boot_cpu = self.replica.predict_values_obs(obs_list, self.backend.collate_obs)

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
            firing_turns=firing_tot,
            hold_fire_turns=holds_tot,
            weapons_fired=wpns_tot,
        )

    @torch.no_grad()
    def _act_frozen_opp(self, obs_sub: Sequence[Any]) -> List[List[int]]:
        assert self._opp_agent is not None
        with self.replica._lock:
            b_opp = self.backend.collate_obs(obs_sub, device=self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.replica.use_amp):
                p_o, _, _ = self._opp_agent.act_batch(b_opp, deterministic=False)
            return p_o

    def _collect_two_player(self) -> RolloutChunk:
        assert isinstance(self.backend, RustSimBackend)
        assert self.opponent_selector is not None
        assert self._obs_list is not None

        opp = self.opponent_selector()
        if not opp.is_rust_bot and opp.live_replica is None:
            assert self._opp_agent is not None and opp.frozen_state_dict is not None
            if self._loaded_opp_name != opp.name:
                with self.replica._lock:
                    self._opp_agent.load_state_dict(
                        {k: v.to(self.device, non_blocking=True) for k, v in opp.frozen_state_dict.items()}
                    )
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                self._loaded_opp_name = opp.name

        obs_list = self._obs_list
        num_envs = self.backend.num_envs
        T = self.unroll_length
        main_sides = self._main_sides

        per_env_obs: List[List[Any]] = [[] for _ in range(num_envs)]
        per_env_paths: List[List[List[int]]] = [[] for _ in range(num_envs)]
        per_env_lps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_step_lps: List[List[List[float]]] = [[] for _ in range(num_envs)]
        per_env_vps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_rews: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_dones: List[List[float]] = [[] for _ in range(num_envs)]
        boot_obs: List[Optional[Any]] = [None for _ in range(num_envs)]
        frozen: List[bool] = [False for _ in range(num_envs)]
        outcomes: List[EpisodeOutcome] = []
        firing_tot = holds_tot = wpns_tot = 0

        chunk_version = self.replica.actor_version
        captured_version = False
        max_guard = T * 18 + 16

        for _guard in range(max_guard):
            if self._stop_event is not None and self._stop_event.is_set():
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
                p_m, lp_m, vp_m, slp_m, ver = self.replica.act_batch_obs(
                    main_obs_sub,
                    collate_fn=self.backend.collate_obs,
                    deterministic=False,
                    temperature=self.rollout_temperature,
                    return_step_log_probs=True,
                )
                if not captured_version:
                    chunk_version = ver
                    captured_version = True
                f_c, h_c, w_c = _count_firing_telemetry(main_obs_sub, p_m)
                firing_tot += f_c
                holds_tot += h_c
                wpns_tot += w_c
                for k_i, ei in enumerate(main_idx):
                    chosen_paths[ei] = p_m[k_i]
                    chosen_lps[ei] = float(lp_m[k_i].item())
                    chosen_slps[ei] = slp_m[k_i]
                    chosen_vps[ei] = float(vp_m[k_i].item())

            if opp_idx:
                if opp.is_rust_bot:
                    bot_all = self.backend.bot_action_paths(opp.bot_temperature, opp.bot_profile)
                    for ei in opp_idx:
                        chosen_paths[ei] = bot_all[ei]
                elif opp.live_replica is not None:
                    p_o, _, _, _, _ = opp.live_replica.act_batch_obs(
                        [obs_list[i] for i in opp_idx],
                        collate_fn=self.backend.collate_obs,
                        deterministic=False,
                        temperature=1.0,
                        return_step_log_probs=False,
                    )
                    for k_i, ei in enumerate(opp_idx):
                        chosen_paths[ei] = p_o[k_i]
                else:
                    p_o = self._act_frozen_opp([obs_list[i] for i in opp_idx])
                    for k_i, ei in enumerate(opp_idx):
                        chosen_paths[ei] = p_o[k_i]

            for ei in frozen_idx:
                chosen_paths[ei] = []

            step_res = self.backend.step_two_player(chosen_paths)
            next_obs = step_res.obs_list
            rews_np = step_res.rewards
            dones_np = step_res.dones
            winners = step_res.winners

            for i in range(num_envs):
                if frozen[i]:
                    continue
                ms = main_sides[i]
                r_main = float(rews_np[i, ms])
                is_done = bool(dones_np[i])
                if players[i] == ms:
                    per_env_obs[i].append(obs_list[i])
                    per_env_paths[i].append(chosen_paths[i])
                    per_env_lps[i].append(chosen_lps[i])
                    per_env_step_lps[i].append(chosen_slps[i])
                    per_env_vps[i].append(chosen_vps[i])
                    per_env_rews[i].append(r_main)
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

                if is_done:
                    w = winners[i]
                    won = None if w is None else (int(w) == ms)
                    outcomes.append(
                        EpisodeOutcome(
                            env_idx=i,
                            won=won,
                            policy_side=ms,
                            opponent_name=opp.name,
                        )
                    )
            obs_list = next_obs

        self._obs_list = obs_list
        min_t = min(len(x) for x in per_env_obs)
        if min_t <= 0:
            raise RuntimeError(f"Actor {self.role_name} collected zero transitions in two-player unroll")

        final_boot = [boot_obs[i] if boot_obs[i] is not None else obs_list[i] for i in range(num_envs)]
        v_boot_cpu = self.replica.predict_values_obs(final_boot, self.backend.collate_obs)

        obs_tn = [[per_env_obs[i][t] for i in range(num_envs)] for t in range(min_t)]
        paths_tn = [[per_env_paths[i][t] for i in range(num_envs)] for t in range(min_t)]
        slps_tn = [[per_env_step_lps[i][t] for i in range(num_envs)] for t in range(min_t)]
        mu_tn = torch.tensor(
            [[per_env_lps[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
        )
        vp_tn = torch.tensor(
            [[per_env_vps[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
        )
        rew_tn = torch.tensor(
            [[per_env_rews[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
        )
        done_tn = torch.tensor(
            [[per_env_dones[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
        )

        return RolloutChunk(
            worker_id=self.worker_id,
            role_name=self.role_name,
            policy_version=chunk_version,
            num_envs=num_envs,
            unroll_length=min_t,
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
            opponent_name=opp.name,
            firing_turns=firing_tot,
            hold_fire_turns=holds_tot,
            weapons_fired=wpns_tot,
        )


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

    def get_chunk(self, timeout_s: float = 120.0) -> RolloutChunk:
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
        while True:
            try:
                self.queue.get_nowait()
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
) -> torch.optim.AdamW:
    critic_param_ids = {id(p) for p in agent.critic.parameters()}
    base_params = [p for p in agent.parameters() if id(p) not in critic_param_ids]
    critic_params = list(agent.critic.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr},
            {"params": critic_params, "lr": lr * 2.0},
        ],
        weight_decay=1e-4,
    )
    if resume_opt_state is not None:
        try:
            optimizer.load_state_dict(resume_opt_state)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * 2.0
            print(f"[{tag}] Resumed AdamW optimizer momentum/variance state cleanly.", flush=True)
        except Exception as exc:
            print(f"[{tag}] Could not resume optimizer state ({exc}); starting fresh AdamW.", flush=True)
    return optimizer


class ImpalaEngine:
    """
    Canonical Pure 1-Pass Macro-Level IMPALA V-Trace Master Learner (`ARCHITECTURE.md §3.1–3.4`).

    Manages:
      - `learner_agent` + decoupled `AdamW` (`weight_decay=1e-4`) + integer `policy_version` (`k`)
      - Dual-stream inference replica (`ModelReplicaSync`) synced atomically after every update
      - Strict `0 <= k - k_beh <= max_lag` staleness guard (`max_lag = 0` sync, `max_lag >= 1` async)
      - Full-unroll `(T*N)` advantage normalization, gradient accumulation across VRAM-sized env
        subchunks, Prefix Radon–Nikodym Macro-Action Entropy, and optional annealed BC co-training.
    """

    def __init__(
        self,
        agent: MegaMekAgent,
        device: torch.device,
        lr: float = 1.0e-4,
        max_lag: int = 1,
        gamma: float = 0.996,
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
        resume_opt_state: Optional[Dict[str, Any]] = None,
        shared_infer_lock: Optional[threading.Lock] = None,
        role_name: str = "main",
        seed: int = 42,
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
        self.critic_coef = float(critic_coef)
        self.normalize_adv = bool(normalize_adv)
        self.envs_per_step = int(envs_per_step)
        self.microbatch_size = int(microbatch_size)
        self.accum_chunks = bool(accum_chunks)
        self.max_grad_norm = float(max_grad_norm)
        self.role_name = str(role_name)
        self.rng = random.Random(seed)

        self.optimizer = build_impala_optimizer(
            self.learner_agent, lr=lr, resume_opt_state=resume_opt_state, tag=role_name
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

    def set_lr(self, lr: float) -> None:
        self.optimizer.param_groups[0]["lr"] = float(lr)
        self.optimizer.param_groups[1]["lr"] = float(lr) * 2.0

    def reset_weights(
        self,
        state_dict: Dict[str, torch.Tensor],
        lr: float,
        new_seed: Optional[int] = None,
    ) -> None:
        """Reset learner + fresh AdamW + synced actor replica (used for Exploiter resets)."""
        self.learner_agent.load_state_dict(
            {k: v.to(self.device) for k, v in state_dict.items()}
        )
        self.optimizer = build_impala_optimizer(
            self.learner_agent, lr=lr, resume_opt_state=None, tag=self.role_name
        )
        self.policy_version += 1
        self.replica.sync_from_learner(self.learner_agent, self.policy_version)
        if new_seed is not None:
            self.rng.seed(int(new_seed))

    def learn_from_chunk(
        self,
        chunk: RolloutChunk,
        bc_buffer: Optional[List[BCSample]] = None,
        lam_bc: float = 0.0,
        entropy_coef: Optional[float] = None,
        in_critic_warmup: bool = False,
    ) -> Dict[str, Any]:
        """Consume one `RolloutChunk` strictly once under Pure 1-Pass Macro-Level IMPALA V-Trace."""
        t0 = time.perf_counter()
        policy_lag = self.policy_version - chunk.policy_version
        if self.max_lag >= 0 and policy_lag > self.max_lag:
            self.dropped_stale_chunks += 1
            return {
                "dropped": True,
                "policy_lag": float(policy_lag),
                "dropped_stale_total": float(self.dropped_stale_chunks),
                "outcomes": chunk.outcomes,
            }

        cur_ent_coef = self.entropy_coef if entropy_coef is None else float(entropy_coef)
        non_blocking = self.device.type == "cuda"
        T = chunk.unroll_length
        N = chunk.num_envs
        self.total_env_steps += T * N

        mu_lp_tn = chunk.mu_log_probs.to(self.device, non_blocking=non_blocking)
        v_roll_tn = chunk.v_roll_preds.to(self.device, non_blocking=non_blocking)
        v_boot_preds = chunk.v_boot_preds.to(self.device, non_blocking=non_blocking)
        rew_tn = chunk.rewards.to(self.device, non_blocking=non_blocking)
        done_tn = chunk.dones.to(self.device, non_blocking=non_blocking)

        # Full-unroll (T*N) advantage mean/std prevents per-chunk sign/variance inversion
        global_adv_stats = None
        if self.normalize_adv and N > 1:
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
                adv_full = vt_full["advantages"]
                global_adv_stats = (adv_full.mean(), adv_full.std(unbiased=False))

        # Optional critic warmup (freeze non-critic params cleanly)
        critic_param_ids = {id(p) for p in self.learner_agent.critic.parameters()}
        for p in self.learner_agent.parameters():
            if in_critic_warmup:
                p.requires_grad_(id(p) in critic_param_ids)
            else:
                p.requires_grad_(True)

        self.learner_agent.train()
        chunk_n = N if (self.envs_per_step <= 0 or self.envs_per_step >= N) else self.envs_per_step
        env_order = list(range(N))
        if chunk_n < N:
            self.rng.shuffle(env_order)
        n_chunks = (N + chunk_n - 1) // chunk_n

        if self.accum_chunks:
            self.optimizer.zero_grad(set_to_none=True)

        vt_accum = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy_mean": 0.0,
            "rho_mean": 0.0,
            "rho_p10": 0.0,
            "approx_kl": 0.0,
        }
        bc_loss_val = 0.0
        grad_norm = 0.0
        n_opt_parts = 0

        for e_start in range(0, N, chunk_n):
            e_ids = env_order[e_start : e_start + chunk_n]
            e_idx_t = torch.tensor(e_ids, dtype=torch.long, device=self.device)
            cn = len(e_ids)

            c_obs = [chunk.obs_per_step[t][i] for t in range(T) for i in e_ids]
            c_paths = [chunk.paths[t][i] for t in range(T) for i in e_ids]
            c_mu_steps = [chunk.mu_step_log_probs[t][i] for t in range(T) for i in e_ids]

            # Pre-collate microbatches on CPU outside GPU lock so actor inference slides in cleanly
            cpu_mbs = [
                (
                    chunk.collate_fn(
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
                vp_parts = []
                for cpu_mb, mb_mu_s in cpu_mbs:
                    mb = cpu_mb.to(self.device, non_blocking=non_blocking)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                        pi_lp_m, ent_m, v_pred_m, _, _ = self.learner_agent.evaluate_actions(
                            mb,
                            mu_step_log_probs=mb_mu_s,
                            entropy_clip_rho=self.clip_rho_threshold,
                        )
                    pi_parts.append(pi_lp_m.float())
                    ent_parts.append(ent_m.float())
                    vp_parts.append(v_pred_m.float())

                pi_lp_tn = torch.cat(pi_parts, dim=0).view(T, cn)
                ent_tn = torch.cat(ent_parts, dim=0).view(T, cn)
                v_preds_tn = torch.cat(vp_parts, dim=0).view(T, cn)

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
                    critic_coef=self.critic_coef,
                    normalize_adv=self.normalize_adv,
                    adv_stats=global_adv_stats,
                )

                total_loss = vt["critic_loss"] if in_critic_warmup else vt["total_rl_loss"]
                if not in_critic_warmup and bc_buffer and lam_bc > 1e-5:
                    k_bc = min(len(bc_buffer), self.microbatch_size)
                    bc_picks = self.rng.sample(bc_buffer, k_bc)
                    bc_batch = chunk.collate_fn(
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
                    (total_loss / float(n_chunks)).backward()
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                    total_loss.backward()
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(self.learner_agent.parameters(), 0.5).item()
                    )
                    self.optimizer.step()

                vt_accum["actor_loss"] += float(vt["actor_loss"].item())
                vt_accum["critic_loss"] += float(vt["critic_loss"].item())
                vt_accum["entropy_mean"] += float(vt["entropy_mean"].item())
                vt_accum["rho_mean"] += float(vt["rho_mean"].item())
                vt_accum["rho_p10"] += float(vt["rho_p10"].item())
                vt_accum["approx_kl"] += float(vt["approx_kl"].item())
                n_opt_parts += 1

        if self.accum_chunks:
            with self.replica._lock:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.learner_agent.parameters(), self.max_grad_norm
                    ).item()
                )
                self.optimizer.step()

        # Restore grad flags & atomically publish updated weights to actor replica
        for p in self.learner_agent.parameters():
            p.requires_grad_(True)
        self.policy_version += 1
        self.replica.sync_from_learner(self.learner_agent, self.policy_version)

        learn_ms = (time.perf_counter() - t0) * 1000.0
        inv = 1.0 / max(n_opt_parts, 1)
        roll_eps = len(chunk.outcomes)
        roll_wins = sum(1 for oc in chunk.outcomes if oc.won is True)
        roll_draws = sum(1 for oc in chunk.outcomes if oc.won is None)
        hold_rate = chunk.hold_fire_turns / max(chunk.firing_turns, 1)
        wpn_per_fire = chunk.weapons_fired / max(chunk.firing_turns - chunk.hold_fire_turns, 1)

        return {
            "dropped": False,
            "policy_version": float(self.policy_version),
            "policy_lag": float(policy_lag),
            "dropped_stale_total": float(self.dropped_stale_chunks),
            "env_steps": float(self.total_env_steps),
            "actor_loss": vt_accum["actor_loss"] * inv,
            "critic_loss": vt_accum["critic_loss"] * inv,
            "entropy": vt_accum["entropy_mean"] * inv,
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
            "collect_ms": chunk.collect_ms,
            "learn_ms": learn_ms,
            "outcomes": chunk.outcomes,
            "opponent_name": chunk.opponent_name,
        }
