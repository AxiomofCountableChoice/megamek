"""
Stage 0 Behavioral Cloning (BC) datasets, teacher-forcing training epochs,
and encoder-stage ablation utilities.

Supports both:
  1. High-throughput in-memory native Rust tactical heuristic bot trajectory generation
     (default for all training runs, supporting arbitrary 1v1..4v4+ lances).
  2. Offline MegaMek `.pt` trajectory files (`MegaMekBCDataset`) for legacy/external replays.
"""

from __future__ import annotations

import glob
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset
from torch_geometric.loader import DataLoader

from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch
from training.common import (
    compute_weight_norm,
    enforce_gpu_thermal_guard,
    save_checkpoint_atomic,
)


@dataclass
class BCSample:
    obs: Dict[str, Any]
    path: List[int]
    mc_return: float


def generate_rust_bot_bc_dataset(
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    num_samples: int,
    team_size: int = 1,
    team_sizes: Optional[Sequence[int]] = None,
    num_envs: int = 16,
    bot_temperature: float = 0.10,
    bot_profile: str = "princess",
    winners_only: bool = False,
    gamma: float = 0.99,
    bv_weight: float = 0.25,
    kill_weight: float = 0.0,
    seed: int = 100,
    max_rounds: int = 30,
    max_rounds_2sheet: Optional[int] = None,
    use_deployment: bool = False,
    force_mix: str = "uniform",
    skill_diversity: bool = False,
    stitch_prob: float = 0.0,
    asymmetric_prob: float = 0.0,
    freeform_bv_prob: float = 0.0,
    center_control_weight: float = 0.0,
) -> List[BCSample]:
    """
    Generate schema-exact `(obs, canonical_action_path, mc_return)` demonstrations
    directly from the native Rust tactical heuristic bot at thousands of steps/sec.
    """
    import rust_sim  # type: ignore

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
        team_sizes=list(team_sizes) if team_sizes else None,
        use_deployment=bool(use_deployment),
        force_mix=str(force_mix),
        skill_diversity=bool(skill_diversity),
        stitch_prob=float(stitch_prob),
        asymmetric_prob=float(asymmetric_prob),
        freeform_bv_prob=float(freeform_bv_prob),
        center_control_weight=float(center_control_weight),
        max_rounds_2sheet=None if max_rounds_2sheet is None else int(max_rounds_2sheet),
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(bv_weight, kill_weight, float(gamma))
    obs_list = vec.reset_all()

    ep_bufs: List[Dict[int, List[tuple[Dict[str, Any], List[int], float]]]] = [
        {0: [], 1: []} for _ in range(num_envs)
    ]
    dataset: List[BCSample] = []

    def _flush_player_traj(traj: List[tuple[Dict[str, Any], List[int], float]]) -> None:
        g = 0.0
        out = []
        for o, p, r in reversed(traj):
            g = r + gamma * g
            out.append(BCSample(obs=o, path=p, mc_return=g))
        out.reverse()
        dataset.extend(out)

    while len(dataset) < num_samples:
        players = vec.active_players()
        paths = vec.bot_action_paths(bot_temperature)
        next_obs, rews, dones, winners = vec.step_batch(paths)

        for i in range(num_envs):
            p = int(players[i])
            r0, r1 = float(rews[i, 0]), float(rews[i, 1])
            ep_bufs[i][p].append((obs_list[i], list(paths[i]), r0 if p == 0 else r1))
            opp = 1 - p
            if ep_bufs[i][opp]:
                last_o, last_p, last_r = ep_bufs[i][opp][-1]
                ep_bufs[i][opp][-1] = (last_o, last_p, last_r + (r0 if opp == 0 else r1))

            if bool(dones[i]):
                w_i = winners[i]
                for side in (0, 1):
                    if ep_bufs[i][side]:
                        if (not winners_only) or (w_i is not None and int(w_i) == side):
                            _flush_player_traj(ep_bufs[i][side])
                        ep_bufs[i][side] = []
        obs_list = next_obs

    return dataset[:num_samples]


def run_bc_epoch(
    agent: MegaMekAgent,
    samples: Sequence[BCSample],
    optimizer: Optional[torch.optim.Optimizer],
    batch_size: int,
    device: torch.device,
    critic_weight: float = 0.25,
    grad_clip: float = 1.0,
    rng: Optional[random.Random] = None,
    max_gpu_temp: int = 54,
) -> Dict[str, float]:
    """Run one pure teacher-forcing training (`optimizer != None`) or validation BC epoch."""
    is_train = optimizer is not None
    agent.train(is_train)

    indices = list(range(len(samples)))
    if is_train and rng is not None:
        rng.shuffle(indices)

    tot_ce = 0.0
    tot_critic = 0.0
    tot_correct1 = 0.0
    tot_correct3 = 0.0
    tot_steps = 0.0
    tot_graphs = 0
    t0 = time.perf_counter()

    ctx_mgr = torch.enable_grad() if is_train else torch.no_grad()
    use_amp = device.type == "cuda"
    step_idx = 0
    with ctx_mgr:
        for start in range(0, len(indices), batch_size):
            idx_chunk = indices[start : start + batch_size]
            if not idx_chunk:
                continue
            obs_chunk = [samples[i].obs for i in idx_chunk]
            path_chunk = [samples[i].path for i in idx_chunk]
            ret_chunk = torch.tensor(
                [samples[i].mc_return for i in idx_chunk], dtype=torch.float32, device=device
            )

            batch = collate_rust_obs_batch(obs_chunk, y_sequences=path_chunk, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                pi_lp, _ent, v_pred, corr1, steps, corr3 = agent.evaluate_actions(
                    batch, return_top3=True
                )

                valid_steps = steps.sum().clamp(min=1.0)
                ce_loss = -pi_lp.sum() / valid_steps
                critic_loss = ((v_pred.float() - ret_chunk) ** 2).mean()
                loss = ce_loss + critic_weight * critic_loss

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
                optimizer.step()
                step_idx += 1
                if max_gpu_temp > 0 and (step_idx % 20 == 0):
                    enforce_gpu_thermal_guard(max_core_temp_c=max_gpu_temp)

            n_g = len(idx_chunk)
            tot_ce += float(ce_loss.item()) * float(valid_steps.item())
            tot_critic += float(critic_loss.item()) * n_g
            tot_correct1 += float(corr1.sum().item())
            tot_correct3 += float(corr3.sum().item())
            tot_steps += float(valid_steps.item())
            tot_graphs += n_g

    dt = max(time.perf_counter() - t0, 1e-6)
    return {
        "ce_loss": tot_ce / max(tot_steps, 1.0),
        "critic_mse": tot_critic / max(tot_graphs, 1),
        "top1_acc": tot_correct1 / max(tot_steps, 1.0),
        "top3_acc": tot_correct3 / max(tot_steps, 1.0),
        "weight_norm": compute_weight_norm(agent),
        "graphs_per_sec": tot_graphs / dt,
        "sec": dt,
    }


def run_encoder_ablation(
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    device: torch.device,
    team_size: int = 1,
    team_sizes: Optional[Sequence[int]] = None,
    num_samples: int = 4000,
    epochs: int = 6,
    hidden_dim: int = 128,
    num_latent_queries: int = 32,
    num_heads: int = 4,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Empirically ablate `hgt_stages=(4,2)` vs `(2,2)` vs `(2,2,2)` on identical Stage-0 BC split."""
    print(f"Generating {num_samples} schema-exact Rust-bot BC samples...", flush=True)
    t0 = time.perf_counter()
    dataset = generate_rust_bot_bc_dataset(
        board_paths,
        mech_paths,
        num_samples=num_samples,
        team_size=team_size,
        team_sizes=team_sizes,
        seed=seed,
    )
    print(f"  Generated {len(dataset)} samples in {time.perf_counter() - t0:.2f}s.", flush=True)

    split = int(0.85 * len(dataset))
    train_set = dataset[:split]
    val_set = dataset[split:]

    configs = [(4, 2), (2, 2), (2, 2, 2)]
    results: Dict[str, Dict[str, float]] = {}

    for stages in configs:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        agent = MegaMekAgent(
            hidden_dim=hidden_dim,
            num_latent_queries=num_latent_queries,
            hgt_stages=stages,
            num_heads=num_heads,
        ).to(device)
        n_params = sum(p.numel() for p in agent.parameters())
        opt = torch.optim.AdamW(agent.parameters(), lr=1e-3, weight_decay=1e-4)

        best_val = None
        for ep in range(1, epochs + 1):
            tr = run_bc_epoch(agent, train_set, opt, batch_size, device, rng=rng)
            va = run_bc_epoch(agent, val_set, None, batch_size, device)
            if best_val is None or va["ce_loss"] < best_val["ce_loss"]:
                best_val = dict(va)
                best_val["train_graphs_per_sec"] = tr["graphs_per_sec"]
                best_val["params"] = float(n_params)
            if ep == epochs:
                print(
                    f"  hgt_stages={str(stages):9s} (params={n_params/1e6:.2f}M) | "
                    f"val_CE={best_val['ce_loss']:.4f} | val_Top1={best_val['top1_acc']:.2%} | "
                    f"val_Top3={best_val['top3_acc']:.2%} | val_MSE={best_val['critic_mse']:.4f} | "
                    f"train={tr['graphs_per_sec']:.0f} g/s",
                    flush=True,
                )
        results[str(stages)] = best_val  # type: ignore

    return results


class MegaMekBCDataset(IterableDataset):
    """Streams offline MegaMek `.pt` trajectory files with strictly zero-sum MC returns (no TP)."""

    def __init__(
        self,
        file_paths: Sequence[str],
        shuffle: bool = False,
        gamma: float = 0.99,
        beta_bv: float = 0.25,
        beta_kill: float = 0.0,
        beta_vp: float = 1.0,
    ):
        self.file_paths = list(file_paths)
        self.shuffle = shuffle
        self.gamma = gamma
        self.beta_bv = beta_bv
        self.beta_kill = beta_kill
        self.beta_vp = beta_vp

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            files_to_process = list(self.file_paths)
        else:
            per_worker = int(math.ceil(len(self.file_paths) / float(worker_info.num_workers)))
            wid = worker_info.id
            files_to_process = self.file_paths[wid * per_worker : (wid + 1) * per_worker]

        if self.shuffle:
            random.shuffle(files_to_process)

        for f in files_to_process:
            try:
                match_data = torch.load(f, weights_only=False, map_location="cpu")
                trajectories = match_data.get("trajectories", [])
                if not trajectories:
                    continue

                step_rewards_p0: List[float] = []
                step_players: List[int] = []
                prev_bv_p0 = prev_bv_p1 = None
                prev_alive_p0 = prev_alive_p1 = None
                prev_vp_p0 = 0.0
                total_initial_bv = 1.0

                for data in trajectories:
                    if hasattr(data, "raw_rewards") and data.raw_rewards is not None:
                        rr = data.raw_rewards[0]
                        bv1 = float(rr[0].item())
                        bv2 = float(rr[1].item())
                        alive_bv1 = float(rr[2].item())
                        alive_bv2 = float(rr[3].item())
                        init_bv1 = float(rr[4].item())
                        init_bv2 = float(rr[5].item())
                        vp1 = float(rr[6].item())
                        player_id = int(round(float(rr[8].item())))
                    else:
                        ctx = data.global_context[0]
                        player_id = int(round(float(ctx[3].item())))
                        bv1 = float(ctx[6].item())
                        bv2 = float(ctx[7].item())
                        alive_bv1, alive_bv2 = bv1, bv2
                        init_bv1 = init_bv2 = 0.0
                        vp1 = float(ctx[8].item())

                    if player_id == 0:
                        bv_p0, bv_p1 = bv1, bv2
                        alive_p0, alive_p1 = alive_bv1, alive_bv2
                        vp_p0 = vp1
                    else:
                        bv_p0, bv_p1 = bv2, bv1
                        alive_p0, alive_p1 = alive_bv2, alive_bv1
                        vp_p0 = -vp1

                    if prev_bv_p0 is None:
                        prev_bv_p0, prev_bv_p1 = bv_p0, bv_p1
                        prev_alive_p0, prev_alive_p1 = alive_p0, alive_p1
                        prev_vp_p0 = vp_p0
                        total_initial_bv = (
                            (init_bv1 + init_bv2)
                            if (init_bv1 + init_bv2) > 0.0
                            else max(bv_p0 + bv_p1, 1.0)
                        )

                    d_bv0 = bv_p0 - prev_bv_p0
                    d_bv1 = bv_p1 - prev_bv_p1
                    d_al0 = alive_p0 - prev_alive_p0  # type: ignore[operator]
                    d_al1 = alive_p1 - prev_alive_p1  # type: ignore[operator]
                    d_vp0 = vp_p0 - prev_vp_p0

                    r_p0 = (
                        self.beta_bv * 2.0 * (d_bv0 - d_bv1) / total_initial_bv
                        + self.beta_kill * 2.0 * (d_al0 - d_al1) / total_initial_bv
                        + self.beta_vp * d_vp0
                    )
                    step_rewards_p0.append(r_p0)
                    step_players.append(player_id)
                    prev_bv_p0, prev_bv_p1 = bv_p0, bv_p1
                    prev_alive_p0, prev_alive_p1 = alive_p0, alive_p1
                    prev_vp_p0 = vp_p0

                T = len(trajectories)
                g0 = g1 = 0.0
                returns_p0 = [0.0] * T
                returns_p1 = [0.0] * T
                for t in reversed(range(T)):
                    r_t_p0 = step_rewards_p0[t]
                    g0 = r_t_p0 + self.gamma * g0
                    g1 = (-r_t_p0) + self.gamma * g1
                    returns_p0[t] = g0
                    returns_p1[t] = g1

                for t in range(T):
                    g_t = returns_p0[t] if step_players[t] == 0 else returns_p1[t]
                    trajectories[t].y_value = torch.tensor([g_t], dtype=torch.float32)

                if self.shuffle:
                    random.shuffle(trajectories)

                for data in trajectories:
                    if hasattr(data, "y_sequence"):
                        data.y_len = torch.tensor([data.y_sequence.size(0)], dtype=torch.long)
                    else:
                        data.y_len = torch.tensor([0], dtype=torch.long)
                    if hasattr(data, "action_mask"):
                        delattr(data, "action_mask")
                    if (
                        "weapon" in data.node_types
                        and hasattr(data["weapon"], "x")
                        and data["weapon"].x.size(0) > 0
                    ):
                        data["weapon"].x[data["weapon"].x < -1000.0] = 0.0
                    yield data
            except Exception as e:
                print(f"[MegaMekBCDataset] Error loading {f}: {e}", flush=True)


def train_bc_from_megamek(
    agent: MegaMekAgent,
    dataset_dir: Path,
    checkpoint_path: Path,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 16,
    accumulation_steps: int = 8,
    lr: float = 3e-4,
    critic_weight: float = 0.5,
    seed: int = 42,
) -> Dict[str, float]:
    """Train Stage 0 BC from offline MegaMek `.pt` trajectories."""
    all_files = sorted(glob.glob(os.path.join(str(dataset_dir), "*.pt")))
    if not all_files:
        raise FileNotFoundError(f"No .pt trajectory files found in {dataset_dir}")

    rng = random.Random(seed)
    rng.shuffle(all_files)
    val_size = max(1, int(len(all_files) * 0.2)) if len(all_files) > 1 else 0
    val_files = all_files[:val_size]
    train_files = all_files[val_size:] if val_size < len(all_files) else all_files

    train_loader = DataLoader(MegaMekBCDataset(train_files, shuffle=True), batch_size=batch_size)
    val_loader = DataLoader(MegaMekBCDataset(val_files, shuffle=False), batch_size=batch_size) if val_files else None

    optimizer = torch.optim.AdamW(agent.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )

    best_val_ce = float("inf")
    last_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        agent.train()
        optimizer.zero_grad(set_to_none=True)
        tr_ce = tr_crit = tr_corr = tr_steps = 0.0
        n_b = 0
        for idx, batch in enumerate(train_loader):
            batch = batch.to(device)
            pi_lp, _ent, v_pred, corr, steps = agent.evaluate_actions(batch)
            mask = steps > 0
            if not mask.any():
                continue
            valid_steps = steps[mask].sum().clamp(min=1.0)
            loss_actor = -pi_lp[mask].sum() / valid_steps
            if hasattr(batch, "y_value") and batch.y_value is not None:
                loss_critic = F.mse_loss(v_pred[mask], batch.y_value[mask].view(-1))
            else:
                loss_critic = torch.tensor(0.0, device=device)

            loss = (loss_actor + critic_weight * loss_critic) / float(max(1, accumulation_steps))
            loss.backward()
            if (idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            tr_ce += float(loss_actor.item()) * float(valid_steps.item())
            tr_crit += float(loss_critic.item())
            tr_corr += float(corr.sum().item())
            tr_steps += float(valid_steps.item())
            n_b += 1

        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        va_ce = va_corr = va_steps = 0.0
        if val_loader is not None:
            agent.eval()
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    pi_lp, _ent, _vp, corr, steps = agent.evaluate_actions(batch)
                    mask = steps > 0
                    if not mask.any():
                        continue
                    va_ce += float((-pi_lp[mask]).sum().item())
                    va_corr += float(corr.sum().item())
                    va_steps += float(steps[mask].sum().item())

        tr_ce_avg = tr_ce / max(tr_steps, 1.0)
        va_ce_avg = va_ce / max(va_steps, 1.0) if va_steps > 0 else tr_ce_avg
        w_norm = compute_weight_norm(agent)
        last_metrics = {
            "epoch": float(ep),
            "train_ce": tr_ce_avg,
            "train_acc": tr_corr / max(tr_steps, 1.0),
            "train_critic_mse": tr_crit / max(n_b, 1),
            "val_ce": va_ce_avg,
            "val_acc": va_corr / max(va_steps, 1.0) if va_steps > 0 else 0.0,
            "weight_norm": w_norm,
        }
        print(
            f"  [MegaMek-BC ep {ep:2d}/{epochs}] tr_CE={tr_ce_avg:.4f} tr_Acc={last_metrics['train_acc']:.2%} | "
            f"val_CE={va_ce_avg:.4f} val_Acc={last_metrics['val_acc']:.2%} ||w||={w_norm:.1f}",
            flush=True,
        )
        latest_p = checkpoint_path.with_name(checkpoint_path.stem + "_latest" + checkpoint_path.suffix)
        save_checkpoint_atomic(latest_p, agent, optimizer, meta=last_metrics)
        if va_ce_avg <= best_val_ce:
            best_val_ce = va_ce_avg
            save_checkpoint_atomic(checkpoint_path, agent, optimizer, meta=last_metrics)

    return last_metrics
