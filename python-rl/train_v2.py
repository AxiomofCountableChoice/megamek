#!/usr/bin/env python3
"""
Unified Purely Model-Free v2 Trainer for BattleTech Classic (`rust_sim` + RTX 5090).

Implements the Crawl -> Walk -> Run pipeline specified in ARCHITECTURE.md §3–4:
  - Stage 0 (`--stage bc` / `--ablate-encoders`):
      Instant schema-exact Rust heuristic bot BC dataset generation (with Monte Carlo
      returns G_t for Critic warm-start), teacher-forcing pre-training, and encoder
      stage ablation (`hgt_stages=(4,2)` vs `(2,2)` vs `(2,2,2)`).
  - Stage 1 (`--stage stage1`):
      Stationary MDP validation against the fixed Rust tactical heuristic bot using
      Exact Macro-Level IMPALA V-Trace (`ARCHITECTURE.md` §3.1-3.4), Bootstrapped
      E=8 Critic Ensemble, annealed epistemic bonus, annealed BC co-training, and
      in-memory PSI resets.
  - Stage 2 (`--stage league`):
      Model-free Self-Play Elo League annealing lambda_BC -> 0 and BV/TP shaping -> 0
      against an Elo-tracked pool of frozen historical checkpoints + Rust bot anchor.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rust_sim  # type: ignore
from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


# ---------------------------------------------------------------------------
# Asset Discovery & Annealing Schedules
# ---------------------------------------------------------------------------


def default_training_assets(preset: str = "standard") -> Tuple[List[str], List[str]]:
    """Return clean v1 `16x17` IntroTech boards & iconic 3025 BattleMechs."""
    boards = [
        MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Grassland 3.board",
        MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Desert 2.board",
        MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 1.board",
        MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 2.board",
        MM_DATA_DIR / "boards" / "GrassLands" / "16x17 Grasslands Lakes.board",
    ]
    base = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
    if preset == "fast":
        mechs = [
            base / "Hunchback HBK-4G.mtf",
            base / "Centurion CN9-A.mtf",
            base / "Wolverine WVR-6R.mtf",
            base / "Shadow Hawk SHD-2H.mtf",
        ]
        boards = boards[:3]
    else:
        mechs = [
            base / "Hunchback HBK-4G.mtf",
            base / "Centurion CN9-A.mtf",
            base / "Wolverine WVR-6R.mtf",
            base / "Shadow Hawk SHD-2H.mtf",
            base / "Awesome AWS-8Q.mtf",
            base / "Catapult CPLT-C1.mtf",
            base / "Jenner JR7-D.mtf",
            base / "Warhammer WHM-6R.mtf",
        ]
    return [str(p) for p in boards], [str(p) for p in mechs]


def compute_annealed_weight(
    step: int,
    initial: float,
    final: float,
    warmup_steps: int,
    decay_steps: int,
    schedule: str = "cosine",
) -> float:
    if step < warmup_steps:
        return float(initial)
    if decay_steps <= 0:
        return float(final)
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(decay_steps)))
    if schedule == "linear":
        return float(initial + (final - initial) * progress)
    if schedule == "exponential":
        if initial <= 0.0:
            return float(final)
        ratio = max(final, 1e-6) / initial
        val = initial * (ratio ** progress)
        return float(final if progress >= 1.0 else val)
    # Cosine decay (default)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(final + (initial - final) * cosine)


# ---------------------------------------------------------------------------
# Exact Macro-Level IMPALA V-Trace (ARCHITECTURE.md §3.1–3.3)
# ---------------------------------------------------------------------------


def compute_macro_vtrace(
    pi_log_probs: torch.Tensor,
    mu_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    v_preds: torch.Tensor,
    v_var: torch.Tensor,
    v_boot_preds: torch.Tensor,
    v_boot_var: torch.Tensor,
    gamma: float = 0.99,
    clip_rho_threshold: float = 1.0,
    clip_c_threshold: float = 1.0,
    lam_epistemic: float = 0.1,
    bootstrap_prob: float = 0.63,
    entropy: Optional[torch.Tensor] = None,
    entropy_coef: float = 0.01,
    critic_coef: float = 0.5,
    normalize_adv: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Purely model-free Exact Macro-Level IMPALA V-Trace over a chunk of shape `(T, N)`:
      - `pi_log_probs`: `(T, N)` sum of current-policy log-probs over each turn's ActionTree path (grad)
      - `mu_log_probs`: `(T, N)` behavior-policy log-probs recorded at rollout time (no grad)
      - `rewards`:      `(T, N)` zero-sum policy-side rewards
      - `dones`:        `(T, N)` float `{0.0, 1.0}` episode-termination flags
      - `v_preds`:      `(T, N, E)` current critic ensemble predictions (grad)
      - `v_var`:        `(T, N)` posterior variance across the E heads (detached inside targets)
      - `v_boot_preds`: `(N, E)` critic ensemble predictions for state `g_T` (no grad)
      - `v_boot_var`:   `(N,)` posterior variance for state `g_T` (no grad)

    Strictly follows `ARCHITECTURE.md` §3.1–3.3:
      - Macro importance ratio `rho_t = exp(log pi(a_t|g_t) - log mu(a_t|g_t))`.
      - Per-head V-Trace targets `v_{t,e}` computed strictly WITHOUT epistemic bonus.
      - Epistemic bonus `lam_epistemic * sqrt(sigma^2(g_{t+1}) + eps)` enters ONLY Actor advantage.
      - Bootstrapped per-trajectory, per-head `Bernoulli(bootstrap_prob)` Critic MSE mask.
    """
    T, N, E = v_preds.shape
    device = v_preds.device

    discounts = gamma * (1.0 - dones.float())  # (T, N)

    with torch.no_grad():
        log_rhos = torch.clamp(pi_log_probs.detach() - mu_log_probs.detach(), -20.0, 20.0)
        rhos = torch.exp(log_rhos)
        rho_bar = torch.clamp(rhos, max=clip_rho_threshold)  # (T, N)
        c_bar = torch.clamp(rhos, max=clip_c_threshold)  # (T, N)

        v_det = v_preds.detach()  # (T, N, E)
        v_next_all = torch.cat([v_det[1:], v_boot_preds.detach().unsqueeze(0)], dim=0)  # (T, N, E)
        var_next_all = torch.cat([v_var.detach()[1:], v_boot_var.detach().unsqueeze(0)], dim=0)  # (T, N)

        # Backward per-head V-Trace recursion (strictly no epistemic bonus inside v_{t,e})
        deltas = rho_bar.unsqueeze(-1) * (
            rewards.unsqueeze(-1) + discounts.unsqueeze(-1) * v_next_all - v_det
        )  # (T, N, E)

        v_targets = torch.zeros_like(v_det)
        next_vs_minus_v = torch.zeros((N, E), device=device, dtype=v_det.dtype)
        for t in range(T - 1, -1, -1):
            disc_t = discounts[t].unsqueeze(-1)
            c_t = c_bar[t].unsqueeze(-1)
            vs_minus_v = deltas[t] + disc_t * c_t * next_vs_minus_v
            v_targets[t] = v_det[t] + vs_minus_v
            next_vs_minus_v = vs_minus_v

        # Mean V-Trace target at t+1 for Actor 1-step advantage
        v_bar_next = torch.cat(
            [v_targets[1:].mean(dim=-1), v_boot_preds.detach().mean(dim=-1).unsqueeze(0)],
            dim=0,
        )  # (T, N)
        v_bar_cur = v_det.mean(dim=-1)  # (T, N)

        epistemic_bonus = lam_epistemic * torch.sqrt(var_next_all.clamp(min=0.0) + 1e-6)
        advantages = rewards + discounts * (v_bar_next + epistemic_bonus) - v_bar_cur
        if normalize_adv and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)

        # Independent Bernoulli(p_boot) mask per (env_trajectory, head), broadcast across T
        boot_mask = (torch.rand((1, N, E), device=device) < bootstrap_prob).float()
        # Guarantee at least one active head per env so denominator is always well-conditioned
        zero_rows = boot_mask.sum(dim=-1, keepdim=True) == 0
        if zero_rows.any():
            boot_mask = boot_mask.masked_fill(zero_rows, 1.0)
        boot_mask = boot_mask.expand(T, N, E)

    # Actor Policy Gradient Loss (exact macro-level rho_bar)
    actor_loss = -(rho_bar * pi_log_probs * advantages).mean()

    # Bootstrapped Ensemble Critic MSE Loss
    critic_sq_err = (v_preds - v_targets) ** 2
    critic_loss = (critic_sq_err * boot_mask).sum() / boot_mask.sum().clamp(min=1.0)

    # Entropy Regularization
    if entropy is not None:
        entropy_mean = entropy.mean()
        entropy_loss = -entropy_coef * entropy_mean
    else:
        entropy_mean = torch.tensor(0.0, device=device)
        entropy_loss = torch.tensor(0.0, device=device)

    total_rl_loss = actor_loss + critic_coef * critic_loss + entropy_loss

    # Diagnostics (`VTrace/Rho_Mean`, `VTrace/Rho_P10`, epistemic std)
    rhos_flat = rhos.reshape(-1)
    rho_p10 = torch.quantile(rhos_flat, 0.10) if rhos_flat.numel() > 0 else torch.tensor(1.0, device=device)

    return {
        "total_rl_loss": total_rl_loss,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "entropy_loss": entropy_loss,
        "entropy_mean": entropy_mean,
        "rho_mean": rhos.mean(),
        "rho_p10": rho_p10,
        "v_targets": v_targets,
        "advantages": advantages,
        "epistemic_std": torch.sqrt(v_var.detach().clamp(min=0.0) + 1e-6).mean(),
    }


# ---------------------------------------------------------------------------
# Stage 0: Instant In-Memory Rust-Bot BC Dataset & Pre-Training / Ablation
# ---------------------------------------------------------------------------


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
    num_envs: int = 16,
    bot_temperature: float = 0.10,
    bot_profile: str = "princess",
    gamma: float = 0.99,
    seed: int = 100,
    max_rounds: int = 30,
) -> List[BCSample]:
    """
    Generate schema-exact `(obs, canonical_action_path, discounted_mc_return)` demonstrations
    directly from the native Rust tactical heuristic bot at thousands of steps/sec.
    """
    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
    )
    vec.set_bot_profile(bot_profile)
    obs_list = vec.reset_all()
    # Track per-env, per-player unfinished episode trajectories for exact Monte Carlo returns G_t
    ep_bufs: List[Dict[int, List[Tuple[Dict[str, Any], List[int], float]]]] = [
        {0: [], 1: []} for _ in range(num_envs)
    ]
    dataset: List[BCSample] = []

    def _flush_player_traj(traj: List[Tuple[Dict[str, Any], List[int], float]]):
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
        next_obs, rews, dones, _winners = vec.step_batch(paths)

        for i in range(num_envs):
            p = int(players[i])
            r0, r1 = float(rews[i, 0]), float(rews[i, 1])
            # Record action under active player's perspective, plus credit intervening reward to opponent
            ep_bufs[i][p].append((obs_list[i], list(paths[i]), r0 if p == 0 else r1))
            opp = 1 - p
            if ep_bufs[i][opp]:
                last_o, last_p, last_r = ep_bufs[i][opp][-1]
                ep_bufs[i][opp][-1] = (last_o, last_p, last_r + (r0 if opp == 0 else r1))

            if bool(dones[i]):
                for side in (0, 1):
                    if ep_bufs[i][side]:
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
    bootstrap_prob: float = 0.63,
    grad_clip: float = 1.0,
    rng: Optional[random.Random] = None,
) -> Dict[str, float]:
    """Run one training (`optimizer != None`) or validation (`optimizer == None`) BC epoch."""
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
                pi_lp, _ent, _v_mean, _v_var, v_preds, corr1, steps, corr3 = agent.evaluate_actions(
                    batch, return_top3=True
                )

                valid_steps = steps.sum().clamp(min=1.0)
                ce_loss = -pi_lp.sum() / valid_steps

                # Bootstrapped Critic MC warm-start
                target_v = ret_chunk.unsqueeze(-1).expand_as(v_preds)
                if is_train:
                    bmask = (torch.rand_like(v_preds) < bootstrap_prob).float()
                    critic_loss = (
                        (((v_preds.float() - target_v) ** 2) * bmask).sum()
                        / bmask.sum().clamp(min=1.0)
                    )
                else:
                    critic_loss = ((v_preds.float().mean(dim=-1) - ret_chunk) ** 2).mean()

                loss = ce_loss + critic_weight * critic_loss
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
                optimizer.step()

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
        "graphs_per_sec": tot_graphs / dt,
        "sec": dt,
    }


def save_checkpoint_atomic(
    path: Path,
    agent: MegaMekAgent,
    optimizer: Optional[torch.optim.Optimizer] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "schema_version": agent.schema_version,
        "feature_dims": dict(agent.encoder.feature_dims),
        "hidden_dim": agent.hidden_dim,
        "ensemble_size": agent.ensemble_size,
        "hgt_stages": agent.encoder.hgt_stages,
        "num_latent_queries": agent.encoder.num_latent_queries,
        "model_state_dict": agent.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def warm_start_expand_v20_to_v21(
    agent: MegaMekAgent, state_dict: Dict[str, torch.Tensor]
) -> Tuple[Dict[str, torch.Tensor], bool]:
    """
    Expand a Phase-3 `v2.0` checkpoint (`unit: 56, weapon: 12`) cleanly into a `v2.1` model
    (`unit: 66, weapon: 14`): preserves all ~8.2M HGT/Perceiver/Decoder/Critic parameters intact,
    copies the existing `[0:old_dim]` input projection & LayerNorm parameters, and zero-initializes
    the newly added `Linear` columns (with LayerNorm weight=1.0, bias=0.0 on new dims).
    """
    target_sd = agent.state_dict()
    adapted = dict(state_dict)
    expanded = False

    for nt in ("unit", "weapon"):
        ln_w_key = f"encoder.node_proj.{nt}.0.weight"
        ln_b_key = f"encoder.node_proj.{nt}.0.bias"
        lin_w_key = f"encoder.node_proj.{nt}.1.weight"
        if lin_w_key not in adapted or lin_w_key not in target_sd:
            continue
        src_w = adapted[lin_w_key]
        dst_w = target_sd[lin_w_key]
        if src_w.shape == dst_w.shape:
            continue
        old_in = src_w.size(1)
        new_in = dst_w.size(1)
        if src_w.size(0) != dst_w.size(0) or old_in > new_in:
            raise ValueError(
                f"Incompatible projection shape for {nt}: ckpt {tuple(src_w.shape)} vs model {tuple(dst_w.shape)}"
            )
        new_lin_w = torch.zeros_like(dst_w)
        new_lin_w[:, :old_in] = src_w
        adapted[lin_w_key] = new_lin_w

        if ln_w_key in adapted and ln_w_key in target_sd:
            new_ln_w = torch.ones_like(target_sd[ln_w_key])
            new_ln_w[:old_in] = adapted[ln_w_key]
            adapted[ln_w_key] = new_ln_w
        if ln_b_key in adapted and ln_b_key in target_sd:
            new_ln_b = torch.zeros_like(target_sd[ln_b_key])
            new_ln_b[:old_in] = adapted[ln_b_key]
            adapted[ln_b_key] = new_ln_b
        expanded = True

    return adapted, expanded


def load_checkpoint(
    path: Path, device: torch.device, allow_v20_expand: bool = True
) -> Tuple[MegaMekAgent, Dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    agent = MegaMekAgent(
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
        ensemble_size=int(ckpt.get("ensemble_size", 8)),
        num_latent_queries=int(ckpt.get("num_latent_queries", 32)),
        hgt_stages=tuple(ckpt.get("hgt_stages", (4, 2))),
        schema_version="2.1",
    ).to(device)
    sd = ckpt["model_state_dict"]
    if allow_v20_expand:
        sd, expanded = warm_start_expand_v20_to_v21(agent, sd)
        if expanded:
            print(
                f"[load_checkpoint] Expanded v2.0 checkpoint {path.name} -> v2.1 (unit:56->66, weapon:12->14)",
                flush=True,
            )
    agent.load_state_dict(sd)
    return agent, ckpt


# ---------------------------------------------------------------------------
# Evaluation Gauntlet vs. Rust Tactical Heuristic Bot + HTML Replay Export
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_vs_rust_bot(
    agent: MegaMekAgent,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    num_matches: int = 32,
    team_size: int = 1,
    device: torch.device = torch.device("cuda"),
    deterministic: bool = True,
    bot_temperature: float = 0.0,
    bot_profile: str = "princess",
    seed: int = 7777,
    max_rounds: int = 30,
) -> Dict[str, float]:
    """
    Evaluate `agent` against the fixed Rust tactical heuristic bot over `num_matches`
    full skirmishes (balanced 50/50 between P0 and P1 starting sides).
    """
    was_training = agent.training
    agent.eval()

    num_envs = min(num_matches, 64)
    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(0.0, 0.0)
    policy_sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(policy_sides, bot_temperature)

    wins = 0
    losses = 0
    draws = 0
    completed = 0
    total_steps = 0

    use_amp = device.type == "cuda"
    while completed < num_matches:
        batch = collate_rust_obs_batch(obs_list, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            paths, _lps, _vm, _vv, _vp = agent.act_batch(batch, deterministic=deterministic)
        obs_list, _rews, dones, winners = vec.step_batch_vs_bot(
            paths, policy_sides, bot_temperature
        )
        total_steps += num_envs
        for i in range(num_envs):
            if bool(dones[i]) and completed < num_matches:
                completed += 1
                w = winners[i]
                if w is None:
                    draws += 1
                elif int(w) == policy_sides[i]:
                    wins += 1
                else:
                    losses += 1

    agent.train(was_training)
    return {
        "matches": float(completed),
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "win_rate": wins / max(completed, 1),
        "score_rate": (wins + 0.5 * draws) / max(completed, 1),
        "eval_steps": float(total_steps),
    }


@torch.no_grad()
def export_policy_vs_bot_replay(
    agent: MegaMekAgent,
    board_path: str,
    team0_mtfs: Sequence[str],
    team1_mtfs: Sequence[str],
    out_html: Path,
    device: torch.device,
    seed: int = 2026,
    max_rounds: int = 20,
) -> Dict[str, Any]:
    """Play one full recorded match (P0 = trained v2 agent, P1 = Rust bot) & render HTML replay."""
    sys.path.insert(0, str(SCRIPT_DIR / "validations"))
    from render_game_state import generate_rust_replay_html

    was_training = agent.training
    agent.eval()
    env = rust_sim.BattleTechEnv(
        board_path,
        list(team0_mtfs),
        list(team1_mtfs),
        seed=seed,
        max_rounds=max_rounds,
        record_replay=True,
    )
    obs = env.obs()
    done = False
    steps = 0
    while not done and steps < 400:
        if int(obs["active_player"]) == 0:
            batch = collate_rust_obs_batch([obs], device=device)
            paths, _, _, _, _ = agent.act_batch(batch, deterministic=True)
            path = paths[0]
        else:
            path = env.bot_action_path(0.0)
        obs, _rew, done, info = env.step_action_path(path)
        steps += 1

    agent.train(was_training)
    replay_data = json.loads(env.export_replay_json())
    out_html.parent.mkdir(parents=True, exist_ok=True)
    generate_rust_replay_html(replay_data, out_html)
    return {
        "frames": len(replay_data["frames"]),
        "steps": steps,
        "winner": replay_data.get("winner"),
        "rounds": replay_data.get("rounds"),
        "html_path": str(out_html),
    }


# ---------------------------------------------------------------------------
# Stage 1: Purely Model-Free Macro-Level IMPALA V-Trace vs. Rust Bot
# ---------------------------------------------------------------------------


def train_stage1_vs_bot(
    agent: MegaMekAgent,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    device: torch.device,
    bc_buffer: Optional[List[BCSample]] = None,
    team_size: int = 1,
    num_envs: int = 32,
    unroll_length: int = 12,
    total_updates: int = 300,
    microbatch_size: int = 64,
    lr: float = 3e-4,
    gamma: float = 0.99,
    entropy_coef: float = 0.015,
    critic_coef: float = 0.5,
    lam_bc_init: float = 0.5,
    lam_bc_final: float = 0.0,
    bc_warmup_updates: int = 20,
    bc_decay_updates: int = 160,
    lam_epistemic_init: float = 0.15,
    lam_epistemic_final: float = 0.0,
    bv_weight: float = 1.0,
    tp_weight: float = 0.05,
    psi_prob: float = 0.25,
    bot_temperature: float = 0.0,
    bot_profile: str = "princess",
    eval_every: int = 50,
    eval_matches: int = 32,
    critic_warmup_updates: int = 0,
    vtrace_epochs: int = 1,
    rollout_temperature: float = 1.0,
    normalize_adv: bool = False,
    envs_per_step: int = 0,
    checkpoint_path: Optional[Path] = None,
    log_dir: Optional[Path] = None,
    seed: int = 42,
    max_rounds: int = 30,
) -> Dict[str, Any]:
    """
    Stage 1 Stationary-MDP training against the fixed Rust tactical heuristic bot using
    zero-staleness in-memory Macro-Level IMPALA V-Trace + annealed BC + in-memory PSI.
    """
    rng = random.Random(seed)
    critic_param_ids = {id(p) for p in agent.ensembles.parameters()}
    base_params = [p for p in agent.parameters() if id(p) not in critic_param_ids]
    critic_params = list(agent.ensembles.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr},
            {"params": critic_params, "lr": lr * 2.0},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_updates), eta_min=lr * 0.2
    )
    writer = SummaryWriter(log_dir=str(log_dir)) if (log_dir and SummaryWriter) else None

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(bv_weight, tp_weight)
    vec.set_psi(psi_prob, max_pool=64)

    policy_sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(policy_sides, bot_temperature)

    best_win_rate = -1.0
    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()
    total_env_steps = 0

    use_amp = device.type == "cuda"
    for upd in range(1, total_updates + 1):
        # 1. Collect fresh unroll of length T across N parallel envs on GPU
        agent.eval()
        traj_obs: List[List[Dict[str, Any]]] = []
        traj_paths: List[List[List[int]]] = []
        traj_mu_lps: List[torch.Tensor] = []
        traj_rewards: List[torch.Tensor] = []
        traj_dones: List[torch.Tensor] = []

        roll_wins = 0
        roll_eps = 0

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for _t in range(unroll_length):
                batch_t = collate_rust_obs_batch(obs_list, device=device)
                paths, mu_lps, _vm, _vv, _vp = agent.act_batch(
                    batch_t, deterministic=False, temperature=rollout_temperature
                )
                next_obs, rews_np, dones_np, winners = vec.step_batch_vs_bot(
                    paths, policy_sides, bot_temperature
                )

                traj_obs.append(obs_list)
                traj_paths.append(paths)
                traj_mu_lps.append(mu_lps.detach().float())
                traj_rewards.append(torch.from_numpy(rews_np).to(device=device, dtype=torch.float32))
                traj_dones.append(torch.from_numpy(dones_np).to(device=device, dtype=torch.float32))

                for i in range(num_envs):
                    if bool(dones_np[i]):
                        roll_eps += 1
                        if winners[i] is not None and int(winners[i]) == policy_sides[i]:
                            roll_wins += 1

                obs_list = next_obs
                total_env_steps += num_envs

            # Bootstrap value at g_T
            boot_batch = collate_rust_obs_batch(obs_list, device=device)
            z_boot, _mem_boot, _xd_boot = agent.encoder(boot_batch)
            _bm, v_boot_var, v_boot_preds = agent.compute_values(z_boot, return_all=True)
            v_boot_var = v_boot_var.squeeze(-1).float()
            v_boot_preds = v_boot_preds.float()

        # 2. Evaluate all T * N transitions with grad (chunked into microbatches to stay sleek on VRAM)
        agent.train()
        in_critic_warmup = upd <= critic_warmup_updates
        for p in agent.encoder.parameters():
            p.requires_grad_(not in_critic_warmup)
        for p in agent.actor_pointer.parameters():
            p.requires_grad_(not in_critic_warmup)

        rl_step = max(0, upd - 1 - critic_warmup_updates)
        lam_bc = compute_annealed_weight(
            rl_step, lam_bc_init, lam_bc_final, bc_warmup_updates, bc_decay_updates, "cosine"
        )
        lam_ep = compute_annealed_weight(
            rl_step,
            lam_epistemic_init,
            lam_epistemic_final,
            0,
            max(1, total_updates - critic_warmup_updates),
            "linear",
        )

        mu_lp_tn = torch.stack(traj_mu_lps, dim=0)
        rew_tn = torch.stack(traj_rewards, dim=0)
        done_tn = torch.stack(traj_dones, dim=0)

        n_passes = 1 if in_critic_warmup else max(1, vtrace_epochs)
        chunk_n = num_envs if (envs_per_step <= 0 or envs_per_step >= num_envs) else envs_per_step
        bc_loss_val = 0.0
        grad_norm = 0.0
        vt_accum: Dict[str, float] = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy_mean": 0.0,
            "rho_mean": 0.0,
            "rho_p10": 0.0,
            "epistemic_std": 0.0,
        }
        n_opt_steps = 0

        for _pass in range(n_passes):
            env_order = list(range(num_envs))
            if chunk_n < num_envs:
                rng.shuffle(env_order)

            for e_start in range(0, num_envs, chunk_n):
                e_ids = env_order[e_start : e_start + chunk_n]
                cn = len(e_ids)
                e_idx_t = torch.tensor(e_ids, dtype=torch.long, device=device)

                c_obs = [traj_obs[t][i] for t in range(unroll_length) for i in e_ids]
                c_paths = [traj_paths[t][i] for t in range(unroll_length) for i in e_ids]
                c_items = len(c_obs)

                pi_lp_parts = []
                ent_parts = []
                v_var_parts = []
                v_pred_parts = []

                for s in range(0, c_items, microbatch_size):
                    mb = collate_rust_obs_batch(
                        c_obs[s : s + microbatch_size],
                        y_sequences=c_paths[s : s + microbatch_size],
                        device=device,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        pi_lp_m, ent_m, _vm_m, v_var_m, v_preds_m, _c_m, _st_m = (
                            agent.evaluate_actions(mb)
                        )
                    pi_lp_parts.append(pi_lp_m.float())
                    ent_parts.append(ent_m.float())
                    v_var_parts.append(v_var_m.float())
                    v_pred_parts.append(v_preds_m.float())

                pi_lp_tn = torch.cat(pi_lp_parts, dim=0).view(unroll_length, cn)
                ent_tn = torch.cat(ent_parts, dim=0).view(unroll_length, cn)
                v_var_tn = torch.cat(v_var_parts, dim=0).view(unroll_length, cn)
                v_preds_tn = torch.cat(v_pred_parts, dim=0).view(
                    unroll_length, cn, agent.ensemble_size
                )

                vt = compute_macro_vtrace(
                    pi_log_probs=pi_lp_tn,
                    mu_log_probs=mu_lp_tn[:, e_idx_t],
                    rewards=rew_tn[:, e_idx_t],
                    dones=done_tn[:, e_idx_t],
                    v_preds=v_preds_tn,
                    v_var=v_var_tn,
                    v_boot_preds=v_boot_preds[e_idx_t],
                    v_boot_var=v_boot_var[e_idx_t],
                    gamma=gamma,
                    lam_epistemic=lam_ep,
                    entropy=ent_tn,
                    entropy_coef=entropy_coef,
                    critic_coef=critic_coef,
                    normalize_adv=normalize_adv,
                )

                total_loss = vt["critic_loss"] if in_critic_warmup else vt["total_rl_loss"]
                # Annealed BC co-training (skipped completely once lambda_bc <= 1e-5 per ARCHITECTURE.md §3.4)
                if not in_critic_warmup and bc_buffer and lam_bc > 1e-5:
                    k_bc = min(len(bc_buffer), microbatch_size)
                    bc_picks = rng.sample(bc_buffer, k_bc)
                    bc_batch = collate_rust_obs_batch(
                        [x.obs for x in bc_picks],
                        y_sequences=[x.path for x in bc_picks],
                        device=device,
                    )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        bc_lp, _, _, _, _, _, bc_steps = agent.evaluate_actions(bc_batch)
                    bc_loss = -bc_lp.float().sum() / bc_steps.float().sum().clamp(min=1.0)
                    total_loss = total_loss + lam_bc * bc_loss
                    bc_loss_val = float(bc_loss.item())

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5).item())
                optimizer.step()

                vt_accum["actor_loss"] += float(vt["actor_loss"].item())
                vt_accum["critic_loss"] += float(vt["critic_loss"].item())
                vt_accum["entropy_mean"] += float(vt["entropy_mean"].item())
                vt_accum["rho_mean"] += float(vt["rho_mean"].item())
                vt_accum["rho_p10"] += float(vt["rho_p10"].item())
                vt_accum["epistemic_std"] += float(vt["epistemic_std"].item())
                n_opt_steps += 1
        if not in_critic_warmup:
            scheduler.step()

        # Logging & periodic clean evaluation
        elapsed = max(time.perf_counter() - t_start, 1e-6)
        sps = total_env_steps / elapsed
        inv_steps = 1.0 / max(n_opt_steps, 1)
        metrics = {
            "update": float(upd),
            "env_steps": float(total_env_steps),
            "sps": sps,
            "actor_loss": vt_accum["actor_loss"] * inv_steps,
            "critic_loss": vt_accum["critic_loss"] * inv_steps,
            "bc_loss": bc_loss_val,
            "lam_bc": lam_bc,
            "entropy": vt_accum["entropy_mean"] * inv_steps,
            "rho_mean": vt_accum["rho_mean"] * inv_steps,
            "rho_p10": vt_accum["rho_p10"] * inv_steps,
            "epistemic_std": vt_accum["epistemic_std"] * inv_steps,
            "roll_win_rate": roll_wins / max(roll_eps, 1),
            "grad_norm": grad_norm,
        }

        if writer is not None:
            writer.add_scalar("VTrace/Rho_Mean", metrics["rho_mean"], upd)
            writer.add_scalar("VTrace/Rho_P10", metrics["rho_p10"], upd)
            writer.add_scalar("Loss/Actor", metrics["actor_loss"], upd)
            writer.add_scalar("Loss/Critic", metrics["critic_loss"], upd)
            writer.add_scalar("Loss/BC", metrics["bc_loss"], upd)
            writer.add_scalar("Policy/Entropy", metrics["entropy"], upd)
            writer.add_scalar("Critic/EpistemicStd", metrics["epistemic_std"], upd)
            writer.add_scalar("Perf/EnvStepsPerSec", metrics["sps"], upd)

        if upd == 1 or upd % max(1, eval_every // 2) == 0 or upd == total_updates:
            print(
                f"[Stage1 upd {upd:4d}/{total_updates}] steps={total_env_steps:7d} ({sps:6.0f} sps) | "
                f"L_act={metrics['actor_loss']:+.3f} L_crit={metrics['critic_loss']:.3f} "
                f"L_bc={bc_loss_val:.3f}(w={lam_bc:.2f}) | H={metrics['entropy']:.2f} "
                f"rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f}) "
                f"ep_std={metrics['epistemic_std']:.3f} | rollWR={metrics['roll_win_rate']:.2%}"
            )

        if upd % eval_every == 0 or upd == total_updates:
            ev = evaluate_vs_rust_bot(
                agent,
                board_paths,
                mech_paths,
                num_matches=eval_matches,
                team_size=team_size,
                device=device,
                deterministic=True,
                bot_temperature=bot_temperature,
                bot_profile=bot_profile,
                seed=9000,
                max_rounds=max_rounds,
            )
            metrics["eval_win_rate"] = ev["win_rate"]
            metrics["eval_score_rate"] = ev["score_rate"]
            if writer is not None:
                writer.add_scalar("Eval/WinRate_vs_Bot", ev["win_rate"], upd)
                writer.add_scalar("Eval/ScoreRate_vs_Bot", ev["score_rate"], upd)
            print(
                f"  >>> EVAL vs Rust Bot ({int(ev['matches'])} matches): "
                f"W={int(ev['wins'])} L={int(ev['losses'])} D={int(ev['draws'])} | "
                f"WinRate={ev['win_rate']:.1%} (Score={ev['score_rate']:.1%})"
            )
            if checkpoint_path is not None and ev["win_rate"] >= best_win_rate:
                best_win_rate = ev["win_rate"]
                save_checkpoint_atomic(checkpoint_path, agent, optimizer, meta=metrics)

        history.append(metrics)

    # Ensure all params have grad re-enabled cleanly upon exit
    for p in agent.parameters():
        p.requires_grad_(True)

    if writer is not None:
        writer.close()

    return {
        "best_win_rate": best_win_rate,
        "final_metrics": history[-1] if history else {},
        "history": history,
    }


# ---------------------------------------------------------------------------
# Stage 2: Model-Free Self-Play Elo League (Shaping Annealed -> 0)
# ---------------------------------------------------------------------------


@dataclass
class LeagueMember:
    name: str
    elo: float = 1200.0
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    is_rust_bot: bool = False
    bot_profile: str = "princess"
    games: int = 0


class EloLeague:
    """Elo-tracked Self-Play League maintaining frozen historical checkpoints + Rust bot anchors."""

    def __init__(
        self,
        k_factor: float = 24.0,
        bot_profile: str = "princess",
        include_legacy_anchor: bool = False,
        max_snapshots: int = 8,
    ):
        self.k_factor = k_factor
        self.max_snapshots = max(2, max_snapshots)
        self.main_elo: float = 1200.0
        self.members: List[LeagueMember] = [
            LeagueMember(
                name=f"rust_{bot_profile}_bot",
                elo=1200.0,
                is_rust_bot=True,
                bot_profile=bot_profile,
            )
        ]
        if include_legacy_anchor and bot_profile != "legacy":
            self.members.append(
                LeagueMember(
                    name="rust_legacy_bot",
                    elo=1170.0,
                    is_rust_bot=True,
                    bot_profile="legacy",
                )
            )

    def add_snapshot(self, name: str, agent: MegaMekAgent) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
        self.members.append(LeagueMember(name=name, elo=self.main_elo, state_dict=sd))
        # Prune oldest non-anchor snapshot beyond max_snapshots to bound RAM
        snaps = [i for i, m in enumerate(self.members) if not m.is_rust_bot]
        while len(snaps) > self.max_snapshots:
            drop_i = snaps.pop(0)
            self.members.pop(drop_i)
            snaps = [i for i, m in enumerate(self.members) if not m.is_rust_bot]

    def sample_opponent(self, rng: random.Random, anchor_prob: float = 0.0) -> LeagueMember:
        anchors = [m for m in self.members if m.is_rust_bot]
        snaps = [m for m in self.members if not m.is_rust_bot]
        pool = self.members
        if anchor_prob > 0.0 and anchors and snaps:
            pool = anchors if rng.random() < anchor_prob else snaps

        # Prioritized Fictitious Self-Play (PFSP): weight harder / closer-skill opponents higher
        weights = []
        for m in pool:
            win_prob = 1.0 / (1.0 + 10.0 ** ((m.elo - self.main_elo) / 400.0))
            w = max(0.1, (1.0 - win_prob) ** 1.5 + 0.15)
            weights.append(w)
        return rng.choices(pool, weights=weights, k=1)[0]

    def record_result(self, opp: LeagueMember, main_score: float) -> None:
        expected = 1.0 / (1.0 + 10.0 ** ((opp.elo - self.main_elo) / 400.0))
        delta = self.k_factor * (main_score - expected)
        self.main_elo += delta
        if not opp.is_rust_bot:
            opp.elo -= delta
        opp.games += 1


def train_stage2_league(
    agent: MegaMekAgent,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    device: torch.device,
    team_size: int = 1,
    num_envs: int = 16,
    unroll_length: int = 12,
    total_updates: int = 200,
    microbatch_size: int = 64,
    envs_per_step: int = 0,
    lr: float = 1.0e-4,
    gamma: float = 0.99,
    entropy_coef: float = 0.001,
    critic_coef: float = 1.0,
    lam_epistemic_init: float = 0.05,
    lam_epistemic_final: float = 0.0,
    bv_weight_init: float = 0.5,
    bv_weight_final: float = 0.0,
    tp_weight_init: float = 0.025,
    tp_weight_final: float = 0.0,
    psi_prob: float = 0.20,
    bot_profile: str = "princess",
    include_legacy_anchor: bool = True,
    anchor_prob: float = 0.45,
    opponent_switch_every: int = 6,
    snapshot_every: int = 30,
    critic_warmup_updates: int = 0,
    normalize_adv: bool = True,
    eval_every: int = 0,
    eval_matches: int = 48,
    checkpoint_path: Optional[Path] = None,
    seed: int = 2026,
    max_rounds: int = 30,
) -> Dict[str, Any]:
    """
    Stage 2 Model-Free Self-Play Elo League (accelerated with `bfloat16` AMP, 2× Critic LR,
    env-chunked Exact Macro-Level IMPALA V-Trace, and exact per-env bootstrap freezing):
      - Anneals dense BV/TP shaping linearly from `(bv_weight_init, tp_weight_init)` to
        `(bv_weight_final, tp_weight_final)` (optimizing true win/loss probability).
      - Trains purely via Macro-Level IMPALA V-Trace (`lambda_BC = 0.0`) against a PFSP-sampled
        pool of frozen historical checkpoints + native Rust Princess/Legacy tactical bot anchors.
      - Freezes each env trajectory the exact instant its `unroll_length`-th main action finishes
        any intervening opponent turns (preventing post-unroll reward leakage & stale bootstraps).
    """
    rng = random.Random(seed)
    critic_param_ids = {id(p) for p in agent.ensembles.parameters()}
    base_params = [p for p in agent.parameters() if id(p) not in critic_param_ids]
    critic_params = list(agent.ensembles.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": lr},
            {"params": critic_params, "lr": lr * 2.0},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_updates), eta_min=lr * 0.2
    )
    league = EloLeague(
        bot_profile=bot_profile,
        include_legacy_anchor=include_legacy_anchor,
    )
    league.add_snapshot("init_snapshot", agent)

    opp_agent = copy.deepcopy(agent).to(device)
    opp_agent.eval()

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
    )
    vec.set_bot_profile(bot_profile)
    vec.set_psi(psi_prob, max_pool=64)
    obs_list = vec.reset_all()
    main_sides = [i % 2 for i in range(num_envs)]

    active_opp = league.sample_opponent(rng, anchor_prob=anchor_prob)
    if active_opp.state_dict is not None:
        opp_agent.load_state_dict({k: v.to(device) for k, v in active_opp.state_dict.items()})

    use_amp = device.type == "cuda"
    best_win_rate = -1.0
    total_env_steps = 0
    t_start = time.perf_counter()
    history: List[Dict[str, float]] = []

    for upd in range(1, total_updates + 1):
        # Anneal dense BV/TP shaping -> final across Stage 2
        decay_u = max(1, int(total_updates * 0.65))
        bv_w = compute_annealed_weight(upd - 1, bv_weight_init, bv_weight_final, 0, decay_u, "linear")
        tp_w = compute_annealed_weight(upd - 1, tp_weight_init, tp_weight_final, 0, decay_u, "linear")
        vec.set_shaping_weights(bv_w, tp_w)

        if upd > 1 and (upd - 1) % max(1, opponent_switch_every) == 0:
            active_opp = league.sample_opponent(rng, anchor_prob=anchor_prob)
            if active_opp.state_dict is not None:
                opp_agent.load_state_dict({k: v.to(device) for k, v in active_opp.state_dict.items()})

        # Step parallel self-play envs collecting exactly `unroll_length` main-player turns per env
        agent.eval()
        per_env_obs: List[List[Dict[str, Any]]] = [[] for _ in range(num_envs)]
        per_env_paths: List[List[List[int]]] = [[] for _ in range(num_envs)]
        per_env_lps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_rews: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_dones: List[List[float]] = [[] for _ in range(num_envs)]
        boot_obs: List[Optional[Dict[str, Any]]] = [None for _ in range(num_envs)]
        frozen: List[bool] = [False for _ in range(num_envs)]

        roll_wins = 0
        roll_eps = 0

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            guard = 0
            max_guard = unroll_length * (4 + 2 * team_size) + 8
            while not all(frozen) and guard < max_guard:
                guard += 1
                players = vec.active_players()

                # Freeze any env that has collected `unroll_length` main actions and returned to main's turn
                for i in range(num_envs):
                    if not frozen[i] and len(per_env_obs[i]) == unroll_length and int(players[i]) == main_sides[i]:
                        boot_obs[i] = obs_list[i]
                        frozen[i] = True
                if all(frozen):
                    break

                main_idx = [i for i in range(num_envs) if not frozen[i] and int(players[i]) == main_sides[i]]
                opp_idx = [i for i in range(num_envs) if not frozen[i] and int(players[i]) != main_sides[i]]
                frozen_idx = [i for i in range(num_envs) if frozen[i]]

                chosen_paths: List[Optional[List[int]]] = [None] * num_envs
                chosen_lps: Dict[int, float] = {}

                if main_idx:
                    b_main = collate_rust_obs_batch([obs_list[i] for i in main_idx], device=device)
                    p_m, lp_m, _, _, _ = agent.act_batch(b_main, deterministic=False)
                    for k, ei in enumerate(main_idx):
                        chosen_paths[ei] = p_m[k]
                        chosen_lps[ei] = float(lp_m[k].item())

                if opp_idx:
                    if active_opp.is_rust_bot:
                        bot_all = vec.bot_action_paths(0.02, active_opp.bot_profile)
                        for ei in opp_idx:
                            chosen_paths[ei] = bot_all[ei]
                    else:
                        b_opp = collate_rust_obs_batch([obs_list[i] for i in opp_idx], device=device)
                        p_o, _, _, _, _ = opp_agent.act_batch(b_opp, deterministic=False)
                        for k, ei in enumerate(opp_idx):
                            chosen_paths[ei] = p_o[k]

                if frozen_idx:
                    # Cheap random placeholder for already-frozen envs while stragglers finish 1-2 ticks
                    rand_all = vec.sample_random_paths()
                    for ei in frozen_idx:
                        chosen_paths[ei] = rand_all[ei]

                next_obs, rews_np, dones_np, winners = vec.step_batch(chosen_paths)  # type: ignore

                for i in range(num_envs):
                    if frozen[i]:
                        continue
                    ms = main_sides[i]
                    r_main = float(rews_np[i, ms])
                    is_done = bool(dones_np[i])
                    if int(players[i]) == ms:
                        per_env_obs[i].append(obs_list[i])
                        per_env_paths[i].append(chosen_paths[i])  # type: ignore
                        per_env_lps[i].append(chosen_lps[i])
                        per_env_rews[i].append(r_main)
                        per_env_dones[i].append(1.0 if is_done else 0.0)
                        total_env_steps += 1
                        if len(per_env_obs[i]) == unroll_length and is_done:
                            boot_obs[i] = next_obs[i]
                            frozen[i] = True
                    else:
                        # Credit intervening opponent reward ONLY to an active (non-terminated) main turn
                        if per_env_rews[i] and per_env_dones[i][-1] == 0.0:
                            per_env_rews[i][-1] += r_main
                            if is_done:
                                per_env_dones[i][-1] = 1.0
                                if len(per_env_obs[i]) == unroll_length:
                                    boot_obs[i] = next_obs[i]
                                    frozen[i] = True

                    if is_done:
                        w = winners[i]
                        score = 0.5 if w is None else (1.0 if int(w) == ms else 0.0)
                        league.record_result(active_opp, score)
                        roll_eps += 1
                        if w is not None and int(w) == ms:
                            roll_wins += 1

                obs_list = next_obs

            # Fallback bootstrap for any env that hit `max_guard` without freezing
            min_t = min(len(x) for x in per_env_obs)
            if min_t == 0:
                continue
            final_boot_obs = [boot_obs[i] if boot_obs[i] is not None else obs_list[i] for i in range(num_envs)]
            boot_b = collate_rust_obs_batch(final_boot_obs, device=device)
            zb, _, _ = agent.encoder(boot_b)
            _, v_boot_var, v_boot_preds = agent.compute_values(zb, return_all=True)
            v_boot_var = v_boot_var.squeeze(-1).float()
            v_boot_preds = v_boot_preds.float()

        # Learner phase: exact env-chunked Macro-Level IMPALA V-Trace in bfloat16 AMP
        agent.train()
        in_critic_warmup = upd <= critic_warmup_updates
        for p in agent.encoder.parameters():
            p.requires_grad_(not in_critic_warmup)
        for p in agent.actor_pointer.parameters():
            p.requires_grad_(not in_critic_warmup)

        lam_ep = compute_annealed_weight(
            max(0, upd - 1 - critic_warmup_updates),
            lam_epistemic_init,
            lam_epistemic_final,
            0,
            max(1, total_updates - critic_warmup_updates),
            "linear",
        )

        mu_all = torch.tensor(
            [[per_env_lps[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
            device=device,
        )
        rew_all = torch.tensor(
            [[per_env_rews[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
            device=device,
        )
        done_all = torch.tensor(
            [[per_env_dones[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
            device=device,
        )

        chunk_n = num_envs if (envs_per_step <= 0 or envs_per_step >= num_envs) else envs_per_step
        env_order = list(range(num_envs))
        if chunk_n < num_envs:
            rng.shuffle(env_order)

        vt_accum = {"actor": 0.0, "critic": 0.0, "ent": 0.0, "rho": 0.0, "rho_p10": 0.0, "ep": 0.0}
        n_opt = 0
        for e_start in range(0, num_envs, chunk_n):
            e_ids = env_order[e_start : e_start + chunk_n]
            cn = len(e_ids)
            e_idx_t = torch.tensor(e_ids, dtype=torch.long, device=device)

            c_obs = [per_env_obs[i][t] for t in range(min_t) for i in e_ids]
            c_paths = [per_env_paths[i][t] for t in range(min_t) for i in e_ids]

            pi_parts, ent_parts, var_parts, vp_parts = [], [], [], []
            for s in range(0, len(c_obs), microbatch_size):
                mb = collate_rust_obs_batch(
                    c_obs[s : s + microbatch_size],
                    y_sequences=c_paths[s : s + microbatch_size],
                    device=device,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    plp, ent, _, vv, vp, _, _ = agent.evaluate_actions(mb)
                pi_parts.append(plp.float())
                ent_parts.append(ent.float())
                var_parts.append(vv.float())
                vp_parts.append(vp.float())

            pi_tn = torch.cat(pi_parts, dim=0).view(min_t, cn)
            ent_tn = torch.cat(ent_parts, dim=0).view(min_t, cn)
            var_tn = torch.cat(var_parts, dim=0).view(min_t, cn)
            vp_tn = torch.cat(vp_parts, dim=0).view(min_t, cn, agent.ensemble_size)

            vt = compute_macro_vtrace(
                pi_log_probs=pi_tn,
                mu_log_probs=mu_all[:, e_idx_t],
                rewards=rew_all[:, e_idx_t],
                dones=done_all[:, e_idx_t],
                v_preds=vp_tn,
                v_var=var_tn,
                v_boot_preds=v_boot_preds[e_idx_t],
                v_boot_var=v_boot_var[e_idx_t],
                gamma=gamma,
                lam_epistemic=lam_ep,
                entropy=ent_tn,
                entropy_coef=entropy_coef,
                critic_coef=critic_coef,
                normalize_adv=normalize_adv,
            )

            loss = vt["critic_loss"] if in_critic_warmup else vt["total_rl_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
            optimizer.step()

            vt_accum["actor"] += float(vt["actor_loss"].item())
            vt_accum["critic"] += float(vt["critic_loss"].item())
            vt_accum["ent"] += float(vt["entropy_mean"].item())
            vt_accum["rho"] += float(vt["rho_mean"].item())
            vt_accum["rho_p10"] += float(vt["rho_p10"].item())
            vt_accum["ep"] += float(vt["epistemic_std"].item())
            n_opt += 1

        if not in_critic_warmup:
            scheduler.step()

        inv_n = 1.0 / max(n_opt, 1)
        sps = total_env_steps / max(time.perf_counter() - t_start, 1e-6)
        metrics = {
            "update": float(upd),
            "env_steps": float(total_env_steps),
            "sps": sps,
            "main_elo": league.main_elo,
            "bv_w": bv_w,
            "tp_w": tp_w,
            "actor_loss": vt_accum["actor"] * inv_n,
            "critic_loss": vt_accum["critic"] * inv_n,
            "entropy": vt_accum["ent"] * inv_n,
            "rho_mean": vt_accum["rho"] * inv_n,
            "rho_p10": vt_accum["rho_p10"] * inv_n,
            "epistemic_std": vt_accum["ep"] * inv_n,
            "roll_win_rate": roll_wins / max(roll_eps, 1),
        }

        if upd % max(1, snapshot_every) == 0:
            league.add_snapshot(f"league_upd_{upd}", agent)
            if checkpoint_path is not None and eval_every <= 0:
                save_checkpoint_atomic(checkpoint_path, agent, optimizer, meta=metrics)

        log_int = max(1, (eval_every // 2) if eval_every > 0 else 15)
        if upd == 1 or upd % log_int == 0 or upd == total_updates:
            print(
                f"[Stage2 upd {upd:4d}/{total_updates}] steps={total_env_steps:7d} ({sps:5.0f} sps) "
                f"opp={active_opp.name:18s} | Elo={league.main_elo:6.1f} bv={bv_w:.2f} | "
                f"L_act={metrics['actor_loss']:+.3f} L_crit={metrics['critic_loss']:.3f} "
                f"H={metrics['entropy']:.2f} rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f}) "
                f"| rollWR={metrics['roll_win_rate']:.1%}",
                flush=True,
            )

        if eval_every > 0 and (upd % eval_every == 0 or upd == total_updates):
            ev_p = evaluate_vs_rust_bot(
                agent,
                board_paths,
                mech_paths,
                num_matches=eval_matches,
                team_size=team_size,
                device=device,
                deterministic=True,
                bot_temperature=0.0,
                bot_profile=bot_profile,
                seed=9000,
                max_rounds=max_rounds,
            )
            metrics["eval_win_rate"] = ev_p["win_rate"]
            extra_str = ""
            if bot_profile != "legacy":
                ev_l = evaluate_vs_rust_bot(
                    agent,
                    board_paths,
                    mech_paths,
                    num_matches=eval_matches,
                    team_size=team_size,
                    device=device,
                    deterministic=True,
                    bot_temperature=0.0,
                    bot_profile="legacy",
                    seed=9000,
                    max_rounds=max_rounds,
                )
                metrics["eval_legacy_win_rate"] = ev_l["win_rate"]
                extra_str = f" | vs Legacy={ev_l['win_rate']:.1%}"
            print(
                f"  >>> EVAL vs RustBot({bot_profile}, {int(ev_p['matches'])}g): "
                f"W={int(ev_p['wins'])} L={int(ev_p['losses'])} D={int(ev_p['draws'])} | "
                f"WinRate={ev_p['win_rate']:.1%}{extra_str}",
                flush=True,
            )
            if checkpoint_path is not None and ev_p["win_rate"] >= best_win_rate:
                best_win_rate = ev_p["win_rate"]
                save_checkpoint_atomic(checkpoint_path, agent, optimizer, meta=metrics)

        history.append(metrics)

    for p in agent.parameters():
        p.requires_grad_(True)

    return {
        "main_elo": league.main_elo,
        "best_win_rate": best_win_rate,
        "league_size": len(league.members),
        "members": [(m.name, round(m.elo, 1), m.games) for m in league.members],
        "history": history,
    }


# ---------------------------------------------------------------------------
# Stage 0 Encoder Ablation Runner (`hgt_stages=(4,2)` vs `(2,2)` vs `(2,2,2)`)
# ---------------------------------------------------------------------------


def run_encoder_ablation(
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    device: torch.device,
    team_size: int = 1,
    num_samples: int = 4000,
    epochs: int = 6,
    hidden_dim: int = 128,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Empirically ablate `hgt_stages=(4,2)` vs `(2,2)` vs `(2,2,2)` on identical Stage-0 BC split."""
    print(f"Generating {num_samples} schema-exact Rust-bot BC samples ({team_size}v{team_size})...")
    t0 = time.perf_counter()
    dataset = generate_rust_bot_bc_dataset(
        board_paths, mech_paths, num_samples=num_samples, team_size=team_size, seed=seed
    )
    print(f"  Generated {len(dataset)} samples in {time.perf_counter() - t0:.2f}s.")

    split = int(0.85 * len(dataset))
    train_set = dataset[:split]
    val_set = dataset[split:]

    configs = [(4, 2), (2, 2), (2, 2, 2)]
    results: Dict[str, Dict[str, float]] = {}

    for stages in configs:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        agent = MegaMekAgent(hidden_dim=hidden_dim, ensemble_size=8, hgt_stages=stages).to(device)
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
                    f"train={tr['graphs_per_sec']:.0f} g/s"
                )
        results[str(stages)] = best_val  # type: ignore

    return results


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_stages(s: str) -> Tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def main():
    parser = argparse.ArgumentParser(description="v2 Purely Model-Free BattleTech Trainer")
    parser.add_argument(
        "--stage",
        choices=["ablate", "bc", "stage1", "league", "full"],
        default="full",
        help="Training stage to run",
    )
    parser.add_argument("--preset", choices=["fast", "standard"], default="standard")
    parser.add_argument("--team-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--hgt-stages", type=str, default="4,2")
    parser.add_argument("--bc-samples", type=int, default=8000)
    parser.add_argument("--bc-epochs", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--unroll-len", type=int, default=12)
    parser.add_argument("--stage1-updates", type=int, default=200)
    parser.add_argument("--league-updates", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--lam-bc-init", type=float, default=0.25)
    parser.add_argument("--bc-warmup-updates", type=int, default=0)
    parser.add_argument("--bc-decay-updates", type=int, default=60)
    parser.add_argument("--entropy-coef", type=float, default=0.002)
    parser.add_argument("--critic-coef", type=float, default=0.5)
    parser.add_argument("--critic-warmup-updates", type=int, default=15)
    parser.add_argument("--vtrace-epochs", type=int, default=1)
    parser.add_argument("--envs-per-step", type=int, default=0)
    parser.add_argument("--bot-profile", choices=["princess", "legacy"], default="princess")
    parser.add_argument("--bv-init", type=float, default=0.5)
    parser.add_argument("--bv-final", type=float, default=0.0)
    parser.add_argument("--anchor-prob", type=float, default=0.45)
    parser.add_argument("--snapshot-every", type=int, default=30)
    parser.add_argument("--bc-bot-temp", type=float, default=0.05)
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--normalize-adv", action="store_true")
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--eval-matches", type=int, default=32)
    parser.add_argument("--psi-prob", type=float, default=0.25)
    parser.add_argument("--checkpoint", type=Path, default=SCRIPT_DIR / "model_objects" / "v2_agent.pt")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--export-replay", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    board_paths, mech_paths = default_training_assets(args.preset)
    stages = parse_stages(args.hgt_stages)
    print(
        f"train_v2 | device={device} | stage={args.stage} | {args.team_size}v{args.team_size} | "
        f"hidden_dim={args.hidden_dim} | hgt_stages={stages}"
    )

    if args.stage == "ablate":
        run_encoder_ablation(
            board_paths,
            mech_paths,
            device=device,
            team_size=args.team_size,
            num_samples=args.bc_samples,
            epochs=args.bc_epochs,
            hidden_dim=args.hidden_dim,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        return

    if args.load is not None and args.load.is_file():
        agent, _ = load_checkpoint(args.load, device)
        print(f"Loaded checkpoint from {args.load}")
    else:
        torch.manual_seed(args.seed)
        agent = MegaMekAgent(
            hidden_dim=args.hidden_dim, ensemble_size=8, hgt_stages=stages
        ).to(device)

    bc_dataset: Optional[List[BCSample]] = None

    if args.stage in ("bc", "full"):
        print(f"\n=== Stage 0: Rust-Bot Behavioral Cloning ({args.bc_samples} samples, {args.bc_epochs} epochs) ===")
        t0 = time.perf_counter()
        bc_dataset = generate_rust_bot_bc_dataset(
            board_paths,
            mech_paths,
            num_samples=args.bc_samples,
            team_size=args.team_size,
            bot_temperature=args.bc_bot_temp,
            bot_profile=args.bot_profile,
            seed=args.seed,
        )
        print(f"Generated {len(bc_dataset)} BC samples in {time.perf_counter() - t0:.2f}s.")
        split = int(0.90 * len(bc_dataset))
        train_set, val_set = bc_dataset[:split], bc_dataset[split:]
        opt_bc = torch.optim.AdamW(agent.parameters(), lr=args.bc_lr, weight_decay=1e-4)
        sched_bc = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_bc, T_max=max(1, args.bc_epochs), eta_min=args.bc_lr * 0.1
        )
        rng = random.Random(args.seed)
        best_val_ce = float("inf")
        for ep in range(1, args.bc_epochs + 1):
            tr = run_bc_epoch(agent, train_set, opt_bc, args.batch_size, device, rng=rng)
            va = run_bc_epoch(agent, val_set, None, args.batch_size, device)
            sched_bc.step()
            print(
                f"  [BC ep {ep:2d}/{args.bc_epochs}] "
                f"tr_CE={tr['ce_loss']:.4f} tr_Top1={tr['top1_acc']:.2%} | "
                f"val_CE={va['ce_loss']:.4f} val_Top1={va['top1_acc']:.2%} val_Top3={va['top3_acc']:.2%} "
                f"val_MSE={va['critic_mse']:.4f} ({tr['graphs_per_sec']:.0f} g/s)"
            )
            if va["ce_loss"] < best_val_ce:
                best_val_ce = va["ce_loss"]
                save_checkpoint_atomic(args.checkpoint, agent, opt_bc, meta={"stage": "bc", "val_ce": best_val_ce})
        # Reload best val_CE weights before post-BC eval / Stage 1
        agent, _ = load_checkpoint(args.checkpoint, device)
        ev0 = evaluate_vs_rust_bot(
            agent,
            board_paths,
            mech_paths,
            num_matches=args.eval_matches,
            team_size=args.team_size,
            device=device,
            bot_profile=args.bot_profile,
            seed=8888,
        )
        print(
            f"  >>> Post-BC EVAL vs Rust Bot ({int(ev0['matches'])} matches): "
            f"WinRate={ev0['win_rate']:.1%} (Score={ev0['score_rate']:.1%})"
        )

    if args.stage in ("stage1", "full"):
        print(f"\n=== Stage 1: Purely Model-Free Macro-Level IMPALA V-Trace vs. Rust Bot ===")
        if bc_dataset is None and args.bc_samples > 0:
            bc_dataset = generate_rust_bot_bc_dataset(
                board_paths,
                mech_paths,
                num_samples=min(args.bc_samples, 4000),
                team_size=args.team_size,
                seed=args.seed + 1,
            )
        train_stage1_vs_bot(
            agent,
            board_paths,
            mech_paths,
            device=device,
            bc_buffer=bc_dataset,
            team_size=args.team_size,
            num_envs=args.num_envs,
            unroll_length=args.unroll_len,
            total_updates=args.stage1_updates,
            microbatch_size=args.batch_size,
            lr=args.lr,
            entropy_coef=args.entropy_coef,
            critic_coef=args.critic_coef,
            lam_bc_init=args.lam_bc_init,
            bc_warmup_updates=args.bc_warmup_updates,
            bc_decay_updates=args.bc_decay_updates,
            normalize_adv=args.normalize_adv,
            envs_per_step=args.envs_per_step,
            critic_warmup_updates=args.critic_warmup_updates,
            vtrace_epochs=args.vtrace_epochs,
            rollout_temperature=args.rollout_temp,
            psi_prob=args.psi_prob,
            bot_profile=args.bot_profile,
            eval_every=args.eval_every,
            eval_matches=args.eval_matches,
            checkpoint_path=args.checkpoint,
            seed=args.seed,
        )

    if args.stage in ("league", "full"):
        print(f"\n=== Stage 2: Model-Free Self-Play Elo League (anchor={args.bot_profile}) ===")
        res_l = train_stage2_league(
            agent,
            board_paths,
            mech_paths,
            device=device,
            team_size=args.team_size,
            num_envs=args.num_envs,
            unroll_length=args.unroll_len,
            total_updates=args.league_updates,
            microbatch_size=args.batch_size,
            envs_per_step=args.envs_per_step,
            lr=args.lr,
            entropy_coef=args.entropy_coef,
            critic_coef=args.critic_coef,
            bv_weight_init=args.bv_init,
            bv_weight_final=args.bv_final,
            psi_prob=args.psi_prob,
            bot_profile=args.bot_profile,
            anchor_prob=args.anchor_prob,
            snapshot_every=args.snapshot_every,
            critic_warmup_updates=args.critic_warmup_updates,
            normalize_adv=args.normalize_adv,
            eval_every=args.eval_every,
            eval_matches=args.eval_matches,
            checkpoint_path=args.checkpoint,
            seed=args.seed + 100,
        )
        print(
            f"Stage 2 League complete: MainElo={res_l['main_elo']:.1f}, "
            f"bestWR={res_l['best_win_rate']:.1%}, pool={res_l['members']}"
        )

    if args.export_replay is not None:
        info = export_policy_vs_bot_replay(
            agent,
            board_paths[0],
            mech_paths[: args.team_size],
            mech_paths[args.team_size : 2 * args.team_size],
            args.export_replay,
            device=device,
        )
        print(f"Exported Policy vs Rust Bot HTML replay: {info}")


if __name__ == "__main__":
    main()
