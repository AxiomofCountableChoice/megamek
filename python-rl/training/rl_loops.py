"""
Stage 1 (Stationary MDP vs. Rust Bot) and Stage 2 (Elo-Tracked Self-Play League)
purely model-free RL training loops using Exact Macro-Level IMPALA V-Trace.

Supports arbitrary 1v1..4v4+ team sizes, annealed Lanchester kill_weight + BV shaping -> 0.0,
in-memory PSI resets, weight-norm logging, and `_best` + `_latest` atomic checkpointing.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch
from training.bc import BCSample
from training.common import (
    compute_annealed_weight,
    compute_weight_norm,
    evaluate_vs_rust_bot,
    save_checkpoint_atomic,
)
from training.vtrace import compute_macro_vtrace

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


def _build_rl_optimizer(
    agent: MegaMekAgent,
    lr: float,
    resume_opt_state: Optional[Dict[str, Any]],
    tag: str,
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
    team_sizes: Optional[Sequence[int]] = None,
    num_envs: int = 32,
    unroll_length: int = 12,
    total_updates: int = 300,
    microbatch_size: int = 64,
    lr: float = 2.0e-4,
    gamma: float = 0.99,
    entropy_coef: float = 0.002,
    critic_coef: float = 0.5,
    lam_bc_init: float = 0.0,
    lam_bc_final: float = 0.0,
    bc_warmup_updates: int = 0,
    bc_decay_updates: int = 60,
    bv_weight: float = 0.15,
    bv_weight_final: Optional[float] = None,
    kill_weight: float = 0.50,
    kill_weight_final: Optional[float] = None,
    psi_prob: float = 0.25,
    bot_temperature: float = 0.0,
    bot_profile: str = "princess_varied",
    eval_every: int = 50,
    eval_matches: int = 64,
    eval_zero_shot_4v4: bool = False,
    eval_5v5: bool = False,
    critic_warmup_updates: int = 0,
    trace_lambda: float = 0.95,
    rollout_temperature: float = 1.0,
    normalize_adv: bool = True,
    envs_per_step: int = 0,
    accum_chunks: bool = False,
    checkpoint_path: Optional[Path] = None,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    const_lr: bool = False,
    log_dir: Optional[Path] = None,
    seed: int = 42,
    max_rounds: int = 30,
) -> Dict[str, Any]:
    """
    Stage 1 Stationary-MDP RL training against the native Rust tactical heuristic bot using
    Pure 1-Pass Exact Macro-Level IMPALA V-Trace (zero PPO clipping), smooth Lanchester
    `kill_weight` + `bv_weight` annealing -> `0.0`, optional BC co-training, and in-memory PSI.
    """
    import rust_sim  # type: ignore

    rng = random.Random(seed)
    optimizer = _build_rl_optimizer(agent, lr, resume_opt_state, tag="Stage1")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_updates), eta_min=lr if const_lr else (lr * 0.2)
    )
    writer = SummaryWriter(log_dir=str(log_dir)) if (log_dir and SummaryWriter) else None

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
        team_sizes=list(team_sizes) if team_sizes else None,
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(bv_weight, kill_weight)
    vec.set_psi(psi_prob, max_pool=64)

    policy_sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(policy_sides, bot_temperature)

    best_win_rate = -1.0
    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()
    total_env_steps = 0

    bv_final = bv_weight if bv_weight_final is None else float(bv_weight_final)
    kill_final = kill_weight if kill_weight_final is None else float(kill_weight_final)
    use_amp = device.type == "cuda"
    for upd in range(1, total_updates + 1):
        decay_u = max(1, total_updates - 1)
        cur_bv_w = compute_annealed_weight(upd - 1, bv_weight, bv_final, 0, decay_u, "linear")
        cur_kill_w = compute_annealed_weight(upd - 1, kill_weight, kill_final, 0, decay_u, "linear")
        vec.set_shaping_weights(cur_bv_w, cur_kill_w)

        # 1. Collect fresh unroll of length T across N parallel envs
        agent.eval()
        traj_obs: List[List[Dict[str, Any]]] = []
        traj_paths: List[List[List[int]]] = []
        traj_mu_lps: List[torch.Tensor] = []
        traj_mu_step_lps: List[List[List[float]]] = []
        traj_v_roll: List[torch.Tensor] = []
        traj_rewards: List[torch.Tensor] = []
        traj_dones: List[torch.Tensor] = []

        roll_wins = 0
        roll_eps = 0

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for _t in range(unroll_length):
                batch_t = collate_rust_obs_batch(obs_list, device=device)
                paths, mu_lps, vp_roll, mu_step_lps = agent.act_batch(
                    batch_t,
                    deterministic=False,
                    temperature=rollout_temperature,
                    return_step_log_probs=True,
                )
                next_obs, rews_np, dones_np, winners = vec.step_batch_vs_bot(
                    paths, policy_sides, bot_temperature
                )

                traj_obs.append(obs_list)
                traj_paths.append(paths)
                traj_mu_lps.append(mu_lps.detach().float())
                traj_mu_step_lps.append(mu_step_lps)
                traj_v_roll.append(vp_roll.detach().float())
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
            mem_boot, _xd_boot = agent.encoder(boot_batch)
            v_boot_preds = agent.compute_values(mem_boot).squeeze(-1).float()

        # 2. Evaluate all T * N transitions with grad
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

        mu_lp_tn = torch.stack(traj_mu_lps, dim=0)
        v_roll_tn = torch.stack(traj_v_roll, dim=0)
        rew_tn = torch.stack(traj_rewards, dim=0)
        done_tn = torch.stack(traj_dones, dim=0)

        # Compute full-unroll (T*N) advantage mean/std to prevent per-chunk sign/variance inversion
        global_adv_stats = None
        if normalize_adv and num_envs > 1:
            with torch.no_grad():
                vt_full = compute_macro_vtrace(
                    pi_log_probs=mu_lp_tn,
                    mu_log_probs=mu_lp_tn,
                    rewards=rew_tn,
                    dones=done_tn,
                    v_preds=v_roll_tn,
                    v_boot_preds=v_boot_preds,
                    gamma=gamma,
                    trace_lambda=trace_lambda,
                    normalize_adv=False,
                )
                adv_full = vt_full["advantages"]
                global_adv_stats = (adv_full.mean(), adv_full.std(unbiased=False))

        chunk_n = num_envs if (envs_per_step <= 0 or envs_per_step >= num_envs) else envs_per_step
        bc_loss_val = 0.0
        grad_norm = 0.0
        vt_accum = {
            "actor_loss": 0.0,
            "critic_loss": 0.0,
            "entropy_mean": 0.0,
            "rho_mean": 0.0,
            "rho_p10": 0.0,
            "approx_kl": 0.0,
        }
        n_opt_steps = 0

        # Canonical Pure 1-Pass Macro-Level IMPALA V-Trace (consume each rollout strictly once)
        env_order = list(range(num_envs))
        if chunk_n < num_envs:
            rng.shuffle(env_order)

        n_chunks = (num_envs + chunk_n - 1) // chunk_n
        if accum_chunks:
            optimizer.zero_grad(set_to_none=True)

        for e_start in range(0, num_envs, chunk_n):
            e_ids = env_order[e_start : e_start + chunk_n]
            e_idx_t = torch.tensor(e_ids, dtype=torch.long, device=device)
            cn = len(e_ids)
            pi_lp_parts = []
            ent_parts = []
            v_pred_parts = []

            c_obs = [traj_obs[t][i] for t in range(unroll_length) for i in e_ids]
            c_paths = [traj_paths[t][i] for t in range(unroll_length) for i in e_ids]
            c_mu_step_lps = [traj_mu_step_lps[t][i] for t in range(unroll_length) for i in e_ids]
            for s in range(0, len(c_obs), microbatch_size):
                mb = collate_rust_obs_batch(
                    c_obs[s : s + microbatch_size],
                    y_sequences=c_paths[s : s + microbatch_size],
                    device=device,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pi_lp_m, ent_m, v_pred_m, _c_m, _st_m = agent.evaluate_actions(
                        mb,
                        mu_step_log_probs=c_mu_step_lps[s : s + microbatch_size],
                    )
                pi_lp_parts.append(pi_lp_m.float())
                ent_parts.append(ent_m.float())
                v_pred_parts.append(v_pred_m.float())

            pi_lp_tn = torch.cat(pi_lp_parts, dim=0).view(unroll_length, cn)
            ent_tn = torch.cat(ent_parts, dim=0).view(unroll_length, cn)
            v_preds_tn = torch.cat(v_pred_parts, dim=0).view(unroll_length, cn)

            vt = compute_macro_vtrace(
                pi_log_probs=pi_lp_tn,
                mu_log_probs=mu_lp_tn[:, e_idx_t],
                rewards=rew_tn[:, e_idx_t],
                dones=done_tn[:, e_idx_t],
                v_preds=v_preds_tn,
                v_boot_preds=v_boot_preds[e_idx_t],
                gamma=gamma,
                trace_lambda=trace_lambda,
                entropy=ent_tn,
                entropy_coef=entropy_coef,
                critic_coef=critic_coef,
                normalize_adv=normalize_adv,
                adv_stats=global_adv_stats,
            )

            total_loss = vt["critic_loss"] if in_critic_warmup else vt["total_rl_loss"]
            if not in_critic_warmup and bc_buffer and lam_bc > 1e-5:
                k_bc = min(len(bc_buffer), microbatch_size)
                bc_picks = rng.sample(bc_buffer, k_bc)
                bc_batch = collate_rust_obs_batch(
                    [x.obs for x in bc_picks],
                    y_sequences=[x.path for x in bc_picks],
                    device=device,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    bc_lp, _, _, _, bc_steps = agent.evaluate_actions(bc_batch)
                bc_loss = -bc_lp.float().sum() / bc_steps.float().sum().clamp(min=1.0)
                total_loss = total_loss + lam_bc * bc_loss
                bc_loss_val = float(bc_loss.item())

            if accum_chunks:
                (total_loss / float(n_chunks)).backward()
            else:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5).item())
                optimizer.step()

            vt_accum["actor_loss"] += float(vt["actor_loss"].item())
            vt_accum["critic_loss"] += float(vt["critic_loss"].item())
            vt_accum["entropy_mean"] += float(vt["entropy_mean"].item())
            vt_accum["rho_mean"] += float(vt["rho_mean"].item())
            vt_accum["rho_p10"] += float(vt["rho_p10"].item())
            vt_accum["approx_kl"] += float(vt["approx_kl"].item())
            n_opt_steps += 1

        if accum_chunks:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0).item())
            optimizer.step()

        if not in_critic_warmup:
            scheduler.step()

        elapsed = max(time.perf_counter() - t_start, 1e-6)
        sps = total_env_steps / elapsed
        inv_steps = 1.0 / max(n_opt_steps, 1)
        w_norm = compute_weight_norm(agent)
        metrics = {
            "update": float(upd),
            "env_steps": float(total_env_steps),
            "sps": sps,
            "bv_w": cur_bv_w,
            "kill_w": cur_kill_w,
            "actor_loss": vt_accum["actor_loss"] * inv_steps,
            "critic_loss": vt_accum["critic_loss"] * inv_steps,
            "bc_loss": bc_loss_val,
            "lam_bc": lam_bc,
            "entropy": vt_accum["entropy_mean"] * inv_steps,
            "rho_mean": vt_accum["rho_mean"] * inv_steps,
            "rho_p10": vt_accum["rho_p10"] * inv_steps,
            "approx_kl": vt_accum["approx_kl"] * inv_steps,
            "roll_win_rate": roll_wins / max(roll_eps, 1),
            "grad_norm": grad_norm,
            "weight_norm": w_norm,
        }

        if writer is not None:
            writer.add_scalar("VTrace/Rho_Mean", metrics["rho_mean"], upd)
            writer.add_scalar("VTrace/Rho_P10", metrics["rho_p10"], upd)
            writer.add_scalar("VTrace/ApproxKL", metrics["approx_kl"], upd)
            writer.add_scalar("Loss/Actor", metrics["actor_loss"], upd)
            writer.add_scalar("Loss/Critic", metrics["critic_loss"], upd)
            writer.add_scalar("Loss/BC", metrics["bc_loss"], upd)
            writer.add_scalar("Policy/Entropy", metrics["entropy"], upd)
            writer.add_scalar("Model/WeightNorm", w_norm, upd)
            writer.add_scalar("Perf/EnvStepsPerSec", metrics["sps"], upd)

        if upd == 1 or upd % max(1, eval_every // 2) == 0 or upd == total_updates:
            print(
                f"[Stage1 upd {upd:4d}/{total_updates}] steps={total_env_steps:7d} ({sps:6.0f} sps) "
                f"bv={cur_bv_w:.2f} kill={cur_kill_w:.2f} | "
                f"L_act={metrics['actor_loss']:+.3f} L_crit={metrics['critic_loss']:.3f} | "
                f"H={metrics['entropy']:.2f} rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f}) "
                f"||w||={w_norm:.1f} | rollWR={metrics['roll_win_rate']:.2%}",
                flush=True,
            )

        if eval_every > 0 and (upd % eval_every == 0 or upd == total_updates):
            ev = evaluate_vs_rust_bot(
                agent,
                board_paths,
                mech_paths,
                num_matches=eval_matches,
                team_size=team_size,
                team_sizes=team_sizes,
                device=device,
                deterministic=True,
                bot_temperature=bot_temperature,
                bot_profile=bot_profile,
                seed=9000,
                max_rounds=max_rounds,
            )
            metrics["eval_win_rate"] = ev["win_rate"]
            metrics["eval_score_rate"] = ev["score_rate"]
            zs_str = ""
            if eval_zero_shot_4v4:
                ev4 = evaluate_vs_rust_bot(
                    agent,
                    board_paths,
                    mech_paths,
                    num_matches=min(eval_matches, 64),
                    team_size=4,
                    device=device,
                    deterministic=True,
                    bot_temperature=0.0,
                    bot_profile="princess",
                    seed=9444,
                    max_rounds=max_rounds,
                )
                metrics["eval_4v4_default"] = ev4["win_rate"]
                zs_str += f" | [4v4-DEF={ev4['win_rate']:.1%}]"
            if eval_5v5:
                ev5 = evaluate_vs_rust_bot(
                    agent,
                    board_paths,
                    mech_paths,
                    num_matches=min(eval_matches, 64),
                    team_size=5,
                    device=device,
                    deterministic=True,
                    bot_temperature=0.0,
                    bot_profile="hard_tactical",
                    seed=9555,
                    max_rounds=max_rounds,
                )
                metrics["eval_5v5_hard"] = ev5["win_rate"]
                zs_str += f" | [5v5-HARD={ev5['win_rate']:.1%}]"
            if writer is not None:
                writer.add_scalar("Eval/WinRate_vs_Bot", ev["win_rate"], upd)
                writer.add_scalar("Eval/ScoreRate_vs_Bot", ev["score_rate"], upd)
            print(
                f"  >>> EVAL vs Rust Bot ({int(ev['matches'])} matches): "
                f"W={int(ev['wins'])} L={int(ev['losses'])} D={int(ev['draws'])} | "
                f"WinRate={ev['win_rate']:.1%} (Score={ev['score_rate']:.1%}){zs_str}",
                flush=True,
            )
            if checkpoint_path is not None:
                latest_path = checkpoint_path.with_name(
                    checkpoint_path.stem + "_latest" + checkpoint_path.suffix
                )
                save_checkpoint_atomic(latest_path, agent, optimizer, meta=metrics)
                if ev["win_rate"] >= best_win_rate:
                    best_win_rate = ev["win_rate"]
                    save_checkpoint_atomic(checkpoint_path, agent, optimizer, meta=metrics)

        history.append(metrics)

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
# Stage 2: Model-Free Self-Play Elo League (BV & Kill Shaping Annealed -> 0)
# ---------------------------------------------------------------------------


@dataclass
class LeagueMember:
    name: str
    elo: float = 1200.0
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    is_rust_bot: bool = False
    bot_profile: str = "princess_varied"
    games: int = 0


class EloLeague:
    """Elo-tracked Self-Play League maintaining frozen historical snapshots + Rust bot anchors."""

    def __init__(
        self,
        k_factor: float = 24.0,
        bot_profile: str = "princess_varied",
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
    team_sizes: Optional[Sequence[int]] = None,
    num_envs: int = 32,
    unroll_length: int = 12,
    total_updates: int = 200,
    microbatch_size: int = 64,
    envs_per_step: int = 0,
    accum_chunks: bool = False,
    lr: float = 1.0e-4,
    gamma: float = 0.99,
    entropy_coef: float = 0.001,
    critic_coef: float = 1.0,
    bv_weight_init: float = 0.25,
    bv_weight_final: float = 0.0,
    kill_weight_init: float = 0.40,
    kill_weight_final: float = 0.0,
    psi_prob: float = 0.20,
    bot_profile: str = "princess_varied",
    include_legacy_anchor: bool = False,
    anchor_prob: float = 0.50,
    opponent_switch_every: int = 6,
    snapshot_every: int = 30,
    critic_warmup_updates: int = 0,
    trace_lambda: float = 0.95,
    normalize_adv: bool = True,
    eval_every: int = 0,
    eval_matches: int = 64,
    eval_zero_shot_4v4: bool = False,
    eval_5v5: bool = False,
    checkpoint_path: Optional[Path] = None,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    const_lr: bool = False,
    seed: int = 2026,
    max_rounds: int = 30,
) -> Dict[str, Any]:
    """
    Stage 2 Model-Free Self-Play Elo League:
      - Smoothly anneals BOTH `bv_weight` and Lanchester `kill_weight` -> `0.0` (pure sparse win/loss).
      - Trains purely via Macro-Level IMPALA V-Trace (`lambda_BC = 0.0`) against a PFSP-sampled
        pool of frozen historical snapshots + native Rust bot anchors.
      - Freezes each env trajectory the exact instant its `unroll_length`-th main action finishes
        any intervening opponent turns (preventing post-unroll reward leakage & stale bootstraps).
    """
    import rust_sim  # type: ignore

    rng = random.Random(seed)
    optimizer = _build_rl_optimizer(agent, lr, resume_opt_state, tag="Stage2")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_updates), eta_min=lr if const_lr else (lr * 0.2)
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
        team_sizes=list(team_sizes) if team_sizes else None,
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
        # Anneal BOTH BV survival shaping AND Lanchester kill shaping -> final (0.0 = pure sparse win/loss)
        decay_u = max(1, int(total_updates * 0.65))
        bv_w = compute_annealed_weight(upd - 1, bv_weight_init, bv_weight_final, 0, decay_u, "linear")
        kill_w = compute_annealed_weight(upd - 1, kill_weight_init, kill_weight_final, 0, decay_u, "linear")
        vec.set_shaping_weights(bv_w, kill_w)

        if upd > 1 and (upd - 1) % max(1, opponent_switch_every) == 0:
            active_opp = league.sample_opponent(rng, anchor_prob=anchor_prob)
            if active_opp.state_dict is not None:
                opp_agent.load_state_dict({k: v.to(device) for k, v in active_opp.state_dict.items()})

        agent.eval()
        per_env_obs: List[List[Dict[str, Any]]] = [[] for _ in range(num_envs)]
        per_env_paths: List[List[List[int]]] = [[] for _ in range(num_envs)]
        per_env_lps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_step_lps: List[List[List[float]]] = [[] for _ in range(num_envs)]
        per_env_vps: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_rews: List[List[float]] = [[] for _ in range(num_envs)]
        per_env_dones: List[List[float]] = [[] for _ in range(num_envs)]
        boot_obs: List[Optional[Dict[str, Any]]] = [None for _ in range(num_envs)]
        frozen: List[bool] = [False for _ in range(num_envs)]

        roll_wins = 0
        roll_eps = 0

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            guard = 0
            max_ts = max(team_sizes) if team_sizes else team_size
            max_guard = unroll_length * (4 + 2 * max_ts) + 8
            while not all(frozen) and guard < max_guard:
                guard += 1
                players = vec.active_players()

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
                chosen_step_lps: Dict[int, List[float]] = {}
                chosen_vps: Dict[int, float] = {}

                if main_idx:
                    b_main = collate_rust_obs_batch([obs_list[i] for i in main_idx], device=device)
                    p_m, lp_m, vp_m, slp_m = agent.act_batch(
                        b_main, deterministic=False, return_step_log_probs=True
                    )
                    for k, ei in enumerate(main_idx):
                        chosen_paths[ei] = p_m[k]
                        chosen_lps[ei] = float(lp_m[k].item())
                        chosen_step_lps[ei] = slp_m[k]
                        chosen_vps[ei] = float(vp_m[k].item())

                if opp_idx:
                    if active_opp.is_rust_bot:
                        bot_all = vec.bot_action_paths(0.02, active_opp.bot_profile)
                        for ei in opp_idx:
                            chosen_paths[ei] = bot_all[ei]
                    else:
                        b_opp = collate_rust_obs_batch([obs_list[i] for i in opp_idx], device=device)
                        p_o, _, _ = opp_agent.act_batch(b_opp, deterministic=False)
                        for k, ei in enumerate(opp_idx):
                            chosen_paths[ei] = p_o[k]

                if frozen_idx:
                    for ei in frozen_idx:
                        chosen_paths[ei] = []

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
                        per_env_step_lps[i].append(chosen_step_lps[i])
                        per_env_vps[i].append(chosen_vps[i])
                        per_env_rews[i].append(r_main)
                        per_env_dones[i].append(1.0 if is_done else 0.0)
                        total_env_steps += 1
                        if len(per_env_obs[i]) == unroll_length and is_done:
                            boot_obs[i] = next_obs[i]
                            frozen[i] = True
                    else:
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

            min_t = min(len(x) for x in per_env_obs)
            if min_t == 0:
                continue
            final_boot_obs = [
                boot_obs[i] if boot_obs[i] is not None else obs_list[i] for i in range(num_envs)
            ]
            boot_b = collate_rust_obs_batch(final_boot_obs, device=device)
            mem_b, _ = agent.encoder(boot_b)
            v_boot_preds = agent.compute_values(mem_b).squeeze(-1).float()

        agent.train()
        in_critic_warmup = upd <= critic_warmup_updates
        for p in agent.encoder.parameters():
            p.requires_grad_(not in_critic_warmup)
        for p in agent.actor_pointer.parameters():
            p.requires_grad_(not in_critic_warmup)

        mu_all = torch.tensor(
            [[per_env_lps[i][t] for i in range(num_envs)] for t in range(min_t)],
            dtype=torch.float32,
            device=device,
        )
        vp_roll_all = torch.tensor(
            [[per_env_vps[i][t] for i in range(num_envs)] for t in range(min_t)],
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

        global_adv_stats_l = None
        if normalize_adv and num_envs > 1:
            with torch.no_grad():
                vt_full_l = compute_macro_vtrace(
                    pi_log_probs=mu_all,
                    mu_log_probs=mu_all,
                    rewards=rew_all,
                    dones=done_all,
                    v_preds=vp_roll_all,
                    v_boot_preds=v_boot_preds,
                    gamma=gamma,
                    trace_lambda=trace_lambda,
                    normalize_adv=False,
                )
                adv_full_l = vt_full_l["advantages"]
                global_adv_stats_l = (adv_full_l.mean(), adv_full_l.std(unbiased=False))

        chunk_n = num_envs if (envs_per_step <= 0 or envs_per_step >= num_envs) else envs_per_step
        env_order = list(range(num_envs))
        vt_accum = {"actor": 0.0, "critic": 0.0, "ent": 0.0, "rho": 0.0, "rho_p10": 0.0, "kl": 0.0}
        n_opt = 0

        # Canonical Pure 1-Pass Macro-Level IMPALA V-Trace
        if chunk_n < num_envs:
            rng.shuffle(env_order)
        n_chunks_l = (num_envs + chunk_n - 1) // chunk_n
        if accum_chunks:
            optimizer.zero_grad(set_to_none=True)

        for e_start in range(0, num_envs, chunk_n):
            e_ids = env_order[e_start : e_start + chunk_n]
            cn = len(e_ids)
            e_idx_t = torch.tensor(e_ids, dtype=torch.long, device=device)

            c_obs = [per_env_obs[i][t] for t in range(min_t) for i in e_ids]
            c_paths = [per_env_paths[i][t] for t in range(min_t) for i in e_ids]
            c_mu_step_lps = [per_env_step_lps[i][t] for t in range(min_t) for i in e_ids]

            pi_parts, ent_parts, vp_parts = [], [], []
            for s in range(0, len(c_obs), microbatch_size):
                mb = collate_rust_obs_batch(
                    c_obs[s : s + microbatch_size],
                    y_sequences=c_paths[s : s + microbatch_size],
                    device=device,
                )
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    plp, ent, vp, _, _ = agent.evaluate_actions(
                        mb,
                        mu_step_log_probs=c_mu_step_lps[s : s + microbatch_size],
                    )
                pi_parts.append(plp.float())
                ent_parts.append(ent.float())
                vp_parts.append(vp.float())

            pi_tn = torch.cat(pi_parts, dim=0).view(min_t, cn)
            ent_tn = torch.cat(ent_parts, dim=0).view(min_t, cn)
            vp_tn = torch.cat(vp_parts, dim=0).view(min_t, cn)

            vt = compute_macro_vtrace(
                pi_log_probs=pi_tn,
                mu_log_probs=mu_all[:, e_idx_t],
                rewards=rew_all[:, e_idx_t],
                dones=done_all[:, e_idx_t],
                v_preds=vp_tn,
                v_boot_preds=v_boot_preds[e_idx_t],
                gamma=gamma,
                trace_lambda=trace_lambda,
                entropy=ent_tn,
                entropy_coef=entropy_coef,
                critic_coef=critic_coef,
                normalize_adv=normalize_adv,
                adv_stats=global_adv_stats_l,
            )

            loss = vt["critic_loss"] if in_critic_warmup else vt["total_rl_loss"]
            if accum_chunks:
                (loss / float(n_chunks_l)).backward()
            else:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

            vt_accum["actor"] += float(vt["actor_loss"].item())
            vt_accum["critic"] += float(vt["critic_loss"].item())
            vt_accum["ent"] += float(vt["entropy_mean"].item())
            vt_accum["rho"] += float(vt["rho_mean"].item())
            vt_accum["rho_p10"] += float(vt["rho_p10"].item())
            vt_accum["kl"] += float(vt["approx_kl"].item())
            n_opt += 1

        if accum_chunks:
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()

        if not in_critic_warmup:
            scheduler.step()

        inv_n = 1.0 / max(n_opt, 1)
        sps = total_env_steps / max(time.perf_counter() - t_start, 1e-6)
        w_norm = compute_weight_norm(agent)
        metrics = {
            "update": float(upd),
            "env_steps": float(total_env_steps),
            "sps": sps,
            "main_elo": league.main_elo,
            "bv_w": bv_w,
            "kill_w": kill_w,
            "actor_loss": vt_accum["actor"] * inv_n,
            "critic_loss": vt_accum["critic"] * inv_n,
            "entropy": vt_accum["ent"] * inv_n,
            "rho_mean": vt_accum["rho"] * inv_n,
            "rho_p10": vt_accum["rho_p10"] * inv_n,
            "approx_kl": vt_accum["kl"] * inv_n,
            "weight_norm": w_norm,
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
                f"opp={active_opp.name:18s} | Elo={league.main_elo:6.1f} bv={bv_w:.2f} kill={kill_w:.2f} | "
                f"L_act={metrics['actor_loss']:+.3f} L_crit={metrics['critic_loss']:.3f} "
                f"H={metrics['entropy']:.2f} rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f},kl={metrics['approx_kl']:.4f}) "
                f"||w||={w_norm:.1f} | rollWR={metrics['roll_win_rate']:.1%}",
                flush=True,
            )

        if eval_every > 0 and (upd % eval_every == 0 or upd == total_updates):
            ev_p = evaluate_vs_rust_bot(
                agent,
                board_paths,
                mech_paths,
                num_matches=eval_matches,
                team_size=team_size,
                team_sizes=team_sizes,
                device=device,
                deterministic=True,
                bot_temperature=0.0,
                bot_profile=bot_profile,
                seed=9000,
                max_rounds=max_rounds,
            )
            metrics["eval_win_rate"] = ev_p["win_rate"]
            extra_str = ""
            if eval_zero_shot_4v4:
                ev4 = evaluate_vs_rust_bot(
                    agent,
                    board_paths,
                    mech_paths,
                    num_matches=min(eval_matches, 64),
                    team_size=4,
                    device=device,
                    deterministic=True,
                    bot_temperature=0.0,
                    bot_profile=bot_profile,
                    seed=9444,
                    max_rounds=max_rounds,
                )
                metrics["eval_zs4v4_win_rate"] = ev4["win_rate"]
                extra_str += f" | [Read-Only ZS-4v4={ev4['win_rate']:.1%}]"
            print(
                f"  >>> EVAL vs RustBot({bot_profile}, {int(ev_p['matches'])}g): "
                f"W={int(ev_p['wins'])} L={int(ev_p['losses'])} D={int(ev_p['draws'])} | "
                f"WinRate={ev_p['win_rate']:.1%}{extra_str}",
                flush=True,
            )
            if checkpoint_path is not None:
                latest_path = checkpoint_path.with_name(
                    checkpoint_path.stem + "_latest" + checkpoint_path.suffix
                )
                save_checkpoint_atomic(latest_path, agent, optimizer, meta=metrics)
                if ev_p["win_rate"] >= best_win_rate:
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
