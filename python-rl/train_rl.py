#!/usr/bin/env python3
"""
Stage 1 (Stationary MDP vs. Rust Bot) & Stage 2 (Self-Play Elo League) RL CLI.

Uses purely model-free Exact Macro-Level IMPALA V-Trace (`--ppo-clip 0.0` default;
opt-in `--ppo-clip` + `--target-kl` for sync multi-epoch runs), zero-sum Lanchester
`kill_weight` + `bv_weight` annealing -> `0.0`, and lean `AttentionPooledCritic`.
Supports arbitrary `1v1..4v4+` team sizes directly in native `rust-sim`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.agent import MegaMekAgent
from training.bc import BCSample, generate_rust_bot_bc_dataset
from training.common import (
    default_training_assets,
    export_policy_vs_bot_replay,
    load_checkpoint,
    parse_stages,
    parse_team_sizes,
)
from training.rl_loops import train_stage1_vs_bot, train_stage2_league


def main() -> None:
    parser = argparse.ArgumentParser(description="Purely Model-Free BattleTech RL Trainer (Stage 1 / Stage 2 League)")
    parser.add_argument("--stage", choices=["stage1", "league", "full"], default="stage1")
    parser.add_argument("--preset", choices=["fast", "standard", "extended"], default="extended")
    parser.add_argument("--team-size", type=int, default=2)
    parser.add_argument(
        "--team-sizes",
        type=str,
        default=None,
        help="Optional weighted comma-separated multi-scale team sizes (e.g. '1,2,2,3,3,4,4')",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-latent-queries", type=int, default=48)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-val-queries", type=int, default=4)
    parser.add_argument("--hgt-stages", type=str, default="4,2")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--unroll-len", type=int, default=12)
    parser.add_argument("--stage1-updates", type=int, default=200)
    parser.add_argument("--league-updates", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--envs-per-step", type=int, default=0)
    parser.add_argument("--accum-chunks", action="store_true", help="Accumulate grads across env chunks before 1 step")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--const-lr", action="store_true", help="Keep constant LR across chunk instead of cosine decay")
    parser.add_argument("--resume-optimizer", action="store_true", help="Resume AdamW state from --load checkpoint")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--critic-coef", type=float, default=0.5)
    parser.add_argument("--critic-warmup-updates", type=int, default=0)
    parser.add_argument("--vtrace-epochs", type=int, default=1)
    parser.add_argument("--trace-lambda", type=float, default=1.0)
    parser.add_argument("--ppo-clip", type=float, default=0.0, help="Opt-in macro-PPO clip epsilon for sync multi-epoch runs (0.0 = Pure IMPALA)")
    parser.add_argument("--target-kl", type=float, default=0.0, help="Opt-in Schulman k3 KL early-stop threshold per rollout")
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--normalize-adv", action="store_true")
    parser.add_argument("--bot-profile", choices=["princess", "princess_varied", "legacy"], default="princess_varied")
    parser.add_argument("--bv-weight", type=float, default=0.10, help="Stage 1 surviving-BV shaping weight")
    parser.add_argument("--kill-weight", type=float, default=0.60, help="Stage 1 Lanchester unit-destruction BV shaping weight")
    parser.add_argument("--bv-init", type=float, default=0.10, help="Stage 2 initial BV shaping weight (anneals to --bv-final)")
    parser.add_argument("--bv-final", type=float, default=0.0, help="Stage 2 final BV shaping weight")
    parser.add_argument("--kill-init", type=float, default=0.40, help="Stage 2 initial Lanchester kill weight (anneals to --kill-final)")
    parser.add_argument("--kill-final", type=float, default=0.0, help="Stage 2 final Lanchester kill weight (0.0 = pure sparse win/loss)")
    parser.add_argument("--lam-bc-init", type=float, default=0.0, help="Optional annealed Stage 1 BC co-training weight")
    parser.add_argument("--bc-samples", type=int, default=0)
    parser.add_argument("--bc-warmup-updates", type=int, default=0)
    parser.add_argument("--bc-decay-updates", type=int, default=60)
    parser.add_argument("--psi-prob", type=float, default=0.25)
    parser.add_argument("--anchor-prob", type=float, default=0.50)
    parser.add_argument("--include-legacy-anchor", action="store_true")
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--eval-matches", type=int, default=64)
    parser.add_argument("--eval-zero-shot-4v4", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=SCRIPT_DIR / "model_objects" / "rl_agent.pt")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--export-replay", type=Path, default=None)
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    board_paths, mech_paths = default_training_assets(args.preset)
    stages = parse_stages(args.hgt_stages)
    team_sizes = parse_team_sizes(args.team_sizes)
    ts_desc = f"multi{team_sizes}" if team_sizes else f"{args.team_size}v{args.team_size}"

    loaded_opt_state = None
    if args.load is not None and args.load.is_file():
        agent, loaded_ckpt = load_checkpoint(args.load, device)
        if args.resume_optimizer:
            loaded_opt_state = loaded_ckpt.get("optimizer_state_dict")
        print(f"Loaded checkpoint from {args.load}", flush=True)
    else:
        torch.manual_seed(args.seed)
        agent = MegaMekAgent(
            hidden_dim=args.hidden_dim,
            num_latent_queries=args.num_latent_queries,
            hgt_stages=stages,
            num_heads=args.num_heads,
            num_val_queries=args.num_val_queries,
        ).to(device)

    n_params = sum(p.numel() for p in agent.parameters())
    print(
        f"train_rl | device={device} | stage={args.stage} | {ts_desc} | preset={args.preset} | "
        f"bot={args.bot_profile} | params={n_params/1e6:.2f}M (d={agent.hidden_dim}, K={agent.encoder.num_latent_queries}) | "
        f"ppo_clip={args.ppo_clip} epochs={args.vtrace_epochs}",
        flush=True,
    )

    if args.stage in ("stage1", "full"):
        print("\n=== Stage 1: Exact Macro-Level IMPALA V-Trace vs. Rust Bot ===", flush=True)
        bc_buf: Optional[List[BCSample]] = None
        if args.bc_samples > 0 and args.lam_bc_init > 1e-5:
            bc_buf = generate_rust_bot_bc_dataset(
                board_paths,
                mech_paths,
                num_samples=args.bc_samples,
                team_size=args.team_size,
                team_sizes=team_sizes,
                bot_temperature=0.0,
                bot_profile=args.bot_profile,
                seed=args.seed + 1,
                max_rounds=args.max_rounds,
            )
        train_stage1_vs_bot(
            agent=agent,
            board_paths=board_paths,
            mech_paths=mech_paths,
            device=device,
            bc_buffer=bc_buf,
            team_size=args.team_size,
            team_sizes=team_sizes,
            num_envs=args.num_envs,
            unroll_length=args.unroll_len,
            total_updates=args.stage1_updates,
            microbatch_size=args.batch_size,
            lr=args.lr,
            gamma=args.gamma,
            entropy_coef=args.entropy_coef,
            critic_coef=args.critic_coef,
            lam_bc_init=args.lam_bc_init,
            bc_warmup_updates=args.bc_warmup_updates,
            bc_decay_updates=args.bc_decay_updates,
            bv_weight=args.bv_weight,
            kill_weight=args.kill_weight,
            psi_prob=args.psi_prob,
            bot_profile=args.bot_profile,
            eval_every=args.eval_every,
            eval_matches=args.eval_matches,
            eval_zero_shot_4v4=args.eval_zero_shot_4v4,
            critic_warmup_updates=args.critic_warmup_updates,
            vtrace_epochs=args.vtrace_epochs,
            trace_lambda=args.trace_lambda,
            ppo_clip=args.ppo_clip,
            target_kl=args.target_kl,
            rollout_temperature=args.rollout_temp,
            normalize_adv=args.normalize_adv,
            envs_per_step=args.envs_per_step,
            accum_chunks=args.accum_chunks,
            checkpoint_path=args.checkpoint,
            resume_opt_state=loaded_opt_state,
            const_lr=args.const_lr,
            log_dir=args.log_dir,
            seed=args.seed,
            max_rounds=args.max_rounds,
        )

    if args.stage in ("league", "full"):
        print(f"\n=== Stage 2: Model-Free Self-Play Elo League (anchor={args.bot_profile}) ===", flush=True)
        res_l = train_stage2_league(
            agent=agent,
            board_paths=board_paths,
            mech_paths=mech_paths,
            device=device,
            team_size=args.team_size,
            team_sizes=team_sizes,
            num_envs=args.num_envs,
            unroll_length=args.unroll_len,
            total_updates=args.league_updates,
            microbatch_size=args.batch_size,
            envs_per_step=args.envs_per_step,
            accum_chunks=args.accum_chunks,
            lr=args.lr,
            gamma=args.gamma,
            entropy_coef=args.entropy_coef,
            critic_coef=args.critic_coef,
            bv_weight_init=args.bv_init,
            bv_weight_final=args.bv_final,
            kill_weight_init=args.kill_init,
            kill_weight_final=args.kill_final,
            psi_prob=args.psi_prob,
            bot_profile=args.bot_profile,
            include_legacy_anchor=args.include_legacy_anchor,
            anchor_prob=args.anchor_prob,
            snapshot_every=args.snapshot_every,
            critic_warmup_updates=args.critic_warmup_updates,
            vtrace_epochs=args.vtrace_epochs,
            trace_lambda=args.trace_lambda,
            ppo_clip=args.ppo_clip,
            target_kl=args.target_kl,
            normalize_adv=args.normalize_adv,
            eval_every=args.eval_every,
            eval_matches=args.eval_matches,
            eval_zero_shot_4v4=args.eval_zero_shot_4v4,
            checkpoint_path=args.checkpoint,
            resume_opt_state=loaded_opt_state if args.stage == "league" else None,
            const_lr=args.const_lr,
            seed=args.seed + 100,
            max_rounds=args.max_rounds,
        )
        print(
            f"Stage 2 League complete: MainElo={res_l['main_elo']:.1f}, "
            f"bestWR={res_l['best_win_rate']:.1%}, pool={res_l['members']}",
            flush=True,
        )

    if args.export_replay is not None:
        info = export_policy_vs_bot_replay(
            agent,
            board_paths[0],
            mech_paths[: args.team_size],
            mech_paths[args.team_size : 2 * args.team_size],
            args.export_replay,
            device=device,
            max_rounds=args.max_rounds,
        )
        print(f"Exported Policy vs Rust Bot HTML replay: {info}", flush=True)


if __name__ == "__main__":
    main()
