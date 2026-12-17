#!/usr/bin/env python3
"""
Online DAgger Soft-Target KL Policy Distillation CLI.

Distills an M-model Product-of-Experts (PoE) ensemble into ONE standalone `MegaMekAgent`
checkpoint across arbitrary `1v1..4v4+` team sizes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from training.common import default_training_assets, load_checkpoint, parse_team_sizes
from training.distill import distill_poe_student


def main() -> None:
    parser = argparse.ArgumentParser(description="Product-of-Experts Online DAgger Soft-Target KL Distillation")
    parser.add_argument("--teachers", type=str, required=True, help="Comma-separated teacher checkpoint paths")
    parser.add_argument("--student-init", type=Path, required=True, help="Initial student checkpoint path")
    parser.add_argument("--out", type=Path, required=True, help="Output distilled student checkpoint path")
    parser.add_argument("--preset", choices=["fast", "standard", "extended"], default="extended")
    parser.add_argument("--team-size", type=int, default=2)
    parser.add_argument(
        "--team-sizes",
        type=str,
        default="1,2,2,3,3,4,4",
        help="Weighted comma-separated team sizes (e.g. '1,2,2,3,3,4,4')",
    )
    parser.add_argument(
        "--max-team-size",
        type=int,
        default=None,
        help="Optional strict upper bound on team_sizes (e.g. 3 for zero-shot 4v4 experiments)",
    )
    parser.add_argument("--bot-profile", choices=["princess", "princess_varied", "legacy"], default="princess_varied")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--steps-per-round", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--rollout-temp", type=float, default=0.35)
    parser.add_argument("--dagger-prob", type=float, default=0.35)
    parser.add_argument("--critic-coef", type=float, default=0.5)
    parser.add_argument("--resume-optimizer", action="store_true")
    parser.add_argument("--const-lr", action="store_true")
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--eval-matches", type=int, default=64)
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=9101)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    boards, mechs = default_training_assets(args.preset)
    team_sizes = parse_team_sizes(args.team_sizes)

    teacher_paths = [Path(x.strip()) for x in args.teachers.split(",") if x.strip()]
    teachers = [load_checkpoint(p, device)[0] for p in teacher_paths]
    print(f"Loaded {len(teachers)} PoE teachers: {[p.name for p in teacher_paths]}", flush=True)

    student, ckpt_raw = load_checkpoint(args.student_init, device)
    print(
        f"Initialized student (d={student.hidden_dim}, K={student.encoder.num_latent_queries}) "
        f"from {args.student_init.name}",
        flush=True,
    )
    opt_state = ckpt_raw.get("optimizer_state_dict") if args.resume_optimizer else None

    distill_poe_student(
        teachers=teachers,
        student=student,
        board_paths=boards,
        mech_paths=mechs,
        device=device,
        team_size=args.team_size,
        team_sizes=team_sizes,
        max_team_size=args.max_team_size,
        num_envs=args.num_envs,
        rounds=args.rounds,
        steps_per_round=args.steps_per_round,
        batch_size=args.batch_size,
        lr=args.lr,
        rollout_temp=args.rollout_temp,
        dagger_prob=args.dagger_prob,
        critic_coef=args.critic_coef,
        bot_profile=args.bot_profile,
        eval_every=args.eval_every,
        eval_matches=args.eval_matches,
        checkpoint_path=args.out,
        resume_opt_state=opt_state,
        const_lr=args.const_lr,
        seed=args.seed,
        max_rounds=args.max_rounds,
    )


if __name__ == "__main__":
    main()
