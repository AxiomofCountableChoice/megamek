#!/usr/bin/env python3
"""
Stage 0 Behavioral Cloning (BC) CLI for BattleTech Classic.

Supports:
  - `--source rust` (default): High-throughput native Rust tactical heuristic bot
    demonstration generation + pure teacher-forcing CE & scalar Critic MC warm-start
    across arbitrary 1v1..4v4+ lances.
  - `--source megamek`: Offline MegaMek `.pt` trajectory dataset BC training.
  - `--ablate`: Empirical encoder stage ablation (`hgt_stages=(4,2)` vs `(2,2)` vs `(2,2,2)`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.agent import MegaMekAgent
from training.bc import (
    generate_rust_bot_bc_dataset,
    run_bc_epoch,
    run_encoder_ablation,
    train_bc_from_megamek,
)
from training.common import (
    default_training_assets,
    evaluate_vs_rust_bot,
    load_checkpoint,
    parse_stages,
    parse_team_sizes,
    save_checkpoint_atomic,
    warm_start_expand_checkpoint,
)
from training.config import apply_config_to_parser, resolve_device


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(description="Stage 0 Behavioral Cloning (BC) Trainer")
    parser.add_argument("--config", type=Path, default=None, help="Path to centralized TOML training config")
    parser.add_argument("--dump-config", action="store_true", help="Print resolved hyperparameters as JSON and exit")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--source", choices=["rust", "megamek"], default="rust")
    parser.add_argument("--ablate", action="store_true", help="Run HGT stage ablation instead of BC training")
    parser.add_argument("--preset", choices=["fast", "standard", "extended", "combined_arms"], default="extended")
    parser.add_argument("--map-size", choices=["1sheet", "2sheet", "mixed", "1sheet_heldout", "2sheet_heldout", "mixed_heldout"], default="1sheet", help="Board pool: 1sheet, 2sheet, mixed, or heldout")
    parser.add_argument("--map-pool", choices=["core10", "full_corpus", "full_plus_random"], default="core10", help="Official/procedural map corpus pool")
    parser.add_argument("--unit-pool", choices=["core32", "full_3025", "full_3025_heldout", "full_3025_all"], default="core32", help="IntroTech 3025/3039 unit roster pool")
    parser.add_argument("--stitch-prob", type=float, default=0.0, help="Probability of on-the-fly horizontal 2-sheet stitching in Rust (mixed/2sheet)")
    parser.add_argument("--asymmetric-prob", type=float, default=0.0, help="Probability of sampling physics-derived 6-archetype asymmetric Combined-Arms matchups")
    parser.add_argument("--freeform-bv-prob", type=float, default=0.0, help="Probability of sampling free-form independent n0,n1 in {1..6} BV2-balanced matchups")
    parser.add_argument("--center-control-weight", type=float, default=0.0, help="Strictly-terminal zero-sum cumulative center-control tiebreak weight in [0, 1]")
    parser.add_argument("--use-deployment", action="store_true", default=False, help="Enable alternating edge-zone GamePhase.DEPLOYMENT")
    parser.add_argument("--no-use-deployment", dest="use_deployment", action="store_false")
    parser.add_argument("--force-mix", choices=["uniform", "combined_arms"], default="uniform")
    parser.add_argument(
        "--skill-diversity",
        action="store_true",
        default=False,
        help="Enable per-unit mixed + TechManual p.315 BV2-balanced pilot skills ({2/3, 3/4, 4/5, 5/6}) in rust-sim",
    )
    parser.add_argument("--no-skill-diversity", dest="skill_diversity", action="store_false")
    parser.add_argument(
        "--max-gpu-temp",
        type=int,
        default=54,
        help="Active GPU core ceiling (°C) to keep core & GDDR7 memory strictly < 60°C (0=disable)",
    )
    parser.add_argument("--team-size", type=int, default=2)
    parser.add_argument(
        "--team-sizes",
        type=str,
        default=None,
        help="Optional weighted comma-separated team sizes (e.g. '1,2,2,3,3,4,4')",
    )
    parser.add_argument(
        "--bot-profile",
        choices=[
            "princess",
            "hard_tactical",
            "caspar",
            "princess_varied",
            "aggressive_swarm",
            "ruthless_flanker",
            "cautious_sniper",
            "legacy",
        ],
        default="princess",
    )
    parser.add_argument("--bot-temp", type=float, default=0.05)
    parser.add_argument("--winners-only", action="store_true", default=False, help="Keep only winning-side BC trajectories")
    parser.add_argument("--no-winners-only", dest="winners_only", action="store_false")
    parser.add_argument("--samples", type=int, default=60000)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--bv-weight", type=float, default=0.0)
    parser.add_argument("--critic-weight", type=float, default=0.25)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-latent-queries", type=int, default=48)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-val-queries", type=int, default=4)
    parser.add_argument("--hgt-stages", type=str, default="4,2")
    parser.add_argument("--use-move-unit-cross-attn", action="store_true", default=True)
    parser.add_argument("--no-move-unit-cross-attn", dest="use_move_unit_cross_attn", action="store_false")
    parser.add_argument("--eval-matches", type=int, default=64)
    parser.add_argument("--dataset-dir", type=Path, default=SCRIPT_DIR / "data" / "bc_trajectories")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument(
        "--warm-start-from",
        type=Path,
        default=None,
        help="Optional narrower-schema checkpoint (e.g. 89/21 -> 99/23) to curriculum warm-start expand",
    )
    parser.add_argument("--checkpoint", type=Path, default=SCRIPT_DIR / "model_objects" / "bc_agent.pt")
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--max-rounds-2sheet", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    loaded_cfg = apply_config_to_parser(parser, pre_args.config)
    args = parser.parse_args()

    if args.dump_config:
        serializable = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        print(json.dumps(serializable, indent=2, sort_keys=True), flush=True)
        return

    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    board_paths, mech_paths = default_training_assets(
        args.preset, map_size=args.map_size, map_pool=args.map_pool, unit_pool=args.unit_pool
    )
    stages = parse_stages(args.hgt_stages)
    team_sizes = parse_team_sizes(args.team_sizes)
    ts_desc = f"multi{team_sizes}" if team_sizes else f"{args.team_size}v{args.team_size}"

    if loaded_cfg is not None:
        print(loaded_cfg.summary_str(), flush=True)
    print(
        f"train_bc | device={device} | source={args.source} | {ts_desc} | preset={args.preset} | units={args.unit_pool}({len(mech_paths)}) | "
        f"map={args.map_pool}/{args.map_size} ({len(board_paths)} boards, stitch={args.stitch_prob:.2f}) | "
        f"gamma={args.gamma} | bot={args.bot_profile} | d={args.hidden_dim} K={args.num_latent_queries} stages={stages}",
        flush=True,
    )

    if args.ablate:
        run_encoder_ablation(
            board_paths,
            mech_paths,
            device=device,
            team_size=args.team_size,
            team_sizes=team_sizes,
            num_samples=args.samples,
            epochs=args.epochs,
            hidden_dim=args.hidden_dim,
            num_latent_queries=args.num_latent_queries,
            num_heads=args.num_heads,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        return

    if args.warm_start_from is not None and args.warm_start_from.is_file():
        agent, _ = warm_start_expand_checkpoint(args.warm_start_from, device)
    elif args.load is not None and args.load.is_file():
        agent, _ = load_checkpoint(args.load, device)
        print(f"Loaded initial weights from {args.load}", flush=True)
    else:
        torch.manual_seed(args.seed)
        agent = MegaMekAgent(
            hidden_dim=args.hidden_dim,
            num_latent_queries=args.num_latent_queries,
            hgt_stages=stages,
            num_heads=args.num_heads,
            num_val_queries=args.num_val_queries,
            use_move_unit_cross_attn=bool(args.use_move_unit_cross_attn),
        ).to(device)

    n_params = sum(p.numel() for p in agent.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M (schema={agent.schema_version})", flush=True)

    if args.source == "megamek":
        train_bc_from_megamek(
            agent=agent,
            dataset_dir=args.dataset_dir,
            checkpoint_path=args.checkpoint,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            critic_weight=args.critic_weight,
            seed=args.seed,
        )
        return

    print(
        f"\n=== Stage 0: Rust-Bot Behavioral Cloning ({args.samples} samples, {args.epochs} epochs) ===",
        flush=True,
    )
    t0 = time.perf_counter()
    bc_dataset = generate_rust_bot_bc_dataset(
        board_paths,
        mech_paths,
        num_samples=args.samples,
        team_size=args.team_size,
        team_sizes=team_sizes,
        num_envs=max(8, args.num_envs),
        gamma=args.gamma,
        bv_weight=args.bv_weight,
        bot_temperature=args.bot_temp,
        bot_profile=args.bot_profile,
        winners_only=args.winners_only,
        seed=args.seed,
        max_rounds=args.max_rounds,
        max_rounds_2sheet=args.max_rounds_2sheet,
        use_deployment=args.use_deployment,
        force_mix=args.force_mix,
        skill_diversity=args.skill_diversity,
        stitch_prob=args.stitch_prob,
        asymmetric_prob=args.asymmetric_prob,
        freeform_bv_prob=args.freeform_bv_prob,
        center_control_weight=args.center_control_weight,
    )
    print(f"Generated {len(bc_dataset)} BC samples in {time.perf_counter() - t0:.2f}s.", flush=True)

    split = int(0.90 * len(bc_dataset))
    train_set, val_set = bc_dataset[:split], bc_dataset[split:]
    optimizer = torch.optim.AdamW(agent.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.1
    )
    rng = random.Random(args.seed)
    best_val_ce = float("inf")
    latest_path = args.checkpoint.with_name(args.checkpoint.stem + "_latest" + args.checkpoint.suffix)

    for ep in range(1, args.epochs + 1):
        tr = run_bc_epoch(
            agent,
            train_set,
            optimizer,
            args.batch_size,
            device,
            critic_weight=args.critic_weight,
            rng=rng,
            max_gpu_temp=args.max_gpu_temp,
        )
        va = run_bc_epoch(
            agent,
            val_set,
            None,
            args.batch_size,
            device,
            critic_weight=args.critic_weight,
            max_gpu_temp=args.max_gpu_temp,
        )
        scheduler.step()
        print(
            f"  [BC ep {ep:2d}/{args.epochs}] "
            f"tr_CE={tr['ce_loss']:.4f} tr_Top1={tr['top1_acc']:.2%} | "
            f"val_CE={va['ce_loss']:.4f} val_Top1={va['top1_acc']:.2%} val_Top3={va['top3_acc']:.2%} "
            f"val_MSE={va['critic_mse']:.4f} ||w||={va['weight_norm']:.1f} ({tr['graphs_per_sec']:.0f} g/s)",
            flush=True,
        )
        meta = {
            "stage": "bc",
            "epoch": ep,
            "val_ce": va["ce_loss"],
            "val_top1": va["top1_acc"],
            "val_top3": va["top3_acc"],
            "weight_norm": va["weight_norm"],
        }
        save_checkpoint_atomic(latest_path, agent, optimizer, meta=meta)
        if va["ce_loss"] < best_val_ce:
            best_val_ce = va["ce_loss"]
            save_checkpoint_atomic(args.checkpoint, agent, optimizer, meta=meta)

    if args.eval_matches > 0:
        best_agent, _ = load_checkpoint(args.checkpoint, device)
        ev0 = evaluate_vs_rust_bot(
            best_agent,
            board_paths,
            mech_paths,
            num_matches=args.eval_matches,
            team_size=args.team_size,
            team_sizes=team_sizes,
            device=device,
            bot_profile=args.bot_profile,
            seed=8888,
            max_rounds=args.max_rounds,
            use_deployment=args.use_deployment,
            force_mix=args.force_mix,
            skill_diversity=args.skill_diversity,
            stitch_prob=args.stitch_prob,
            asymmetric_prob=args.asymmetric_prob,
            freeform_bv_prob=args.freeform_bv_prob,
        )
        print(
            f"  >>> Post-BC EVAL vs Rust Bot ({int(ev0['matches'])} matches): "
            f"WinRate={ev0['win_rate']:.1%} (Score={ev0['score_rate']:.1%})",
            flush=True,
        )


if __name__ == "__main__":
    main()
