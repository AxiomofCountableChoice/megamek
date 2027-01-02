#!/usr/bin/env python3
"""
Unified BattleTech RL CLI: Stage 1 (Stationary MDP vs. Rust Bot or Live MegaMek) &
Stage 2 (AlphaStar-Style 3-Role Nash Self-Play League).

Runs Pure 1-Pass Macro-Level IMPALA V-Trace + Exact Prefix Radon–Nikodym Macro-Action
Entropy over pinned host-RAM `RolloutChunk` queues (`--max-lag 0` strict sync on-policy,
`--max-lag 1` 1-step prefetch async CPU/GPU overlap) and swappable `BatchedEnvBackend`
(`--backend rust` or `--backend megamek`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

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
    warm_start_expand_checkpoint,
)
from training.config import apply_config_to_parser, resolve_device
from training.rl_loops import train_stage1_vs_bot, train_stage2_league


def _parse_role_weights(spec: Optional[str]) -> Optional[Dict[str, int]]:
    if not spec:
        return None
    out: Dict[str, int] = {}
    for item in spec.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k.strip()] = max(1, int(v.strip()))
    return out or None


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(
        description="Unified Sync/Async Pure-IMPALA & 3-Role Nash League RL Trainer"
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to centralized TOML training config")
    parser.add_argument("--dump-config", action="store_true", help="Print resolved hyperparameters as JSON and exit")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--stage", choices=["stage1", "league", "full"], default="stage1")
    parser.add_argument("--backend", choices=["rust", "megamek"], default="rust")
    parser.add_argument("--max-lag", type=int, default=1, help="0=strict sync on-policy, 1=1-step prefetch async")
    parser.add_argument("--num-actors", type=int, default=1, help="Number of concurrent Stage 1 actor threads")
    parser.add_argument("--preset", choices=["fast", "standard", "extended", "combined_arms"], default="extended")
    parser.add_argument("--map-size", choices=["1sheet", "2sheet", "mixed", "1sheet_heldout", "2sheet_heldout", "mixed_heldout"], default="1sheet", help="Board pool: 1sheet, 2sheet, mixed, or heldout")
    parser.add_argument("--map-pool", choices=["core10", "full_corpus", "full_plus_random"], default="core10", help="Official/procedural map corpus pool")
    parser.add_argument("--unit-pool", choices=["core32", "full_3025", "full_3025_heldout", "full_3025_all"], default="core32", help="IntroTech 3025/3039 unit roster pool")
    parser.add_argument("--stitch-prob", type=float, default=0.0, help="Probability of on-the-fly horizontal 2-sheet stitching in Rust")
    parser.add_argument("--asymmetric-prob", type=float, default=0.0, help="Probability of sampling physics-derived 6-archetype asymmetric Combined-Arms matchups (incl. 2v4..3v6)")
    parser.add_argument("--freeform-bv-prob", type=float, default=0.0, help="Probability of sampling completely free-form independent n0,n1 in {1..6} BV2-balanced battles (complement is exact mirror)")
    parser.add_argument("--center-control-weight", type=float, default=0.0, help="Strictly-terminal zero-sum R_180-invariant cumulative center-control tiebreak payoff weight in [0, 1]")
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
        help="Active GPU core temperature ceiling (°C) to keep core & GDDR7 memory strictly < 60°C (0=disable)",
    )
    parser.add_argument("--team-size", type=int, default=4)
    parser.add_argument(
        "--team-sizes",
        type=str,
        default=None,
        help="Weighted comma-separated multi-scale team sizes (e.g. '1,2,2,3,3,4,4,5,5')",
    )
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-latent-queries", type=int, default=48)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-val-queries", type=int, default=4)
    parser.add_argument("--hgt-stages", type=str, default="4,2")
    parser.add_argument("--use-move-unit-cross-attn", action="store_true", default=True)
    parser.add_argument("--no-move-unit-cross-attn", dest="use_move_unit_cross_attn", action="store_false")
    parser.add_argument("--num-envs", type=int, default=48)
    parser.add_argument("--unroll-len", type=int, default=32)
    parser.add_argument("--stage1-updates", type=int, default=200)
    parser.add_argument("--league-updates", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--envs-per-step", type=int, default=8)
    parser.add_argument("--accum-chunks", action="store_true", default=True)
    parser.add_argument("--no-accum-chunks", dest="accum_chunks", action="store_false")
    parser.add_argument("--grad-checkpoint", action="store_true", default=False, help="Enable activation checkpointing across ResidualHGTLayer blocks to cut backward VRAM by ~50%%")
    parser.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    parser.add_argument(
        "--chunks-per-update",
        type=int,
        default=1,
        help="Number of RolloutChunks accumulated into one AdamW optimizer step (M_eff = num_envs * unroll_len * chunks_per_update)",
    )
    parser.add_argument("--lr", type=float, default=8.0e-5)
    parser.add_argument(
        "--input-proj-lr-mult",
        type=float,
        default=1.0,
        help="Discriminative LR multiplier on unit_proj & expanded LOSThreat edge projections during warm-start calibration",
    )
    parser.add_argument("--exploiter-lr", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--const-lr", action="store_true", default=False)
    parser.add_argument("--no-const-lr", dest="const_lr", action="store_false")
    parser.add_argument("--resume-optimizer", action="store_true", default=False)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--entropy-coef", type=float, default=0.0003)
    parser.add_argument("--entropy-coef-final", type=float, default=None)
    parser.add_argument("--exploiter-entropy-coef", type=float, default=None, help="Optional dedicated Prefix-RN entropy bonus for Stage 2 Exploiters")
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="Layer-3 Borkar MTSA moving-anchor Prefix-RN Reverse KL penalty (MDPO / R-NaD)",
    )
    parser.add_argument(
        "--exploiter-kl-coef",
        type=float,
        default=None,
        help="Optional separate Reverse-KL penalty for Stage 2 Exploiters (default: 0.5 * kl_coef)",
    )
    parser.add_argument(
        "--ref-ema-alpha",
        type=float,
        default=0.03,
        help="Polyak EMA step size alpha_ref for moving magnetic anchor theta_ref",
    )
    parser.add_argument(
        "--exploiter-ref-ema-alpha",
        type=float,
        default=0.05,
        help="Polyak EMA step size alpha_ref for Stage 2 Exploiters",
    )
    parser.add_argument(
        "--critic-lr-mult",
        type=float,
        default=2.5,
        help="Layer-1 > Layer-2 Borkar timescale separation: Critic head LR multiplier vs. shared encoder/actor",
    )
    parser.add_argument(
        "--paired-mirror-train",
        action="store_true",
        default=False,
        help="Enable antithetic paired_mirror=True side-swapped rollout pairs in training for variance reduction",
    )
    parser.add_argument("--no-paired-mirror-train", dest="paired_mirror_train", action="store_false")
    parser.add_argument("--critic-coef", type=float, default=1.0)
    parser.add_argument("--critic-warmup-updates", type=int, default=0)
    parser.add_argument("--trace-lambda", type=float, default=0.95)
    parser.add_argument("--clip-rho", dest="clip_rho_threshold", type=float, default=1.0)
    parser.add_argument("--clip-c", dest="clip_c_threshold", type=float, default=1.0)
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--normalize-adv", action="store_true", default=True)
    parser.add_argument("--no-normalize-adv", dest="normalize_adv", action="store_false")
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
        default="princess_varied",
    )
    parser.add_argument("--bv-weight", type=float, default=0.15)
    parser.add_argument("--bv-weight-final", type=float, default=None)
    parser.add_argument("--kill-weight", type=float, default=0.50)
    parser.add_argument("--kill-weight-final", type=float, default=None)
    parser.add_argument("--bv-init", type=float, default=0.0)
    parser.add_argument("--bv-final", type=float, default=0.0)
    parser.add_argument("--kill-init", type=float, default=0.0)
    parser.add_argument("--kill-final", type=float, default=0.0)
    parser.add_argument("--lam-bc-init", type=float, default=0.0)
    parser.add_argument("--bc-samples", type=int, default=0)
    parser.add_argument("--bc-warmup-updates", type=int, default=0)
    parser.add_argument("--bc-decay-updates", type=int, default=60)
    parser.add_argument(
        "--psi-prob",
        type=float,
        default=None,
        help="PSI mid-game reset probability (default: 0.15 for stage1, 0.0 for Stage 2 league)",
    )

    # Track C: 3-Role AlphaStar Nash Self-Play League controls
    parser.add_argument("--league-mode", choices=["nash", "elo"], default="nash")
    parser.add_argument(
        "--league-roles",
        type=str,
        default=None,
        help="Comma-separated roles (default for nash: 'main,main_exploiter,league_exploiter')",
    )
    parser.add_argument(
        "--role-weights",
        type=str,
        default="main=2,main_exploiter=1,league_exploiter=1",
        help="Weighted round-robin GPU step schedule (e.g. 'main=2,main_exploiter=1,league_exploiter=1')",
    )
    parser.add_argument("--exploiter-prior", type=Path, default=None, help="Clean Stage-1 prior ckpt for Exploiter resets")
    parser.add_argument("--league-dir", type=Path, default=None, help="Directory for persistent snapshots, league_state.json, and league_history.jsonl")
    parser.add_argument("--anchor-prob", type=float, default=0.25)
    parser.add_argument("--mirror-prob", type=float, default=0.15)
    parser.add_argument(
        "--nash-br-prob",
        type=float,
        default=0.0,
        help="Probability Main samples directly from unified-pool Empirical Nash BR (0.0=legacy buckets, 0.50=PSRO-first unified pool)",
    )
    parser.add_argument(
        "--pfsp-p-exp",
        type=float,
        default=2.0,
        help="PFSP f_hard exponent p in (1 - win_prob)^p + min_weight (3.0 recommended for sharp prioritization)",
    )
    parser.add_argument(
        "--pfsp-min-weight",
        type=float,
        default=0.10,
        help="PFSP additive floor epsilon in (1 - win_prob)^p + epsilon (0.02 recommended so strong opponents aren't flattened)",
    )
    parser.add_argument(
        "--bootstrap-anchor-eval-matches",
        type=int,
        default=0,
        help="Optional fast u=0 stationary CRN anchor seeding matches per anchor (plus pure-CPU 6x6 anchor crossplay) so Nash is dense before update 1",
    )
    parser.add_argument("--exploiter-focus-prob", type=float, default=0.15)
    parser.add_argument("--exploiter-mirror-prob", type=float, default=0.15)
    parser.add_argument("--exploiter-pbrs-warmup-updates", type=int, default=15)
    parser.add_argument("--exploiter-pbrs-bv", type=float, default=0.08)
    parser.add_argument("--exploiter-pbrs-kill", type=float, default=0.25)
    parser.add_argument("--use-archetype-anchors", action="store_true", default=True)
    parser.add_argument("--no-archetype-anchors", dest="use_archetype_anchors", action="store_false")
    parser.add_argument("--include-legacy-anchor", action="store_true", default=False)
    parser.add_argument("--snapshot-every", type=int, default=12)
    parser.add_argument("--min-exploiter-updates", type=int, default=24)
    parser.add_argument("--max-exploiter-updates", type=int, default=60)
    parser.add_argument("--rolling-window", type=int, default=64)
    parser.add_argument("--main-exploiter-threshold", type=float, default=0.60)
    parser.add_argument("--league-exploiter-threshold", type=float, default=0.65)
    parser.add_argument(
        "--exploiter-div-h2-coef",
        type=float,
        default=0.0,
        help="Exploiter-only Prefix-RN Squared Hellinger action repulsion weight (annealed -> 0; Main always 0.0)",
    )
    parser.add_argument(
        "--exploiter-div-rff-coef",
        type=float,
        default=0.0,
        help="Exploiter-only Full-Graph Random-GNN RFF GP posterior std reward scale (annealed -> 0; Main always 0.0)",
    )
    parser.add_argument(
        "--exploiter-div-anneal-frac",
        type=float,
        default=0.65,
        help="Fraction of max_exploiter_updates over which Exploiter diversity bonuses linearly anneal to 0.0",
    )
    parser.add_argument(
        "--exploiter-meta-mode",
        choices=["off", "gp_ucb", "discrete_ucb"],
        default="off",
        help="Outer-loop 1D CARA risk-attitude meta-controller mode for Stage 2 Exploiters (Main always pure +1/0/-1)",
    )
    parser.add_argument(
        "--exploiter-meta-gamma",
        type=float,
        default=0.85,
        help="Non-stationary forgetting factor gamma_meta in (0, 1] for outer-loop 1D CARA GP-UCB",
    )
    parser.add_argument(
        "--exploiter-meta-ucb-beta",
        type=float,
        default=1.5,
        help="Exploration coefficient beta_UCB for outer-loop 1D CARA GP-UCB",
    )
    parser.add_argument(
        "--plr-replay-prob",
        type=float,
        default=0.0,
        help="Zero-transition Prioritized Level Replay (PLR) replay probability in [0, 1] (0.0=disabled, 0.50=50/50 fresh/replay)",
    )
    parser.add_argument(
        "--plr-capacity",
        type=int,
        default=2048,
        help="Max stored deterministic pair_seed levels in PLRLevelStore (~32 bytes/level)",
    )
    parser.add_argument(
        "--plr-staleness-coef",
        type=float,
        default=0.25,
        help="PLR staleness mixture weight rho in P = (1 - rho)*P_S + rho*P_C",
    )
    parser.add_argument(
        "--online-payoff-decay",
        type=float,
        default=0.98,
        help="EWMA discount lambda in (0, 1] for non-stationary active learners' online PayoffMatrix",
    )
    parser.add_argument(
        "--tournament-matches",
        type=int,
        default=32,
        help="Deterministic (temp=0) mirrored H2H matches per opponent in periodic League tournaments (0=skip)",
    )
    parser.add_argument(
        "--tournament-top-k",
        type=int,
        default=5,
        help="Max historical main_snap opponents included in each periodic deterministic tournament",
    )
    parser.add_argument(
        "--crossplay-matches",
        type=int,
        default=32,
        help="Cached stationary snapshot-vs-snapshot mirrored CRN cross-play matches in eval_payoff (0=skip)",
    )
    parser.add_argument(
        "--tournament-only",
        action="store_true",
        help="Run a standalone deterministic round-robin tournament + eval checkpoint without training updates",
    )
    parser.add_argument(
        "--render-dashboard",
        type=Path,
        default=None,
        help="Optional HTML output path auto-rendered after every League evaluation checkpoint",
    )

    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--eval-matches", type=int, default=96)
    parser.add_argument("--eval-zero-shot-4v4", action="store_true", default=False)
    parser.add_argument("--no-eval-zero-shot-4v4", dest="eval_zero_shot_4v4", action="store_false")
    parser.add_argument("--eval-5v5", action="store_true", default=False)
    parser.add_argument("--no-eval-5v5", dest="eval_5v5", action="store_false")
    parser.add_argument("--checkpoint", type=Path, default=SCRIPT_DIR / "model_objects" / "rl_agent.pt")
    parser.add_argument("--load", type=Path, default=None)
    parser.add_argument("--warm-start-from", type=Path, default=None, help="Zero-init expand narrower node/edge projections from prior checkpoint")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--export-replay", type=Path, default=None)
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument(
        "--max-rounds-2sheet",
        type=int,
        default=None,
        help="Optional explicit round cap on 2-sheet (32x17) boards (default None -> max(max_rounds, 45))",
    )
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

    loaded_opt_state = None
    if args.warm_start_from is not None and args.warm_start_from.is_file():
        agent, _ = warm_start_expand_checkpoint(args.warm_start_from, device)
    elif args.load is not None and args.load.is_file():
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
            use_move_unit_cross_attn=bool(args.use_move_unit_cross_attn),
            grad_checkpoint=bool(args.grad_checkpoint),
        ).to(device)
    agent.set_grad_checkpoint(bool(args.grad_checkpoint))

    exploiter_prior_sd = None
    if args.exploiter_prior is not None and args.exploiter_prior.is_file():
        prior_ckpt = torch.load(args.exploiter_prior, map_location="cpu", weights_only=False)
        exploiter_prior_sd = prior_ckpt["model_state_dict"]
        print(f"Loaded Exploiter reset prior from {args.exploiter_prior}", flush=True)

    n_params = sum(p.numel() for p in agent.parameters())
    m_eff = int(args.num_envs) * int(args.unroll_len) * max(1, int(args.chunks_per_update))
    if loaded_cfg is not None:
        print(loaded_cfg.summary_str(), flush=True)
    print(
        f"train_rl | device={device} | backend={args.backend} | max_lag={args.max_lag} | "
        f"stage={args.stage} | {ts_desc} | preset={args.preset} | units={args.unit_pool}({len(mech_paths)}) | map={args.map_pool}/{args.map_size} "
        f"({len(board_paths)} boards, stitch={args.stitch_prob:.2f}, asym={args.asymmetric_prob:.2f}, ff={args.freeform_bv_prob:.2f}, cc_w={args.center_control_weight:.2f}) | "
        f"plr={args.plr_replay_prob:.2f} gckpt={args.grad_checkpoint} | "
        f"skill_div={args.skill_diversity} | max_gpu={args.max_gpu_temp}C | bot={args.bot_profile} | "
        f"params={n_params/1e6:.2f}M (d={agent.hidden_dim}, K={agent.encoder.num_latent_queries}) | "
        f"gamma={args.gamma} lam={args.trace_lambda} clips=({args.clip_rho_threshold},{args.clip_c_threshold}) | "
        f"pure-1pass-IMPALA+PrefixRN unroll={args.unroll_len} M_eff={m_eff} ({args.num_envs}x{args.unroll_len}x{args.chunks_per_update})",
        flush=True,
    )

    if args.stage in ("stage1", "full"):
        print("\n=== Stage 1: Unified Sync/Async Pure-IMPALA + Prefix-RN Entropy ===", flush=True)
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
                use_deployment=args.use_deployment,
                force_mix=args.force_mix,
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
            entropy_coef_final=args.entropy_coef_final,
            critic_coef=args.critic_coef,
            lam_bc_init=args.lam_bc_init,
            bc_warmup_updates=args.bc_warmup_updates,
            bc_decay_updates=args.bc_decay_updates,
            bv_weight=args.bv_weight,
            bv_weight_final=args.bv_weight_final,
            kill_weight=args.kill_weight,
            kill_weight_final=args.kill_weight_final,
            psi_prob=0.15 if args.psi_prob is None else float(args.psi_prob),
            bot_profile=args.bot_profile,
            eval_every=args.eval_every,
            eval_matches=args.eval_matches,
            eval_zero_shot_4v4=args.eval_zero_shot_4v4,
            eval_5v5=args.eval_5v5,
            critic_warmup_updates=args.critic_warmup_updates,
            trace_lambda=args.trace_lambda,
            clip_rho_threshold=args.clip_rho_threshold,
            clip_c_threshold=args.clip_c_threshold,
            max_grad_norm=args.max_grad_norm,
            weight_decay=args.weight_decay,
            rollout_temperature=args.rollout_temp,
            normalize_adv=args.normalize_adv,
            envs_per_step=args.envs_per_step,
            accum_chunks=args.accum_chunks,
            chunks_per_update=args.chunks_per_update,
            max_lag=args.max_lag,
            num_actors=args.num_actors,
            backend_kind=args.backend,
            megamek_preset=args.preset,
            checkpoint_path=args.checkpoint,
            resume_opt_state=loaded_opt_state,
            const_lr=args.const_lr,
            log_dir=args.log_dir,
            seed=args.seed,
            max_rounds=args.max_rounds,
            max_rounds_2sheet=args.max_rounds_2sheet,
            use_deployment=args.use_deployment,
            force_mix=args.force_mix,
            skill_diversity=args.skill_diversity,
            max_gpu_temp=args.max_gpu_temp,
            input_proj_lr_mult=args.input_proj_lr_mult,
            critic_lr_mult=args.critic_lr_mult,
            kl_coef=args.kl_coef,
            ref_ema_alpha=args.ref_ema_alpha,
            paired_mirror_train=args.paired_mirror_train,
            stitch_prob=args.stitch_prob,
            asymmetric_prob=args.asymmetric_prob,
            freeform_bv_prob=args.freeform_bv_prob,
            center_control_weight=args.center_control_weight,
            plr_replay_prob=args.plr_replay_prob,
            plr_capacity=args.plr_capacity,
            plr_staleness_coef=args.plr_staleness_coef,
            exploiter_div_h2_coef=args.exploiter_div_h2_coef,
            exploiter_div_rff_coef=args.exploiter_div_rff_coef,
            exploiter_div_anneal_frac=args.exploiter_div_anneal_frac,
        )

    if args.stage in ("league", "full"):
        roles_list = (
            [r.strip() for r in args.league_roles.split(",") if r.strip()]
            if args.league_roles
            else None
        )
        print(
            f"\n=== Stage 2: {args.league_mode.upper()} Self-Play League "
            f"(roles={roles_list or args.league_mode}, max_lag={args.max_lag}, anchor={args.bot_profile}) ===",
            flush=True,
        )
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
            chunks_per_update=args.chunks_per_update,
            max_lag=args.max_lag,
            lr=args.lr,
            exploiter_lr=args.exploiter_lr,
            gamma=args.gamma,
            entropy_coef=args.entropy_coef,
            entropy_coef_final=args.entropy_coef_final,
            exploiter_entropy_coef=args.exploiter_entropy_coef,
            critic_coef=args.critic_coef,
            bv_weight_init=args.bv_init,
            bv_weight_final=args.bv_final,
            kill_weight_init=args.kill_init,
            kill_weight_final=args.kill_final,
            psi_prob=0.0 if args.psi_prob is None else float(args.psi_prob),
            bot_profile=args.bot_profile,
            include_legacy_anchor=args.include_legacy_anchor,
            use_archetype_anchors=args.use_archetype_anchors,
            anchor_prob=args.anchor_prob,
            mirror_prob=args.mirror_prob,
            nash_br_prob=args.nash_br_prob,
            pfsp_p_exp=args.pfsp_p_exp,
            pfsp_min_weight=args.pfsp_min_weight,
            bootstrap_anchor_eval_matches=args.bootstrap_anchor_eval_matches,
            exploiter_focus_prob=args.exploiter_focus_prob,
            exploiter_mirror_prob=args.exploiter_mirror_prob,
            exploiter_pbrs_warmup_updates=args.exploiter_pbrs_warmup_updates,
            exploiter_pbrs_bv=args.exploiter_pbrs_bv,
            exploiter_pbrs_kill=args.exploiter_pbrs_kill,
            snapshot_every=args.snapshot_every,
            critic_warmup_updates=args.critic_warmup_updates,
            trace_lambda=args.trace_lambda,
            clip_rho_threshold=args.clip_rho_threshold,
            clip_c_threshold=args.clip_c_threshold,
            max_grad_norm=args.max_grad_norm,
            weight_decay=args.weight_decay,
            normalize_adv=args.normalize_adv,
            league_mode=args.league_mode,
            roles=roles_list,
            role_weights=_parse_role_weights(args.role_weights),
            exploiter_prior_state_dict=exploiter_prior_sd,
            min_exploiter_updates=args.min_exploiter_updates,
            max_exploiter_updates=args.max_exploiter_updates,
            rolling_window=args.rolling_window,
            main_exploiter_win_threshold=args.main_exploiter_threshold,
            league_exploiter_win_threshold=args.league_exploiter_threshold,
            online_payoff_decay=args.online_payoff_decay,
            tournament_matches=args.tournament_matches,
            tournament_top_k=args.tournament_top_k,
            crossplay_matches=args.crossplay_matches,
            tournament_only=args.tournament_only,
            dashboard_path=args.render_dashboard,
            league_dir=args.league_dir,
            eval_every=args.eval_every,
            eval_matches=args.eval_matches,
            eval_zero_shot_4v4=args.eval_zero_shot_4v4,
            eval_5v5=args.eval_5v5,
            checkpoint_path=args.checkpoint,
            resume_opt_state=loaded_opt_state if args.stage == "league" else None,
            const_lr=args.const_lr,
            log_dir=args.log_dir,
            seed=args.seed + 100,
            max_rounds=args.max_rounds,
            max_rounds_2sheet=args.max_rounds_2sheet,
            use_deployment=args.use_deployment,
            force_mix=args.force_mix,
            skill_diversity=args.skill_diversity,
            max_gpu_temp=args.max_gpu_temp,
            critic_lr_mult=args.critic_lr_mult,
            kl_coef=args.kl_coef,
            exploiter_kl_coef=args.exploiter_kl_coef,
            ref_ema_alpha=args.ref_ema_alpha,
            exploiter_ref_ema_alpha=args.exploiter_ref_ema_alpha,
            paired_mirror_train=args.paired_mirror_train,
            stitch_prob=args.stitch_prob,
            asymmetric_prob=args.asymmetric_prob,
            freeform_bv_prob=args.freeform_bv_prob,
            center_control_weight=args.center_control_weight,
            plr_replay_prob=args.plr_replay_prob,
            plr_capacity=args.plr_capacity,
            plr_staleness_coef=args.plr_staleness_coef,
            exploiter_div_h2_coef=args.exploiter_div_h2_coef,
            exploiter_div_rff_coef=args.exploiter_div_rff_coef,
            exploiter_div_anneal_frac=args.exploiter_div_anneal_frac,
            exploiter_meta_mode=args.exploiter_meta_mode,
            exploiter_meta_gamma=args.exploiter_meta_gamma,
            exploiter_meta_ucb_beta=args.exploiter_meta_ucb_beta,
        )
        print(
            f"Stage 2 League complete: DetElo={res_l['det_main_elo']:.1f}±{1.96 * res_l['det_main_elo_se']:.1f} "
            f"(OnlineElo={res_l['main_elo']:.1f}), "
            f"DetExpl={res_l['det_nash_exploitability']:+.3f} ({res_l['det_hardest_opponent']}), "
            f"bestWR={res_l['best_win_rate']:.1%}, graduations={len(res_l['graduations'])}, "
            f"pool={res_l['members']}",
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
            use_deployment=args.use_deployment,
        )
        print(f"Exported Policy vs Rust Bot HTML replay: {info}", flush=True)


if __name__ == "__main__":
    main()
