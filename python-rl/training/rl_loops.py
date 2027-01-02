"""
Clean Stage 1 (Stationary MDP vs. Rust Bot or Live MegaMek) and Stage 2 (Elo / 3-Role
AlphaStar Nash Self-Play League) entrypoints built directly on the unified Sync/Async
`ImpalaEngine`, swappable `BatchedEnvBackend`, and `NashLeagueCoordinator`.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from models.agent import MegaMekAgent
from training.backends import (
    BatchedEnvBackend,
    MegaMekSocketBackend,
    RustSimBackend,
    build_match_schedule,
)
from training.bc import BCSample
from training.common import (
    compute_annealed_weight,
    enforce_gpu_thermal_guard,
    evaluate_vs_rust_bot,
    save_checkpoint_atomic,
)
from training.impala_engine import (
    AsyncActorPool,
    ImpalaActorWorker,
    ImpalaEngine,
)
from training.league import EloLeague, LeagueMember, NashLeagueCoordinator
from training.plr import PLRLevelStore

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None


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
    gamma: float = 1.0,
    entropy_coef: float = 0.0005,
    entropy_coef_final: Optional[float] = None,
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
    bot_temperature: float = 0.02,
    bot_profile: str = "princess_varied",
    eval_every: int = 50,
    eval_matches: int = 32,
    eval_zero_shot_4v4: bool = False,
    eval_5v5: bool = False,
    critic_warmup_updates: int = 0,
    trace_lambda: float = 0.95,
    clip_rho_threshold: float = 1.0,
    clip_c_threshold: float = 1.0,
    max_grad_norm: float = 1.0,
    weight_decay: float = 1e-4,
    rollout_temperature: float = 1.0,
    normalize_adv: bool = True,
    envs_per_step: int = 0,
    accum_chunks: bool = True,
    chunks_per_update: int = 1,
    max_lag: int = 1,
    num_actors: int = 1,
    backend_kind: str = "rust",
    megamek_preset: str = "extended",
    megamek_princess_suite: Optional[str] = "hard4",
    checkpoint_path: Optional[Path] = None,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    const_lr: bool = False,
    log_dir: Optional[Path] = None,
    seed: int = 42,
    max_rounds: int = 30,
    max_rounds_2sheet: Optional[int] = None,
    use_deployment: bool = False,
    force_mix: str = "uniform",
    skill_diversity: bool = False,
    max_gpu_temp: int = 54,
    input_proj_lr_mult: float = 1.0,
    critic_lr_mult: float = 2.5,
    kl_coef: float = 0.0,
    ref_ema_alpha: float = 0.04,
    paired_mirror_train: bool = False,
    stitch_prob: float = 0.0,
    asymmetric_prob: float = 0.0,
    freeform_bv_prob: float = 0.0,
    center_control_weight: float = 0.0,
    plr_replay_prob: float = 0.0,
    plr_capacity: int = 2048,
    plr_staleness_coef: float = 0.25,
    exploiter_div_h2_coef: float = 0.0,
    exploiter_div_rff_coef: float = 0.0,
    exploiter_div_anneal_frac: float = 0.65,
    exploiter_meta_mode: str = "off",
    exploiter_meta_gamma: float = 0.85,
    exploiter_meta_ucb_beta: float = 1.5,
) -> Dict[str, Any]:
    """
    Purely model-free Pure 1-Pass Macro-Level IMPALA V-Trace vs. stationary opponent
    (`rust-sim` PrincessVaried/HardTactical OR live headless MegaMek JVMs) using the
    unified Sync (`max_lag=0`) / Async (`max_lag>=1`) `ImpalaEngine`.
    """
    bv_final = bv_weight if bv_weight_final is None else float(bv_weight_final)
    kill_final = kill_weight if kill_weight_final is None else float(kill_weight_final)
    ent_final = entropy_coef if entropy_coef_final is None else float(entropy_coef_final)
    writer = SummaryWriter(log_dir=str(log_dir)) if (log_dir and SummaryWriter) else None

    engine = ImpalaEngine(
        agent=agent,
        device=device,
        lr=lr,
        max_lag=max_lag,
        gamma=gamma,
        trace_lambda=trace_lambda,
        clip_rho_threshold=clip_rho_threshold,
        clip_c_threshold=clip_c_threshold,
        entropy_coef=entropy_coef,
        critic_coef=critic_coef,
        normalize_adv=normalize_adv,
        envs_per_step=envs_per_step,
        microbatch_size=microbatch_size,
        accum_chunks=accum_chunks,
        max_grad_norm=max_grad_norm,
        weight_decay=weight_decay,
        resume_opt_state=resume_opt_state,
        role_name="stage1",
        seed=seed,
        input_proj_lr_mult=input_proj_lr_mult,
        critic_lr_mult=critic_lr_mult,
        kl_coef=kl_coef,
        ref_ema_alpha=ref_ema_alpha,
        max_gpu_temp=max_gpu_temp,
    )
    if const_lr:
        scheduler = torch.optim.lr_scheduler.LambdaLR(engine.optimizer, lr_lambda=lambda _e: 1.0)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            engine.optimizer, T_max=max(1, total_updates), eta_min=lr * 0.2
        )

    shaping_lock = threading.Lock()
    cur_shaping = [float(bv_weight), float(kill_weight)]

    def _get_shaping() -> Tuple[float, float]:
        with shaping_lock:
            return cur_shaping[0], cur_shaping[1]

    n_actors = 1 if max_lag <= 0 else max(1, int(num_actors))
    plr_store: Optional[PLRLevelStore] = (
        PLRLevelStore(
            capacity=int(plr_capacity),
            replay_prob=float(plr_replay_prob),
            staleness_coef=float(plr_staleness_coef),
            seed=int(seed) + 2501,
        )
        if float(plr_replay_prob) > 0.0 and backend_kind == "rust"
        else None
    )
    backends: List[BatchedEnvBackend] = []
    workers: List[ImpalaActorWorker] = []
    for a_idx in range(n_actors):
        if backend_kind == "megamek":
            sched = build_match_schedule(
                num_matches=max(16, num_envs * 4),
                team_size=team_size,
                preset=megamek_preset,
                random_map=False,
                princess_suite=megamek_princess_suite,
                start_match=a_idx * 16,
                use_deployment=use_deployment,
            )
            be: BatchedEnvBackend = MegaMekSocketBackend(
                schedule=sched,
                num_envs=num_envs,
                base_port=26500 + a_idx * 400,
                max_rounds=max_rounds,
                auto_reset=True,
                bv_weight=bv_weight,
                kill_weight=kill_weight,
            )
        else:
            be = RustSimBackend(
                num_envs=num_envs,
                board_paths=board_paths,
                mech_paths=mech_paths,
                team_size=team_size,
                team_sizes=team_sizes,
                mode="vs_bot",
                bot_profile=bot_profile,
                bot_temperature=bot_temperature,
                bv_weight=bv_weight,
                kill_weight=kill_weight,
                gamma=gamma,
                psi_prob=psi_prob,
                psi_max_pool=64,
                seed=seed + a_idx * 997,
                max_rounds=max_rounds,
                max_rounds_2sheet=max_rounds_2sheet,
                use_deployment=use_deployment,
                force_mix=force_mix,
                skill_diversity=skill_diversity,
                paired_mirror=paired_mirror_train,
                stitch_prob=stitch_prob,
                asymmetric_prob=asymmetric_prob,
                freeform_bv_prob=freeform_bv_prob,
                center_control_weight=center_control_weight,
            )
        backends.append(be)
        workers.append(
            ImpalaActorWorker(
                worker_id=a_idx,
                role_name="stage1",
                backend=be,
                replica=engine.replica,
                unroll_length=unroll_length,
                rollout_temperature=rollout_temperature,
                two_player=False,
                shaping_provider=_get_shaping,
                device=device,
                plr_store=plr_store,
                paired_mirror=paired_mirror_train,
            )
        )

    pool: Optional[AsyncActorPool] = None
    if max_lag >= 1:
        pool = AsyncActorPool(workers, max_lag=max_lag)
        pool.start()

    best_win_rate = -1.0
    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    try:
        for upd in range(1, total_updates + 1):
            decay_u = max(1, total_updates - 1)
            cur_bv_w = compute_annealed_weight(upd - 1, bv_weight, bv_final, 0, decay_u, "linear")
            cur_kill_w = compute_annealed_weight(upd - 1, kill_weight, kill_final, 0, decay_u, "linear")
            cur_ent_c = compute_annealed_weight(upd - 1, entropy_coef, ent_final, 0, decay_u, "cosine")
            with shaping_lock:
                cur_shaping[0] = cur_bv_w
                cur_shaping[1] = cur_kill_w

            lam_bc = (
                compute_annealed_weight(
                    upd - 1, lam_bc_init, lam_bc_final, bc_warmup_updates, bc_decay_updates, "cosine"
                )
                if (bc_buffer and lam_bc_init > 1e-5)
                else 0.0
            )
            in_critic_warmup = upd <= critic_warmup_updates

            k_chunks = max(1, int(chunks_per_update))
            fresh_chunks = []
            while len(fresh_chunks) < k_chunks:
                chunk = pool.get_chunk() if pool is not None else workers[0].collect_chunk()
                if chunk is None:
                    continue
                if engine.is_chunk_stale(chunk):
                    engine.dropped_stale_chunks += 1
                    continue
                fresh_chunks.append(chunk)
            res = engine.learn_from_chunks(
                fresh_chunks,
                bc_buffer=bc_buffer,
                lam_bc=lam_bc,
                entropy_coef=cur_ent_c,
                in_critic_warmup=in_critic_warmup,
            )
            if plr_store is not None:
                for ch_seeds, ch_pvls in res.get("chunk_pvl_records") or []:
                    plr_store.update_pair_scores(ch_seeds, ch_pvls)

            if not in_critic_warmup:
                scheduler.step()
            enforce_gpu_thermal_guard(max_core_temp_c=max_gpu_temp)

            elapsed = max(time.perf_counter() - t_start, 1e-6)
            sps = engine.total_env_steps / elapsed
            metrics: Dict[str, float] = {
                "update": float(upd),
                "env_steps": float(engine.total_env_steps),
                "sps": sps,
                "bv_w": cur_bv_w,
                "kill_w": cur_kill_w,
                "ent_coef": cur_ent_c,
                "actor_loss": float(res["actor_loss"]),
                "critic_loss": float(res["critic_loss"]),
                "bc_loss": float(res["bc_loss"]),
                "lam_bc": lam_bc,
                "entropy": float(res["entropy"]),
                "kl_ref": float(res.get("kl_ref", 0.0)),
                "rho_mean": float(res["rho_mean"]),
                "rho_p10": float(res["rho_p10"]),
                "approx_kl": float(res["approx_kl"]),
                "policy_lag": float(res["policy_lag"]),
                "dropped_stale": float(res["dropped_stale_total"]),
                "roll_win_rate": float(res["roll_win_rate"]),
                "hold_fire_rate": float(res["hold_fire_rate"]),
                "wpn_per_fire": float(res["wpn_per_fire"]),
                "grad_norm": float(res["grad_norm"]),
                "weight_norm": float(res["weight_norm"]),
                "collect_ms": float(res["collect_ms"]),
                "learn_ms": float(res["learn_ms"]),
            }

            if writer is not None:
                writer.add_scalar("VTrace/Rho_Mean", metrics["rho_mean"], upd)
                writer.add_scalar("VTrace/Rho_P10", metrics["rho_p10"], upd)
                writer.add_scalar("VTrace/ApproxKL", metrics["approx_kl"], upd)
                writer.add_scalar("VTrace/PolicyLag", metrics["policy_lag"], upd)
                writer.add_scalar("Loss/Actor", metrics["actor_loss"], upd)
                writer.add_scalar("Loss/Critic", metrics["critic_loss"], upd)
                writer.add_scalar("Loss/BC", metrics["bc_loss"], upd)
                writer.add_scalar("Policy/PrefixEntropy_Nats", metrics["entropy"], upd)
                writer.add_scalar("Policy/HoldFire_Rate", metrics["hold_fire_rate"], upd)
                writer.add_scalar("Policy/WpnPerFire", metrics["wpn_per_fire"], upd)
                writer.add_scalar("Model/WeightNorm", metrics["weight_norm"], upd)
                writer.add_scalar("Perf/EnvStepsPerSec", sps, upd)

            if upd == 1 or upd % max(1, eval_every // 2) == 0 or upd == total_updates:
                kl_s = f" KL={metrics['kl_ref']:.4f}" if kl_coef > 0.0 else ""
                print(
                    f"[Stage1 upd {upd:4d}/{total_updates}] steps={engine.total_env_steps:7d} ({sps:5.0f} sps) "
                    f"bv={cur_bv_w:.2f} kill={cur_kill_w:.2f} | "
                    f"L_act={metrics['actor_loss']:+.3f} L_crit={metrics['critic_loss']:.3f} | "
                    f"H={metrics['entropy']:.2f}{kl_s} hold={metrics['hold_fire_rate']:.1%} wpn={metrics['wpn_per_fire']:.2f} "
                    f"rho={metrics['rho_mean']:.3f}(p10={metrics['rho_p10']:.3f},lag={int(metrics['policy_lag'])}) "
                    f"||w||={metrics['weight_norm']:.1f} | rollWR={metrics['roll_win_rate']:.1%}",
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
                    bot_profile=bot_profile,
                    seed=7777 + upd,
                    max_rounds=max(max_rounds, 30) if max_rounds >= 15 else max_rounds,
                    use_deployment=use_deployment,
                    force_mix=force_mix,
                    skill_diversity=skill_diversity,
                    paired_mirror=True,
                    stitch_prob=stitch_prob,
                    asymmetric_prob=asymmetric_prob,
                    freeform_bv_prob=freeform_bv_prob,
                )
                metrics["eval_win_rate"] = ev["win_rate"]
                metrics["eval_score_rate"] = ev["score_rate"]
                zs_str = ""
                if eval_zero_shot_4v4:
                    ev4 = evaluate_vs_rust_bot(
                        agent,
                        board_paths,
                        mech_paths,
                        num_matches=eval_matches,
                        team_size=4,
                        team_sizes=[4],
                        device=device,
                        deterministic=True,
                        bot_profile="princess",
                        seed=14444 + upd,
                        max_rounds=max(max_rounds, 30) if max_rounds >= 15 else max_rounds,
                        use_deployment=use_deployment,
                        force_mix=force_mix,
                        skill_diversity=skill_diversity,
                        paired_mirror=True,
                        stitch_prob=stitch_prob,
                    )
                    metrics["eval_4v4_def"] = ev4["win_rate"]
                    zs_str += f" | [4v4-DEF={ev4['win_rate']:.1%}]"
                if eval_5v5:
                    ev5 = evaluate_vs_rust_bot(
                        agent,
                        board_paths,
                        mech_paths,
                        num_matches=eval_matches,
                        team_size=5,
                        team_sizes=[5],
                        device=device,
                        deterministic=True,
                        bot_profile="hard_tactical",
                        seed=15555 + upd,
                        max_rounds=max(max_rounds, 30) if max_rounds >= 15 else max_rounds,
                        use_deployment=use_deployment,
                        force_mix=force_mix,
                        skill_diversity=skill_diversity,
                        paired_mirror=True,
                        stitch_prob=stitch_prob,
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
                    save_checkpoint_atomic(latest_path, agent, engine.optimizer, meta=metrics)
                    if ev["win_rate"] >= best_win_rate:
                        best_win_rate = ev["win_rate"]
                        save_checkpoint_atomic(checkpoint_path, agent, engine.optimizer, meta=metrics)

            history.append(metrics)
    finally:
        if pool is not None:
            pool.stop(close_backends=True)
        else:
            for be in backends:
                be.close()
        if writer is not None:
            writer.close()

    return {
        "best_win_rate": best_win_rate,
        "final_metrics": history[-1] if history else {},
        "history": history,
        "dropped_stale_chunks": engine.dropped_stale_chunks,
    }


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
    accum_chunks: bool = True,
    chunks_per_update: int = 1,
    max_lag: int = 1,
    lr: float = 1.0e-4,
    exploiter_lr: Optional[float] = None,
    gamma: float = 1.0,
    entropy_coef: float = 0.0003,
    entropy_coef_final: Optional[float] = None,
    exploiter_entropy_coef: Optional[float] = None,
    critic_coef: float = 1.0,
    bv_weight_init: float = 0.0,
    bv_weight_final: float = 0.0,
    kill_weight_init: float = 0.0,
    kill_weight_final: float = 0.0,
    psi_prob: float = 0.0,
    bot_profile: str = "princess_varied",
    include_legacy_anchor: bool = False,
    use_archetype_anchors: bool = True,
    anchor_prob: float = 0.25,
    mirror_prob: float = 0.15,
    nash_br_prob: float = 0.0,
    pfsp_p_exp: float = 2.0,
    pfsp_min_weight: float = 0.10,
    bootstrap_anchor_eval_matches: int = 0,
    exploiter_focus_prob: float = 0.15,
    exploiter_mirror_prob: float = 0.15,
    exploiter_pbrs_warmup_updates: int = 15,
    exploiter_pbrs_bv: float = 0.08,
    exploiter_pbrs_kill: float = 0.25,
    snapshot_every: int = 12,
    critic_warmup_updates: int = 0,
    trace_lambda: float = 0.95,
    clip_rho_threshold: float = 1.0,
    clip_c_threshold: float = 1.0,
    max_grad_norm: float = 1.0,
    weight_decay: float = 1e-4,
    normalize_adv: bool = True,
    league_mode: str = "nash",
    roles: Optional[Sequence[str]] = None,
    role_weights: Optional[Dict[str, int]] = None,
    exploiter_prior_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    min_exploiter_updates: int = 24,
    max_exploiter_updates: int = 60,
    rolling_window: int = 64,
    main_exploiter_win_threshold: float = 0.60,
    league_exploiter_win_threshold: float = 0.65,
    online_payoff_decay: float = 0.98,
    tournament_matches: int = 32,
    tournament_top_k: int = 5,
    crossplay_matches: int = 32,
    tournament_only: bool = False,
    dashboard_path: Optional[Path] = None,
    league_dir: Optional[Path] = None,
    eval_every: int = 25,
    eval_matches: int = 32,
    eval_zero_shot_4v4: bool = False,
    eval_5v5: bool = False,
    checkpoint_path: Optional[Path] = None,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    const_lr: bool = False,
    log_dir: Optional[Path] = None,
    seed: int = 42,
    max_rounds: int = 30,
    max_rounds_2sheet: Optional[int] = None,
    use_deployment: bool = False,
    force_mix: str = "uniform",
    skill_diversity: bool = False,
    max_gpu_temp: int = 54,
    input_proj_lr_mult: float = 1.0,
    critic_lr_mult: float = 2.5,
    kl_coef: float = 0.0,
    exploiter_kl_coef: Optional[float] = None,
    ref_ema_alpha: float = 0.015,
    exploiter_ref_ema_alpha: float = 0.05,
    paired_mirror_train: bool = False,
    stitch_prob: float = 0.0,
    asymmetric_prob: float = 0.0,
    freeform_bv_prob: float = 0.0,
    center_control_weight: float = 0.0,
    plr_replay_prob: float = 0.0,
    plr_capacity: int = 2048,
    plr_staleness_coef: float = 0.25,
    exploiter_div_h2_coef: float = 0.0,
    exploiter_div_rff_coef: float = 0.0,
    exploiter_div_anneal_frac: float = 0.65,
    exploiter_meta_mode: str = "off",
    exploiter_meta_gamma: float = 0.85,
    exploiter_meta_ucb_beta: float = 1.5,
) -> Dict[str, Any]:
    """
    Stage 2 Self-Play League entrypoint delegating directly to `NashLeagueCoordinator`.
    Use `league_mode="nash"` for the full 3-Role AlphaStar League (`main`, `main_exploiter`,
    `league_exploiter`), or `league_mode="elo"` for single-role `main`-only PFSP League.
    """
    resolved_roles = (
        tuple(roles)
        if roles is not None
        else (("main", "main_exploiter", "league_exploiter") if league_mode == "nash" else ("main",))
    )
    coord = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=board_paths,
        mech_paths=mech_paths,
        device=device,
        roles=resolved_roles,
        role_weights=role_weights,
        exploiter_prior_state_dict=exploiter_prior_state_dict,
        team_size=team_size,
        team_sizes=team_sizes,
        num_envs=num_envs,
        unroll_length=unroll_length,
        envs_per_step=envs_per_step,
        microbatch_size=microbatch_size,
        accum_chunks=accum_chunks,
        chunks_per_update=chunks_per_update,
        max_lag=max_lag,
        lr=lr,
        exploiter_lr=exploiter_lr,
        gamma=gamma,
        trace_lambda=trace_lambda,
        clip_rho_threshold=clip_rho_threshold,
        clip_c_threshold=clip_c_threshold,
        max_grad_norm=max_grad_norm,
        entropy_coef=entropy_coef,
        entropy_coef_final=entropy_coef_final,
        exploiter_entropy_coef=exploiter_entropy_coef,
        critic_coef=critic_coef,
        normalize_adv=normalize_adv,
        bv_weight_init=bv_weight_init,
        bv_weight_final=bv_weight_final,
        kill_weight_init=kill_weight_init,
        kill_weight_final=kill_weight_final,
        psi_prob=psi_prob,
        bot_profile=bot_profile,
        include_legacy_anchor=include_legacy_anchor,
        use_archetype_anchors=use_archetype_anchors,
        anchor_prob=anchor_prob,
        mirror_prob=mirror_prob,
        nash_br_prob=nash_br_prob,
        pfsp_p_exp=pfsp_p_exp,
        pfsp_min_weight=pfsp_min_weight,
        bootstrap_anchor_eval_matches=bootstrap_anchor_eval_matches,
        exploiter_focus_prob=exploiter_focus_prob,
        exploiter_mirror_prob=exploiter_mirror_prob,
        exploiter_pbrs_warmup_updates=exploiter_pbrs_warmup_updates,
        exploiter_pbrs_bv=exploiter_pbrs_bv,
        exploiter_pbrs_kill=exploiter_pbrs_kill,
        snapshot_every=snapshot_every,
        min_exploiter_updates=min_exploiter_updates,
        max_exploiter_updates=max_exploiter_updates,
        rolling_window=rolling_window,
        main_exploiter_win_threshold=main_exploiter_win_threshold,
        league_exploiter_win_threshold=league_exploiter_win_threshold,
        online_payoff_decay=online_payoff_decay,
        tournament_matches=tournament_matches,
        tournament_top_k=tournament_top_k,
        crossplay_matches=crossplay_matches,
        dashboard_path=dashboard_path,
        league_dir=league_dir,
        checkpoint_path=checkpoint_path,
        resume_opt_state=resume_opt_state,
        const_lr=const_lr,
        log_dir=log_dir,
        seed=seed,
        max_rounds=max_rounds,
        max_rounds_2sheet=max_rounds_2sheet,
        use_deployment=use_deployment,
        force_mix=force_mix,
        skill_diversity=skill_diversity,
        max_gpu_temp=max_gpu_temp,
        critic_lr_mult=critic_lr_mult,
        kl_coef=kl_coef,
        exploiter_kl_coef=exploiter_kl_coef,
        ref_ema_alpha=ref_ema_alpha,
        exploiter_ref_ema_alpha=exploiter_ref_ema_alpha,
        paired_mirror_train=paired_mirror_train,
        stitch_prob=stitch_prob,
        asymmetric_prob=asymmetric_prob,
        freeform_bv_prob=freeform_bv_prob,
        center_control_weight=center_control_weight,
        plr_replay_prob=plr_replay_prob,
        plr_capacity=plr_capacity,
        plr_staleness_coef=plr_staleness_coef,
        weight_decay=weight_decay,
        exploiter_div_h2_coef=exploiter_div_h2_coef,
        exploiter_div_rff_coef=exploiter_div_rff_coef,
        exploiter_div_anneal_frac=exploiter_div_anneal_frac,
        exploiter_meta_mode=exploiter_meta_mode,
        exploiter_meta_gamma=exploiter_meta_gamma,
        exploiter_meta_ucb_beta=exploiter_meta_ucb_beta,
    )
    if tournament_only:
        return coord.run_tournament_checkpoint(
            eval_matches=eval_matches,
            eval_zero_shot_4v4=eval_zero_shot_4v4,
            eval_5v5=eval_5v5,
        )
    return coord.run(
        total_main_updates=total_updates,
        critic_warmup_updates=critic_warmup_updates,
        eval_every=eval_every,
        eval_matches=eval_matches,
        eval_zero_shot_4v4=eval_zero_shot_4v4,
        eval_5v5=eval_5v5,
    )


__all__ = [
    "EloLeague",
    "LeagueMember",
    "NashLeagueCoordinator",
    "train_stage1_vs_bot",
    "train_stage2_league",
]
