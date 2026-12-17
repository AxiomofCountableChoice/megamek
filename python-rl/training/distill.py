"""
Online DAgger Soft-Target KL Policy & Value Distillation from a Product-of-Experts (PoE)
Ensemble into a single standalone `MegaMekAgent` checkpoint.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch
from training.common import (
    compute_weight_norm,
    evaluate_vs_rust_bot,
    save_checkpoint_atomic,
)
from training.ensemble import act_batch_poe, segmented_log_softmax


def distill_poe_student(
    teachers: Sequence[MegaMekAgent],
    student: MegaMekAgent,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    device: torch.device,
    team_size: int = 2,
    team_sizes: Optional[Sequence[int]] = None,
    max_team_size: Optional[int] = None,
    num_envs: int = 64,
    rounds: int = 12,
    steps_per_round: int = 48,
    batch_size: int = 64,
    lr: float = 2.0e-4,
    rollout_temp: float = 0.35,
    dagger_prob: float = 0.35,
    critic_coef: float = 0.5,
    bot_profile: str = "princess_varied",
    eval_every: int = 4,
    eval_matches: int = 64,
    checkpoint_path: Optional[Path] = None,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    const_lr: bool = False,
    seed: int = 9101,
    max_rounds: int = 30,
) -> Dict[str, Any]:
    """
    Distill an M-model Product-of-Experts ensemble into one standalone `MegaMekAgent`:
      - Collects DAgger trajectories (mixing student & PoE execution, always supervising with
        exact step-level PoE candidate distributions `KL(pi_PoE || pi_student)` + scalar Critic MSE).
      - Supports any `1v1..4v4+` team_sizes (with optional `max_team_size` guard for zero-shot tests).
    """
    import rust_sim  # type: ignore

    assert len(teachers) >= 1
    if max_team_size is not None:
        check_sizes = list(team_sizes) if team_sizes else [team_size]
        assert all(ts <= max_team_size for ts in check_sizes), (
            f"Team sizes {check_sizes} exceed max_team_size={max_team_size}"
        )

    for t_ag in teachers:
        t_ag.eval()
        for p in t_ag.parameters():
            p.requires_grad_(False)

    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    if resume_opt_state is not None:
        try:
            optimizer.load_state_dict(resume_opt_state)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            print(f"[Distill] Resumed AdamW optimizer state (lr={lr:.2e}).", flush=True)
        except Exception as exc:
            print(f"[Distill] Could not resume optimizer state ({exc}); starting fresh AdamW.", flush=True)

    eta_min = lr if const_lr else (lr * 0.15)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, rounds), eta_min=eta_min
    )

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
    vec.set_shaping_weights(0.0, 0.0)
    sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(sides, 0.0)

    use_amp = device.type == "cuda"
    best_wr = -1.0
    t0 = time.perf_counter()
    total_samples = 0
    inv_m = 1.0 / float(len(teachers))
    history: List[Dict[str, float]] = []

    for rd in range(1, rounds + 1):
        student.eval()
        buf_obs: List[Dict[str, Any]] = []
        buf_paths: List[List[int]] = []
        r_wins = r_eps = 0

        for st_i in range(steps_per_round):
            batch = collate_rust_obs_batch(obs_list, device=device)
            poe_paths = act_batch_poe(teachers, batch, temperature=0.0)
            for i in range(num_envs):
                buf_obs.append(obs_list[i])
                buf_paths.append(poe_paths[i])

            use_student_step = (rd > 1 or resume_opt_state is not None) and (rng.random() < dagger_prob)
            if use_student_step:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    exec_paths, _, _ = student.act_batch(
                        batch, deterministic=(st_i % 2 == 0), temperature=rollout_temp
                    )
            else:
                exec_paths = poe_paths

            obs_list, _, dones, winners = vec.step_batch_vs_bot(exec_paths, sides, 0.0)
            for i in range(num_envs):
                if bool(dones[i]):
                    r_eps += 1
                    if winners[i] is not None and int(winners[i]) == sides[i]:
                        r_wins += 1

        n_samp = len(buf_obs)
        total_samples += n_samp
        order = list(range(n_samp))
        rng.shuffle(order)

        student.train()
        kl_sum = crit_sum = top1_sum = steps_sum = 0.0
        n_b = 0
        for s in range(0, n_samp, batch_size):
            idxs = order[s : s + batch_size]
            if not idxs:
                continue
            mb = collate_rust_obs_batch(
                [buf_obs[j] for j in idxs],
                y_sequences=[buf_paths[j] for j in idxs],
                device=device,
            )

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                t_lp_sum = None
                t_v_sum = None
                seg_ids = None
                n_segs = 0
                for t_ag in teachers:
                    _, _, vp_t, _, _, (c_lp, c_seg, c_ns) = t_ag.evaluate_actions(
                        mb, return_cand_log_probs=True
                    )
                    if t_lp_sum is None:
                        t_lp_sum = c_lp.float()
                        t_v_sum = vp_t.float()
                        seg_ids = c_seg
                        n_segs = c_ns
                    else:
                        t_lp_sum = t_lp_sum + c_lp.float()
                        t_v_sum = t_v_sum + vp_t.float()

                if n_segs == 0 or seg_ids is None or t_lp_sum is None or t_v_sum is None:
                    continue
                poe_log_p = segmented_log_softmax(t_lp_sum * inv_m, seg_ids, n_segs)
                poe_p = poe_log_p.exp()
                poe_v = t_v_sum * inv_m

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, _, vp_s, corr1_s, steps_s, (s_lp, _, _) = student.evaluate_actions(
                    mb, return_cand_log_probs=True
                )
            s_lp_f = s_lp.float()
            kl_loss = (poe_p * (poe_log_p - s_lp_f)).sum() / float(max(1, n_segs))
            crit_loss = ((vp_s.float() - poe_v) ** 2).mean()
            loss = kl_loss + critic_coef * crit_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()

            kl_sum += float(kl_loss.item())
            crit_sum += float(crit_loss.item())
            top1_sum += float(corr1_s.sum().item())
            steps_sum += float(steps_s.sum().item())
            n_b += 1

        scheduler.step()
        dt = max(time.perf_counter() - t0, 1e-6)
        w_norm = compute_weight_norm(student)
        metrics = {
            "round": float(rd),
            "samples": float(total_samples),
            "roll_win_rate": r_wins / max(1, r_eps),
            "kl_loss": kl_sum / max(1, n_b),
            "critic_mse": crit_sum / max(1, n_b),
            "top1_vs_poe": top1_sum / max(1.0, steps_sum),
            "weight_norm": w_norm,
        }
        print(
            f"[Distill rd {rd:2d}/{rounds}] samples={total_samples:6d} ({total_samples/dt:4.0f} s/s) | "
            f"RollWR={metrics['roll_win_rate']:5.1%} ({r_eps}g) | "
            f"KL={metrics['kl_loss']:.4f} L_crit={metrics['critic_mse']:.4f} "
            f"Top1_vs_PoE={metrics['top1_vs_poe']:.2%} ||w||={w_norm:.1f}",
            flush=True,
        )

        if eval_every > 0 and (rd % eval_every == 0 or rd == rounds):
            ev = evaluate_vs_rust_bot(
                student,
                board_paths,
                mech_paths,
                num_matches=eval_matches,
                team_size=team_size,
                team_sizes=team_sizes,
                device=device,
                deterministic=True,
                bot_profile=bot_profile,
                seed=9000,
                max_rounds=max_rounds,
            )
            metrics["eval_win_rate"] = ev["win_rate"]
            print(
                f"  >>> STUDENT EVAL vs RustBot({bot_profile}, {int(ev['matches'])}g): "
                f"W={int(ev['wins'])} L={int(ev['losses'])} | WinRate={ev['win_rate']:.1%}",
                flush=True,
            )
            if checkpoint_path is not None:
                latest_p = checkpoint_path.with_name(
                    checkpoint_path.stem + "_latest" + checkpoint_path.suffix
                )
                save_checkpoint_atomic(latest_p, student, optimizer, meta=metrics)
                if ev["win_rate"] >= best_wr:
                    best_wr = ev["win_rate"]
                    save_checkpoint_atomic(checkpoint_path, student, optimizer, meta=metrics)

        history.append(metrics)

    return {
        "best_win_rate": best_wr,
        "final_metrics": history[-1] if history else {},
        "history": history,
    }
