#!/usr/bin/env python3
"""
Critic Calibration Diagnostic CLI across Rust Tactical Archetypes & Held-Out Maps.

Evaluates a checkpoint's scalar value head `V(g_t) in [-1, +1]` (implied win probability
`p_hat = (V + 1) / 2`) against realized terminal match outcomes `z in {-1, 0, +1}` stratified
by game phase (Early R1-4, Mid R5-12, Late R13+, All) across distinct Rust tactical archetypes:
  - `princess` (Balanced Standard)
  - `hard_tactical` (Hard Focus-Fire / Cover)
  - `aggressive_swarm` (High-Aggression Close-Range Swarm)
  - `ruthless_flanker` (High-TMM Rear-Arc / Flanking)
  - `cautious_sniper` (Long-Range Cover / Preservation)
  - `princess_varied` (Uniform 6-Archetype Mixture)

Reports exact Win Rate, Mean Bias (`E[p_hat - y]`), Brier Score (`E[(p_hat - y)^2]`),
Sign Accuracy (`P(sign(V) == sign(z))`), Conditional Expectations (`E[V|Win]`, `E[V|Loss]`),
and Win/Loss Value Separation (`E[V|Win] - E[V|Loss]`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from training.common import (
    collate_rust_obs_batch,
    default_training_assets,
    load_checkpoint,
    parse_team_sizes,
)
from training.config import resolve_device


DEFAULT_PROFILES = (
    "princess",
    "hard_tactical",
    "aggressive_swarm",
    "ruthless_flanker",
    "cautious_sniper",
    "princess_varied",
)


def _bucket_stats(records: Sequence[Tuple[float, float]]) -> Dict[str, float]:
    """Compute calibration stats over `(v_pred, outcome_z)` pairs where `z in {-1, 0, +1}`."""
    n = len(records)
    if n == 0:
        return {
            "n": 0.0,
            "mean_v": 0.0,
            "mean_z": 0.0,
            "bias_pp": 0.0,
            "brier": 0.0,
            "sign_acc": 0.0,
            "v_given_win": 0.0,
            "v_given_loss": 0.0,
            "wl_sep": 0.0,
        }
    v_sum = 0.0
    z_sum = 0.0
    brier_sum = 0.0
    sign_hits = 0
    sign_tot = 0
    win_vs: List[float] = []
    loss_vs: List[float] = []
    for v, z in records:
        v_sum += v
        z_sum += z
        p_hat = 0.5 * (v + 1.0)
        y = 0.5 * (z + 1.0)
        brier_sum += (p_hat - y) ** 2
        if z != 0.0:
            sign_tot += 1
            if (v > 0.0 and z > 0.0) or (v < 0.0 and z < 0.0):
                sign_hits += 1
        if z > 0.5:
            win_vs.append(v)
        elif z < -0.5:
            loss_vs.append(v)

    mean_v = v_sum / n
    mean_z = z_sum / n
    p_pred = 0.5 * (mean_v + 1.0)
    p_emp = 0.5 * (mean_z + 1.0)
    v_w = sum(win_vs) / len(win_vs) if win_vs else 0.0
    v_l = sum(loss_vs) / len(loss_vs) if loss_vs else 0.0
    return {
        "n": float(n),
        "mean_v": mean_v,
        "mean_z": mean_z,
        "bias_pp": 100.0 * (p_pred - p_emp),
        "brier": brier_sum / n,
        "sign_acc": sign_hits / max(sign_tot, 1),
        "v_given_win": v_w,
        "v_given_loss": v_l,
        "wl_sep": v_w - v_l,
    }


@torch.no_grad()
def evaluate_critic_calibration(
    agent: torch.nn.Module,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    bot_profile: str,
    num_matches: int = 32,
    team_size: int = 5,
    team_sizes: Optional[Sequence[int]] = None,
    device: torch.device = torch.device("cpu"),
    deterministic: bool = True,
    seed: int = 202601,
    max_rounds: int = 30,
    use_deployment: bool = True,
    force_mix: str = "combined_arms",
    skill_diversity: bool = True,
    paired_mirror: bool = True,
    stitch_prob: float = 0.0,
) -> Dict[str, Any]:
    """Roll out `num_matches` full games vs `bot_profile` and return stratified Critic stats."""
    import rust_sim  # type: ignore

    was_training = agent.training
    agent.eval()
    num_envs = min(max(1, int(num_matches)), 32)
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
        paired_mirror=bool(paired_mirror),
        stitch_prob=float(stitch_prob),
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(0.0, 0.0, 1.0)
    policy_sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(policy_sides, 0.0)

    buckets: Dict[str, List[Tuple[float, float]]] = {
        "early": [],  # R0..R4
        "mid": [],    # R5..R12
        "late": [],   # R13+
        "all": [],
    }
    wins = 0
    losses = 0
    draws = 0
    completed = 0
    use_amp = device.type == "cuda"

    while completed < num_matches:
        wave_target = min(num_envs, num_matches - completed)
        wave_done = [i >= wave_target for i in range(num_envs)]
        # Per-env trace of (round_num, v_pred) for the current match
        env_traces: List[List[Tuple[int, float]]] = [[] for _ in range(num_envs)]

        while not all(wave_done):
            batch = collate_rust_obs_batch(obs_list, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                step_paths, _, values_act = agent.act_batch(
                    batch, deterministic=deterministic, temperature=1.0
                )
            vals_cpu = values_act.detach().float().cpu().tolist()
            for env_i in range(wave_target):
                if not wave_done[env_i]:
                    ctx = obs_list[env_i].get("global_context")
                    rnd = int(round(float(ctx[1]) * 30.0)) if ctx is not None and len(ctx) > 1 else 0
                    env_traces[env_i].append((rnd, float(vals_cpu[env_i])))

            next_obs, _rews, dones, winners = vec.step_batch_vs_bot(step_paths, policy_sides, 0.0)
            for env_i in range(wave_target):
                if not wave_done[env_i] and bool(dones[env_i]):
                    w = winners[env_i]
                    if w is None or int(w) not in (0, 1):
                        z = 0.0
                        draws += 1
                    elif int(w) == policy_sides[env_i]:
                        z = 1.0
                        wins += 1
                    else:
                        z = -1.0
                        losses += 1
                    for rnd, v_pred in env_traces[env_i]:
                        buckets["all"].append((v_pred, z))
                        if rnd <= 4:
                            buckets["early"].append((v_pred, z))
                        elif rnd <= 12:
                            buckets["mid"].append((v_pred, z))
                        else:
                            buckets["late"].append((v_pred, z))
                    env_traces[env_i].clear()
                    wave_done[env_i] = True
                    completed += 1
            obs_list = next_obs
        if completed < num_matches:
            obs_list = vec.reset_vs_bot(policy_sides, 0.0)

    if was_training:
        agent.train()
    tot = max(wins + losses + draws, 1)
    return {
        "profile": bot_profile,
        "matches": wins + losses + draws,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / tot,
        "score_rate": (wins + 0.5 * draws) / tot,
        "early": _bucket_stats(buckets["early"]),
        "mid": _bucket_stats(buckets["mid"]),
        "late": _bucket_stats(buckets["late"]),
        "all": _bucket_stats(buckets["all"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate scalar Critic V(s) calibration across Rust tactical archetypes"
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to MegaMekAgent .pt checkpoint")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--preset", choices=["fast", "standard", "extended", "combined_arms"], default="combined_arms")
    parser.add_argument("--map-size", choices=["1sheet", "2sheet", "mixed", "1sheet_heldout", "2sheet_heldout", "mixed_heldout"], default="mixed_heldout")
    parser.add_argument("--map-pool", choices=["core10", "full_corpus", "full_plus_random"], default="full_plus_random")
    parser.add_argument("--unit-pool", choices=["core32", "full_3025", "full_3025_heldout", "full_3025_all"], default="core32")
    parser.add_argument("--stitch-prob", type=float, default=0.0)
    parser.add_argument("--matches", type=int, default=32, help="Matches per archetype profile")
    parser.add_argument("--team-size", type=int, default=5)
    parser.add_argument("--team-sizes", type=str, default=None)
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--use-deployment", action="store_true", default=True)
    parser.add_argument("--no-use-deployment", dest="use_deployment", action="store_false")
    parser.add_argument("--force-mix", choices=["uniform", "combined_arms"], default="combined_arms")
    parser.add_argument("--skill-diversity", action="store_true", default=True)
    parser.add_argument("--no-skill-diversity", dest="skill_diversity", action="store_false")
    parser.add_argument("--paired-mirror", action="store_true", default=True)
    parser.add_argument("--no-paired-mirror", dest="paired_mirror", action="store_false")
    parser.add_argument(
        "--profiles",
        type=str,
        default=",".join(DEFAULT_PROFILES),
        help="Comma-separated Rust bot archetype profiles",
    )
    parser.add_argument("--seed", type=int, default=202601)
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output report path")
    args = parser.parse_args()

    device = resolve_device(args.device)
    board_paths, mech_paths = default_training_assets(
        args.preset, map_size=args.map_size, map_pool=args.map_pool, unit_pool=args.unit_pool
    )
    team_sizes = parse_team_sizes(args.team_sizes)
    agent, _ = load_checkpoint(args.ckpt, device)
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]

    t0 = time.perf_counter()
    print(
        f"Critic Calibration | ckpt={args.ckpt.name} | device={device} | "
        f"units={args.unit_pool}({len(mech_paths)}) | map={args.map_pool}/{args.map_size} ({len(board_paths)} boards) | "
        f"team={team_sizes or args.team_size} | matches/profile={args.matches}",
        flush=True,
    )
    print(
        f"{'Profile':<18} | {'W-L-D':<9} | {'WR':>5} | {'Bucket':<5} | {'Bias(pp)':>8} | "
        f"{'Brier':>6} | {'SignAcc':>7} | {'E[V|W]':>7} | {'E[V|L]':>7} | {'Sep':>6}",
        flush=True,
    )
    print("-" * 102, flush=True)

    results: List[Dict[str, Any]] = []
    for idx, prof in enumerate(profiles):
        res = evaluate_critic_calibration(
            agent=agent,
            board_paths=board_paths,
            mech_paths=mech_paths,
            bot_profile=prof,
            num_matches=args.matches,
            team_size=args.team_size,
            team_sizes=team_sizes,
            device=device,
            seed=args.seed + idx * 1009,
            max_rounds=args.max_rounds,
            use_deployment=args.use_deployment,
            force_mix=args.force_mix,
            skill_diversity=args.skill_diversity,
            paired_mirror=args.paired_mirror,
            stitch_prob=args.stitch_prob,
        )
        results.append(res)
        wld = f"{res['wins']}-{res['losses']}-{res['draws']}"
        for b_name in ("early", "mid", "late", "all"):
            st = res[b_name]
            p_lbl = prof if b_name == "early" else ""
            wld_lbl = wld if b_name == "early" else ""
            wr_lbl = f"{100.0 * res['win_rate']:4.1f}%" if b_name == "early" else ""
            print(
                f"{p_lbl:<18} | {wld_lbl:<9} | {wr_lbl:>5} | {b_name:<5} | "
                f"{st['bias_pp']:+8.2f} | {st['brier']:6.4f} | {100.0 * st['sign_acc']:6.1f}% | "
                f"{st['v_given_win']:+7.3f} | {st['v_given_loss']:+7.3f} | {st['wl_sep']:+6.3f}",
                flush=True,
            )
        print("-" * 102, flush=True)

    print(f"Done in {time.perf_counter() - t0:.2f}s.", flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote JSON report -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
