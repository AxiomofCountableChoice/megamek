#!/usr/bin/env python3
"""
Track B2.2 Asymmetric Combined-Arms & Self-Play Stalemate Diagnostic CLI.

Evaluates any checkpoint (and optional `--baseline`) strictly under pure standard MegaMek
timeout rules (`center_control_weight = 0.0`) on strictly unseen official held-out maps:
  1. All 6 physics-derived Asymmetric Combined-Arms archetypes on `mixed_heldout` (72 unseen maps):
       - `sniper_brawler` : Long-range snipers vs. short-range brawlers
       - `heavy_swarm`    : Uneven counts (2v4, 2v5, 3v5, 3v6) heavy elites vs. light swarm
       - `cavalry_anvil`  : High-MP / Hover / Jump cavalry vs. slow anvil
       - `mek_combined`   : Pure BattleMechs vs. Armor + Infantry task force
       - `glass_zombie`   : Glass-cannon ambushers vs. durable zombies
       - `vet_green`      : Compact Veteran/Ace (2-3) vs. larger Green force (4-6)
     Reporting per-archetype W-L-D, Score %, Mean TMM, Cover %, Focus-Fire %, Hold-Fire %,
     and Mean End Round across `matches` paired-mirror games each.
  2. Symmetric `32x17` (`2sheet_heldout`) Self-Play Stalemate Audit (`selfplay_matches` mirror
     games of the checkpoint vs. itself under pure `center_control_weight = 0.0`), reporting
     exact `draw_rate`, `mean_end_round`, `mean_tmm`, `cover_rate`, and `hold_fire_rate`.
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
)
from training.config import resolve_device
from training.impala_engine import TacticalTelemetry, extract_tactical_telemetry


ASYMMETRIC_ARCHETYPES: Tuple[str, ...] = (
    "sniper_brawler",
    "heavy_swarm",
    "cavalry_anvil",
    "mek_combined",
    "glass_zombie",
    "vet_green",
)


@torch.no_grad()
def evaluate_archetype(
    agent: torch.nn.Module,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    archetype: str,
    bot_profile: str = "princess_varied",
    num_matches: int = 32,
    team_size: int = 4,
    device: torch.device = torch.device("cpu"),
    seed: int = 202622,
    max_rounds: int = 30,
    use_deployment: bool = True,
    skill_diversity: bool = True,
    deterministic: bool = True,
) -> Dict[str, Any]:
    """Evaluate `agent` vs `bot_profile` on one pinned asymmetric archetype under `cc_w=0.0`."""
    import rust_sim  # type: ignore

    was_training = agent.training
    agent.eval()
    num_envs = min(max(2, int(num_matches)), 32)
    if num_envs % 2 == 1:
        num_envs += 1

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=int(team_size),
        seed=int(seed),
        max_rounds=int(max_rounds),
        team_sizes=[3, 4],
        use_deployment=bool(use_deployment),
        force_mix="combined_arms",
        skill_diversity=bool(skill_diversity),
        paired_mirror=True,
        stitch_prob=0.0,
        asymmetric_prob=1.0,
        asymmetric_archetype=archetype,
        center_control_weight=0.0,
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(0.0, 0.0, 1.0)
    policy_sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(policy_sides, 0.0)

    wins = 0
    losses = 0
    draws = 0
    end_rounds: List[int] = []
    tac = TacticalTelemetry()
    completed = 0
    use_amp = device.type == "cuda"

    while completed < num_matches:
        wave_target = min(num_envs, num_matches - completed)
        wave_done = [i >= wave_target for i in range(num_envs)]
        last_round = [0 for _ in range(num_envs)]

        while not all(wave_done):
            batch = collate_rust_obs_batch(obs_list, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                step_paths, _, _ = agent.act_batch(
                    batch, deterministic=deterministic, temperature=1.0
                )
            active_obs = []
            active_paths = []
            for i in range(wave_target):
                if not wave_done[i]:
                    last_round[i] = int(obs_list[i].get("round", last_round[i]))
                    active_obs.append(obs_list[i])
                    active_paths.append(step_paths[i])
            if active_obs:
                tac.add_inplace(extract_tactical_telemetry(active_obs, active_paths))

            next_obs, _, dones_np, winners = vec.step_batch_vs_bot(step_paths, policy_sides, 0.0)
            for i in range(wave_target):
                if not wave_done[i] and bool(dones_np[i]):
                    wave_done[i] = True
                    completed += 1
                    end_rounds.append(last_round[i])
                    w = winners[i]
                    w_norm = None if (w is None or int(w) not in (0, 1)) else int(w)
                    if w_norm is None:
                        draws += 1
                    elif w_norm == policy_sides[i]:
                        wins += 1
                    else:
                        losses += 1
            obs_list = list(next_obs)

    if was_training:
        agent.train()

    tot = max(wins + losses + draws, 1)
    tm = tac.to_metrics()
    return {
        "archetype": archetype,
        "matches": wins + losses + draws,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / tot,
        "score_rate": (wins + 0.5 * draws) / tot,
        "draw_rate": draws / tot,
        "mean_end_round": sum(end_rounds) / max(len(end_rounds), 1),
        "mean_tmm": tm["mean_tmm"],
        "cover_rate": tm["cover_rate"],
        "focus_fire_rate": tm["focus_fire_rate"],
        "hold_fire_rate": tm["hold_fire_rate"],
        "wpn_per_fire": tm["wpn_per_fire"],
    }


@torch.no_grad()
def evaluate_selfplay_stalemate_32x17(
    agent: torch.nn.Module,
    board_paths_32: Sequence[str],
    mech_paths: Sequence[str],
    num_matches: int = 32,
    team_size: int = 5,
    device: torch.device = torch.device("cpu"),
    seed: int = 303622,
    max_rounds: int = 45,
    use_deployment: bool = True,
    skill_diversity: bool = True,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """
    Symmetric `32x17` self-play stalemate audit (`agent` vs. `agent`, `center_control_weight=0.0`,
    `asymmetric_prob=0.0`, `5v5` Combined Arms on unseen `2sheet_heldout` maps).
    """
    import rust_sim  # type: ignore

    was_training = agent.training
    agent.eval()
    num_envs = min(max(2, int(num_matches)), 32)
    if num_envs % 2 == 1:
        num_envs += 1

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths_32),
        list(mech_paths),
        team_size=int(team_size),
        seed=int(seed),
        max_rounds=int(max_rounds),
        team_sizes=[int(team_size)],
        use_deployment=bool(use_deployment),
        force_mix="combined_arms",
        skill_diversity=bool(skill_diversity),
        paired_mirror=True,
        stitch_prob=0.0,
        asymmetric_prob=0.0,
        center_control_weight=0.0,
    )
    vec.set_shaping_weights(0.0, 0.0, 1.0)
    obs_list = list(vec.reset_all())

    p0_wins = 0
    p1_wins = 0
    draws = 0
    end_rounds: List[int] = []
    tac = TacticalTelemetry()
    completed = 0
    use_amp = device.type == "cuda"
    deterministic = float(temperature) <= 1e-6
    eff_temp = 1.0 if deterministic else float(temperature)

    while completed < num_matches:
        wave_target = min(num_envs, num_matches - completed)
        wave_done = [i >= wave_target for i in range(num_envs)]
        last_round = [0 for _ in range(num_envs)]

        while not all(wave_done):
            active_idxs = [i for i in range(wave_target) if not wave_done[i]]
            active_obs = [obs_list[i] for i in active_idxs]
            batch = collate_rust_obs_batch(active_obs, device=device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                act_paths, _, _ = agent.act_batch(
                    batch, deterministic=deterministic, temperature=eff_temp
                )
            tac.add_inplace(extract_tactical_telemetry(active_obs, act_paths))

            step_paths: List[List[int]] = [[] for _ in range(num_envs)]
            for idx_pos, env_i in enumerate(active_idxs):
                last_round[env_i] = int(obs_list[env_i].get("round", last_round[env_i]))
                step_paths[env_i] = act_paths[idx_pos]

            next_obs, _, dones_np, winners = vec.step_batch(step_paths)
            for env_i in active_idxs:
                if bool(dones_np[env_i]):
                    wave_done[env_i] = True
                    completed += 1
                    end_rounds.append(last_round[env_i])
                    w = winners[env_i]
                    w_norm = None if (w is None or int(w) not in (0, 1)) else int(w)
                    if w_norm is None:
                        draws += 1
                    elif w_norm == 0:
                        p0_wins += 1
                    else:
                        p1_wins += 1
            obs_list = list(next_obs)

    if was_training:
        agent.train()

    tot = max(p0_wins + p1_wins + draws, 1)
    tm = tac.to_metrics()
    return {
        "matches": p0_wins + p1_wins + draws,
        "p0_wins": p0_wins,
        "p1_wins": p1_wins,
        "draws": draws,
        "draw_rate": draws / tot,
        "decisive_rate": (p0_wins + p1_wins) / tot,
        "mean_end_round": sum(end_rounds) / max(len(end_rounds), 1),
        "mean_tmm": tm["mean_tmm"],
        "cover_rate": tm["cover_rate"],
        "focus_fire_rate": tm["focus_fire_rate"],
        "hold_fire_rate": tm["hold_fire_rate"],
    }


def run_full_suite(
    ckpt_path: Path,
    board_paths: Sequence[str],
    board_paths_32: Sequence[str],
    mech_paths: Sequence[str],
    device: torch.device,
    matches_per_arch: int = 32,
    selfplay_matches: int = 32,
    bot_profile: str = "princess_varied",
    selfplay_temp: float = 0.0,
    seed: int = 202622,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    agent, _ = load_checkpoint(ckpt_path, device)
    per_arch: Dict[str, Dict[str, Any]] = {}
    tot_w = tot_l = tot_d = 0
    tmm_sum = cov_sum = foc_sum = hold_sum = rnd_sum = 0.0

    for idx, arch in enumerate(ASYMMETRIC_ARCHETYPES):
        res = evaluate_archetype(
            agent=agent,
            board_paths=board_paths,
            mech_paths=mech_paths,
            archetype=arch,
            bot_profile=bot_profile,
            num_matches=matches_per_arch,
            device=device,
            seed=seed + idx * 1009,
        )
        per_arch[arch] = res
        tot_w += res["wins"]
        tot_l += res["losses"]
        tot_d += res["draws"]
        tmm_sum += res["mean_tmm"]
        cov_sum += res["cover_rate"]
        foc_sum += res["focus_fire_rate"]
        hold_sum += res["hold_fire_rate"]
        rnd_sum += res["mean_end_round"]

    n_arch = len(ASYMMETRIC_ARCHETYPES)
    tot_m = max(tot_w + tot_l + tot_d, 1)
    overall = {
        "matches": tot_w + tot_l + tot_d,
        "wins": tot_w,
        "losses": tot_l,
        "draws": tot_d,
        "score_rate": (tot_w + 0.5 * tot_d) / tot_m,
        "draw_rate": tot_d / tot_m,
        "mean_tmm": tmm_sum / n_arch,
        "cover_rate": cov_sum / n_arch,
        "focus_fire_rate": foc_sum / n_arch,
        "hold_fire_rate": hold_sum / n_arch,
        "mean_end_round": rnd_sum / n_arch,
    }

    sp = evaluate_selfplay_stalemate_32x17(
        agent=agent,
        board_paths_32=board_paths_32,
        mech_paths=mech_paths,
        num_matches=selfplay_matches,
        team_size=5,
        device=device,
        seed=seed + 99991,
        temperature=selfplay_temp,
    ) if selfplay_matches > 0 else {}

    return {
        "checkpoint": str(ckpt_path),
        "bot_profile": bot_profile,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "overall_asymmetric": overall,
        "per_archetype": per_arch,
        "selfplay_32x17_stalemate": sp,
    }


def _print_report(res: Dict[str, Any], base: Optional[Dict[str, Any]] = None) -> None:
    print(f"\n=== Asymmetric Combined-Arms Suite: {Path(res['checkpoint']).name} (vs {res['bot_profile']}, cc_w=0.0, {res['elapsed_s']:.1f}s) ===")
    hdr = f"{'Archetype':<16} | {'W-L-D':<9} | {'Score%':>7} | {'Draw%':>6} | {'TMM':>5} | {'Cov%':>5} | {'Foc%':>5} | {'Hold%':>5} | {'EndR':>5}"
    if base is not None:
        hdr += f" | {'dScore':>7} | {'dTMM':>6}"
    print(hdr)
    print("-" * len(hdr))
    for arch in ASYMMETRIC_ARCHETYPES:
        r = res["per_archetype"][arch]
        wld = f"{r['wins']}-{r['losses']}-{r['draws']}"
        line = (
            f"{arch:<16} | {wld:<9} | {100*r['score_rate']:6.1f}% | {100*r['draw_rate']:5.1f}% | "
            f"{r['mean_tmm']:5.2f} | {100*r['cover_rate']:4.0f}% | {100*r['focus_fire_rate']:4.0f}% | "
            f"{100*r['hold_fire_rate']:4.1f}% | {r['mean_end_round']:5.1f}"
        )
        if base is not None:
            br = base["per_archetype"][arch]
            ds = 100.0 * (r["score_rate"] - br["score_rate"])
            dt = r["mean_tmm"] - br["mean_tmm"]
            line += f" | {ds:+6.1f}pp | {dt:+6.2f}"
        print(line)
    ov = res["overall_asymmetric"]
    wld = f"{ov['wins']}-{ov['losses']}-{ov['draws']}"
    tot_line = (
        f"{'OVERALL (6x)':<16} | {wld:<9} | {100*ov['score_rate']:6.1f}% | {100*ov['draw_rate']:5.1f}% | "
        f"{ov['mean_tmm']:5.2f} | {100*ov['cover_rate']:4.0f}% | {100*ov['focus_fire_rate']:4.0f}% | "
        f"{100*ov['hold_fire_rate']:4.1f}% | {ov['mean_end_round']:5.1f}"
    )
    if base is not None:
        bov = base["overall_asymmetric"]
        tot_line += (
            f" | {100*(ov['score_rate']-bov['score_rate']):+6.1f}pp"
            f" | {ov['mean_tmm']-bov['mean_tmm']:+6.2f}"
        )
    print("-" * len(hdr))
    print(tot_line)

    sp = res.get("selfplay_32x17_stalemate") or {}
    if sp:
        delta_s = ""
        if base is not None and base.get("selfplay_32x17_stalemate"):
            bsp = base["selfplay_32x17_stalemate"]
            delta_s = (
                f" (dDraw={100*(sp['draw_rate']-bsp['draw_rate']):+.1f}pp, "
                f"dTMM={sp['mean_tmm']-bsp['mean_tmm']:+.2f}, "
                f"dEndR={sp['mean_end_round']-bsp['mean_end_round']:+.1f})"
            )
        print(
            f"\n[32x17 Held-Out Self-Play Stalemate Audit ({sp['matches']}m, cc_w=0.0)]: "
            f"P0={sp['p0_wins']} P1={sp['p1_wins']} Draws={sp['draws']} "
            f"(DrawRate={100*sp['draw_rate']:.1f}%, MeanEndRnd={sp['mean_end_round']:.1f}) | "
            f"TMM={sp['mean_tmm']:.2f} Cov={100*sp['cover_rate']:.0f}% Hold={100*sp['hold_fire_rate']:.1f}%{delta_s}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track B2.2 Asymmetric Combined-Arms & 32x17 Stalemate Diagnostic Suite"
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Primary checkpoint to evaluate")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline checkpoint for side-by-side deltas")
    parser.add_argument("--matches", type=int, default=32, help="Paired-mirror matches per asymmetric archetype")
    parser.add_argument("--selfplay-matches", type=int, default=32, help="Symmetric 32x17 self-play stalemate mirror matches")
    parser.add_argument("--selfplay-temp", type=float, default=0.0, help="Sampling temperature for 32x17 self-play audit (0.0=greedy)")
    parser.add_argument("--bot-profile", type=str, default="princess_varied")
    parser.add_argument("--map-size", type=str, default="mixed_heldout")
    parser.add_argument("--map-pool", type=str, default="full_corpus")
    parser.add_argument("--unit-pool", choices=["core32", "full_3025", "full_3025_heldout", "full_3025_all"], default="core32")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=202622)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    board_paths, mech_paths = default_training_assets(
        "combined_arms", map_size=args.map_size, map_pool=args.map_pool, unit_pool=args.unit_pool
    )
    board_paths_32, _ = default_training_assets(
        "combined_arms", map_size="2sheet_heldout", map_pool=args.map_pool, unit_pool=args.unit_pool
    )
    print(f"Unit pool: {args.unit_pool} ({len(mech_paths)} units) | Maps: {args.map_pool}/{args.map_size} ({len(board_paths)} boards)", flush=True)

    base_res = None
    if args.baseline is not None:
        base_res = run_full_suite(
            args.baseline,
            board_paths,
            board_paths_32,
            mech_paths,
            device=device,
            matches_per_arch=args.matches,
            selfplay_matches=args.selfplay_matches,
            bot_profile=args.bot_profile,
            selfplay_temp=args.selfplay_temp,
            seed=args.seed,
        )
        _print_report(base_res)

    res = run_full_suite(
        args.ckpt,
        board_paths,
        board_paths_32,
        mech_paths,
        device=device,
        matches_per_arch=args.matches,
        selfplay_matches=args.selfplay_matches,
        bot_profile=args.bot_profile,
        selfplay_temp=args.selfplay_temp,
        seed=args.seed,
    )
    _print_report(res, base=base_res)

    if args.out_json is not None:
        payload = {"primary": res}
        if base_res is not None:
            payload["baseline"] = base_res
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
