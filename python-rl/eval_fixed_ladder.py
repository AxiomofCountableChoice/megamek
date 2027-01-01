#!/usr/bin/env python3
"""
Cross-Generational Fixed Benchmark Ladder CLI (Track B2.5).

Runs a dense deterministic (`temp = 0.0`), side-mirrored (`paired_mirror = True`),
pure zero-sum (`cc_w = 0.0`, `30 / 45` rounds) round-robin across specified `schema 1.0`
RL champions and all 6 Rust tactical anchors (`princess_varied`, `hard_tactical`,
`aggressive_swarm`, `ruthless_flanker`, `cautious_sniper`, `caspar`) across one or more
held-out unit pools (`core32`, `full_3025_heldout`) on all `72` unseen maps (`mixed_heldout`).

Solves exact Anchored Bradley–Terry GLM (+/- 95% Fisher CI, anchored at
`rust_princess_varied_bot = 1200.0`) and Regret Matching+ Empirical Nash Support.

Example:
  python-rl/venv/bin/python3 python-rl/eval_fixed_ladder.py \\
    --candidates B2.4_Best=python-rl/model_objects/rl_d256_ca_b24_best.pt \\
    --unit-pools core32,full_3025_heldout --asymmetric-prob 0.50 --matches 16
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

from rust_env_adapter import collate_rust_obs_batch
from training.common import default_training_assets, enforce_gpu_thermal_guard, load_checkpoint
from training.config import resolve_device
from training.league import PayoffMatrix


DEFAULT_RL_CHAMPS: List[Tuple[str, Path]] = [
    ("B2.0_Best", SCRIPT_DIR / "model_objects" / "rl_d256_ca_b20_best.pt"),
    ("B2.1_Best", SCRIPT_DIR / "model_objects" / "rl_d256_ca_b21_best.pt"),
    ("B2.3b_Best", SCRIPT_DIR / "model_objects" / "rl_d256_ca_b23b_best.pt"),
    ("B2.4_Best", SCRIPT_DIR / "model_objects" / "rl_d256_ca_b24_best.pt"),
]

BASE_RUST_ANCHORS: List[Tuple[str, str]] = [
    ("rust_princess_varied_bot", "princess_varied"),
    ("rust_hard_tactical_bot", "hard_tactical"),
    ("rust_aggressive_swarm_bot", "aggressive_swarm"),
    ("rust_ruthless_flanker_bot", "ruthless_flanker"),
    ("rust_cautious_sniper_bot", "cautious_sniper"),
]

CASPAR_ANCHOR: Tuple[str, str] = ("rust_caspar_bot", "caspar")


def _parse_candidates(spec: Optional[str]) -> List[Tuple[str, Path]]:
    if not spec:
        return [(name, p) for name, p in DEFAULT_RL_CHAMPS if p.is_file()]
    out: List[Tuple[str, Path]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            name, path_s = item.split("=", 1)
            out.append((name.strip(), Path(path_s.strip())))
        else:
            p = Path(item)
            out.append((p.stem, p))
    return out


@torch.no_grad()
def eval_pair(
    agent_a: Any,  # MegaMekAgent or bot_profile str
    agent_b: Any,  # MegaMekAgent or bot_profile str
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    num_matches: int,
    device: torch.device,
    seed: int,
    asymmetric_prob: float = 0.50,
    freeform_bv_prob: float = 0.0,
) -> Tuple[int, int, int]:
    """Run `num_matches` deterministic paired-mirror games (`a` vs `b`) at `cc_w=0.0`."""
    import rust_sim  # type: ignore

    num_envs = min(max(2, int(num_matches)), 32)
    if num_envs % 2 == 1:
        num_envs += 1

    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=4,
        seed=int(seed),
        max_rounds=30,
        team_sizes=[2, 3, 4, 5],
        use_deployment=True,
        force_mix="combined_arms",
        skill_diversity=True,
        paired_mirror=True,
        stitch_prob=0.0,
        asymmetric_prob=float(asymmetric_prob),
        freeform_bv_prob=float(freeform_bv_prob),
        center_control_weight=0.0,
    )
    vec.set_shaping_weights(0.0, 0.0, 1.0)
    a_sides = [i % 2 for i in range(num_envs)]
    use_amp = device.type == "cuda"

    wins = losses = draws = 0
    completed = 0
    obs_list = list(vec.reset_all())

    def _choose(agent_obj: Any, idxs: List[int], cur_obs: List[Any]) -> Dict[int, List[int]]:
        if not idxs:
            return {}
        if isinstance(agent_obj, str):
            all_paths = vec.bot_action_paths(0.0, agent_obj)
            return {ei: all_paths[ei] for ei in idxs}
        sub = [cur_obs[ei] for ei in idxs]
        batch = collate_rust_obs_batch(sub, device=device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            paths, _, _ = agent_obj.act_batch(batch, deterministic=True, temperature=1.0)
        return {ei: paths[k] for k, ei in enumerate(idxs)}

    while completed < num_matches:
        wave_target = min(num_envs, num_matches - completed)
        wave_done = [i >= wave_target for i in range(num_envs)]
        while not all(wave_done):
            players = [int(p) for p in vec.active_players()]
            a_idx = [i for i in range(wave_target) if not wave_done[i] and players[i] == a_sides[i]]
            b_idx = [i for i in range(wave_target) if not wave_done[i] and players[i] != a_sides[i]]
            p_a = _choose(agent_a, a_idx, obs_list)
            p_b = _choose(agent_b, b_idx, obs_list)
            chosen: List[List[int]] = [[] for _ in range(num_envs)]
            for ei, p in p_a.items():
                chosen[ei] = p
            for ei, p in p_b.items():
                chosen[ei] = p
            next_obs, _rews, dones, winners = vec.step_batch(chosen)
            for i in range(wave_target):
                if not wave_done[i] and bool(dones[i]):
                    wave_done[i] = True
                    completed += 1
                    w = winners[i]
                    w_norm = None if (w is None or int(w) not in (0, 1)) else int(w)
                    if w_norm is None:
                        draws += 1
                    elif w_norm == a_sides[i]:
                        wins += 1
                    else:
                        losses += 1
            obs_list = list(next_obs)
        if completed < num_matches:
            obs_list = list(vec.reset_all())
    return wins, losses, draws


def run_suite(
    suite_name: str,
    unit_pool: str,
    rl_names: Sequence[str],
    anchor_names: Sequence[str],
    agents: Dict[str, Any],
    device: torch.device,
    map_size: str = "mixed_heldout",
    map_pool: str = "full_corpus",
    asymmetric_prob: float = 0.50,
    freeform_bv_prob: float = 0.0,
    rl_matches: int = 16,
    bot_matches: int = 32,
    base_seed: int = 250000,
    max_gpu_temp: int = 54,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    boards, mechs = default_training_assets(
        "combined_arms", map_size=map_size, map_pool=map_pool, unit_pool=unit_pool
    )
    names = list(rl_names) + list(anchor_names)
    pm = PayoffMatrix(k_factor=24.0, online_decay=1.0, non_stationary_entities=())
    for n in names:
        pm.register_entity(n, initial_elo=1200.0, fixed_elo=(n == "rust_princess_varied_bot"))

    print(
        f"\n================ {suite_name} (units={unit_pool} [{len(mechs)}], maps={len(boards)} [{map_size}], "
        f"asym={asymmetric_prob:.2f}, freeform={freeform_bv_prob:.2f}, cc_w=0.0) ================",
        flush=True,
    )
    pair_idx = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            both_bots = isinstance(agents[na], str) and isinstance(agents[nb], str)
            m = bot_matches if both_bots else rl_matches
            w, l, d = eval_pair(
                agents[na],
                agents[nb],
                boards,
                mechs,
                num_matches=m,
                device=device,
                seed=base_seed + pair_idx * 131,
                asymmetric_prob=asymmetric_prob,
                freeform_bv_prob=freeform_bv_prob,
            )
            pm.set_pair_counts(na, nb, w, l, d)
            pair_idx += 1
            if not both_bots and max_gpu_temp > 0:
                enforce_gpu_thermal_guard(max_gpu_temp)
        print(f"  Completed row {i + 1}/{len(names)} ({names[i]}) [{time.perf_counter() - t0:.1f}s]", flush=True)

    elos, ses = pm.compute_bradley_terry(
        names, anchor_name="rust_princess_varied_bot", anchor_elo=1200.0, prior_strength=0.25
    )
    nash_w, eq_expl = pm.compute_pool_nash(names, iterations=3000)
    gs = pm.gamescape_metrics(names)

    ranked = sorted(names, key=lambda n: elos[n], reverse=True)
    print(
        f"\n--- {suite_name} Anchored Bradley-Terry Ladder (95% Fisher CI) | "
        f"GS={gs['gamescape_nuclear_norm']:.2f} (r={gs['gamescape_eff_rank']:.1f}) ---"
    )
    print(f"{'Rank':<4} | {'Entity':<26} | {'BT Elo':>7} | {'95% CI':>7} | {'NashW':>6} | {'AvgScore':>8}")
    print("-" * 72)
    summary_rows = []
    for rk, n in enumerate(ranked, 1):
        scores = [pm.win_prob(n, o) for o in names if o != n]
        avg_s = sum(scores) / max(len(scores), 1)
        print(f"#{rk:<3} | {n:<26} | {elos[n]:7.1f} | ±{1.96*ses[n]:5.1f} | {nash_w.get(n, 0.0):6.3f} | {100*avg_s:7.1f}%")
        summary_rows.append(
            {
                "rank": rk,
                "name": n,
                "bt_elo": round(float(elos[n]), 2),
                "bt_se": round(float(ses[n]), 2),
                "ci95": round(float(1.96 * ses[n]), 2),
                "nash_weight": round(float(nash_w.get(n, 0.0)), 4),
                "avg_score": round(float(avg_s), 4),
            }
        )

    rl_matrix: Dict[str, Dict[str, Any]] = {}
    if len(rl_names) >= 2:
        print(f"\n--- {suite_name} RL-vs-RL Pairwise Matrix (row score % vs col) ---")
        hdr = f"{'Row \\ Col':<14}" + "".join(f"{c:>13}" for c in rl_names)
        print(hdr)
        for a in rl_names:
            row_s = f"{a:<14}"
            rl_matrix[a] = {}
            for b in rl_names:
                if a == b:
                    row_s += f"{'—':>13}"
                else:
                    p = pm.win_prob(a, b)
                    rec = pm.records[a][b]
                    cell = f"{100*p:5.1f}%({int(rec[0])}-{int(rec[1])}-{int(rec[2])})"
                    row_s += cell.rjust(13)
                    rl_matrix[a][b] = {
                        "score": round(float(p), 4),
                        "w": int(rec[0]),
                        "l": int(rec[1]),
                        "d": int(rec[2]),
                    }
            print(row_s)

    return {
        "suite": suite_name,
        "unit_pool": unit_pool,
        "map_size": map_size,
        "num_units": len(mechs),
        "num_boards": len(boards),
        "asymmetric_prob": asymmetric_prob,
        "freeform_bv_prob": freeform_bv_prob,
        "rl_matches_per_pair": rl_matches,
        "bot_matches_per_pair": bot_matches,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "gamescape": gs,
        "pool_eq_expl": round(float(eq_expl), 5),
        "ladder": summary_rows,
        "rl_matrix": rl_matrix,
        "payoff": pm.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Generational Fixed Benchmark Ladder Evaluator")
    parser.add_argument(
        "--candidates",
        type=str,
        default=None,
        help="Comma-separated 'Name=path.pt,...' list (defaults to canonical schema-1.0 B2.0/B2.1/B2.3b/B2.4 champions)",
    )
    parser.add_argument(
        "--unit-pools",
        type=str,
        default="core32,full_3025_heldout",
        help="Comma-separated unit pools to evaluate (e.g. 'core32,full_3025_heldout')",
    )
    parser.add_argument("--map-size", type=str, default="mixed_heldout")
    parser.add_argument("--map-pool", type=str, default="full_corpus")
    parser.add_argument("--asymmetric-prob", type=float, default=0.50)
    parser.add_argument("--freeform-bv-prob", type=float, default=0.0)
    parser.add_argument("--matches", type=int, default=16, help="Matches per pair involving an RL policy")
    parser.add_argument("--bot-matches", type=int, default=32, help="Matches per bot-vs-bot pair")
    parser.add_argument("--include-caspar", action="store_true", default=True)
    parser.add_argument("--no-include-caspar", dest="include_caspar", action="store_false")
    parser.add_argument("--max-gpu-temp", type=int, default=54)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    torch.set_float32_matmul_precision("high")
    device = resolve_device(args.device)
    candidates = _parse_candidates(args.candidates)
    anchors = list(BASE_RUST_ANCHORS)
    if args.include_caspar:
        anchors.append(CASPAR_ANCHOR)

    agents: Dict[str, Any] = {}
    rl_names: List[str] = []
    for name, path in candidates:
        if not path.is_file():
            raise FileNotFoundError(f"Candidate checkpoint not found: {path}")
        ag, _ = load_checkpoint(path, device)
        ag.eval()
        agents[name] = ag
        rl_names.append(name)
    anchor_names: List[str] = []
    for name, prof in anchors:
        agents[name] = prof
        anchor_names.append(name)

    pools = [p.strip() for p in args.unit_pools.split(",") if p.strip()]
    results: Dict[str, Any] = {}
    for idx, upool in enumerate(pools):
        suite_tag = f"{upool.upper()}_LADDER"
        results[upool] = run_suite(
            suite_tag,
            upool,
            rl_names,
            anchor_names,
            agents,
            device,
            map_size=args.map_size,
            map_pool=args.map_pool,
            asymmetric_prob=args.asymmetric_prob,
            freeform_bv_prob=args.freeform_bv_prob,
            rl_matches=args.matches,
            bot_matches=args.bot_matches,
            base_seed=250100 + idx * 10000,
            max_gpu_temp=args.max_gpu_temp,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved Fixed Benchmark Ladder -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
