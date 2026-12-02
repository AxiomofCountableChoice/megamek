#!/usr/bin/env python3
"""
Phase 2 Throughput Benchmark & Replay Smoke Tool for `rust_sim`.

Measures:
  1. Pure-Rust rayon parallel rollout (`VecBattleTechEnv.bench_random_rollout`) —
     includes full BattleTech rules, v2 StateGraph (28 edge types), Canonical
     Weapon-Ordered ActionTree construction, and automatic episode resets.
  2. Full PyO3 Python + NumPy roundtrip (`VecBattleTechEnv.step_batch`) —
     includes GIL-released parallel stepping plus Python dict/NumPy obs packing.

Optionally exports a full 2v2 skirmish to an interactive standalone HTML replay
via `python-rl/validations/render_game_state.py` (`--export-replay <out.html>`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import rust_sim  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"


def default_assets():
    boards = [
        MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Grassland 3.board",
        MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Desert 2.board",
        MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 1.board",
        MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 2.board",
        MM_DATA_DIR / "boards" / "GrassLands" / "16x17 Grasslands Lakes.board",
    ]
    base = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
    mechs = [
        base / "Hunchback HBK-4G.mtf",
        base / "Centurion CN9-A.mtf",
        base / "Wolverine WVR-6R.mtf",
        base / "Shadow Hawk SHD-2H.mtf",
        base / "Awesome AWS-8Q.mtf",
        base / "Catapult CPLT-C1.mtf",
        base / "Jenner JR7-D.mtf",
        base / "Warhammer WHM-6R.mtf",
    ]
    return [str(p) for p in boards], [str(p) for p in mechs]


def bench_pure_rust(
    board_paths, mech_paths, num_envs: int, team_size: int, steps_per_env: int, seed: int
):
    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        board_paths,
        mech_paths,
        team_size=team_size,
        seed=seed,
        max_rounds=30,
    )
    # Warmup
    vec.bench_random_rollout(25)

    t0 = time.perf_counter()
    total_steps, total_eps = vec.bench_random_rollout(steps_per_env)
    dt = time.perf_counter() - t0
    sps = total_steps / dt
    print(
        f"  [Pure Rust rayon] {team_size}v{team_size} | envs={num_envs:2d} | "
        f"steps={total_steps:6d} | eps={total_eps:4d} | "
        f"time={dt:5.2f}s | {sps:9.1f} env steps/sec"
    )
    return sps, total_steps, total_eps, dt


def bench_pyo3_roundtrip(
    board_paths, mech_paths, num_envs: int, team_size: int, batches: int, seed: int
):
    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        board_paths,
        mech_paths,
        team_size=team_size,
        seed=seed,
        max_rounds=30,
    )
    vec.reset_all()
    # Warmup
    for _ in range(5):
        paths = vec.sample_random_paths()
        vec.step_batch(paths)

    t0 = time.perf_counter()
    total_eps = 0
    for _ in range(batches):
        paths = vec.sample_random_paths()
        _obs, _rews, dones, _winners = vec.step_batch(paths)
        total_eps += int(dones.sum())
    dt = time.perf_counter() - t0
    total_steps = num_envs * batches
    sps = total_steps / dt
    print(
        f"  [PyO3+NumPy step] {team_size}v{team_size} | envs={num_envs:2d} | "
        f"steps={total_steps:6d} | eps={total_eps:4d} | "
        f"time={dt:5.2f}s | {sps:9.1f} env steps/sec"
    )
    return sps, total_steps, total_eps, dt


def export_sample_replay(board_path: str, mech_paths, out_html: Path, seed: int = 2026):
    sys.path.insert(0, str(REPO_ROOT / "python-rl" / "validations"))
    from render_game_state import generate_rust_replay_html

    env = rust_sim.BattleTechEnv(
        board_path,
        [mech_paths[0], mech_paths[2]],  # HBK-4G + WVR-6R
        [mech_paths[1], mech_paths[3]],  # CN9-A + SHD-2H
        seed=seed,
        max_rounds=12,
        record_replay=True,
    )
    steps = 0
    done = False
    while not done and steps < 200:
        path = env.sample_random_path()
        _obs, _rew, done, _info = env.step_action_path(path)
        steps += 1
    replay_data = json.loads(env.export_replay_json())
    out_html.parent.mkdir(parents=True, exist_ok=True)
    generate_rust_replay_html(replay_data, out_html)
    print(
        f"\nExported 2v2 Rust replay ({len(replay_data['frames'])} frames, "
        f"{steps} macro steps, done={done}) -> {out_html}"
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark rust_sim VecBattleTechEnv throughput.")
    parser.add_argument("--steps-per-env", type=int, default=400, help="Pure-Rust steps per env")
    parser.add_argument("--batches", type=int, default=150, help="PyO3 step_batch iterations")
    parser.add_argument("--min-sps", type=float, default=5000.0, help="Phase 2 throughput gate (steps/s)")
    parser.add_argument("--export-replay", type=Path, default=None, help="Optional HTML replay output path")
    args = parser.parse_args()

    board_paths, mech_paths = default_assets()
    print(
        f"rust_sim throughput benchmark (schema={rust_sim.schema_version()}, "
        f"cpu_count={os.cpu_count()}, boards={len(board_paths)}, mechs={len(mech_paths)})"
    )
    print("-" * 86)

    peak_rust_2v2 = 0.0
    peak_pyo3_2v2 = 0.0
    for team_size in (1, 2):
        for num_envs in (8, 16, 32):
            sps, _, _, _ = bench_pure_rust(
                board_paths, mech_paths, num_envs, team_size, args.steps_per_env, seed=100 + num_envs
            )
            if team_size == 2:
                peak_rust_2v2 = max(peak_rust_2v2, sps)
        for num_envs in (16, 32):
            sps, _, _, _ = bench_pyo3_roundtrip(
                board_paths, mech_paths, num_envs, team_size, args.batches, seed=200 + num_envs
            )
            if team_size == 2:
                peak_pyo3_2v2 = max(peak_pyo3_2v2, sps)
        print("-" * 86)

    print(
        f"Peak 2v2 Pure-Rust rayon: {peak_rust_2v2:,.1f} steps/sec | "
        f"Peak 2v2 PyO3+NumPy roundtrip: {peak_pyo3_2v2:,.1f} steps/sec"
    )
    if args.export_replay is not None:
        export_sample_replay(board_paths[4], mech_paths, args.export_replay)

    if peak_rust_2v2 < args.min_sps:
        print(f"FAIL: Peak 2v2 Pure-Rust {peak_rust_2v2:.1f} < gate {args.min_sps:.1f} steps/sec")
        sys.exit(1)
    print(f"PASS: Exceeds Phase 2 throughput gate (>= {args.min_sps:,.0f} env steps/sec).")


if __name__ == "__main__":
    main()
