"""
Live Headless MegaMek Princess Gauntlet Evaluator & Interactive HTML Replay Exporter.

Evaluates a trained `MegaMekAgent` (or Product-of-Experts ensemble) directly against live
MegaMek Princess over TCP MessagePack using the native Java `RLTensorBuilder` -> Python
`StateParser` bridge with ZERO runtime dependency on `rust-sim` (unless `--verify-parity`
is explicitly requested).

Features:
  - Clean official 16x17 `.board` files via `-board` (or `-randomMap`), mirrored lance pairs
    to eliminate BV bias across matches.
  - Parallel headless MegaMek JVMs with unique `(server_port, rl_port = server_port + 1000)`
    allocation and strict POSIX process-group cleanup (`start_new_session=True`).
  - Uncontended single-pass inference latency telemetry (`p50`, `p95`, `max` ms/turn on CPU/GPU),
    beam-search width selection (`--beam-width 1` vs `3`), 95% Wilson score CI, surviving BV ratio,
    torso-twist & heat discipline metrics, and zero-error bridge accounting.
  - Optional standalone interactive HTML replay export (`--export-replay`) featuring the SVG hex
    map, facing/torso-twist indicators, firing arcs, real MegaMek combat reports, unit HUD cards,
    and an interactive Critic `V(s)` trajectory chart.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MEGAMEK_DIR = REPO_ROOT / "megamek"
MEGAMEK_BIN = MEGAMEK_DIR / "build" / "install" / "MegaMek" / "bin" / "megamek"
VALIDATIONS_DIR = SCRIPT_DIR / "validations"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env import MegaMekEnvironment
from models.agent import MegaMekAgent
from training.common import default_training_assets, load_checkpoint
from training.ensemble import EnsembleMegaMekAgent


# ---------------------------------------------------------------------------
# Statistics & Port Helpers
# ---------------------------------------------------------------------------


def wilson_ci(wins: float, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Exact 95% Wilson score confidence interval for proportion `wins / total`."""
    if total <= 0:
        return 0.0, 0.0
    p = max(0.0, min(1.0, float(wins) / float(total)))
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def allocate_port_pair(preferred_base: int, used_ports: set[int], lock: threading.Lock) -> Tuple[int, int]:
    """Allocate a verified-free `(server_port, rl_port = server_port + 1000)` pair."""
    with lock:
        cand = preferred_base
        for _ in range(400):
            rl_cand = cand + 1000
            if cand in used_ports or rl_cand in used_ports:
                cand += 7
                continue
            s1 = s2 = None
            try:
                s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s1.bind(("127.0.0.1", cand))
                s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s2.bind(("127.0.0.1", rl_cand))
                used_ports.add(cand)
                used_ports.add(rl_cand)
                return cand, rl_cand
            except OSError:
                cand += 7
            finally:
                if s1 is not None:
                    s1.close()
                if s2 is not None:
                    s2.close()
    raise RuntimeError(f"Could not allocate free (server_port, rl_port) pair near {preferred_base}")


def terminate_proc_group(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            try:
                proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5.0)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Matchup Scheduling & Result Schema
# ---------------------------------------------------------------------------


PRINCESS_PROFILES: Tuple[str, ...] = (
    "DEFAULT",
    "RUTHLESS",
    "BERSERK",
    "CAUTIOUS_SNIPER",
    "COHESIVE_LANCE",
    "PIRATE",
)

HARD_PRINCESS_PROFILES: Tuple[str, ...] = (
    "DEFAULT",
    "DEFAULT_HARD",
    "HARD_UTILITY",
    "AGGRESSIVE_SWARM",
)


@dataclass
class MatchSpec:
    match_idx: int
    board_path: Optional[str]
    p1_mechs: List[str]
    p2_mechs: List[str]
    princess_profile: str = "DEFAULT"
    princess_skill: Optional[str] = None


@dataclass
class MatchResult:
    match_idx: int
    board_name: str
    p1_names: List[str]
    p2_names: List[str]
    outcome: str  # "WIN", "LOSS", "DRAW", "ADJ_WIN", "ADJ_LOSS", "ERROR"
    raw_win: bool
    bv_win: Optional[bool]
    rounds_played: int
    rl_turns: int
    wall_seconds: float
    final_bv1: float
    final_bv2: float
    initial_bv1: float
    initial_bv2: float
    surviving_bv_ratio_p1: float
    surviving_bv_ratio_p2: float
    princess_profile: str = "DEFAULT"
    latencies_ms: List[float] = field(default_factory=list)
    firing_turns: int = 0
    nonzero_twists: int = 0
    hold_fire_turns: int = 0
    friendly_heats: List[float] = field(default_factory=list)
    shutdown_turns: int = 0
    parity_checks_passed: int = 0
    error: Optional[str] = None


def build_match_schedule(
    num_matches: int,
    team_size: int,
    preset: str,
    random_map: bool,
    princess_profile: str = "DEFAULT",
    vary_princess: bool = False,
    princess_suite: Optional[str] = None,
    princess_skill: Optional[str] = None,
    start_match: int = 0,
) -> List[MatchSpec]:
    boards, mechs = default_training_assets(preset)
    assert len(mechs) >= 2 * team_size, f"Preset '{preset}' needs >= {2 * team_size} mechs, has {len(mechs)}"

    # Create BV-balanced paired rosters (match 2k = A vs B, match 2k+1 = B vs A on identical board & Princess profile!)
    pairs: List[Tuple[List[str], List[str]]] = []
    if team_size == 1:
        # Classic balanced 1v1 duels (each pair closely matched in BV)
        pairs = [
            ([mechs[0]], [mechs[1]]),  # HBK-4G (1041) vs CN9-A (945)
            ([mechs[2]], [mechs[3]]),  # WVR-6R (1101) vs SHD-2H (1064)
        ]
        if len(mechs) >= 8:
            pairs.append(([mechs[4]], [mechs[7]]))  # AWS-8Q vs WHM-6R
            pairs.append(([mechs[5]], [mechs[2]]))  # CPLT-C1 vs WVR-6R
    elif team_size == 2:
        # Balanced 2v2 lances
        pairs = [
            ([mechs[0], mechs[2]], [mechs[1], mechs[3]]),  # HBK+WVR (2142) vs CN9+SHD (2009)
            ([mechs[0], mechs[3]], [mechs[1], mechs[2]]),  # HBK+SHD (2105) vs CN9+WVR (2046)
        ]
        if len(mechs) >= 8:
            pairs.append(([mechs[4], mechs[6]], [mechs[7], mechs[5]]))
    elif team_size == 3:
        # Balanced 3v3 lances
        if len(mechs) >= 12:
            pairs = [
                ([mechs[7], mechs[2], mechs[1]], [mechs[5], mechs[3], mechs[6]]),
                ([mechs[4], mechs[0], mechs[11]], [mechs[9], mechs[10], mechs[6]]),
                ([mechs[8], mechs[1], mechs[11]], [mechs[5], mechs[10], mechs[0]]),
            ]
        else:
            pairs = [
                ([mechs[4], mechs[0], mechs[6]], [mechs[5], mechs[7], mechs[1]]),
                ([mechs[7], mechs[2], mechs[1]], [mechs[5], mechs[3], mechs[6]]),
            ]
    elif team_size == 4:
        # 4v4 lance-on-lance pairings (all pairs within ~0.1% - 1.6% BV before mirroring!)
        if len(mechs) >= 12:
            pairs = [
                # Pair 0: WHM+CPLT+WVR+JR7 (4674) vs AWS+HBK+SHD+CN9 (4655)
                ([mechs[7], mechs[5], mechs[2], mechs[6]], [mechs[4], mechs[0], mechs[3], mechs[1]]),
                # Pair 1: AS7+GRF+HBK+PNT (4979) vs AWS+TDR+WVR+CN9 (4986)
                ([mechs[8], mechs[10], mechs[0], mechs[11]], [mechs[4], mechs[9], mechs[2], mechs[1]]),
                # Pair 2: CPLT+TDR+SHD+JR7 (4673) vs WHM+GRF+WVR+CN9 (4617)
                ([mechs[5], mechs[9], mechs[3], mechs[6]], [mechs[7], mechs[10], mechs[2], mechs[1]]),
                # Pair 3: AS7+TDR+CN9+JR7 (5052) vs AWS+CPLT+WHM+PNT (5072)
                ([mechs[8], mechs[9], mechs[1], mechs[6]], [mechs[4], mechs[5], mechs[7], mechs[11]]),
                # Pair 4: GRF+WVR+HBK+PNT (4183) vs TDR+SHD+CN9+JR7 (4219)
                ([mechs[10], mechs[2], mechs[0], mechs[11]], [mechs[9], mechs[3], mechs[1], mechs[6]]),
                # Pair 5: AWS+WHM+SHD+PNT (4737) vs CPLT+GRF+HBK+WVR (4813)
                ([mechs[4], mechs[7], mechs[3], mechs[11]], [mechs[5], mechs[10], mechs[0], mechs[2]]),
            ]
        else:
            pairs = [
                # Pair 0: WHM+CPLT+WVR+JR7 (4674) vs AWS+HBK+SHD+CN9 (4655)
                ([mechs[7], mechs[5], mechs[2], mechs[6]], [mechs[4], mechs[0], mechs[3], mechs[1]]),
                # Pair 1: AWS+WVR+SHD+JR7 (4645) vs CPLT+WHM+HBK+CN9 (4684)
                ([mechs[4], mechs[2], mechs[3], mechs[6]], [mechs[5], mechs[7], mechs[0], mechs[1]]),
            ]
    else:
        # 5v5 reinforced lance / Star pairings (all 6 pairs within 0.16% - 0.85% BV before mirroring!)
        pairs = [
            # Pair 0: AS7+WHM+WVR+HBK+PNT (6107) vs AWS+CPLT+TDR+CN9+JR7 (6159)
            ([mechs[8], mechs[7], mechs[2], mechs[0], mechs[11]], [mechs[4], mechs[5], mechs[9], mechs[1], mechs[6]]),
            # Pair 1: AS7+CPLT+GRF+CN9+JR7 (6388) vs AWS+TDR+WHM+WVR+SHD (6404)
            ([mechs[8], mechs[5], mechs[10], mechs[1], mechs[6]], [mechs[4], mechs[9], mechs[7], mechs[2], mechs[3]]),
            # Pair 2: AS7+TDR+SHD+HBK+PNT (6106) vs AWS+CPLT+GRF+CN9+JR7 (6096)
            ([mechs[8], mechs[9], mechs[3], mechs[0], mechs[11]], [mechs[4], mechs[5], mechs[10], mechs[1], mechs[6]]),
            # Pair 3: AWS+WHM+GRF+CN9+PNT (5890) vs CPLT+TDR+WVR+SHD+HBK (5940)
            ([mechs[4], mechs[7], mechs[10], mechs[1], mechs[11]], [mechs[5], mechs[9], mechs[2], mechs[3], mechs[0]]),
            # Pair 4: AS7+GRF+WVR+CN9+PNT (5984) vs CPLT+TDR+WHM+SHD+JR7 (5972)
            ([mechs[8], mechs[10], mechs[2], mechs[1], mechs[11]], [mechs[5], mechs[9], mechs[7], mechs[3], mechs[6]]),
            # Pair 5: AWS+TDR+WVR+HBK+JR7 (5957) vs AS7+WHM+SHD+CN9+PNT (5974)
            ([mechs[4], mechs[9], mechs[2], mechs[0], mechs[6]], [mechs[8], mechs[7], mechs[3], mechs[1], mechs[11]]),
        ]

    active_suite: Optional[Tuple[str, ...]] = None
    if princess_suite == "hard4":
        active_suite = HARD_PRINCESS_PROFILES
    elif princess_suite == "varied6" or vary_princess:
        active_suite = PRINCESS_PROFILES

    schedule: List[MatchSpec] = []
    for offset in range(num_matches):
        i = start_match + offset
        pair_num = i // 2
        if active_suite is not None:
            profile = active_suite[pair_num % len(active_suite)]
            suite_len = len(active_suite)
        else:
            profile = princess_profile.upper()
            suite_len = len(PRINCESS_PROFILES)
        # Decorrelate lance pairs from Princess profiles across cycles
        pair_idx = (pair_num + pair_num // suite_len) % len(pairs)
        board_idx = pair_num % len(boards)
        a_team, b_team = pairs[pair_idx]
        if i % 2 == 0:
            p1, p2 = list(a_team), list(b_team)
        else:
            p1, p2 = list(b_team), list(a_team)
        schedule.append(
            MatchSpec(
                match_idx=i,
                board_path=None if random_map else boards[board_idx],
                p1_mechs=p1,
                p2_mechs=p2,
                princess_profile=profile,
                princess_skill=princess_skill,
            )
        )
    return schedule


# ---------------------------------------------------------------------------
# Single-Pass Neural Inference with Value Trajectory Capture
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_agent_step(
    agent: Any,
    state_graph,
    deterministic: bool,
    beam_width: int,
    device: torch.device,
    infer_lock: threading.Lock,
) -> Tuple[Dict[str, Any], float, float, float, float]:
    """
    Single encoder+actor+critic forward pass returning:
      `(action_dict, v_mean, v_std, log_prob, elapsed_ms)`.
    Serializes behind `infer_lock` so measured CPU/GPU latencies reflect true uncontended
    single-turn latency without parallel worker thread thrashing.
    """
    with infer_lock:
        g = state_graph.to(device) if device.type != "cpu" else state_graph
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        if isinstance(agent, EnsembleMegaMekAgent):
            action_dict, v_mean, v_std, lp = agent.infer_step(g, deterministic, beam_width)
        else:
            memory, x_dict = agent.encoder(g)
            v_mean_t = agent.compute_values(memory)
            v_mean = float(v_mean_t.squeeze().item())
            v_std = 0.0

            if (
                "action" not in g.node_types
                or g["action"].x is None
                or g["action"].x.size(0) == 0
            ):
                action_dict = {"selected_entity_id": -1, "selected_path_index": -1}
                lp = 0.0
            else:
                e_actions = agent.actor_pointer.compute_action_embeddings(x_dict, g)
                seq, lp = agent._sample_agnostic_trajectory(
                    memory,
                    e_actions,
                    g,
                    deterministic=deterministic,
                    beam_width=beam_width,
                )
                action_dict = agent._decode_trajectory(g, seq)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return action_dict, v_mean, v_std, float(lp), elapsed_ms


# ---------------------------------------------------------------------------
# Replay Frame Recorder & Interactive HTML Exporter (with Critic V(s) +/- 2s)
# ---------------------------------------------------------------------------


def _build_replay_frame(
    step_idx: int,
    payload: Dict[str, Any],
    action_dict: Dict[str, Any],
    v_mean: float,
    v_std: float,
    latency_ms: float,
    width: int,
    height: int,
) -> Dict[str, Any]:
    state = payload.get("state") or {}
    entities = state.get("entities") or []
    positions = state.get("unit_positions") or []
    meta_list = state.get("entities_meta") or []
    rewards = payload.get("rewards") or {}

    units_snap = []
    for i, u in enumerate(entities):
        if len(u) < 66:
            continue
        if i < len(positions) and len(positions[i]) == 2:
            ux, uy = int(positions[i][0]), int(positions[i][1])
        else:
            ux = int(round(((u[1] + 1.0) * 0.5) * max(width - 1, 1)))
            uy = int(round(((u[2] + 1.0) * 0.5) * max(height - 1, 1)))
        ang = math.atan2(u[3], u[4])
        facing = int(round(ang / (math.pi / 3.0))) % 6
        s_ang = math.atan2(u[5], u[6])
        sec_facing = int(round(s_ang / (math.pi / 3.0))) % 6

        m = meta_list[i] if i < len(meta_list) and isinstance(meta_list[i], dict) else {}
        units_snap.append({
            "idx": i,
            "id": int(m.get("id", i)),
            "name": str(m.get("short_name") or m.get("name") or f"Unit#{i}"),
            "friendly": bool(u[0] > 0.5),
            "x": ux,
            "y": uy,
            "facing": facing,
            "sec_facing": sec_facing,
            "heat": int(round(u[7] * 30.0)),
            "heat_cap": int(round(u[8] * 30.0)),
            "armor_pct": round(float(u[9]) * 100.0, 1),
            "int_pct": round(float(u[10]) * 100.0, 1),
            "prone": bool(u[19] > 0.5),
            "destroyed": bool(u[20] > 0.5),
            "shutdown": bool(u[22] > 0.5),
            "pilot_hits": int(round(u[56] * 6.0)),
            "expl_ammo_max": round(max(u[58:66]) * 200.0, 0),
            "front_armor_pct": [round(float(u[36 + loc]) * 100.0, 0) for loc in range(8)],
            "internal_pct": [round(float(u[47 + loc]) * 100.0, 0) for loc in range(8)],
            "init_bv": int(round(u[55] * 3000.0)),
        })

    ctx = str(payload.get("context", "UNKNOWN"))
    mask = payload.get("mask") or {}
    summary = _format_live_action_summary(ctx, action_dict, mask, units_snap, width)
    attacks_viz = []
    if ctx.startswith("WEAPON") and isinstance(action_dict.get("attacks"), list):
        src_i = int(action_dict.get("selected_entity_id", -1))
        for att in action_dict["attacks"]:
            if isinstance(att, dict):
                attacks_viz.append({"src": src_i, "dst": int(att.get("target_id", -1))})
    elif ctx.startswith("PHYSICAL") and isinstance(action_dict.get("attack"), dict):
        src_i = int(action_dict.get("selected_entity_id", -1))
        attacks_viz.append({"src": src_i, "dst": int(action_dict["attack"].get("target_id", -1))})

    return {
        "step": step_idx,
        "round": int(state.get("round_number", 0)),
        "turn": int(state.get("turn_number", step_idx)),
        "phase": str(state.get("phase_main", ctx)),
        "context": ctx,
        "action_summary": summary,
        "v_mean": round(v_mean, 4),
        "v_std": round(v_std, 4),
        "latency_ms": round(latency_ms, 2),
        "bv1": round(float(rewards.get("bv1", 0.0)), 1),
        "bv2": round(float(rewards.get("bv2", 0.0)), 1),
        "units": units_snap,
        "attacks": attacks_viz,
        "reports": list(payload.get("reports") or []),
    }


def _format_live_action_summary(
    ctx: str,
    action_dict: Dict[str, Any],
    mask: Dict[str, Any],
    units_snap: List[Dict[str, Any]],
    width: int,
) -> str:
    def uname(idx: int) -> str:
        if 0 <= idx < len(units_snap):
            return f"#{idx} {units_snap[idx]['name']}"
        return f"Unit#{idx}"

    src_i = int(action_dict.get("selected_entity_id", -1))
    if ctx.startswith("MOVEMENT"):
        pidx = int(action_dict.get("selected_path_index", -1))
        paths = mask.get("valid_paths") or []
        if 0 <= pidx < len(paths):
            pm = paths[pidx]
            di = int(pm.get("dest_index", 0))
            hx, hy = di % max(width, 1), di // max(width, 1)
            mode = "JUMP" if pm.get("is_jump") else ("RUN" if pm.get("is_run") else ("WALK" if pm.get("mp_used", 0) > 0 else "STAND"))
            return f"{uname(src_i)} {mode} -> ({hx+1:02d}{hy+1:02d}) F={pm.get('dest_facing')} MP={pm.get('mp_used')} TMM=+{pm.get('tmm', 0)}"
        return f"{uname(src_i)} Path#{pidx}"
    if ctx.startswith("WEAPON"):
        tw = int(action_dict.get("twist", 0))
        atks = action_dict.get("attacks") or []
        if not atks:
            return f"{uname(src_i)} HOLD FIRE (twist={tw:+d})"
        tgts = sorted({int(a.get("target_id", -1)) for a in atks if isinstance(a, dict)})
        tgt_str = ", ".join(uname(t) for t in tgts)
        return f"{uname(src_i)} twist={tw:+d} | {len(atks)} wpn(s) -> {tgt_str}"
    if ctx.startswith("PHYSICAL"):
        att = action_dict.get("attack")
        if isinstance(att, dict) and att.get("target_id") is not None:
            return f"{uname(src_i)} physical(type={att.get('action_type')}) -> {uname(int(att['target_id']))}"
        return f"{uname(src_i)} PASS physical"
    return json.dumps(action_dict)


def export_live_megamek_replay_html(
    replay_bundle: Dict[str, Any],
    output_path: Path,
) -> None:
    """Export standalone interactive HTML replay with MegaMek combat reports & Critic V(s) +/- 2s chart."""
    safe_json = json.dumps(replay_bundle).replace("</", "<\\/")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Live MegaMek RL Policy vs. Princess — Interactive Replay</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; display: flex; flex-direction: column; height: 100vh; margin: 0; background: #111419; color: #e2e8f0; }}
    #header {{ background: #1a1f29; padding: 10px 16px; display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid #2d3545; gap: 12px; }}
    #controls {{ display: flex; align-items: center; gap: 8px; }}
    #scrubber {{ width: 200px; accent-color: #38bdf8; }}
    button {{ background: #262e3d; color: #e2e8f0; border: 1px solid #3c465c; border-radius: 4px; padding: 5px 11px; cursor: pointer; font-size: 13px; }}
    button:hover:not(:disabled) {{ background: #364156; }}
    button:disabled {{ opacity: 0.4; cursor: not-allowed; }}
    #main {{ display: flex; flex: 1; overflow: hidden; }}
    #map-container {{ flex: 1; overflow: auto; background: #151921; padding: 14px; display: flex; justify-content: center; align-items: flex-start; }}
    #sidebar {{ width: 440px; background: #1a1f29; border-left: 1px solid #2d3545; display: flex; flex-direction: column; overflow: hidden; }}
    .panel {{ padding: 9px 13px; border-bottom: 1px solid #293140; }}
    .panel-title {{ font-weight: 700; font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; margin-bottom: 5px; display: flex; justify-content: space-between; }}
    #units-panel {{ max-height: 33%; overflow-y: auto; }}
    #reports-panel {{ flex: 1; overflow-y: auto; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; }}
    .unit-card {{ background: #212734; border: 1px solid #313a4d; border-radius: 6px; padding: 7px 9px; margin-bottom: 6px; cursor: pointer; }}
    .unit-card.selected {{ border-color: #facc15; }}
    .unit-card.dead {{ opacity: 0.45; }}
    .unit-hdr {{ display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 12.5px; margin-bottom: 3px; }}
    .badge {{ display: inline-block; padding: 1px 5px; border-radius: 3px; font-size: 10px; font-weight: 700; margin-left: 3px; }}
    .badge-rl {{ background: #2563eb; color: #fff; }}
    .badge-pr {{ background: #dc2626; color: #fff; }}
    .badge-warn {{ background: #d97706; color: #fff; }}
    .badge-dead {{ background: #475569; color: #fff; }}
    .bar-row {{ display: flex; align-items: center; gap: 6px; font-size: 11px; margin: 2px 0; }}
    .bar-bg {{ flex: 1; height: 6px; background: #12161e; border-radius: 3px; overflow: hidden; }}
    .bar-armor {{ height: 100%; background: #38bdf8; }}
    .bar-int {{ height: 100%; background: #f59e0b; }}
    .bar-heat {{ height: 100%; background: #ef4444; }}
    .loc-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 3px; margin-top: 4px; font-size: 9.5px; font-family: monospace; }}
    .loc-cell {{ background: #171b24; padding: 2px 3px; border-radius: 3px; text-align: center; }}
    .report-line {{ padding: 2px 0; border-bottom: 1px solid #242b38; white-space: pre-wrap; }}
    .report-hit {{ color: #fbbf24; }}
    .report-kill {{ color: #f87171; font-weight: 700; }}
    .report-hdr {{ color: #38bdf8; font-weight: 700; }}
    svg#board-svg {{ background: #101318; border: 1px solid #2b3342; border-radius: 6px; }}
    svg#critic-svg {{ width: 100%; height: 112px; background: #131720; border: 1px solid #2b3342; border-radius: 5px; cursor: pointer; }}
    .hex {{ stroke: #2c3442; stroke-width: 1; }}
    .hex-coord {{ fill: #64748b; font-size: 8px; text-anchor: middle; pointer-events: none; }}
    .hex-elev {{ fill: #cbd5e1; font-size: 9px; font-weight: 700; text-anchor: middle; pointer-events: none; }}
    .hex-tag {{ fill: #86efac; font-size: 8px; text-anchor: middle; pointer-events: none; }}
    .facing-line {{ stroke: #fde047; stroke-width: 2.5; stroke-linecap: round; pointer-events: none; }}
    .torso-line {{ stroke: #38bdf8; stroke-width: 2; stroke-dasharray: 3,2; stroke-linecap: round; pointer-events: none; }}
    .atk-line {{ stroke: #fb923c; stroke-width: 3; stroke-dasharray: 6,3; opacity: 0.92; }}
  </style>
</head>
<body>
  <div id="header">
    <div>
      <strong>Live MegaMek RL vs. Princess</strong>
      <span id="meta-banner" style="margin-left: 10px; color: #94a3b8; font-size: 12.5px;"></span>
    </div>
    <div id="controls">
      <button id="btn-first">&#171;</button>
      <button id="btn-prev">&#9664; Prev</button>
      <button id="btn-play">&#9654; Play</button>
      <button id="btn-next">Next &#9654;</button>
      <button id="btn-last">&#187;</button>
      <input id="scrubber" type="range" min="0" max="0" value="0" />
      <span id="step-label" style="min-width: 82px; text-align: right; font-family: monospace; font-size: 12.5px;"></span>
    </div>
  </div>
  <div id="main">
    <div id="map-container"><svg id="board-svg"></svg></div>
    <div id="sidebar">
      <div class="panel">
        <div class="panel-title">
          <span>Attention-Pooled Critic V(s)</span>
          <span id="critic-readout" style="color: #38bdf8; font-family: monospace;"></span>
        </div>
        <svg id="critic-svg" viewBox="0 0 410 110"></svg>
      </div>
      <div class="panel">
        <div class="panel-title">
          <span>Selected RL Action</span>
          <span id="latency-readout" style="color: #86efac; font-family: monospace;"></span>
        </div>
        <div id="action-summary" style="font-size: 12.5px; color: #f8fafc;"></div>
      </div>
      <div id="units-panel" class="panel">
        <div class="panel-title"><span>Combatants (Blue = RL Agent, Red = Princess)</span><span id="bv-readout" style="font-family: monospace;"></span></div>
        <div id="units-list"></div>
      </div>
      <div id="reports-panel" class="panel" style="border-bottom: none;">
        <div class="panel-title">
          <span>Live MegaMek Combat Reports</span>
          <label style="font-size: 10.5px; font-weight: normal; text-transform: none; cursor: pointer;">
            <input type="checkbox" id="chk-full-log" onchange="renderReports()" /> Full Log
          </label>
        </div>
        <div id="reports-list"></div>
      </div>
    </div>
  </div>
  <script>
    const DATA = {safe_json};
    const W = DATA.width, H = DATA.height;
    const HEXES = DATA.hex_nodes || [];
    const FRAMES = DATA.frames || [];
    const ALL_REPORTS = DATA.all_reports || [];
    const HEX_R = 24, HEX_W = HEX_R * 2, HEX_H = Math.sqrt(3) * HEX_R, PAD = 34;
    const LOC_ABBR = ["HD", "CT", "RT", "LT", "RA", "LA", "RL", "LL"];

    let cur = 0, selectedIdx = null, playTimer = null;
    const svg = document.getElementById("board-svg");
    const criticSvg = document.getElementById("critic-svg");
    const scrubber = document.getElementById("scrubber");
    scrubber.max = Math.max(0, FRAMES.length - 1);

    function pxpy(x, y) {{
      return [PAD + x * HEX_W * 0.75, PAD + y * HEX_H + ((x & 1) ? HEX_H / 2 : 0)];
    }}
    function hexFill(h) {{
      const elev = Math.round((h[4] || 0) * 10);
      const water = Math.round((h[7] || 0) * 4);
      const hw = (h[6] || 0) > 0.5, lw = (h[5] || 0) > 0.5;
      const rough = (h[8] || 0) > 0.5, pave = (h[9] || 0) > 0.5, road = (h[10] || 0) > 0.5;
      if (water >= 2) return "#103a5c";
      if (water === 1) return "#1b5682";
      if (hw) return "#1c4620";
      if (lw) return "#2d6030";
      if (road || pave) return "#525866";
      if (rough) return "#5b4c3a";
      const base = 44 + Math.max(-2, Math.min(4, elev)) * 11;
      return `rgb(${{base}},${{base + 3}},${{base - 2}})`;
    }}
    function hexPoints(cx, cy) {{
      const pts = [];
      for (let i = 0; i < 6; i++) {{
        const a = Math.PI / 3 * i;
        pts.push(`${{(cx + HEX_R * Math.cos(a)).toFixed(1)}},${{(cy + HEX_R * Math.sin(a)).toFixed(1)}}`);
      }}
      return pts.join(" ");
    }}
    function facingVec(f, len) {{
      const rad = f * Math.PI / 3;
      return [Math.sin(rad) * len, -Math.cos(rad) * len];
    }}

    function initSvg() {{
      svg.setAttribute("width", PAD * 2 + (W - 1) * HEX_W * 0.75 + HEX_W);
      svg.setAttribute("height", PAD * 2 + H * HEX_H + HEX_H * 0.5);
    }}

    function renderCriticChart() {{
      const ns = "http://www.w3.org/2000/svg";
      while (criticSvg.firstChild) criticSvg.removeChild(criticSvg.firstChild);
      if (!FRAMES.length) return;
      const CW = 410, CH = 110, ML = 32, MR = 10, MT = 10, MB = 18;
      const PW = CW - ML - MR, PH = CH - MT - MB;
      let yMin = -0.3, yMax = 0.3;
      FRAMES.forEach(f => {{
        yMin = Math.min(yMin, f.v_mean - 2 * f.v_std);
        yMax = Math.max(yMax, f.v_mean + 2 * f.v_std);
      }});
      const pad = Math.max(0.1, (yMax - yMin) * 0.12);
      yMin -= pad; yMax += pad;
      const xOf = i => ML + (FRAMES.length > 1 ? (i / (FRAMES.length - 1)) * PW : PW / 2);
      const yOf = v => MT + (1 - (v - yMin) / (yMax - yMin)) * PH;

      // Zero line
      if (yMin < 0 && yMax > 0) {{
        const zl = document.createElementNS(ns, "line");
        zl.setAttribute("x1", ML); zl.setAttribute("x2", CW - MR);
        zl.setAttribute("y1", yOf(0)); zl.setAttribute("y2", yOf(0));
        zl.setAttribute("stroke", "#334155"); zl.setAttribute("stroke-dasharray", "3,3");
        criticSvg.appendChild(zl);
      }}
      // +/- 2 sigma band
      const upper = FRAMES.map((f, i) => `${{xOf(i).toFixed(1)}},${{yOf(f.v_mean + 2 * f.v_std).toFixed(1)}}`);
      const lower = FRAMES.map((f, i) => `${{xOf(i).toFixed(1)}},${{yOf(f.v_mean - 2 * f.v_std).toFixed(1)}}`).reverse();
      const band = document.createElementNS(ns, "polygon");
      band.setAttribute("points", upper.concat(lower).join(" "));
      band.setAttribute("fill", "rgba(56, 189, 248, 0.20)");
      criticSvg.appendChild(band);

      // V(s) curve
      const line = document.createElementNS(ns, "polyline");
      line.setAttribute("fill", "none");
      line.setAttribute("stroke", "#38bdf8");
      line.setAttribute("stroke-width", "2");
      line.setAttribute("points", FRAMES.map((f, i) => `${{xOf(i).toFixed(1)}},${{yOf(f.v_mean).toFixed(1)}}`).join(" "));
      criticSvg.appendChild(line);

      // Axis labels
      [[yMax, MT + 8], [0, yOf(0) + 3], [yMin, CH - MB]].forEach(([val, yy]) => {{
        if (yy < 6 || yy > CH - 4) return;
        const t = document.createElementNS(ns, "text");
        t.setAttribute("x", ML - 4); t.setAttribute("y", yy);
        t.setAttribute("text-anchor", "end"); t.setAttribute("fill", "#64748b"); t.setAttribute("font-size", "9");
        t.textContent = val.toFixed(2);
        criticSvg.appendChild(t);
      }});

      // Playhead
      const px = xOf(cur), py = yOf(FRAMES[cur].v_mean);
      const ph = document.createElementNS(ns, "line");
      ph.setAttribute("x1", px); ph.setAttribute("x2", px); ph.setAttribute("y1", MT); ph.setAttribute("y2", CH - MB);
      ph.setAttribute("stroke", "#facc15"); ph.setAttribute("stroke-width", "1.5");
      criticSvg.appendChild(ph);
      const dot = document.createElementNS(ns, "circle");
      dot.setAttribute("cx", px); dot.setAttribute("cy", py); dot.setAttribute("r", "3.5");
      dot.setAttribute("fill", "#facc15");
      criticSvg.appendChild(dot);

      criticSvg.onclick = (e) => {{
        const rect = criticSvg.getBoundingClientRect();
        const rx = (e.clientX - rect.left) / rect.width * CW;
        const idx = Math.round(((rx - ML) / PW) * (FRAMES.length - 1));
        cur = Math.max(0, Math.min(FRAMES.length - 1, idx));
        stopPlay(); renderFrame();
      }};
    }}

    function renderReports() {{
      const rList = document.getElementById("reports-list");
      const full = document.getElementById("chk-full-log").checked;
      const lines = full ? ALL_REPORTS : ((FRAMES[cur] && FRAMES[cur].reports) || []);
      rList.innerHTML = "";
      if (!lines.length) {{
        rList.innerHTML = '<div style="color:#64748b;font-style:italic;">No reports on this turn (check Full Log to view all).</div>';
        return;
      }}
      lines.forEach(line => {{
        const div = document.createElement("div");
        div.className = "report-line" +
          (line.startsWith("===") ? " report-hdr"
            : (line.includes("DESTROYED") || line.includes("falls") || line.includes("destroyed") ? " report-kill"
              : (line.includes("hits") || line.includes("Critical") || line.includes("damage") ? " report-hit" : "")));
        div.textContent = line;
        rList.appendChild(div);
      }});
      rList.scrollTop = rList.scrollHeight;
    }}

    function renderFrame() {{
      if (!FRAMES.length) return;
      const fr = FRAMES[cur];
      scrubber.value = cur;
      document.getElementById("step-label").textContent = `${{cur}} / ${{FRAMES.length - 1}}`;
      document.getElementById("meta-banner").textContent =
        `Board: ${{DATA.board_name}} | Princess: ${{DATA.princess_profile || "DEFAULT"}} | Outcome: ${{DATA.outcome}} | Rnd ${{fr.round}} | ${{fr.phase}} | Beam=${{DATA.beam_width}} (${{DATA.device}})`;
      document.getElementById("critic-readout").textContent =
        `V=${{fr.v_mean >= 0 ? "+" : ""}}${{fr.v_mean.toFixed(3)}}  2\u03c3=\u00b1${{(2 * fr.v_std).toFixed(3)}}`;
      document.getElementById("latency-readout").textContent = `${{fr.latency_ms.toFixed(1)}} ms`;
      document.getElementById("action-summary").textContent = fr.action_summary || "(none)";
      document.getElementById("bv-readout").textContent = `BV ${{fr.bv1}} vs ${{fr.bv2}}`;
      document.getElementById("btn-prev").disabled = cur === 0;
      document.getElementById("btn-first").disabled = cur === 0;
      document.getElementById("btn-next").disabled = cur === FRAMES.length - 1;
      document.getElementById("btn-last").disabled = cur === FRAMES.length - 1;

      renderCriticChart();
      renderReports();

      const ns = "http://www.w3.org/2000/svg";
      while (svg.firstChild) svg.removeChild(svg.firstChild);

      // 1. Hexes
      for (let y = 0; y < H; y++) {{
        for (let x = 0; x < W; x++) {{
          const h = HEXES[y * W + x] || [];
          const [cx, cy] = pxpy(x, y);
          const poly = document.createElementNS(ns, "polygon");
          poly.setAttribute("points", hexPoints(cx, cy));
          poly.setAttribute("fill", hexFill(h));
          poly.setAttribute("class", "hex");
          svg.appendChild(poly);

          const coord = document.createElementNS(ns, "text");
          coord.setAttribute("x", cx); coord.setAttribute("y", cy - 11);
          coord.setAttribute("class", "hex-coord");
          coord.textContent = `${{String(x + 1).padStart(2, "0")}}${{String(y + 1).padStart(2, "0")}}`;
          svg.appendChild(coord);

          const elev = Math.round((h[4] || 0) * 10);
          if (elev !== 0) {{
            const el = document.createElementNS(ns, "text");
            el.setAttribute("x", cx); el.setAttribute("y", cy + 16);
            el.setAttribute("class", "hex-elev");
            el.textContent = `L${{elev}}`;
            svg.appendChild(el);
          }}
          let tag = "";
          if ((h[6] || 0) > 0.5) tag = "HW";
          else if ((h[5] || 0) > 0.5) tag = "LW";
          else if ((h[7] || 0) > 0.01) tag = `W${{Math.round(h[7] * 4)}}`;
          else if ((h[8] || 0) > 0.5) tag = "RGH";
          if (tag) {{
            const t = document.createElementNS(ns, "text");
            t.setAttribute("x", cx); t.setAttribute("y", cy + 4);
            t.setAttribute("class", "hex-tag");
            t.textContent = tag;
            svg.appendChild(t);
          }}
        }}
      }}

      // 2. Attack lines
      (fr.attacks || []).forEach(a => {{
        const su = fr.units[a.src], tu = fr.units[a.dst];
        if (!su || !tu) return;
        const [x1, y1] = pxpy(su.x, su.y), [x2, y2] = pxpy(tu.x, tu.y);
        const ln = document.createElementNS(ns, "line");
        ln.setAttribute("x1", x1); ln.setAttribute("y1", y1);
        ln.setAttribute("x2", x2); ln.setAttribute("y2", y2);
        ln.setAttribute("class", "atk-line");
        svg.appendChild(ln);
      }});

      // 3. Units
      (fr.units || []).forEach(u => {{
        if (u.destroyed) return;
        const [cx, cy] = pxpy(u.x, u.y);
        const g = document.createElementNS(ns, "g");
        g.style.cursor = "pointer";
        g.onclick = () => {{ selectedIdx = (selectedIdx === u.idx ? null : u.idx); renderFrame(); }};

        const [fx, fy] = facingVec(u.facing, 21);
        const fl = document.createElementNS(ns, "line");
        fl.setAttribute("x1", cx); fl.setAttribute("y1", cy);
        fl.setAttribute("x2", cx + fx); fl.setAttribute("y2", cy + fy);
        fl.setAttribute("class", "facing-line");
        g.appendChild(fl);

        if (u.sec_facing !== u.facing) {{
          const [sx, sy] = facingVec(u.sec_facing, 20);
          const sl = document.createElementNS(ns, "line");
          sl.setAttribute("x1", cx); sl.setAttribute("y1", cy);
          sl.setAttribute("x2", cx + sx); sl.setAttribute("y2", cy + sy);
          sl.setAttribute("class", "torso-line");
          g.appendChild(sl);
        }}

        const c = document.createElementNS(ns, "circle");
        c.setAttribute("cx", cx); c.setAttribute("cy", cy); c.setAttribute("r", 13);
        c.setAttribute("fill", u.friendly ? "#2563eb" : "#dc2626");
        c.setAttribute("stroke", selectedIdx === u.idx ? "#facc15" : (u.shutdown ? "#94a3b8" : "#fff"));
        c.setAttribute("stroke-width", selectedIdx === u.idx ? 3 : 1.5);
        g.appendChild(c);

        const lbl = document.createElementNS(ns, "text");
        lbl.setAttribute("x", cx); lbl.setAttribute("y", cy + 4);
        lbl.setAttribute("text-anchor", "middle"); lbl.setAttribute("fill", "#fff");
        lbl.setAttribute("font-size", "10"); lbl.setAttribute("font-weight", "700");
        lbl.textContent = u.prone ? `${{u.idx}}P` : `${{u.idx}}`;
        g.appendChild(lbl);
        svg.appendChild(g);
      }});

      // 4. Unit cards
      const uList = document.getElementById("units-list");
      uList.innerHTML = "";
      (fr.units || []).forEach(u => {{
        const card = document.createElement("div");
        card.className = "unit-card" + (selectedIdx === u.idx ? " selected" : "") + (u.destroyed ? " dead" : "");
        card.onclick = () => {{ selectedIdx = (selectedIdx === u.idx ? null : u.idx); renderFrame(); }};
        const locHtml = LOC_ABBR.map((ab, idx) =>
          `<div class="loc-cell">${{ab}} ${{u.front_armor_pct[idx]}}%/${{u.internal_pct[idx]}}%</div>`
        ).join("");
        card.innerHTML = `
          <div class="unit-hdr">
            <span>#${{u.idx}} ${{u.name}}</span>
            <span>
              <span class="badge ${{u.friendly ? "badge-rl" : "badge-pr"}}">${{u.friendly ? "RL" : "PRINCESS"}}</span>
              ${{u.prone ? '<span class="badge badge-warn">PRONE</span>' : ''}}
              ${{u.shutdown ? '<span class="badge badge-warn">SHUTDOWN</span>' : ''}}
              ${{u.destroyed ? '<span class="badge badge-dead">DEAD</span>' : ''}}
            </span>
          </div>
          <div style="font-size:10.5px;color:#94a3b8;margin-bottom:3px;">
            (${{String(u.x+1).padStart(2,"0")}}${{String(u.y+1).padStart(2,"0")}}) F=${{u.facing}} SF=${{u.sec_facing}} | PilotHits=${{u.pilot_hits}} | MaxAmmoBlast=${{u.expl_ammo_max}}
          </div>
          <div class="bar-row"><span style="width:40px;">Armor</span><div class="bar-bg"><div class="bar-armor" style="width:${{u.armor_pct}}%"></div></div><span>${{u.armor_pct}}%</span></div>
          <div class="bar-row"><span style="width:40px;">Struct</span><div class="bar-bg"><div class="bar-int" style="width:${{u.int_pct}}%"></div></div><span>${{u.int_pct}}%</span></div>
          <div class="bar-row"><span style="width:40px;">Heat</span><div class="bar-bg"><div class="bar-heat" style="width:${{Math.min(100, 100*u.heat/30).toFixed(1)}}%"></div></div><span>${{u.heat}} (cap ${{u.heat_cap}})</span></div>
          <div class="loc-grid">${{locHtml}}</div>
        `;
        uList.appendChild(card);
      }});
    }}

    function stopPlay() {{
      if (playTimer) {{ clearInterval(playTimer); playTimer = null; }}
      document.getElementById("btn-play").textContent = "\u25b6 Play";
    }}
    document.getElementById("btn-first").onclick = () => {{ stopPlay(); cur = 0; renderFrame(); }};
    document.getElementById("btn-prev").onclick = () => {{ stopPlay(); if (cur > 0) {{ cur--; renderFrame(); }} }};
    document.getElementById("btn-next").onclick = () => {{ stopPlay(); if (cur < FRAMES.length - 1) {{ cur++; renderFrame(); }} }};
    document.getElementById("btn-last").onclick = () => {{ stopPlay(); cur = FRAMES.length - 1; renderFrame(); }};
    document.getElementById("btn-play").onclick = () => {{
      if (playTimer) {{ stopPlay(); return; }}
      document.getElementById("btn-play").textContent = "\u23f8 Pause";
      playTimer = setInterval(() => {{
        if (cur < FRAMES.length - 1) {{ cur++; renderFrame(); }} else {{ stopPlay(); }}
      }}, 420);
    }};
    scrubber.oninput = (e) => {{ stopPlay(); cur = parseInt(e.target.value, 10); renderFrame(); }};
    window.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowRight" && cur < FRAMES.length - 1) {{ stopPlay(); cur++; renderFrame(); }}
      if (e.key === "ArrowLeft" && cur > 0) {{ stopPlay(); cur--; renderFrame(); }}
      if (e.key === " ") {{ e.preventDefault(); document.getElementById("btn-play").click(); }}
    }});

    initSvg();
    renderFrame();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Live Headless MegaMek Match Runner
# ---------------------------------------------------------------------------


def run_single_megamek_match(
    spec: MatchSpec,
    agent: MegaMekAgent,
    device: torch.device,
    infer_lock: threading.Lock,
    port_lock: threading.Lock,
    used_ports: set[int],
    base_port: int,
    max_rounds: int,
    timeout_s: float,
    deterministic: bool,
    beam_width: int,
    record_replay: bool = False,
    verify_parity: bool = False,
) -> Tuple[MatchResult, Optional[Dict[str, Any]]]:
    t_start = time.perf_counter()
    board_name = Path(spec.board_path).name if spec.board_path else "RandomMap"
    p1_names = [Path(p).stem for p in spec.p1_mechs]
    p2_names = [Path(p).stem for p in spec.p2_mechs]

    server_port, rl_port = allocate_port_pair(base_port + spec.match_idx * 23, used_ports, port_lock)

    env_vars = os.environ.copy()
    env_vars["RL_SERVER_PORT"] = str(server_port)
    env_vars["MEGAMEK_OPTS"] = "-Djava.awt.headless=true -Xmx2G"
    env_vars["RL_DEBUG_SYNC"] = "false"
    env_vars["RL_SILENT"] = "true"
    if verify_parity:
        env_vars["RL_INCLUDE_PARITY_STATE"] = "true"

    cmd = [
        str(MEGAMEK_BIN),
        "-rlexport",
        "-autogen",
        "-p1meks", ",".join(spec.p1_mechs),
        "-p2meks", ",".join(spec.p2_mechs),
        "-princessProfile", spec.princess_profile,
        "-maxRounds", str(max_rounds),
    ]
    if spec.princess_skill:
        cmd.extend(["-p2Skill", spec.princess_skill])
    if spec.board_path:
        cmd.extend(["-board", spec.board_path])
    else:
        cmd.append("-randomMap")

    proc = subprocess.Popen(
        cmd,
        cwd=str(MEGAMEK_DIR),
        env=env_vars,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    mm_env: Optional[MegaMekEnvironment] = None
    latencies: List[float] = []
    friendly_heats: List[float] = []
    firing_turns = 0
    nonzero_twists = 0
    hold_fire_turns = 0
    shutdown_turns = 0
    parity_checks = 0
    rl_turns = 0
    rounds_played = 0
    last_rewards: Dict[str, Any] = {}
    last_gc_bv = (1.0, 1.0)
    replay_frames: List[Dict[str, Any]] = []
    all_reports: List[str] = []
    topo_payload: Dict[str, Any] = {}

    # Optional lazy parity import ONLY when --verify-parity is requested
    rust_sim_mod = None
    assert_parity_fn = None
    obs_to_hetero_fn = None
    mtf_by_stem = {Path(p).stem.lower(): p for p in (spec.p1_mechs + spec.p2_mechs)}
    if verify_parity:
        if str(VALIDATIONS_DIR) not in sys.path:
            sys.path.insert(0, str(VALIDATIONS_DIR))
        import rust_sim as rust_sim_mod  # type: ignore
        from rust_env_adapter import obs_to_heterodata as obs_to_hetero_fn
        from test_schema_parity import assert_graphs_parity as assert_parity_fn

    try:
        # Connect ONCE directly to MegaMek RLBotClient TCP listener (never probe-and-close!)
        connect_deadline = time.time() + min(45.0, timeout_s)
        last_err: Optional[Exception] = None
        connected_sock: Optional[socket.socket] = None
        while time.time() < connect_deadline:
            if proc.poll() is not None:
                _, err_b = proc.communicate(timeout=5.0)
                raise RuntimeError(
                    f"MegaMek JVM exited early (rc={proc.returncode}): {err_b.decode(errors='replace')[-600:]}"
                )
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.settimeout(1.0)
                s.connect(("127.0.0.1", rl_port))
                s.settimeout(max(150.0, timeout_s))
                connected_sock = s
                break
            except OSError as exc:
                s.close()
                last_err = exc
                time.sleep(0.35)
        if connected_sock is None:
            raise TimeoutError(f"Could not connect to MegaMek RL port {rl_port}: {last_err}")
        mm_env = MegaMekEnvironment(host="127.0.0.1", port=rl_port, connect_on_init=False)
        mm_env.network.sock = connected_sock
        mm_env.network.connected = True

        state_graph, mask, payload = mm_env.reset()
        topo_payload = getattr(mm_env, "topology_payload", {}) or {}
        board_w = int(topo_payload.get("width", 16))
        board_h = int(topo_payload.get("height", 17))
        match_deadline = t_start + timeout_s
        raw_win = False
        done = False

        while not done:
            if time.perf_counter() > match_deadline:
                raise TimeoutError(f"Match {spec.match_idx} exceeded timeout {timeout_s:.0f}s at round {rounds_played}")
            if payload is None or state_graph is None:
                break

            if verify_parity and spec.board_path and payload.get("parity_state"):
                ps = payload["parity_state"]
                my_pid = int(payload.get("my_player_id", -1))
                entity_ids = [int(x) for x in payload.get("entity_ids", [])]
                sel_v2 = [int(x) for x in (mask.get("selectable_entities") or [])]
                sel_game_ids = [entity_ids[i] for i in sel_v2 if 0 <= i < len(entity_ids)]
                rust_units = []
                for em in ps.get("entities", []):
                    full_name = f"{em.get('chassis', '')} {em.get('model', '')}".strip().lower()
                    mtf_p = mtf_by_stem.get(full_name)
                    if mtf_p is None:
                        continue
                    rust_units.append({
                        "id": int(em["id"]),
                        "mtf": mtf_p,
                        "player": 0 if int(em.get("owner_id", -1)) == my_pid else 1,
                        "x": int(em["x"]),
                        "y": int(em["y"]),
                        "elevation": int(em.get("elevation", 0)),
                        "facing": int(em.get("facing", 0)),
                        "secondary_facing": int(em.get("secondary_facing", em.get("facing", 0))),
                        "prone": bool(em.get("prone", False)),
                        "shutdown": bool(em.get("shutdown", False)),
                        "destroyed": bool(em.get("destroyed", False)),
                        "done": bool(em.get("done", False)),
                        "heat": int(em.get("heat", 0)),
                        "heat_buildup": int(em.get("heat_buildup", 0)),
                        "moved": str(em.get("moved", "MOVE_NONE")),
                        "delta_distance": int(em.get("delta_distance", 0)),
                        "gunnery": int(em.get("gunnery", 4)),
                        "piloting": int(em.get("piloting", 5)),
                        "pilot_hits": int(em.get("pilot_hits", 0)),
                        "pilot_unconscious": bool(em.get("pilot_unconscious", False)),
                        "pilot_dead": bool(em.get("pilot_dead", False)),
                        "armor_front": [max(0, int(v)) for v in em.get("armor_front", [])],
                        "armor_rear": [max(0, int(v)) for v in em.get("armor_rear", [])],
                        "internal": [max(0, int(v)) for v in em.get("internal", [])],
                        "crits_hit": em.get("crits_hit", []),
                        "ammo_shots": em.get("ammo_shots", []),
                        "weapons_status": em.get("weapons_status", []),
                    })
                ctx_p = str(payload.get("context", ""))
                ph_p = "MOVEMENT" if ctx_p.startswith("MOVEMENT") else ("FIRING" if ctx_p.startswith("WEAPON") else "PHYSICAL")
                init_me = bool(payload.get("initiative_winner_is_me", False))
                rust_obs = rust_sim_mod.extract_obs_from_parity_json(
                    spec.board_path,
                    board_w,
                    board_h,
                    None,
                    json.dumps(rust_units),
                    ph_p,
                    0,
                    sel_game_ids,
                    json.dumps(payload.get("pending_weapon_attacks") or []),
                    int(ps.get("round", 1)),
                    int(payload.get("turn_counter", 0)),
                    0 if init_me else 1,
                    None,
                )
                try:
                    assert_parity_fn(state_graph, obs_to_hetero_fn(rust_obs), f"m{spec.match_idx}_t{rl_turns}", atol=1e-6)
                except BaseException:
                    print(
                        f"PARITY_DIAG m{spec.match_idx}_t{rl_turns} phase={ph_p} rnd={ps.get('round')} "
                        f"units={[(u['id'], u['x'], u['y'], u['elevation'], u['facing'], u['prone'], u['heat'], u['moved'], u['delta_distance'], u['crits_hit']) for u in rust_units]}",
                        flush=True,
                    )
                    raise
                parity_checks += 1

            # Track telemetry
            state_d = payload.get("state") or {}
            rounds_played = max(rounds_played, int(state_d.get("round_number", 0)))
            if isinstance(payload.get("rewards"), dict):
                last_rewards = payload["rewards"]
            gc = state_graph.global_context
            if gc is not None and gc.size(-1) >= 8:
                last_gc_bv = (float(gc[0, 6].item()), float(gc[0, 7].item()))

            # Friendly heat & shutdown stats
            ux = state_graph["unit"].x
            for ui in range(ux.size(0)):
                if float(ux[ui, 0].item()) > 0.5 and float(ux[ui, 20].item()) < 0.5:
                    friendly_heats.append(float(ux[ui, 7].item()) * 30.0)
                    if float(ux[ui, 22].item()) > 0.5:
                        shutdown_turns += 1

            # Single-pass neural inference
            action_dict, v_mean, v_std, _lp, ms = run_agent_step(
                agent, state_graph, deterministic, beam_width, device, infer_lock
            )
            latencies.append(ms)
            rl_turns += 1

            ctx = str(payload.get("context", ""))
            if ctx.startswith("WEAPON"):
                firing_turns += 1
                if int(action_dict.get("twist", 0)) != 0:
                    nonzero_twists += 1
                if not (action_dict.get("attacks") or []):
                    hold_fire_turns += 1

            if record_replay:
                reps = list(payload.get("reports") or [])
                all_reports.extend(reps)
                replay_frames.append(
                    _build_replay_frame(
                        len(replay_frames), payload, action_dict, v_mean, v_std, ms, board_w, board_h
                    )
                )

            rem_s = match_deadline - time.perf_counter()
            if rem_s <= 0.5:
                raise TimeoutError(f"Match {spec.match_idx} exceeded timeout {timeout_s:.0f}s at round {rounds_played}")
            if mm_env.network.sock is not None:
                mm_env.network.sock.settimeout(rem_s)
            state_graph, mask, done, payload = mm_env.step(action_dict)
            if done and isinstance(payload, dict):
                raw_win = bool(payload.get("win", False))
                if isinstance(payload.get("rewards"), dict):
                    last_rewards = payload["rewards"]
                if record_replay and payload.get("reports"):
                    all_reports.extend(list(payload["reports"]))

        bv1 = float(last_rewards.get("bv1", 0.0))
        bv2 = float(last_rewards.get("bv2", 0.0))
        init_bv1 = max(1.0, float(last_rewards.get("initial_bv1", 1.0)))
        init_bv2 = max(1.0, float(last_rewards.get("initial_bv2", 1.0)))
        r_p1 = bv1 / init_bv1
        r_p2 = bv2 / init_bv2

        if raw_win:
            outcome = "WIN"
            bv_win: Optional[bool] = True
        elif bv1 <= 0.0 and bv2 > 0.0:
            outcome = "LOSS"
            bv_win = False
        elif bv2 <= 0.0 and bv1 > 0.0:
            outcome = "WIN"
            raw_win = True
            bv_win = True
        else:
            # Turn-limit adjudication: compare surviving BV fraction
            if abs(r_p1 - r_p2) < 1e-4:
                outcome = "DRAW"
                bv_win = None
            elif r_p1 > r_p2:
                outcome = "ADJ_WIN"
                bv_win = True
            else:
                outcome = "ADJ_LOSS"
                bv_win = False

        res = MatchResult(
            match_idx=spec.match_idx,
            board_name=board_name,
            p1_names=p1_names,
            p2_names=p2_names,
            outcome=outcome,
            raw_win=raw_win,
            bv_win=bv_win,
            rounds_played=rounds_played,
            rl_turns=rl_turns,
            wall_seconds=time.perf_counter() - t_start,
            final_bv1=bv1,
            final_bv2=bv2,
            initial_bv1=init_bv1,
            initial_bv2=init_bv2,
            surviving_bv_ratio_p1=r_p1,
            surviving_bv_ratio_p2=r_p2,
            princess_profile=spec.princess_profile,
            latencies_ms=latencies,
            firing_turns=firing_turns,
            nonzero_twists=nonzero_twists,
            hold_fire_turns=hold_fire_turns,
            friendly_heats=friendly_heats,
            shutdown_turns=shutdown_turns,
            parity_checks_passed=parity_checks,
            error=None,
        )
        replay_bundle = None
        if record_replay and replay_frames:
            replay_bundle = {
                "board_name": board_name,
                "princess_profile": spec.princess_profile,
                "width": board_w,
                "height": board_h,
                "hex_nodes": topo_payload.get("hex_nodes") or [],
                "outcome": outcome,
                "beam_width": beam_width,
                "device": str(device),
                "p1_names": p1_names,
                "p2_names": p2_names,
                "frames": replay_frames,
                "all_reports": all_reports,
            }
        return res, replay_bundle

    except Exception as exc:
        res = MatchResult(
            match_idx=spec.match_idx,
            board_name=board_name,
            p1_names=p1_names,
            p2_names=p2_names,
            outcome="ERROR",
            raw_win=False,
            bv_win=None,
            rounds_played=rounds_played,
            rl_turns=rl_turns,
            wall_seconds=time.perf_counter() - t_start,
            final_bv1=float(last_rewards.get("bv1", 0.0)),
            final_bv2=float(last_rewards.get("bv2", 0.0)),
            initial_bv1=float(last_rewards.get("initial_bv1", 0.0)),
            initial_bv2=float(last_rewards.get("initial_bv2", 0.0)),
            surviving_bv_ratio_p1=last_gc_bv[0],
            surviving_bv_ratio_p2=last_gc_bv[1],
            princess_profile=spec.princess_profile,
            latencies_ms=latencies,
            firing_turns=firing_turns,
            nonzero_twists=nonzero_twists,
            hold_fire_turns=hold_fire_turns,
            friendly_heats=friendly_heats,
            shutdown_turns=shutdown_turns,
            parity_checks_passed=parity_checks,
            error=f"{type(exc).__name__}: {exc}",
        )
        return res, None
    finally:
        if mm_env is not None:
            try:
                mm_env.close()
            except Exception:
                pass
        terminate_proc_group(proc)
        with port_lock:
            used_ports.discard(server_port)
            used_ports.discard(rl_port)


# ---------------------------------------------------------------------------
# Main Gauntlet CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate MegaMekAgent directly against live headless MegaMek Princess."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--ensemble-ckpts", type=str, default=None, help="Optional comma-separated extra checkpoints for Product-of-Experts ensemble")
    parser.add_argument("--preset", choices=["fast", "standard", "extended"], default="extended")
    parser.add_argument("--team-size", type=int, choices=[1, 2, 3, 4, 5], default=4)
    parser.add_argument("--matches", type=int, default=6)
    parser.add_argument("--start-match", type=int, default=0, help="Starting global match index for multi-wave gauntlets")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--stochastic", action="store_true", help="Sample stochastically instead of deterministic decoding")
    parser.add_argument("--beam-width", type=int, default=1, help="Beam search width (1 = greedy recommended under DECLARE_FIRE)")
    parser.add_argument(
        "--princess-profile",
        type=str,
        default="DEFAULT",
        help="Princess BehaviorSettings profile (DEFAULT, DEFAULT_HARD, HARD_UTILITY, AGGRESSIVE_SWARM, RUTHLESS, BERSERK, CAUTIOUS_SNIPER, COHESIVE_LANCE, PIRATE)",
    )
    parser.add_argument(
        "--princess-suite",
        choices=["varied6", "hard4"],
        default=None,
        help="Cycle mirrored lance pairs across a profile suite ('varied6' or 'hard4')",
    )
    parser.add_argument(
        "--princess-skill",
        type=str,
        default=None,
        help="Optional Princess pilot skill G/P override (e.g. '3/4' for Veteran stress test; default '4/5')",
    )
    parser.add_argument(
        "--vary-princess",
        action="store_true",
        help="Alias for --princess-suite varied6",
    )
    parser.add_argument("--base-port", type=int, default=24000)
    parser.add_argument("--timeout", type=float, default=240.0, help="Per-match timeout seconds")
    parser.add_argument("--max-rounds", type=int, default=30)
    parser.add_argument("--random-map", action="store_true", help="Use MegaMek random maps instead of official 16x17 boards")
    parser.add_argument("--export-replay", type=Path, default=None, help="Save interactive HTML replay of best match")
    parser.add_argument("--verify-parity", action="store_true", help="Assert live atol=1e-6 parity against rust-sim")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    args = parser.parse_args()

    if not MEGAMEK_BIN.is_file():
        raise FileNotFoundError(f"MegaMek dist binary missing at {MEGAMEK_BIN}; run ./gradlew :megamek:installDist")

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        # Avoid PyTorch OpenMP thread oversubscription against parallel MegaMek JVMs
        torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // max(1, args.workers))))
    deterministic = not args.stochastic

    agent, ckpt = load_checkpoint(args.checkpoint, device=device)
    agent.eval()
    if args.ensemble_ckpts:
        members = [agent]
        for extra_p in [Path(x.strip()) for x in args.ensemble_ckpts.split(",") if x.strip()]:
            m_ag, _ = load_checkpoint(extra_p, device=device)
            m_ag.eval()
            members.append(m_ag)
        agent = EnsembleMegaMekAgent(members)
        print(f"Loaded Product-of-Experts Ensemble ({len(members)} models)", flush=True)

    schedule = build_match_schedule(
        args.matches,
        args.team_size,
        args.preset,
        args.random_map,
        princess_profile=args.princess_profile,
        vary_princess=args.vary_princess,
        princess_suite=args.princess_suite,
        princess_skill=args.princess_skill,
        start_match=args.start_match,
    )
    if args.princess_suite == "hard4":
        prof_desc = "HARD(4)"
    elif args.princess_suite == "varied6" or args.vary_princess:
        prof_desc = "VARIED(6)"
    else:
        prof_desc = args.princess_profile.upper()
    if args.princess_skill:
        prof_desc += f"[skill={args.princess_skill}]"
    print(
        f"=== Live MegaMek Princess Gauntlet ({args.team_size}v{args.team_size}, {args.matches} matches "
        f"[idx {args.start_match}..{args.start_match + args.matches - 1}], princess={prof_desc}, preset={args.preset}, "
        f"workers={args.workers}, device={device}, det={deterministic}, beam={args.beam_width}, "
        f"max_rounds={args.max_rounds}, verify_parity={args.verify_parity}) ===",
        flush=True,
    )
    print(f"Checkpoint: {args.checkpoint} (schema={ckpt.get('schema_version', '1.0')}, hgt_stages={ckpt.get('hgt_stages', [4, 2])})", flush=True)

    infer_lock = threading.Lock()
    port_lock = threading.Lock()
    used_ports: set[int] = set()
    t_all = time.perf_counter()

    results: List[MatchResult] = []
    recorded_replays: List[Tuple[MatchResult, Dict[str, Any]]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {}
        for spec in schedule:
            want_replay = args.export_replay is not None
            fut = pool.submit(
                run_single_megamek_match,
                spec,
                agent,
                device,
                infer_lock,
                port_lock,
                used_ports,
                args.base_port,
                args.max_rounds,
                args.timeout,
                deterministic,
                args.beam_width,
                want_replay,
                args.verify_parity,
            )
            futs[fut] = spec

        for fut in concurrent.futures.as_completed(futs):
            res, rep_bundle = fut.result()
            results.append(res)
            if rep_bundle is not None:
                recorded_replays.append((res, rep_bundle))
            p50_m = float(np.median(res.latencies_ms)) if res.latencies_ms else 0.0
            print(
                f"  [Match {res.match_idx:02d}] {res.outcome:8s} | {res.princess_profile:15s} | {res.board_name:28s} | "
                f"Rnd={res.rounds_played:2d} Turns={res.rl_turns:3d} | "
                f"BV% {res.surviving_bv_ratio_p1*100:5.1f}% vs {res.surviving_bv_ratio_p2*100:5.1f}% | "
                f"p50={p50_m:5.1f}ms | {res.wall_seconds:5.1f}s"
                + (f" | parity_ok={res.parity_checks_passed}" if args.verify_parity else "")
                + (f" | ERR={res.error}" if res.error else ""),
                flush=True,
            )

    results.sort(key=lambda r: r.match_idx)
    if args.export_replay is not None and recorded_replays:
        # Prefer the most action-packed decisive WIN, else longest completed match
        recorded_replays.sort(
            key=lambda pair: (
                2 if pair[0].outcome == "WIN" else (1 if pair[0].outcome != "ERROR" else 0),
                len(pair[1].get("frames") or []),
            ),
            reverse=True,
        )
        best_res, best_rep = recorded_replays[0]
        export_live_megamek_replay_html(best_rep, args.export_replay)
        print(
            f"Saved interactive live MegaMek replay HTML to {args.export_replay} "
            f"(Match {best_res.match_idx:02d}, {best_res.outcome}, {len(best_rep['frames'])} turns)",
            flush=True,
        )

    # Aggregate statistics
    valid = [r for r in results if r.outcome != "ERROR"]
    errors = [r for r in results if r.outcome == "ERROR"]
    n_valid = len(valid)
    raw_wins = sum(1 for r in valid if r.outcome == "WIN")
    adj_wins = sum(1 for r in valid if r.outcome == "ADJ_WIN")
    draws = sum(1 for r in valid if r.outcome == "DRAW")
    raw_losses = sum(1 for r in valid if r.outcome == "LOSS")
    adj_losses = sum(1 for r in valid if r.outcome == "ADJ_LOSS")

    # Effective score (decisive + BV-adjudicated wins + 0.5 * draws)
    score_pts = float(raw_wins + adj_wins) + 0.5 * float(draws)
    eff_wr = score_pts / max(1, n_valid)
    ci_lo, ci_hi = wilson_ci(score_pts, n_valid)

    all_lat = [x for r in valid for x in r.latencies_ms]
    lat_p50 = float(np.percentile(all_lat, 50)) if all_lat else 0.0
    lat_p95 = float(np.percentile(all_lat, 95)) if all_lat else 0.0
    lat_max = float(np.max(all_lat)) if all_lat else 0.0

    tot_fire = sum(r.firing_turns for r in valid)
    tot_twist = sum(r.nonzero_twists for r in valid)
    tot_hold = sum(r.hold_fire_turns for r in valid)
    all_heats = [h for r in valid for h in r.friendly_heats]
    mean_heat = float(np.mean(all_heats)) if all_heats else 0.0
    max_heat = float(np.max(all_heats)) if all_heats else 0.0
    pct_high_heat = (100.0 * sum(1 for h in all_heats if h >= 14.0) / max(1, len(all_heats)))
    mean_bv1 = float(np.mean([r.surviving_bv_ratio_p1 for r in valid])) if valid else 0.0
    mean_bv2 = float(np.mean([r.surviving_bv_ratio_p2 for r in valid])) if valid else 0.0
    mean_rnds = float(np.mean([r.rounds_played for r in valid])) if valid else 0.0
    total_wall = time.perf_counter() - t_all

    # Per-Princess-profile breakdown
    by_profile: Dict[str, Dict[str, Any]] = {}
    for r in valid:
        entry = by_profile.setdefault(
            r.princess_profile,
            {"n": 0, "wins": 0, "adj_wins": 0, "draws": 0, "adj_losses": 0, "losses": 0, "score": 0.0},
        )
        entry["n"] += 1
        if r.outcome == "WIN":
            entry["wins"] += 1
            entry["score"] += 1.0
        elif r.outcome == "ADJ_WIN":
            entry["adj_wins"] += 1
            entry["score"] += 1.0
        elif r.outcome == "DRAW":
            entry["draws"] += 1
            entry["score"] += 0.5
        elif r.outcome == "ADJ_LOSS":
            entry["adj_losses"] += 1
        elif r.outcome == "LOSS":
            entry["losses"] += 1
    for p_name, entry in by_profile.items():
        entry["wr"] = entry["score"] / max(1, entry["n"])

    print("\n" + "=" * 88)
    print(f"GAUNTLET SUMMARY ({n_valid}/{len(results)} completed, {len(errors)} bridge errors, {total_wall:.1f}s wall)")
    print(
        f"  Outcomes     : {raw_wins} WIN, {adj_wins} ADJ_WIN, {draws} DRAW, {adj_losses} ADJ_LOSS, {raw_losses} LOSS"
    )
    print(
        f"  Effective WR : {eff_wr*100:.1f}%  [95% Wilson CI: {ci_lo*100:.1f}% .. {ci_hi*100:.1f}%]"
    )
    if by_profile:
        prof_parts = [
            f"{k}={v['score']:.1f}/{v['n']} ({v['wr']*100:.0f}%)"
            for k, v in sorted(by_profile.items())
        ]
        print(f"  By Princess  : " + " | ".join(prof_parts))
    print(
        f"  Surviving BV : RL Agent {mean_bv1*100:.1f}% vs Princess {mean_bv2*100:.1f}% "
        f"(ratio={mean_bv1/max(mean_bv2, 1e-4):.2f}x) | Mean Rounds: {mean_rnds:.1f}"
    )
    print(
        f"  Latency ({args.device:3s}) : p50={lat_p50:.1f} ms | p95={lat_p95:.1f} ms | max={lat_max:.1f} ms ({len(all_lat)} turns)"
    )
    print(
        f"  Tactics      : Non-zero Twist={100.0*tot_twist/max(1,tot_fire):.1f}% | "
        f"Hold-Fire={100.0*tot_hold/max(1,tot_fire):.1f}% | "
        f"MeanHeat={mean_heat:.2f} (max={max_heat:.0f}, >=14: {pct_high_heat:.1f}%)"
    )
    if args.verify_parity:
        print(f"  Live Parity  : {sum(r.parity_checks_passed for r in valid)} turns verified at atol=1e-6")
    print("=" * 88, flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "team_size": args.team_size,
        "preset": args.preset,
        "princess_profile": prof_desc,
        "start_match": args.start_match,
        "matches_requested": args.matches,
        "matches_completed": n_valid,
        "bridge_errors": len(errors),
        "device": str(device),
        "deterministic": deterministic,
        "beam_width": args.beam_width,
        "raw_wins": raw_wins,
        "adj_wins": adj_wins,
        "draws": draws,
        "adj_losses": adj_losses,
        "raw_losses": raw_losses,
        "effective_win_rate": eff_wr,
        "wilson_ci_95": [ci_lo, ci_hi],
        "by_princess_profile": by_profile,
        "mean_surviving_bv_p1": mean_bv1,
        "mean_surviving_bv_p2": mean_bv2,
        "mean_rounds": mean_rnds,
        "latency_ms": {"p50": lat_p50, "p95": lat_p95, "max": lat_max, "turns": len(all_lat)},
        "tactics": {
            "firing_turns": tot_fire,
            "nonzero_twist_pct": 100.0 * tot_twist / max(1, tot_fire),
            "hold_fire_pct": 100.0 * tot_hold / max(1, tot_fire),
            "mean_heat": mean_heat,
            "max_heat": max_heat,
            "pct_heat_ge_14": pct_high_heat,
        },
        "wall_seconds": total_wall,
        "matches": [
            {k: v for k, v in asdict(r).items() if k not in ("latencies_ms", "friendly_heats")}
            for r in results
        ],
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved JSON metrics to {args.json_out}", flush=True)

    if errors:
        sys.exit(2)


if __name__ == "__main__":
    main()
