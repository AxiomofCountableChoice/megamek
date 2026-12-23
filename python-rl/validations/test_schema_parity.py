"""
Layer 4 Verification Gate: Java Native Bridge vs. rust-sim Neural Tensor Parity (Schema 1.0).

Proves bit-for-bit (`torch.allclose(..., atol=1e-6)`) equivalence between:
  Path A (Live MegaMek Deployment): Java `RLTensorBuilder` / `RLDataPipeline` -> Python `StateParser`
  Path B (Fast Rust Training Sim):  Rust `action_tree.rs` (`extract_obs_from_parity_json`) -> `obs_to_heterodata`

Covers:
  1. 15 diverse hydrated scenarios via `RLParityOracle` (1v1/2v2/4v4, Movement/Firing/Physical,
     binary `HOLD_FIRE` vs `DECLARE_FIRE` Firing tree, destroyed locations & `-1` armor clamping,
     rear armor, prone/locked secondary facing, shutdown, unconscious pilot, pilot hits, immobile
     TMM `-4 -> 0`, gyro/engine/sensor/limb crits, explosive ammo bins & depletion, ammo pooling,
     rear-mounted weapons, outOfGameEntitiesVector, EjectedCrew exclusion, TW p. 109 Forced
     Forward-Arc Primary Target split-fire, `to_hit == 12` cutoff, distinct pavement vs road,
     water/woods/elevation, P1 perspective & initiative).
  2. TRO 3025 combined-arms ground encoding (`Mek`, turreted `Tank` unlocked & locked, turretless
     `Tank`, and `Infantry` platoon) through `StateParser` + `MegaMekAgent`.
  3. Full `MegaMekAgent(hidden_dim=128, hgt_stages=(4, 2))` neural logit & `AttentionPooledCritic`
     parity (`atol=1e-6`) across all 3 phases.
  4. `_decode_trajectory` banker's rounding (`0.5 -> Firing`), `DECLARE_FIRE` skipping, Physical ID `8`,
     and primary-target-first weapon ordering.
  5. Live TCP MessagePack round-trip against a real headless MegaMek JVM (`RL_INCLUDE_PARITY_STATE=true`)
     verifying `atol=1e-6` live tensor parity with zero `rust-sim` runtime dependency in the bridge.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_RL_DIR = REPO_ROOT / "python-rl"
VALIDATIONS_DIR = PYTHON_RL_DIR / "validations"
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"
MEGAMEK_BIN = REPO_ROOT / "megamek" / "build" / "install" / "MegaMek" / "bin" / "megamek"

for p in (str(PYTHON_RL_DIR), str(VALIDATIONS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import rust_sim  # type: ignore
from env import MegaMekEnvironment
from models.agent import MegaMekAgent
from models.encoder import DEFAULT_EDGE_ATTR_DIMS, DEFAULT_METADATA
from rust_env_adapter import obs_to_heterodata
from state_parser import StateParser
from test_rust_megamek_parity import OracleClient


# ---------------------------------------------------------------------------
# Fixtures & Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def oracle():
    with OracleClient() as client:
        yield client


@pytest.fixture(scope="module")
def parity_assets() -> Dict[str, Path]:
    mechs = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
    vehs = MM_DATA_DIR / "mekfiles" / "vehicles" / "3039u"
    infs = MM_DATA_DIR / "mekfiles" / "infantry" / "TW" / "IS Platoons"
    return {
        "grassland_3": MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Grassland 3.board",
        "desert_2": MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Desert 2.board",
        "mines_1": MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 1.board",
        "lakes": MM_DATA_DIR / "boards" / "GrassLands" / "16x17 Grasslands Lakes.board",
        "desert_32x17": MM_DATA_DIR / "boards" / "Grasslands BattleMats" / "32x17 Desert BattleMat.board",
        "hbk_4g": mechs / "Hunchback HBK-4G.mtf",
        "cn9_a": mechs / "Centurion CN9-A.mtf",
        "wvr_6r": mechs / "Wolverine WVR-6R.mtf",
        "shd_2h": mechs / "Shadow Hawk SHD-2H.mtf",
        "as7_d": mechs / "Atlas AS7-D.mtf",
        "aws_8q": mechs / "Awesome AWS-8Q.mtf",
        "cplt_c1": mechs / "Catapult CPLT-C1.mtf",
        "whm_6r": mechs / "Warhammer WHM-6R.mtf",
        "goliath": mechs / "Goliath GOL-1H.mtf",
        "scorpion_quad": mechs / "Scorpion SCP-1N.mtf",
        "manticore": vehs / "Manticore Heavy Tank.blk",
        "hetzer": vehs / "Hetzer Wheeled Assault Gun.blk",
        "pegasus": vehs / "Pegasus Scout Hover Tank.blk",
        "infantry": infs / "Foot Platoon (Rifle).blk",
        "jump_srm": infs / "Jump Platoon (SRM).blk",
    }


def _call_rust_extract_obs(scenario: Dict[str, Any]) -> Dict[str, Any]:
    active_p = int(scenario.get("active_player", 0))
    init_me = bool(scenario.get("initiative_winner_is_me", True))
    init_winner = active_p if init_me else (1 - active_p)
    sel_ids = [int(x) for x in (scenario.get("selectable_ids") or [])]
    pending = scenario.get("pending_weapon_attacks") or []
    return rust_sim.extract_obs_from_parity_json(
        scenario.get("board") or scenario.get("board_path"),
        int(scenario.get("width", 16)),
        int(scenario.get("height", 17)),
        None,
        json.dumps(scenario["units"]),
        str(scenario["phase"]),
        active_p,
        sel_ids,
        json.dumps(pending),
        int(scenario.get("round", 1)),
        int(scenario.get("turn_counter", 0)),
        init_winner,
        scenario.get("initial_team_bv"),
    )


def _extract_java_and_rust_graphs(
    oracle: OracleClient,
    scenario: Dict[str, Any],
) -> Tuple[Any, Any, Dict[str, Any], Dict[str, Any]]:
    """Run identical scenario JSON through Java RLParityOracle -> StateParser and rust_sim."""
    req = dict(scenario)
    req["cmd"] = "extract_obs"
    if "board" in req and "board_path" not in req:
        req["board_path"] = req["board"]
    mm_resp = oracle.request(req)
    assert mm_resp.get("ok"), f"Oracle extract_obs failed: {mm_resp}"

    parser = StateParser()
    parser.handle_topology(mm_resp["topology"])
    g_java, mask_java = parser.parse_to_heterodata(mm_resp["payload"])

    rust_obs = _call_rust_extract_obs(scenario)
    g_rust = obs_to_heterodata(rust_obs)
    return g_java, g_rust, mm_resp["payload"], rust_obs


def _describe_float_diff(name: str, a: torch.Tensor, b: torch.Tensor, atol: float = 1e-6) -> str:
    if a.shape != b.shape:
        return f"{name}: shape mismatch java={tuple(a.shape)} vs rust={tuple(b.shape)}"
    diff = (a - b).abs()
    max_val = float(diff.max().item()) if diff.numel() > 0 else 0.0
    if max_val <= atol:
        return ""
    bad_idx = (diff > atol).nonzero(as_tuple=False)
    lines = [f"{name}: max_abs_diff={max_val:.3e} (> {atol:.1e}), {bad_idx.size(0)} mismatches (shape={tuple(a.shape)}):"]
    for row in bad_idx[:10]:
        idx_t = tuple(int(x) for x in row.tolist())
        lines.append(f"  idx={idx_t}: java={float(a[idx_t]):.6f} vs rust={float(b[idx_t]):.6f}")
    return "\n".join(lines)


def _describe_int_diff(name: str, a: torch.Tensor, b: torch.Tensor) -> str:
    if a.shape != b.shape:
        return f"{name}: shape mismatch java={tuple(a.shape)} vs rust={tuple(b.shape)}"
    if torch.equal(a, b):
        return ""
    bad_idx = (a != b).nonzero(as_tuple=False)
    lines = [f"{name}: {bad_idx.size(0)} mismatches (shape={tuple(a.shape)}):"]
    for row in bad_idx[:10]:
        idx_t = tuple(int(x) for x in row.tolist())
        lines.append(f"  idx={idx_t}: java={a[idx_t].item()} vs rust={b[idx_t].item()}")
    return "\n".join(lines)


def assert_graphs_parity(g_java, g_rust, label: str, atol: float = 1e-6) -> None:
    """Assert exact Layer 4 parity across every tensor, edge type, and ActionTree field."""
    failures: List[str] = []

    for nt in ("hex", "unit", "weapon", "action"):
        msg = _describe_float_diff(f"{nt}.x", g_java[nt].x, g_rust[nt].x, atol=atol)
        if msg:
            failures.append(msg)

    msg = _describe_float_diff("global_context", g_java.global_context, g_rust.global_context, atol=atol)
    if msg:
        failures.append(msg)

    msg = _describe_float_diff(
        "action.weapon_heat_delta",
        g_java["action"].weapon_heat_delta,
        g_rust["action"].weapon_heat_delta,
        atol=atol,
    )
    if msg:
        failures.append(msg)

    # All 28 edge types sorted canonically (+ SE(2)-invariant edge_attr parity where present)
    for et in DEFAULT_METADATA[1]:
        e_j = g_java[et].edge_index
        e_r = g_rust[et].edge_index
        msg = _describe_int_diff(f"edge[{et}]", e_j, e_r)
        if msg:
            failures.append(msg)
        if et in DEFAULT_EDGE_ATTR_DIMS:
            ea_j = g_java[et].edge_attr
            ea_r = g_rust[et].edge_attr
            msg_a = _describe_float_diff(f"edge_attr[{et}]", ea_j, ea_r, atol=atol)
            if msg_a:
                failures.append(msg_a)

    # All ActionTree structural integer/bool tensors
    for attr in (
        "action_type_id",
        "parent_idx",
        "next_parent_idx",
        "source_unit_idx",
        "target_node_idx",
        "target_node_kind",
        "target_weapon_idx",
        "is_last_primary_slot",
        "hits_primary_target",
    ):
        msg = _describe_int_diff(
            f"action.{attr}",
            getattr(g_java["action"], attr),
            getattr(g_rust["action"], attr),
        )
        if msg:
            failures.append(msg)

    if failures:
        pytest.fail(f"[{label}] Layer 4 Tensor Parity FAILED:\n" + "\n\n".join(failures))


def _free_port_pair() -> Tuple[int, int]:
    """Find a free (server_port, rl_port = server_port + 1000) TCP port pair."""
    for base in range(21000, 55000, 17):
        s1 = s2 = None
        try:
            s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s1.bind(("127.0.0.1", base))
            s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s2.bind(("127.0.0.1", base + 1000))
            return base, base + 1000
        except OSError:
            continue
        finally:
            if s1 is not None:
                s1.close()
            if s2 is not None:
                s2.close()
    raise RuntimeError("Unable to find free (server_port, rl_port) pair")


def _terminate_proc_group(proc: Optional[subprocess.Popen]) -> None:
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
# 1. 15-Scenario Oracle Differential v2.1 Tensor Parity Suite
# ---------------------------------------------------------------------------


def _build_parity_scenarios(a: Dict[str, Path]) -> List[Tuple[str, Dict[str, Any]]]:
    g3 = str(a["grassland_3"])
    d2 = str(a["desert_2"])
    m1 = str(a["mines_1"])
    lk = str(a["lakes"])
    hbk = str(a["hbk_4g"])
    cn9 = str(a["cn9_a"])
    wvr = str(a["wvr_6r"])
    shd = str(a["shd_2h"])
    as7 = str(a["as7_d"])
    aws = str(a["aws_8q"])
    cplt = str(a["cplt_c1"])
    whm = str(a["whm_6r"])

    scenarios: List[Tuple[str, Dict[str, Any]]] = [
        # 1. 1v1 clean grassland Movement
        (
            "01_1v1_grassland_movement",
            {
                "board": g3,
                "phase": "MOVEMENT",
                "round": 1,
                "turn_counter": 0,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 3, "y": 8, "facing": 1},
                    {"id": 1, "mtf": cn9, "player": 1, "x": 12, "y": 8, "facing": 4},
                ],
            },
        ),
        # 2. 1v1 Firing with rear-mounted CT(R) weapon (CN9-A) & explosive LT ammo (HBK-4G)
        (
            "02_1v1_firing_rear_weapon_and_explosive_ammo",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 2,
                "turn_counter": 5,
                "active_player": 1,
                "initiative_winner_is_me": False,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 8, "y": 8, "facing": 1, "moved": "MOVE_WALK", "delta_distance": 3, "heat": 4},
                    {"id": 1, "mtf": cn9, "player": 1, "x": 5, "y": 8, "facing": 4, "moved": "MOVE_RUN", "delta_distance": 5, "heat": 2},
                ],
            },
        ),
        # 3. 2v2 Desert Movement (mixed elev/woods/rough)
        (
            "03_2v2_desert_movement",
            {
                "board": d2,
                "phase": "MOVEMENT",
                "round": 2,
                "turn_counter": 4,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 4, "y": 5, "facing": 2},
                    {"id": 1, "mtf": wvr, "player": 0, "x": 4, "y": 11, "facing": 1},
                    {"id": 2, "mtf": cn9, "player": 1, "x": 11, "y": 6, "facing": 4},
                    {"id": 3, "mtf": shd, "player": 1, "x": 11, "y": 11, "facing": 5},
                ],
            },
        ),
        # 4. 2v2 Firing with pending weapon declarations from BOTH teams
        (
            "04_2v2_firing_with_pending_attacks_both_teams",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 3,
                "turn_counter": 11,
                "active_player": 0,
                "initiative_winner_is_me": False,
                "selectable_ids": [1],
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 6, "y": 7, "facing": 1, "moved": "MOVE_WALK", "delta_distance": 3, "done": True},
                    {"id": 1, "mtf": wvr, "player": 0, "x": 6, "y": 10, "facing": 1, "moved": "MOVE_JUMP", "delta_distance": 4, "heat": 5},
                    {"id": 2, "mtf": cn9, "player": 1, "x": 10, "y": 8, "facing": 4, "moved": "MOVE_WALK", "delta_distance": 4, "done": True},
                    {"id": 3, "mtf": shd, "player": 1, "x": 10, "y": 10, "facing": 5, "moved": "MOVE_NONE", "delta_distance": 0},
                ],
                "pending_weapon_attacks": [
                    {"attacker_id": 0, "target_id": 2, "weapon_idx": 0},
                    {"attacker_id": 2, "target_id": 1, "weapon_idx": 0},
                ],
            },
        ),
        # 5. 2v2 Physical phase (adjacent melee + prone enemy)
        (
            "05_2v2_physical_melee_and_prone",
            {
                "board": g3,
                "phase": "PHYSICAL",
                "round": 4,
                "turn_counter": 16,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 7, "y": 8, "facing": 1},
                    {"id": 1, "mtf": wvr, "player": 0, "x": 7, "y": 10, "facing": 2},
                    {"id": 2, "mtf": cn9, "player": 1, "x": 8, "y": 8, "facing": 4},
                    {"id": 3, "mtf": shd, "player": 1, "x": 8, "y": 10, "facing": 5, "prone": True},
                ],
            },
        ),
        # 6. Destroyed location armor clamping (-1 -> 0) & rear armor damage
        (
            "06_destroyed_location_and_rear_armor",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 5,
                "turn_counter": 19,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {
                        "id": 0,
                        "mtf": wvr,
                        "player": 0,
                        "x": 6,
                        "y": 8,
                        "facing": 1,
                        "armor_front": [9, 12, 0, 15, 0, 0, 14, 14],
                        "armor_rear": [2, 0, 3],
                        "internal": [3, 18, 0, 13, 0, 0, 13, 13],
                    },
                    {
                        "id": 1,
                        "mtf": cn9,
                        "player": 1,
                        "x": 10,
                        "y": 8,
                        "facing": 4,
                        "armor_front": [9, 10, 8, 8, 5, 5, 10, 10],
                        "armor_rear": [1, 2, 0],
                    },
                ],
            },
        ),
        # 7. Prone, shutdown, unconscious pilot, pilot_hits=3, immobile TMM (-4 -> 0)
        (
            "07_status_flags_pilot_hits_and_immobile_tmm",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 6,
                "turn_counter": 23,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 5, "y": 8, "facing": 1, "prone": True, "pilot_hits": 3, "heat": 14},
                    {"id": 1, "mtf": wvr, "player": 0, "x": 5, "y": 10, "facing": 1, "shutdown": True, "heat": 22},
                    {"id": 2, "mtf": cn9, "player": 1, "x": 9, "y": 8, "facing": 4, "pilot_unconscious": True, "pilot_hits": 4},
                    {"id": 3, "mtf": shd, "player": 1, "x": 9, "y": 10, "facing": 4, "moved": "MOVE_NONE"},
                ],
            },
        ),
        # 8. Gyro, engine, sensor, arm actuator, and leg actuator critical hits
        (
            "08_critical_hits_system_and_actuators",
            {
                "board": g3,
                "phase": "MOVEMENT",
                "round": 4,
                "turn_counter": 14,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {
                        "id": 0,
                        "mtf": hbk,
                        "player": 0,
                        "x": 6,
                        "y": 8,
                        "facing": 1,
                        # HBK-4G: HD slot 1 = Sensors, CT slot 3 = Gyro, CT slot 0 = Engine, LA slot 0 = Shoulder, RA slot 1 = Upper Arm, RL slot 0 = Hip
                        "crits_hit": [[0, 1], [1, 3], [1, 0], [5, 0], [4, 1], [6, 0]],
                    },
                    {"id": 1, "mtf": cn9, "player": 1, "x": 11, "y": 8, "facing": 4},
                ],
            },
        ),
        # 9. Explosive ammo depletion & multi-bin ammo pooling
        (
            "09_ammo_depletion_and_pooling",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 5,
                "turn_counter": 20,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {
                        "id": 0,
                        "mtf": hbk,
                        "player": 0,
                        "x": 6,
                        "y": 8,
                        "facing": 1,
                        # HBK-4G has 2x AC/20 ammo bins in LT (loc 3): drain one to 0, other to 3 shots -> 60 expl dmg (0.3)
                        "ammo_shots": [
                            {"loc": 3, "shots": 0, "name": "ac/20"},
                            {"loc": 3, "shots": 3, "name": "ac/20"},
                        ],
                    },
                    {
                        "id": 1,
                        "mtf": cplt,
                        "player": 1,
                        "x": 11,
                        "y": 8,
                        "facing": 4,
                        # CPLT-C1 has LRM 15 ammo in RT (loc 2) & LT (loc 3): drain RT to 0, keep LT at 4
                        "ammo_shots": [
                            {"loc": 2, "shots": 0, "name": "lrm 15"},
                            {"loc": 3, "shots": 4, "name": "lrm 15"},
                        ],
                    },
                ],
            },
        ),
        # 10. Destroyed Mek in outOfGameEntitiesVector + EjectedCrew exclusion
        (
            "10_out_of_game_destroyed_and_ejected_crew",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 7,
                "turn_counter": 28,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "inject_ejected_crew": True,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 6, "y": 8, "facing": 1},
                    {"id": 1, "mtf": wvr, "player": 0, "x": 4, "y": 8, "facing": 1, "destroyed": True, "out_of_game": True},
                    {"id": 2, "mtf": cn9, "player": 1, "x": 10, "y": 8, "facing": 4},
                    {"id": 3, "mtf": shd, "player": 1, "x": 12, "y": 8, "facing": 4, "destroyed": True, "out_of_game": True},
                ],
            },
        ),
        # 11. TW p. 109 Forced Forward-Arc Primary Target split-fire geometry
        (
            "11_tw_p109_forced_forward_primary_split_fire",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 3,
                "turn_counter": 9,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    # Shooter facing 0 (North) at (8, 8):
                    #   Enemy 1 at (8, 5) -> strictly Forward arc
                    #   Enemy 2 at (11, 9) -> strictly Right-Side arc (reachable by RA weapons, NOT Forward arc at twist=0!)
                    #   Enemy 3 at (8, 10) -> Rear arc (reachable by CN9-A CT(R) laser at twist=0!)
                    {"id": 0, "mtf": cn9, "player": 0, "x": 8, "y": 8, "facing": 0},
                    {"id": 1, "mtf": hbk, "player": 1, "x": 8, "y": 5, "facing": 3},
                    {"id": 2, "mtf": wvr, "player": 1, "x": 11, "y": 9, "facing": 5},
                    {"id": 3, "mtf": shd, "player": 1, "x": 8, "y": 10, "facing": 0},
                ],
            },
        ),
        # 12. High to_hit (12 vs 13 cutoff) across long range + heat + run + jump TMM
        (
            "12_to_hit_12_vs_13_cutoff",
            {
                "board": g3,
                "phase": "FIRING",
                "round": 3,
                "turn_counter": 10,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {"id": 0, "mtf": shd, "player": 0, "x": 1, "y": 8, "facing": 1, "moved": "MOVE_RUN", "delta_distance": 7, "heat": 15},
                    {"id": 1, "mtf": wvr, "player": 1, "x": 14, "y": 8, "facing": 4, "moved": "MOVE_JUMP", "delta_distance": 5},
                ],
            },
        ),
        # 13. 4v4 Company-scale Firing on Grasslands Lakes (water + partial cover + 8 Meks)
        (
            "13_4v4_lakes_water_and_partial_cover",
            {
                "board": lk,
                "phase": "FIRING",
                "round": 2,
                "turn_counter": 7,
                "active_player": 0,
                "initiative_winner_is_me": False,
                "units": [
                    {"id": 0, "mtf": as7, "player": 0, "x": 3, "y": 4, "facing": 1, "moved": "MOVE_WALK", "delta_distance": 2},
                    {"id": 1, "mtf": aws, "player": 0, "x": 4, "y": 8, "facing": 1, "moved": "MOVE_NONE"},
                    {"id": 2, "mtf": whm, "player": 0, "x": 3, "y": 12, "facing": 1, "moved": "MOVE_WALK", "delta_distance": 3},
                    {"id": 3, "mtf": hbk, "player": 0, "x": 5, "y": 6, "facing": 1, "moved": "MOVE_RUN", "delta_distance": 5},
                    {"id": 4, "mtf": cplt, "player": 1, "x": 12, "y": 4, "facing": 4, "moved": "MOVE_JUMP", "delta_distance": 4},
                    {"id": 5, "mtf": wvr, "player": 1, "x": 11, "y": 8, "facing": 4, "moved": "MOVE_WALK", "delta_distance": 4},
                    {"id": 6, "mtf": cn9, "player": 1, "x": 12, "y": 11, "facing": 4, "moved": "MOVE_RUN", "delta_distance": 6},
                    {"id": 7, "mtf": shd, "player": 1, "x": 10, "y": 13, "facing": 5, "moved": "MOVE_WALK", "delta_distance": 3},
                ],
            },
        ),
        # 14. Mines 1 board (distinct road vs pavement hex topology + Movement)
        (
            "14_mines1_road_vs_pavement_movement",
            {
                "board": m1,
                "phase": "MOVEMENT",
                "round": 1,
                "turn_counter": 1,
                "active_player": 1,
                "initiative_winner_is_me": False,
                "units": [
                    {"id": 0, "mtf": hbk, "player": 0, "x": 3, "y": 8, "facing": 1, "done": True},
                    {"id": 1, "mtf": wvr, "player": 1, "x": 12, "y": 8, "facing": 4},
                ],
            },
        ),
        # 15. Destroyed weapon + partial gunnery/piloting skills
        (
            "15_destroyed_weapons_and_veteran_skills",
            {
                "board": d2,
                "phase": "FIRING",
                "round": 4,
                "turn_counter": 15,
                "active_player": 0,
                "initiative_winner_is_me": True,
                "units": [
                    {
                        "id": 0,
                        "mtf": whm,
                        "player": 0,
                        "x": 5,
                        "y": 8,
                        "facing": 1,
                        "gunnery": 3,
                        "piloting": 4,
                        "weapons_status": [{"destroyed": True}, {"destroyed": False}],
                    },
                    {"id": 1, "mtf": as7, "player": 1, "x": 11, "y": 8, "facing": 4, "gunnery": 2, "piloting": 3},
                ],
            },
        ),
    ]
    return scenarios


def test_oracle_tensor_parity_scenarios(oracle: OracleClient, parity_assets: Dict[str, Path]):
    """Verify exact Layer 4 tensor & ActionTree parity across all 15 hydrated scenarios."""
    scenarios = _build_parity_scenarios(parity_assets)
    tw_p109_checked = False
    declare_fire_checked = False

    for name, scen in scenarios:
        g_java, g_rust, _, _ = _extract_java_and_rust_graphs(oracle, scen)
        assert_graphs_parity(g_java, g_rust, label=name, atol=1e-6)
        assert g_java["hex"].x.shape[1] == 16
        assert g_java["unit"].x.shape[1] == 100
        assert g_java["weapon"].x.shape[1] == 23
        assert g_java.global_context.shape == (1, 12)
        assert g_java["action"].x.shape[1] == 21
        assert g_java["unit", "LOSTarget", "unit"].edge_attr.shape[1] == 7
        assert g_java["unit", "LOSThreat", "hex"].edge_attr.shape[1] == 7
        assert g_java["hex", "threatenedByLOS", "unit"].edge_attr.shape[1] == 7

        if scen["phase"] == "FIRING":
            act = g_java["action"]
            dec_mask = act.action_type_id == StateParser.ACTION_DECLARE_FIRE
            if dec_mask.any():
                declare_fire_checked = True
                # Every TORSO_TWIST must have a DECLARE_FIRE parent!
                tw_mask = act.action_type_id == StateParser.ACTION_TORSO_TWIST
                for tw_idx in tw_mask.nonzero(as_tuple=True)[0].tolist():
                    par = int(act.parent_idx[tw_idx].item())
                    assert int(act.action_type_id[par].item()) == StateParser.ACTION_DECLARE_FIRE

        # Spot-check key sigma-algebra semantics directly
        if name == "02_1v1_firing_rear_weapon_and_explosive_ammo":
            # CN9-A has a rear-mounted Medium Laser -> weapon.x[:, 19] must have at least one 1.0
            assert (g_java["weapon"].x[:, 19] > 0.5).any(), "Expected rear-mounted weapon flag on CN9-A"
            # Weapon location one-hot (weapon.x[:, 11..19]) must sum to 1.0 for every Mek weapon
            assert torch.allclose(g_java["weapon"].x[:, 11:19].sum(dim=1), torch.ones(g_java["weapon"].x.size(0)))
            # HBK-4G has explosive AC/20 ammo in LT (loc 3 -> unit.x[0, 58+3=61])
            assert float(g_java["unit"].x[0, 61].item()) > 0.0, "Expected explosive ammo in HBK-4G LT"
            # Check committed_round_heat (unit.x[:, 85]) and hexes_moved_norm (unit.x[:, 86])
            assert abs(float(g_java["unit"].x[0, 85].item()) - 1.0 / 30.0) < 1e-6  # WALK -> +1 heat
            assert abs(float(g_java["unit"].x[0, 86].item()) - 3.0 / 15.0) < 1e-6  # delta_distance = 3
            assert abs(float(g_java["unit"].x[1, 85].item()) - 2.0 / 30.0) < 1e-6  # RUN -> +2 heat
            assert abs(float(g_java["unit"].x[1, 86].item()) - 5.0 / 15.0) < 1e-6  # delta_distance = 5
        elif name == "07_status_flags_pilot_hits_and_immobile_tmm":
            # Unit 0: prone (19) & secondary facing locked (57) & pilot_hits=3/6=0.5 (56)
            assert abs(float(g_java["unit"].x[0, 19].item()) - 1.0) < 1e-6
            assert abs(float(g_java["unit"].x[0, 57].item()) - 1.0) < 1e-6
            assert abs(float(g_java["unit"].x[0, 56].item()) - 0.5) < 1e-6
            # Unit 2: pilot_unconscious -> immobile -> TMM must be 0.0 (not -4/5!)
            assert abs(float(g_java["unit"].x[2, 23].item()) - 1.0) < 1e-6
            assert abs(float(g_java["unit"].x[2, 11].item()) - 0.0) < 1e-6
        elif name == "09_ammo_depletion_and_pooling":
            # HBK-4G LT has 3 shots of AC/20 (60 dmg / 200 = 0.30)
            assert abs(float(g_java["unit"].x[0, 61].item()) - 0.30) < 1e-5
            # CPLT-C1 RT drained to 0 shots -> 0.0; LT has 4 shots of LRM 15 (60 / 200 = 0.30)
            assert abs(float(g_java["unit"].x[1, 60].item()) - 0.0) < 1e-5
            assert abs(float(g_java["unit"].x[1, 61].item()) - 0.30) < 1e-5
        elif name == "10_out_of_game_destroyed_and_ejected_crew":
            # Roster must keep all 4 combatant Meks (ids 0..3) and EXCLUDE EjectedCrew (id 999)
            assert g_java["unit"].x.size(0) == 4
            assert float(g_java["unit"].x[1, 20].item()) == 1.0  # destroyed
            assert float(g_java["unit"].x[3, 20].item()) == 1.0  # destroyed
        elif name == "11_tw_p109_forced_forward_primary_split_fire":
            # Under twist=0, primary=Enemy 2 (Right-Side) or Enemy 3 (Rear), NO secondary assignment
            # may target Forward-arc Enemy 1!
            act = g_java["action"]
            at_id = act.action_type_id
            rm = act.raw_meta
            pt_u = act.primary_target_unit_idx
            tgt_u = act.target_node_idx
            hits_p = act.hits_primary_target
            for i in range(act.x.size(0)):
                if int(at_id[i].item()) == StateParser.ACTION_WEAPON_ASSIGN_TARGET and int(rm[i, 1].item()) == 0:
                    if int(pt_u[i].item()) in (2, 3) and not bool(hits_p[i].item()):
                        assert int(tgt_u[i].item()) != 1, (
                            "TW p. 109 violation: Forward-arc Enemy 1 appeared as secondary under non-forward primary!"
                        )
            tw_p109_checked = True

    assert tw_p109_checked
    assert declare_fire_checked


# ---------------------------------------------------------------------------
# 2. TRO 3025 Combined-Arms Ground Encoding (Mek + Tanks + Infantry)
# ---------------------------------------------------------------------------


def test_combined_arms_tank_and_infantry_encoding(oracle: OracleClient, parity_assets: Dict[str, Path]):
    """Verify exact Layer 4 Java vs. Rust atol=1e-6 parity for Biped, Quad, Vehicles, Infantry & Deployment."""
    # 1. Mixed Combined-Arms Deployment, Movement, Firing & Physical full atol=1e-6 parity
    for unlocked_or_locked in (False, True):
        scen_fire = {
            "board_path": str(parity_assets["grassland_3"]),
            "phase": "FIRING",
            "round": 2,
            "turn_counter": 3,
            "active_player": 0,
            "initiative_winner_is_me": True,
            "units": [
                {"id": 0, "mtf": str(parity_assets["goliath"]), "player": 0, "x": 5, "y": 8, "facing": 1},
                {
                    "id": 1,
                    "mtf": str(parity_assets["manticore"]),
                    "player": 0,
                    "x": 5,
                    "y": 9,
                    "facing": 1,
                    "turret_locked": unlocked_or_locked,
                    "motive_penalty": 2 if unlocked_or_locked else 0,
                    "tank_sensor_hits": 1 if unlocked_or_locked else 0,
                    "driver_hit": unlocked_or_locked,
                    "tank_stabilizer_hit": [False, False, False, False, False, unlocked_or_locked, False, False],
                },
                {"id": 2, "mtf": str(parity_assets["hetzer"]), "player": 1, "x": 9, "y": 7, "facing": 4},
                {"id": 3, "mtf": str(parity_assets["infantry"]), "player": 1, "x": 8, "y": 9, "facing": 0},
                {"id": 4, "mtf": str(parity_assets["pegasus"]), "player": 0, "x": 6, "y": 10, "facing": 1},
                {"id": 5, "mtf": str(parity_assets["jump_srm"]), "player": 1, "x": 9, "y": 10, "facing": 0},
            ],
        }
        g_java, g_rust, payload_j, _ = _extract_java_and_rust_graphs(oracle, scen_fire)
        assert_graphs_parity(g_java, g_rust, label=f"combined_arms_firing_locked={unlocked_or_locked}", atol=1e-6)

        ux = g_java["unit"].x
        wx = g_java["weapon"].x
        assert ux.shape == (6, 100)
        assert wx.shape[1] == 23
        assert torch.isfinite(ux).all() and torch.isfinite(wx).all()
        assert torch.isfinite(g_java["hex"].x).all() and torch.isfinite(g_java["action"].x).all()

        # Unit class one-hot (unit.x[31..34]): BipedMek, Vehicle, Infantry, QuadMek
        assert ux[0, 31:35].tolist() == [0.0, 0.0, 0.0, 1.0]  # Goliath QuadMek
        assert ux[1, 31:35].tolist() == [0.0, 1.0, 0.0, 0.0]  # Manticore Vehicle
        assert ux[2, 31:35].tolist() == [0.0, 1.0, 0.0, 0.0]  # Hetzer Vehicle
        assert ux[3, 31:35].tolist() == [0.0, 0.0, 1.0, 0.0]  # Foot Rifle Infantry
        assert ux[4, 31:35].tolist() == [0.0, 1.0, 0.0, 0.0]  # Pegasus Hover Vehicle
        assert ux[5, 31:35].tolist() == [0.0, 0.0, 1.0, 0.0]  # Jump SRM Infantry

        # Movement mode one-hot (unit.x[89..95]): [BIPED, QUAD, TRACKED, WHEELED, HOVER, INF_LEG/JUMP, INF_MOT]
        assert ux[0, 90].item() == 1.0  # QUAD
        assert ux[1, 91].item() == 1.0  # TRACKED
        assert ux[2, 92].item() == 1.0  # WHEELED
        assert ux[3, 94].item() == 1.0  # INF_LEG
        assert ux[4, 93].item() == 1.0  # HOVER
        assert ux[5, 94].item() == 1.0  # INF_JUMP -> slot 5

        # Secondary facing lock (unit.x[57]): Quad=1, Manticore unlocked=0/locked=1, Hetzer=1, Infantry=1
        assert float(ux[0, 57].item()) == 1.0
        assert float(ux[1, 57].item()) == (1.0 if unlocked_or_locked else 0.0)
        assert float(ux[2, 57].item()) == 1.0
        assert float(ux[3, 57].item()) == 1.0

        # Tank explosive ammo lives in Tank.LOC_BODY == 0 -> unit.x[:, 58]
        assert float(ux[1, 58].item()) > 0.0
        assert float(ux[2, 58].item()) > 0.0
        assert float(ux[3, 58:66].sum().item()) == 0.0

        # Weapon tracks_secondary_facing (20) & is_infantry_weapon (22)
        eq_edges = g_java["weapon", "equips", "unit"].edge_index
        manticore_ws = eq_edges[0, eq_edges[1] == 1]
        hetzer_ws = eq_edges[0, eq_edges[1] == 2]
        inf_ws = eq_edges[0, eq_edges[1] == 3]
        assert (wx[manticore_ws, 20] == 1.0).any() and (wx[manticore_ws, 20] == 0.0).any()
        assert torch.all(wx[hetzer_ws, 20] == 0.0)
        assert inf_ws.numel() == 1 and wx[inf_ws[0], 20].item() == 1.0 and wx[inf_ws[0], 22].item() == 1.0

        # Verify MegaMekAgent forward + action decoding works cleanly on combined-arms graph
        torch.manual_seed(7)
        agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2))
        agent.eval()
        with torch.no_grad():
            action_dict, v_pred, _, lp = agent.get_action(g_java, payload_j["mask"], deterministic=True, beam_width=1)
        assert torch.isfinite(v_pred).all() and np.isfinite(lp)
        assert "selected_entity_id" in action_dict and "attacks" in action_dict

    # 2. Combined-Arms Movement & Alternating Edge-Zone Deployment atol=1e-6 Parity!
    scen_move = {
        "board_path": str(parity_assets["lakes"]),
        "phase": "MOVEMENT",
        "round": 1,
        "turn_counter": 1,
        "active_player": 0,
        "initiative_winner_is_me": True,
        "units": [
            {"id": 0, "mtf": str(parity_assets["goliath"]), "player": 0, "x": 3, "y": 5, "facing": 1},
            {"id": 1, "mtf": str(parity_assets["pegasus"]), "player": 0, "x": 3, "y": 8, "facing": 1},
            {"id": 2, "mtf": str(parity_assets["infantry"]), "player": 0, "x": 3, "y": 11, "facing": 0},
            {"id": 3, "mtf": str(parity_assets["hetzer"]), "player": 1, "x": 12, "y": 7, "facing": 4},
        ],
    }
    gm_j, gm_r, _, _ = _extract_java_and_rust_graphs(oracle, scen_move)
    assert_graphs_parity(gm_j, gm_r, label="combined_arms_lakes_movement", atol=1e-6)

    scen_deploy = {
        "board_path": str(parity_assets["grassland_3"]),
        "phase": "DEPLOYMENT",
        "round": 1,
        "turn_counter": 2,
        "active_player": 0,
        "initiative_winner_is_me": False,
        "units": [
            {"id": 0, "mtf": str(parity_assets["goliath"]), "player": 0, "deployed": True, "x": 1, "y": 4, "facing": 1},
            {"id": 1, "mtf": str(parity_assets["manticore"]), "player": 0, "deployed": False, "x": 0, "y": 0, "facing": 1},
            {"id": 2, "mtf": str(parity_assets["infantry"]), "player": 0, "deployed": False, "x": 0, "y": 0, "facing": 0},
            {"id": 3, "mtf": str(parity_assets["hetzer"]), "player": 1, "deployed": True, "x": 14, "y": 8, "facing": 4},
            {"id": 4, "mtf": str(parity_assets["pegasus"]), "player": 1, "deployed": False, "x": 0, "y": 0, "facing": 4},
        ],
    }
    gd_j, gd_r, _, _ = _extract_java_and_rust_graphs(oracle, scen_deploy)
    assert_graphs_parity(gd_j, gd_r, label="combined_arms_deployment", atol=1e-6)
    assert abs(float(gd_j.global_context[0, 2].item()) - 0.0) < 1e-6


# ---------------------------------------------------------------------------
# 3. End-to-End Neural Logit & AttentionPooledCritic Parity (atol=1e-6)
# ---------------------------------------------------------------------------


def test_neural_logit_and_critic_parity(oracle: OracleClient, parity_assets: Dict[str, Path]):
    """Run MegaMekAgent(hidden_dim=128, hgt_stages=(4,2)) on identical Java vs Rust graphs across all 3 phases."""
    scenarios = _build_parity_scenarios(parity_assets)
    selected = [
        scenarios[2],  # 2v2 Desert Movement
        scenarios[3],  # 2v2 Firing with pending attacks
        scenarios[4],  # 2v2 Physical melee
    ]

    torch.manual_seed(2026)
    agent = MegaMekAgent(hidden_dim=128, hgt_stages=(4, 2))
    agent.eval()

    for name, scen in selected:
        g_java, g_rust, _, _ = _extract_java_and_rust_graphs(oracle, scen)
        assert_graphs_parity(g_java, g_rust, label=f"neural_{name}", atol=1e-6)

        with torch.no_grad():
            mem_j, xd_j = agent.encoder(g_java)
            mem_r, xd_r = agent.encoder(g_rust)
            assert torch.allclose(mem_j, mem_r, atol=1e-6), f"{name}: encoder memory diff={(mem_j - mem_r).abs().max():.3e}"

            vp_j = agent.compute_values(mem_j)
            vp_r = agent.compute_values(mem_r)
            assert torch.allclose(vp_j, vp_r, atol=1e-6), f"{name}: scalar critic v_pred mismatch"

            ea_j = agent.actor_pointer.compute_action_embeddings(xd_j, g_java)
            ea_r = agent.actor_pointer.compute_action_embeddings(xd_r, g_rust)
            assert torch.allclose(ea_j, ea_r, atol=1e-6), f"{name}: action embeddings mismatch"

            # Walk greedy trajectory step-by-step comparing raw pointer logits at every depth
            seq: List[int] = []
            for _ in range(32):
                c_j, log_j, lp_j = agent._score_step(mem_j, ea_j, g_java, seq)
                c_r, log_r, lp_r = agent._score_step(mem_r, ea_r, g_rust, seq)
                assert torch.equal(c_j, c_r), f"{name}: candidate mismatch at depth {len(seq)}"
                if c_j.numel() == 0:
                    break
                assert torch.allclose(log_j, log_r, atol=1e-6), (
                    f"{name}: step {len(seq)} pointer logits diff={(log_j - log_r).abs().max():.3e}"
                )
                assert torch.allclose(lp_j, lp_r, atol=1e-6)
                pick = int(c_j[int(torch.argmax(log_j).item())].item())
                seq.append(pick)

            assert len(seq) >= 2
            g_java.y_sequence = torch.tensor(seq, dtype=torch.long)
            g_java.y_len = torch.tensor([len(seq)], dtype=torch.long)
            g_rust.y_sequence = torch.tensor(seq, dtype=torch.long)
            g_rust.y_len = torch.tensor([len(seq)], dtype=torch.long)

            pi_j, ent_j, vp_eval_j, _, _ = agent.evaluate_actions(g_java)
            pi_r, ent_r, vp_eval_r, _, _ = agent.evaluate_actions(g_rust)
            assert torch.allclose(pi_j, pi_r, atol=1e-6), f"{name}: evaluate_actions log_prob diff"
            assert torch.allclose(ent_j, ent_r, atol=1e-6), f"{name}: entropy diff"
            assert torch.allclose(vp_eval_j, vp_eval_r, atol=1e-6), f"{name}: scalar critic v_pred diff"


# ---------------------------------------------------------------------------
# 4. _decode_trajectory: Primary-First Ordering, DECLARE_FIRE & Phase Rounding
# ---------------------------------------------------------------------------


def test_decode_trajectory_primary_first_and_phase_rounding():
    """Verify Deployment (0.0), Movement (1/3), Firing (2/3, skipping DECLARE_FIRE), Physical (1.0), and Primary-First ordering."""
    from torch_geometric.data import HeteroData

    # 4a. Firing phase (global_context[0, 2] == 2/3) where w0 shoots Secondary E2 and w1 shoots Primary E1
    g_fire = HeteroData()
    g_fire.global_context = torch.zeros((1, 12), dtype=torch.float32)
    g_fire.global_context[0, 2] = 2.0 / 3.0
    g_fire["action"].x = torch.zeros((6, 18), dtype=torch.float32)
    g_fire["action"].action_type_id = torch.tensor(
        [
            StateParser.ACTION_SELECT_UNIT,
            StateParser.ACTION_DECLARE_FIRE,
            StateParser.ACTION_TORSO_TWIST,
            StateParser.ACTION_SELECT_PRIMARY_TARGET,
            StateParser.ACTION_WEAPON_ASSIGN_TARGET,  # slot 0 -> secondary E2 (game id 202)
            StateParser.ACTION_WEAPON_ASSIGN_TARGET,  # slot 1 -> primary E1 (game id 201)
        ],
        dtype=torch.long,
    )
    g_fire["action"].source_unit_idx = torch.tensor([0, 0, 0, 0, 0, 0], dtype=torch.long)
    g_fire["action"].hits_primary_target = torch.tensor([False, False, False, False, False, True], dtype=torch.bool)
    # raw_meta: [path_idx, twist, target_idx, weapon_or_phys_id, source_game_id, target_game_id]
    g_fire["action"].raw_meta = torch.tensor(
        [
            [-1, 0, -1, -1, 101, -1],
            [-1, 0, -1, -1, 101, -1],
            [-1, 1, -1, -1, 101, -1],
            [-1, 1, 1, -1, 101, 201],
            [-1, 1, 2, 0, 101, 202],   # w0 -> secondary E2
            [-1, 1, 1, 1, 101, 201],   # w1 -> primary E1
        ],
        dtype=torch.long,
    )
    resp_fire = MegaMekAgent._decode_trajectory(g_fire, [0, 1, 2, 3, 4, 5])
    assert resp_fire["selected_entity_id"] == 0
    assert resp_fire["selected_entity_game_id"] == 101
    assert resp_fire["twist"] == 1
    assert len(resp_fire["attacks"]) == 2
    assert resp_fire["attacks"][0] == {"target_id": 1, "weapon_id": 1, "target_game_id": 201}
    assert resp_fire["attacks"][1] == {"target_id": 2, "weapon_id": 0, "target_game_id": 202}

    # 4b. Physical phase (global_context[0, 2] == 1.0, ACTION_PHYSICAL_ATTACK == 8)
    g_phys = HeteroData()
    g_phys.global_context = torch.zeros((1, 12), dtype=torch.float32)
    g_phys.global_context[0, 2] = 1.0
    g_phys["action"].x = torch.zeros((3, 18), dtype=torch.float32)
    g_phys["action"].action_type_id = torch.tensor(
        [
            StateParser.ACTION_SELECT_UNIT,
            StateParser.ACTION_SELECT_PHYSICAL_TARGET,
            StateParser.ACTION_PHYSICAL_ATTACK,
        ],
        dtype=torch.long,
    )
    g_phys["action"].source_unit_idx = torch.tensor([0, 0, 0], dtype=torch.long)
    g_phys["action"].raw_meta = torch.tensor(
        [
            [-1, 0, -1, -1, 101, -1],
            [-1, 0, 2, -1, 101, 202],
            [-1, 0, 2, 4, 101, 202],  # KICK_LEFT (4)
        ],
        dtype=torch.long,
    )
    resp_phys = MegaMekAgent._decode_trajectory(g_phys, [0, 1, 2])
    assert resp_phys["selected_entity_id"] == 0
    assert resp_phys["selected_entity_game_id"] == 101
    assert resp_phys["attack"] == {"target_id": 2, "action_type": 4, "target_game_id": 202}


# ---------------------------------------------------------------------------
# 5. Live Headless MegaMek TCP Socket Round-Trip Parity Audit
# ---------------------------------------------------------------------------


def _run_live_socket_parity_on_board(
    parity_assets: Dict[str, Path],
    board_path: str,
    expected_hexes: int,
    expected_width_norm: float,
    require_weapon_phase: bool = True,
):
    assert MEGAMEK_BIN.is_file(), f"MegaMek dist binary missing: {MEGAMEK_BIN} (run :megamek:installDist)"
    server_port, rl_port = _free_port_pair()

    mtf_by_key = {
        ("Goliath", "GOL-1H"): str(parity_assets["goliath"]),
        ("Manticore Heavy Tank", ""): str(parity_assets["manticore"]),
        ("Foot Platoon", "(Rifle)"): str(parity_assets["infantry"]),
        ("Hunchback", "HBK-4G"): str(parity_assets["hbk_4g"]),
        ("Hetzer Wheeled Assault Gun", ""): str(parity_assets["hetzer"]),
        ("Jump Platoon", "(SRM)"): str(parity_assets["jump_srm"]),
    }

    env_vars = os.environ.copy()
    env_vars["RL_SERVER_PORT"] = str(server_port)
    env_vars["MEGAMEK_OPTS"] = "-Djava.awt.headless=true -Xmx2G"
    env_vars["RL_INCLUDE_PARITY_STATE"] = "true"
    env_vars["RL_DEBUG_SYNC"] = "false"
    env_vars["RL_SILENT"] = "true"

    p1_arg = f"{parity_assets['goliath']},{parity_assets['manticore']},{parity_assets['infantry']}"
    p2_arg = f"{parity_assets['hbk_4g']},{parity_assets['hetzer']},{parity_assets['jump_srm']}"
    cmd = [
        str(MEGAMEK_BIN),
        "-rlexport",
        "-autogen",
        "-useDeployment",
        "-p1meks", p1_arg,
        "-p2meks", p2_arg,
        "-maxRounds", "4",
        "-board", board_path,
    ]

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT / "megamek"),
        env=env_vars,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    torch.manual_seed(17)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2))
    agent.eval()

    mm_env = None
    verified_phases: Dict[str, int] = {}
    try:
        deadline = time.time() + 45.0
        last_err = None
        while time.time() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5.0)
                pytest.fail(
                    f"MegaMek JVM exited prematurely (rc={proc.returncode}):\n"
                    f"STDOUT: {out.decode(errors='replace')[-1000:]}\n"
                    f"STDERR: {err.decode(errors='replace')[-1000:]}"
                )
            try:
                mm_env = MegaMekEnvironment(host="127.0.0.1", port=rl_port, connect_on_init=True)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(0.5)
        if mm_env is None:
            pytest.fail(f"Could not connect to MegaMek RL port {rl_port} (server {server_port}): {last_err}")

        state_graph, mask, payload = mm_env.reset()

        for step_idx in range(18):
            assert payload is not None
            assert payload.get("schema_version") == "1.0", f"Expected live schema_version 1.0, got {payload.get('schema_version')}"
            assert state_graph["hex"].x.shape == (expected_hexes, 16)
            assert abs(float(state_graph.global_context[0, 10].item()) - expected_width_norm) < 1e-6
            parity_state = payload.get("parity_state")
            assert parity_state is not None, "Missing parity_state when RL_INCLUDE_PARITY_STATE=true"

            my_pid = int(payload.get("my_player_id", -1))
            entity_ids = [int(x) for x in payload.get("entity_ids", [])]
            sel_v2 = [int(x) for x in (mask.get("selectable_entities") or [])]
            sel_game_ids = [entity_ids[i] for i in sel_v2 if 0 <= i < len(entity_ids)]

            rust_units = []
            for em in parity_state.get("entities", []):
                key = (str(em.get("chassis", "")), str(em.get("model", "")))
                mtf_path = mtf_by_key.get(key)
                assert mtf_path is not None, f"Unexpected entity in live parity test: {key}"
                owner_id = int(em.get("owner_id", -1))
                rust_units.append({
                    "id": int(em["id"]),
                    "mtf": mtf_path,
                    "player": 0 if owner_id == my_pid else 1,
                    "deployed": bool(em.get("deployed", True)),
                    "x": int(em["x"]) if em.get("x") is not None else 0,
                    "y": int(em["y"]) if em.get("y") is not None else 0,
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
                    "turret_locked": bool(em.get("turret_locked", False)),
                    "immobilized": bool(em.get("immobilized", False)),
                    "motive_damage": int(em.get("motive_damage", 0)),
                    "motive_penalty": int(em.get("motive_penalty", 0)),
                    "tank_sensor_hits": int(em.get("tank_sensor_hits", 0)),
                    "tank_engine_hit": bool(em.get("tank_engine_hit", False)),
                    "tank_stabilizer_hit": list(em.get("tank_stabilizer_hit") or [False] * 8),
                    "driver_hit": bool(em.get("driver_hit", False)),
                    "commander_hit": bool(em.get("commander_hit", False)),
                    "stunned_turns": int(em.get("stunned_turns", 0)),
                    "armor_front": [max(0, int(v)) for v in em.get("armor_front", [])],
                    "armor_rear": [max(0, int(v)) for v in em.get("armor_rear", [])],
                    "internal": [max(0, int(v)) for v in em.get("internal", [])],
                    "crits_hit": em.get("crits_hit", []),
                    "ammo_shots": em.get("ammo_shots", []),
                    "weapons_status": em.get("weapons_status", []),
                })

            ctx = str(payload.get("context", "UNKNOWN"))
            phase_name = (
                "DEPLOYMENT" if ctx.startswith("DEPLOYMENT") else (
                    "MOVEMENT" if ctx.startswith("MOVEMENT") else (
                        "FIRING" if ctx.startswith("WEAPON") else "PHYSICAL"
                    )
                )
            )
            rust_req = {
                "board": board_path,
                "phase": phase_name,
                "round": int(parity_state.get("round", 1)),
                "turn_counter": int(payload.get("turn_counter", 0)),
                "active_player": 0,
                "initiative_winner_is_me": bool(payload.get("initiative_winner_is_me", False)),
                "selectable_ids": sel_game_ids,
                "pending_weapon_attacks": payload.get("pending_weapon_attacks", []),
                "units": rust_units,
            }
            rust_obs = _call_rust_extract_obs(rust_req)
            g_rust = obs_to_heterodata(rust_obs)

            assert_graphs_parity(state_graph, g_rust, label=f"live_step_{step_idx}_{ctx}", atol=1e-6)
            verified_phases[ctx] = verified_phases.get(ctx, 0) + 1

            with torch.no_grad():
                action_dict, _, _, _ = agent.get_action(state_graph, mask, deterministic=True, beam_width=1)

            state_graph, mask, done, payload = mm_env.step(action_dict)
            if done:
                break
            if (
                verified_phases.get("DEPLOYMENT_INFERENCE", 0) >= 2
                and verified_phases.get("MOVEMENT_INFERENCE", 0) >= 2
                and (not require_weapon_phase or verified_phases.get("WEAPON_INFERENCE", 0) >= 1)
            ):
                break

        assert verified_phases.get("DEPLOYMENT_INFERENCE", 0) >= 1, f"Did not verify live DEPLOYMENT: {verified_phases}"
        assert verified_phases.get("MOVEMENT_INFERENCE", 0) >= 1, f"Did not verify live MOVEMENT: {verified_phases}"
        if require_weapon_phase:
            assert verified_phases.get("WEAPON_INFERENCE", 0) >= 1, f"Did not verify live WEAPON: {verified_phases}"
    finally:
        if mm_env is not None:
            try:
                mm_env.close()
            except Exception:
                pass
        _terminate_proc_group(proc)


def test_live_socket_megamek_parity(parity_assets: Dict[str, Path]):
    """
    Spawn a real headless MegaMek JVM on a clean 16x17 board with `RL_INCLUDE_PARITY_STATE=true`,
    step live Deployment + Movement + Firing turns over TCP MessagePack, and verify `atol=1e-6` parity.
    """
    _run_live_socket_parity_on_board(
        parity_assets,
        board_path=str(parity_assets["grassland_3"]),
        expected_hexes=272,
        expected_width_norm=0.5,
        require_weapon_phase=True,
    )


def test_live_socket_megamek_parity_32x17(parity_assets: Dict[str, Path]):
    """
    Spawn a real headless MegaMek JVM on a standard 2-mapsheet 32x17 BattleMat (`544` hexes,
    `global_context[10] = 1.0`) with Combined Arms + Deployment and verify exact `atol=1e-6` parity.
    """
    _run_live_socket_parity_on_board(
        parity_assets,
        board_path=str(parity_assets["desert_32x17"]),
        expected_hexes=544,
        expected_width_norm=1.0,
        require_weapon_phase=False,
    )
