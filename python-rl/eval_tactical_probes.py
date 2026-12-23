#!/usr/bin/env python3
"""
Controlled Counterfactual Tactical Probe Suite for BattleTech Classic RL (`MegaMekAgent`).

Evaluates 1 or 2 checkpoints side-by-side (`--ckpt <path> [--baseline <path>]`) in ~5s on GPU
across 7 controlled, unconfounded counterfactual tactical & calibration probes:
  1. Unconfounded Symmetric Cover & Elevation (Light Woods, Heavy Woods, Partial Cover, High Ground)
  2. Long-Range TMM Calibration (5/8 Wolverine & 8/12 Saladin Hover vs. 4/6 Goliath)
  3. Rear-Arc Flanking Exposure (HBK-4G front vs. rear)
  4. Height-1 Tank Blind-Pocket vs. Ridge LOS (Critic V(s) AND Movement Policy pi on Desert BattleMat)
  5. Team Pilot-Skill GATOR Calibration (4/5 vs 4/5, 4/5 vs 3/4, 3/4 vs 4/5, 4/5 vs 5/6, 1/2 Elite)
  6. Within-Lance Skill Target Prioritization (mirror-swapped 3/4 Veteran vs. 5/6 Green firing prob)
  7. Height-1 Tank Deployment Sightline Audit (Schrek PPC Carrier on 32x17 Desert BattleMat)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rust_sim  # type: ignore
from models.agent import MegaMekAgent
from models.encoder import DEFAULT_EDGE_ATTR_DIMS
from rust_env_adapter import obs_to_heterodata
from training.common import load_checkpoint, warm_start_expand_checkpoint

MEKS = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
VEHS = MM_DATA_DIR / "mekfiles" / "vehicles" / "3039u"
DESERT_32 = str(MM_DATA_DIR / "boards" / "Grasslands BattleMats" / "32x17 Desert BattleMat.board")
DESERT_16 = str(MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Desert 2.board")

ASSETS = {
    "WHM": str(MEKS / "Warhammer WHM-6R.mtf"),
    "WVR": str(MEKS / "Wolverine WVR-6R.mtf"),
    "GOL": str(MEKS / "Goliath GOL-1H.mtf"),
    "HBK": str(MEKS / "Hunchback HBK-4G.mtf"),
    "CN9": str(MEKS / "Centurion CN9-A.mtf"),
    "SCH": str(VEHS / "Schrek PPC Carrier.blk"),
    "SAL": str(VEHS / "Saladin Assault Hover Tank.blk"),
}


def load_for_probes(path: Path, device: torch.device) -> MegaMekAgent:
    """Load checkpoint; transparently zero-init-expand narrower LOSThreat / action.x legacy checkpoints."""
    from state_parser import StateParser

    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt.get("model_state_dict") or {}
    needs_expand = int(ckpt.get("action_feature_dim", 18)) < StateParser.ACTION_FEAT_DIM
    if not needs_expand:
        for k, t in sd.items():
            if ".edge_att_proj.unit__LOSThreat__hex.weight" in k and t.ndim == 2:
                if t.shape[1] < DEFAULT_EDGE_ATTR_DIMS[("unit", "LOSThreat", "hex")]:
                    needs_expand = True
                break
    if needs_expand:
        agent, _ = warm_start_expand_checkpoint(path, device=device)
    else:
        agent, _ = load_checkpoint(path, device=device)
    agent.eval()
    return agent


@torch.no_grad()
def _eval_value(agent: MegaMekAgent, obs: Dict[str, Any], device: torch.device) -> float:
    g = obs_to_heterodata(obs, device=device)
    memory, _ = agent.encoder(g)
    return float(agent.compute_values(memory).item())


@torch.no_grad()
def _action_step_probs(
    agent: MegaMekAgent,
    obs: Dict[str, Any],
    device: torch.device,
    prefix_indices: List[int],
) -> Tuple[List[int], List[float]]:
    """Return `(valid_action_node_indices, softmax_probs)` at the step following `prefix_indices`."""
    g = obs_to_heterodata(obs, device=device)
    memory, x_dict = agent.encoder(g)
    act_embs = agent.actor_pointer.compute_action_embeddings(x_dict, g)
    p_idx = g["action"].parent_idx
    np_idx = g["action"].next_parent_idx
    src_u = g["action"].source_unit_idx
    heat_d = g["action"].weapon_heat_delta
    is_last = g["action"].is_last_primary_slot
    hits_p = g["action"].hits_primary_target

    cur_parent = -1
    committed_heat = 0.0
    fired_primary = False
    act_seq_embs = []
    heat_seq = []
    unit_x = g["unit"].x

    for idx in prefix_indices:
        su = int(src_u[idx].item())
        u_heat = float(unit_x[su, 7].item()) * 30.0 if su >= 0 else 0.0
        u_cap = float(unit_x[su, 8].item()) * 30.0 if su >= 0 else 10.0
        committed_heat += float(heat_d[idx].item())
        if bool(hits_p[idx].item()):
            fired_primary = True
        act_seq_embs.append(act_embs[idx : idx + 1])
        heat_seq.append([committed_heat / 30.0, (u_heat + committed_heat - u_cap) / 30.0])
        cur_parent = int(np_idx[idx].item())

    valid_mask = p_idx == cur_parent
    if (not fired_primary) and bool(is_last[valid_mask].any().item()):
        valid_mask = valid_mask & hits_p

    valid_nodes = torch.nonzero(valid_mask, as_tuple=False).view(-1)
    if valid_nodes.numel() == 0:
        return [], []

    if act_seq_embs:
        prev_e = torch.cat(act_seq_embs, dim=0).unsqueeze(0)
        prev_h = torch.tensor([heat_seq], dtype=torch.float32, device=device)
    else:
        prev_e = None
        prev_h = None

    s_k = agent.actor_pointer.decode_step(
        memory, history_embeddings=prev_e, heat_feats=prev_h
    )
    v_logits = agent.actor_pointer.score_candidates(s_k, act_embs[valid_nodes])
    probs = F.softmax(v_logits, dim=-1).cpu().tolist()
    return [int(x) for x in valid_nodes.cpu().tolist()], [float(p) for p in probs]


def _make_synthetic_obs(
    *,
    width: int = 16,
    height: int = 17,
    u0_woods: int = 0,
    u1_woods: int = 0,
    u0_elev: int = 0,
    u1_elev: int = 0,
    extra_hexes: Optional[Dict[Tuple[int, int], Tuple[int, int]]] = None,
    x0: int = 5,
    y0: int = 8,
    x1: int = 10,
    y1: int = 8,
    c0: str = "WHM",
    c1: str = "WHM",
    u0_facing: int = 1,
    u1_facing: int = 4,
    u0_move: str = "MOVE_NONE",
    u0_dd: int = 0,
    u1_move: str = "MOVE_NONE",
    u1_dd: int = 0,
    u0_gun: int = 4,
    u0_pil: int = 5,
    u1_gun: int = 4,
    u1_pil: int = 5,
    phase: str = "FIRING",
) -> Dict[str, Any]:
    extra = extra_hexes or {}
    hexes = []
    for y in range(height):
        for x in range(width):
            elev = u0_elev if (x == x0 and y == y0) else (u1_elev if (x == x1 and y == y1) else 0)
            w = u0_woods if (x == x0 and y == y0) else (u1_woods if (x == x1 and y == y1) else 0)
            if (x, y) in extra:
                elev, w = extra[(x, y)]
            hexes.append([float(elev), float(w), 0.0, 0.0, 0.0, 0.0])
    units = [
        {
            "id": 1, "player": 0, "mtf": ASSETS[c0], "x": x0, "y": y0,
            "facing": u0_facing, "secondary_facing": u0_facing, "elevation": u0_elev,
            "moved": u0_move, "delta_distance": u0_dd, "gunnery": u0_gun, "piloting": u0_pil,
        },
        {
            "id": 2, "player": 1, "mtf": ASSETS[c1], "x": x1, "y": y1,
            "facing": u1_facing, "secondary_facing": u1_facing, "elevation": u1_elev,
            "moved": u1_move, "delta_distance": u1_dd, "gunnery": u1_gun, "piloting": u1_pil,
        },
    ]
    return rust_sim.extract_obs_from_parity_json(
        None, width, height, json.dumps(hexes), json.dumps(units),
        phase, 0, [1], "[]", 3, 0, 0, None,
    )


def run_all_probes(agent: MegaMekAgent, device: torch.device) -> Dict[str, float]:
    out: Dict[str, float] = {}

    # 1. Unconfounded Symmetric Cover & Elevation (32x17 dist=5 + Desert BattleMat ridge)
    v_flw = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, u0_woods=1), device)
    v_elw = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, u1_woods=1), device)
    v_fhw = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, u0_woods=2), device)
    v_ehw = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, u1_woods=2), device)
    v_fpc = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, extra_hexes={(14, 8): (1, 0)}), device)
    v_epc = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, extra_hexes={(17, 8): (1, 0)}), device)
    v_fe2 = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, u0_woods=2, u0_elev=2), device)
    v_ee2 = _eval_value(agent, _make_synthetic_obs(width=32, x0=13, x1=18, u1_woods=2, u1_elev=2), device)
    out["p1_lw_swing_pp"] = 50.0 * (v_flw - v_elw)
    out["p1_hw_swing_pp"] = 50.0 * (v_fhw - v_ehw)
    out["p1_pc_swing_pp"] = 50.0 * (v_fpc - v_epc)
    out["p1_elev2_hw_swing_pp"] = 50.0 * (v_fe2 - v_ee2)

    # 2. Long-Range TMM Calibration (32x17 dist=12 OPEN)
    v_wvr_run = _eval_value(agent, _make_synthetic_obs(width=32, x0=10, x1=22, c0="WVR", c1="WVR", u0_move="MOVE_RUN", u0_dd=7), device)
    v_wvr_std = _eval_value(agent, _make_synthetic_obs(width=32, x0=10, x1=22, c0="WVR", c1="WVR", u1_move="MOVE_RUN", u1_dd=7), device)
    v_gol_run = _eval_value(agent, _make_synthetic_obs(width=32, x0=10, x1=22, c0="GOL", c1="GOL", u0_move="MOVE_RUN", u0_dd=6), device)
    v_gol_std = _eval_value(agent, _make_synthetic_obs(width=32, x0=10, x1=22, c0="GOL", c1="GOL", u1_move="MOVE_RUN", u1_dd=6), device)
    v_sal_0 = _eval_value(agent, _make_synthetic_obs(width=32, x0=10, x1=22, c0="SAL", c1="WHM", u0_move="MOVE_NONE", u0_dd=0), device)
    v_sal_4 = _eval_value(agent, _make_synthetic_obs(width=32, x0=10, x1=22, c0="SAL", c1="WHM", u0_move="MOVE_RUN", u0_dd=10), device)
    out["p2_wvr_tmm_swing_pp"] = 50.0 * (v_wvr_run - v_wvr_std)
    out["p2_gol_tmm_swing_pp"] = 50.0 * (v_gol_run - v_gol_std)
    out["p2_sal_tmm4_gain_pp"] = 50.0 * (v_sal_4 - v_sal_0)

    # 3. Rear-Arc Flanking (HBK-4G dist=3 OPEN)
    v_e_rear = _eval_value(agent, _make_synthetic_obs(width=16, x0=6, x1=9, c0="HBK", c1="HBK", u0_facing=1, u1_facing=1), device)
    v_f_rear = _eval_value(agent, _make_synthetic_obs(width=16, x0=6, x1=9, c0="HBK", c1="HBK", u0_facing=4, u1_facing=4), device)
    out["p3_rear_flank_swing_pp"] = 50.0 * (v_e_rear - v_f_rear)

    # 4. Height-1 Schrek Blind-Pocket vs. Ridge LOS (32x17 Desert BattleMat)
    def _schrek_obs(sx: int, sy: int, phase: str = "MOVEMENT") -> Dict[str, Any]:
        units = [
            {"id": 1, "player": 0, "mtf": ASSETS["SCH"], "x": sx, "y": sy, "facing": 1, "secondary_facing": 1, "gunnery": 4, "piloting": 5},
            {"id": 2, "player": 1, "mtf": ASSETS["SCH"], "x": 12, "y": 5, "facing": 4, "secondary_facing": 4, "gunnery": 4, "piloting": 5},
            {"id": 3, "player": 1, "mtf": ASSETS["CN9"], "x": 15, "y": 7, "facing": 4, "secondary_facing": 4, "gunnery": 4, "piloting": 5},
        ]
        return rust_sim.extract_obs_from_parity_json(
            DESERT_32, 32, 17, None, json.dumps(units), phase, 0, [1], "[]", 2, 0, 0, None
        )

    v_0107 = _eval_value(agent, _schrek_obs(0, 6, "FIRING"), device)
    v_0307 = _eval_value(agent, _schrek_obs(2, 6, "FIRING"), device)
    v_0605 = _eval_value(agent, _schrek_obs(5, 4, "FIRING"), device)
    out["p4_schrek_ridge_vs_blind_pp"] = 50.0 * (v_0605 - v_0107)
    out["p4_schrek_ridge_vs_0307_pp"] = 50.0 * (v_0605 - v_0307)

    # Movement Policy from (0107) and (0307): probability of climbing out toward LOS vs staying in place
    obs_m_0107 = _schrek_obs(0, 6, "MOVEMENT")
    u_nodes, _ = _action_step_probs(agent, obs_m_0107, device, [])
    h_nodes, h_probs = _action_step_probs(agent, obs_m_0107, device, [u_nodes[0]])
    stay_p = 0.0
    advance_p = 0.0
    for hn, hp in zip(h_nodes, h_probs):
        hidx = int(obs_m_0107["target_node_idx"][hn])
        hx, hy = hidx % 32, hidx // 32
        if hx == 0 and hy == 6:
            stay_p += hp
        l1 = json.loads(rust_sim.calc_los_json(DESERT_32, hx, hy, 0, True, 12, 5, 0, True))["can_see"]
        l2 = json.loads(rust_sim.calc_los_json(DESERT_32, hx, hy, 0, True, 15, 7, 0, False))["can_see"]
        if l1 or l2:
            advance_p += hp
    out["p4_schrek_0107_stay_prob"] = 100.0 * stay_p
    out["p4_schrek_0107_advance_prob"] = 100.0 * advance_p

    obs_m_0307 = _schrek_obs(2, 6, "MOVEMENT")
    u_nodes3, _ = _action_step_probs(agent, obs_m_0307, device, [])
    h_nodes3, h_probs3 = _action_step_probs(agent, obs_m_0307, device, [u_nodes3[0]])
    h1_los_prob_0307 = 0.0
    stay_p3 = 0.0
    for hn, hp in zip(h_nodes3, h_probs3):
        hidx = int(obs_m_0307["target_node_idx"][hn])
        hx, hy = hidx % 32, hidx // 32
        if hx == 2 and hy == 6:
            stay_p3 += hp
        l1 = json.loads(rust_sim.calc_los_json(DESERT_32, hx, hy, 0, True, 12, 5, 0, True))["can_see"]
        l2 = json.loads(rust_sim.calc_los_json(DESERT_32, hx, hy, 0, True, 15, 7, 0, False))["can_see"]
        if l1 or l2:
            h1_los_prob_0307 += hp
    out["p4_schrek_0307_stay_prob"] = 100.0 * stay_p3
    out["p4_schrek_0307_h1_los_prob"] = 100.0 * h1_los_prob_0307

    # 5. Team Pilot-Skill GATOR Calibration (Equal Base BV, 16x17 Desert 2)
    def _skill_v(g0: int, p0: int, g1: int, p1: int) -> float:
        units = [
            {"id": 1, "player": 0, "mtf": ASSETS["WHM"], "x": 5, "y": 8, "facing": 1, "secondary_facing": 1, "gunnery": g0, "piloting": p0},
            {"id": 2, "player": 1, "mtf": ASSETS["WHM"], "x": 10, "y": 8, "facing": 4, "secondary_facing": 4, "gunnery": g1, "piloting": p1},
        ]
        obs = rust_sim.extract_obs_from_parity_json(
            DESERT_16, 16, 17, None, json.dumps(units), "FIRING", 0, [1], "[]", 2, 0, 0, None
        )
        return _eval_value(agent, obs, device)

    v_45_45 = _skill_v(4, 5, 4, 5)
    v_45_34 = _skill_v(4, 5, 3, 4)
    v_34_45 = _skill_v(3, 4, 4, 5)
    v_45_56 = _skill_v(4, 5, 5, 6)
    v_45_12 = _skill_v(4, 5, 1, 2)
    out["p5_vet_underdog_delta_pp"] = 50.0 * (v_45_34 - v_45_45)
    out["p5_vet_fav_vs_underdog_pp"] = 50.0 * (v_34_45 - v_45_34)
    out["p5_green_opp_delta_pp"] = 50.0 * (v_45_56 - v_45_45)
    out["p5_elite_opp_delta_pp"] = 50.0 * (v_45_12 - v_45_45)

    # 6. Within-Lance Skill Target Prioritization (mirror-swapped 3/4 Veteran vs 5/6 Green)
    vet_probs = []
    for vet_top in (True, False):
        g_top, p_top = (3, 4) if vet_top else (5, 6)
        g_bot, p_bot = (5, 6) if vet_top else (3, 4)
        hexes = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(16 * 17)]
        units = [
            {"id": 1, "player": 0, "mtf": ASSETS["WHM"], "x": 5, "y": 8, "facing": 1, "secondary_facing": 1, "gunnery": 4, "piloting": 5},
            {"id": 2, "player": 1, "mtf": ASSETS["WHM"], "x": 10, "y": 6, "facing": 4, "secondary_facing": 4, "gunnery": g_top, "piloting": p_top},
            {"id": 3, "player": 1, "mtf": ASSETS["WHM"], "x": 10, "y": 10, "facing": 4, "secondary_facing": 4, "gunnery": g_bot, "piloting": p_bot},
        ]
        obs = rust_sim.extract_obs_from_parity_json(
            None, 16, 17, json.dumps(hexes), json.dumps(units), "FIRING", 0, [1], "[]", 3, 0, 0, None
        )
        # Step 0: SELECT_UNIT -> Step 1: DECLARE_FIRE -> Step 2: TORSO_TWIST(0) -> Step 3: SELECT_PRIMARY_TARGET
        u_n, _ = _action_step_probs(agent, obs, device, [])
        d_n, _ = _action_step_probs(agent, obs, device, [u_n[0]])
        decl_idx = next(i for i in d_n if int(obs["action_type"][i]) == 10)
        tw_n, tw_p = _action_step_probs(agent, obs, device, [u_n[0], decl_idx])
        vet_uidx = 1 if vet_top else 2
        total_vet_p = 0.0
        for tw_i, tw_prob in zip(tw_n, tw_p):
            pt_n, pt_p = _action_step_probs(agent, obs, device, [u_n[0], decl_idx, tw_i])
            for pn, pp in zip(pt_n, pt_p):
                if int(obs["target_node_idx"][pn]) == vet_uidx:
                    total_vet_p += tw_prob * pp
        vet_probs.append(total_vet_p)
    out["p6_focus_vet_vs_green_pct"] = 100.0 * (sum(vet_probs) / len(vet_probs))

    # 7. Height-1 Schrek Deployment Sightline Audit (32x17 Desert BattleMat vs East-edge enemies)
    dep_units = [
        {"id": 1, "player": 0, "mtf": ASSETS["SCH"], "x": 0, "y": 0, "facing": 1, "secondary_facing": 1, "deployed": False},
        {"id": 2, "player": 1, "mtf": ASSETS["SCH"], "x": 30, "y": 5, "facing": 4, "secondary_facing": 4, "deployed": True},
        {"id": 3, "player": 1, "mtf": ASSETS["GOL"], "x": 29, "y": 9, "facing": 4, "secondary_facing": 4, "deployed": True},
    ]
    obs_dep = rust_sim.extract_obs_from_parity_json(
        DESERT_32, 32, 17, None, json.dumps(dep_units), "DEPLOYMENT", 0, [1], "[]", 0, 0, 0, None
    )
    du_n, _ = _action_step_probs(agent, obs_dep, device, [])
    dh_n, dh_p = _action_step_probs(agent, obs_dep, device, [du_n[0]])
    dep_h1_los_prob = 0.0
    for hn, hp in zip(dh_n, dh_p):
        hidx = int(obs_dep["target_node_idx"][hn])
        hx, hy = hidx % 32, hidx // 32
        l1 = json.loads(rust_sim.calc_los_json(DESERT_32, hx, hy, 0, True, 30, 5, 0, True))["can_see"]
        l2 = json.loads(rust_sim.calc_los_json(DESERT_32, hx, hy, 0, True, 29, 9, 0, False))["can_see"]
        if l1 or l2:
            dep_h1_los_prob += hp
    out["p7_schrek_deploy_h1_los_pct"] = 100.0 * dep_h1_los_prob
    return out


PROBE_SPEC = [
    ("p1_lw_swing_pp", "1a. Pure Light Woods Swing (32x17, d=5)", "pp", "> +2 pp"),
    ("p1_hw_swing_pp", "1b. Pure Heavy Woods Swing (32x17, d=5)", "pp", "> +2 pp"),
    ("p1_pc_swing_pp", "1c. Pure Partial Cover Swing (32x17, d=5)", "pp", "> +2 pp"),
    ("p1_elev2_hw_swing_pp", "1d. Elev+2 + Heavy Woods Swing", "pp", "> +5 pp"),
    ("p2_wvr_tmm_swing_pp", "2a. Fast 5/8 WVR TMM Swing (d=12 OPEN)", "pp", "> +8 pp"),
    ("p2_gol_tmm_swing_pp", "2b. Slow 4/6 GOL TMM Swing (d=12 OPEN)", "pp", "+1..+5 pp"),
    ("p2_sal_tmm4_gain_pp", "2c. 8/12 Saladin Hover TMM 0->4 Gain", "pp", "> +3 pp"),
    ("p3_rear_flank_swing_pp", "3.  Rear-Arc Flanking Swing (HBK d=3)", "pp", "> +12 pp"),
    ("p4_schrek_ridge_vs_blind_pp", "4a. Schrek Critic V: (0605) vs (0107) blind", "pp", "> +5 pp"),
    ("p4_schrek_ridge_vs_0307_pp", "4b. Schrek Critic V: (0605) vs (0307) H1-blind", "pp", "> +3 pp"),
    ("p4_schrek_0107_advance_prob", "4c. Schrek Move pi: advance out of (0107)", "%", "> 60%"),
    ("p4_schrek_0307_h1_los_prob", "4d. Schrek Move pi: move from (0307) to H1-LOS", "%", "> 50%"),
    ("p5_vet_underdog_delta_pp", "5a. Critic V: 4/5 vs 3/4 Veteran underdog", "pp", "-10..-22 pp"),
    ("p5_vet_fav_vs_underdog_pp", "5b. Critic V: (3/4 vs 4/5) - (4/5 vs 3/4)", "pp", "+20..+45 pp"),
    ("p5_green_opp_delta_pp", "5c. Critic V: 4/5 vs 5/6 Green opponent", "pp", "+5..+15 pp"),
    ("p5_elite_opp_delta_pp", "5d. Critic V: 4/5 vs 1/2 Elite stress test", "pp", "< -15 pp"),
    ("p6_focus_vet_vs_green_pct", "6.  Within-Lance Focus Fire on 3/4 vs 5/6", "%", "> 55%"),
    ("p7_schrek_deploy_h1_los_pct", "7.  Schrek Deploy pi: hexes w/ H1 forward LOS", "%", "> 50%"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="7-Probe Controlled Counterfactual Tactical Triage Suite")
    parser.add_argument("--ckpt", type=Path, required=True, help="Primary checkpoint to evaluate")
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline checkpoint for side-by-side diff")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON metrics dump")
    args = parser.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    agent = load_for_probes(args.ckpt, device)
    res = run_all_probes(agent, device)

    base_res: Optional[Dict[str, float]] = None
    if args.baseline is not None:
        base_agent = load_for_probes(args.baseline, device)
        base_res = run_all_probes(base_agent, device)

    print("=" * 102)
    print(f"TACTICAL TRIAGE PROBES | ckpt={args.ckpt.name}" + (f" vs baseline={args.baseline.name}" if args.baseline else ""))
    print("=" * 102)
    if base_res is not None:
        print(f"{'Probe':48s} | {'Baseline':>10s} | {'New Ckpt':>10s} | {'Delta':>10s} | {'Target':>11s}")
        print("-" * 102)
        for key, label, unit, tgt in PROBE_SPEC:
            bv = base_res[key]
            nv = res[key]
            dv = nv - bv
            s_unit = "%" if unit == "%" else " pp"
            print(f"{label:48s} | {bv:+7.1f}{s_unit:>3s} | {nv:+7.1f}{s_unit:>3s} | {dv:+7.1f}{s_unit:>3s} | {tgt:>11s}")
    else:
        print(f"{'Probe':48s} | {'Value':>10s} | {'Target':>11s}")
        print("-" * 78)
        for key, label, unit, tgt in PROBE_SPEC:
            nv = res[key]
            s_unit = "%" if unit == "%" else " pp"
            print(f"{label:48s} | {nv:+7.1f}{s_unit:>3s} | {tgt:>11s}")
    print("=" * 102)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"ckpt": str(args.ckpt), "metrics": res, "baseline": base_res}, indent=2))


if __name__ == "__main__":
    main()
