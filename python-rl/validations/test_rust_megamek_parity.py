"""
4-Layer Parity Verification Suite for MegaMek <-> rust-sim.

Pytest markers:
  - self_replay  (Phase 1.5 gate): MegaMek RLParityOracle queries, DiagnosticCard engine,
                                   and 0-diff MegaMek-vs-MegaMek Princess Golden Trace self-replay.
  - oracle       (Phase 2 L2 gate): rust-sim vs RLParityOracle differential checks.
  - bisimulation (Phase 2 L3 gate): rust-sim replay of Princess Golden Traces & 50k MC stats.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

from parity_diagnostics import (
    GOLDEN_TRACES_DIR,
    MM_DATA_DIR,
    REPO_ROOT,
    DiagnosticCard,
    FieldDiff,
    OracleClient,
    build_card_from_replay_report,
    diff_game_states,
    diff_to_hit,
    record_golden_trace,
    replay_golden_trace,
    sample_introtech_assets,
)


def _has_rust_sim_rules() -> bool:
    try:
        import rust_sim  # type: ignore

        return hasattr(rust_sim, "BattleTechEnv") and hasattr(rust_sim, "parse_mtf_json")
    except Exception:
        return False


@pytest.fixture(scope="module")
def oracle():
    with OracleClient() as client:
        yield client


@pytest.fixture(scope="module")
def assets():
    return sample_introtech_assets()


# ---------------------------------------------------------------------------
# Phase 1.5 Gate: MegaMek Oracle, Diagnostic Card & 0-Diff Self-Replay
# ---------------------------------------------------------------------------


@pytest.mark.self_replay
def test_oracle_parse_introtech_mtfs(oracle: OracleClient, assets):
    expected_specs = {
        "hbk_4g": (50.0, 4, 6, 0, 13),
        "cn9_a": (50.0, 4, 6, 0, 10),
        "wvr_6r": (55.0, 5, 8, 5, 12),
        "shd_2h": (55.0, 5, 8, 3, 12),
    }
    for key, (tonnage, walk, run, jump, heat_cap) in expected_specs.items():
        spec = oracle.parse_mtf(assets[key])
        assert spec["is_mek"] is True
        assert spec["is_biped"] is True
        assert spec["is_clan"] is False
        assert spec["weight"] == pytest.approx(tonnage)
        assert spec["walk_mp"] == walk
        assert spec["run_mp"] == run
        assert spec["jump_mp"] == jump
        assert spec["heat_capacity"] == heat_cap
        assert spec["bv"] > 500
        assert len(spec["armor_front"]) == 8
        assert len(spec["armor_rear"]) == 3
        assert len(spec["internal"]) == 8
        assert len(spec["weapons"]) >= 3
        assert len(spec["crits"]) == 8


@pytest.mark.self_replay
def test_oracle_parse_clean_16x17_boards(oracle: OracleClient, assets):
    for key in ("grassland_3", "desert_2"):
        board = oracle.parse_board(assets[key])
        assert board["width"] == 16
        assert board["height"] == 17
        assert len(board["hexes"]) == 16 * 17
        assert board["is_clean_v1"] is True

    # Verify the clean-map filter properly rejects maps containing bridges
    bridge_board = oracle.parse_board(assets["grassland_2_bridge"])
    assert bridge_board["width"] == 16
    assert bridge_board["height"] == 17
    assert bridge_board["is_clean_v1"] is False


@pytest.mark.self_replay
def test_oracle_los_paths_gator_physical_and_atomic_phase(oracle: OracleClient, assets):
    hbk = str(assets["hbk_4g"])
    cn9 = str(assets["cn9_a"])
    wvr = str(assets["wvr_6r"])
    board = assets["grassland_3"]

    # 1. Clear-board LOS + Weapon To-Hit (GATOR breakdown)
    units_ranged = [
        {
            "id": 0,
            "mtf": hbk,
            "player": 0,
            "x": 4,
            "y": 8,
            "facing": 2,
            "moved": "MOVE_WALK",
            "delta_distance": 3,
            "heat": 5,
        },
        {
            "id": 1,
            "mtf": cn9,
            "player": 1,
            "x": 9,
            "y": 8,
            "facing": 5,
            "moved": "MOVE_RUN",
            "delta_distance": 5,
        },
    ]
    los = oracle.calc_los(None, units_ranged, attacker_id=0, target_id=1)
    assert los["can_see"] is True
    assert los["light_woods"] == 0
    assert los["heavy_woods"] == 0

    hbk_spec = oracle.parse_mtf(hbk)
    ac20 = next(w for w in hbk_spec["weapons"] if "AC/20" in w["name"] or "Autocannon/20" in w["name"])
    gator = oracle.calc_weapon_to_hit(None, units_ranged, attacker_id=0, target_id=1, weapon_eq_num=ac20["eq_num"])
    assert gator["distance"] == 5
    assert gator["in_forward_arc"] is True
    assert gator["secondary_penalty"] == 1
    assert gator["to_hit"]["is_impossible"] is False
    # Gunnery 4 + Walk(+1) + Target moved 5 hexes (+2) + Medium range for AC/20 at dist 5 (+2) = 9
    assert gator["to_hit"]["value"] == 9
    assert len(gator["to_hit"]["modifiers"]) >= 3

    # 2. ShortestPathFinder on real 16x17 board with a jumping Mech (Wolverine 5/8/5)
    units_move = [
        {"id": 0, "mtf": wvr, "player": 0, "x": 3, "y": 8, "facing": 2},
        {"id": 1, "mtf": cn9, "player": 1, "x": 12, "y": 8, "facing": 5},
    ]
    paths_res = oracle.calc_paths(board, units_move, mover_id=0)
    assert paths_res["walk_mp"] == 5
    assert paths_res["run_mp"] == 8
    assert paths_res["jump_mp"] == 5
    assert len(paths_res["paths"]) > 20
    assert any(p["is_jumping"] for p in paths_res["paths"])

    # 3. Physical attacks (adjacent units: (6,8) from odd-col (5,8) is direction 1 = NE)
    units_adj = [
        {"id": 0, "mtf": hbk, "player": 0, "x": 5, "y": 8, "facing": 1},
        {"id": 1, "mtf": cn9, "player": 1, "x": 6, "y": 8, "facing": 4},
    ]
    for atk_type in ("punch_left", "kick_left", "push"):
        phys = oracle.calc_physical_to_hit(None, units_adj, attacker_id=0, target_id=1, attack_type=atk_type)
        assert phys["to_hit"]["is_impossible"] is False
        assert 2 <= phys["to_hit"]["value"] <= 12

    # Facing 2 (SE) puts (6,8) in front arc for punch/kick, but NOT directly ahead for push
    units_adj_angled = [
        {"id": 0, "mtf": hbk, "player": 0, "x": 5, "y": 8, "facing": 2},
        {"id": 1, "mtf": cn9, "player": 1, "x": 6, "y": 8, "facing": 5},
    ]
    push_angled = oracle.calc_physical_to_hit(None, units_adj_angled, attacker_id=0, target_id=1, attack_type="push")
    assert push_angled["to_hit"]["is_impossible"] is True

    # 4. Atomic Phase Resolution (FIRING + HEAT) deterministic TapeMMRandom RECORD -> REPLAY
    firing_actions = [
        {"kind": "WEAPON_ATTACK", "entity_id": 0, "target_id": 1, "weapon_id": ac20["eq_num"]},
    ]
    rec_firing = oracle.resolve_atomic_phase(None, units_ranged, "FIRING", actions=firing_actions, seed=1337)
    assert rec_firing["rng_int_consumed"] > 0
    rep_firing = oracle.resolve_atomic_phase(
        None,
        units_ranged,
        "FIRING",
        actions=firing_actions,
        rng_tape=rec_firing["rng_int_tape"],
    )
    assert rep_firing["rng_int_consumed"] == rec_firing["rng_int_consumed"]
    assert diff_game_states(rec_firing["post_state"], rep_firing["post_state"]) == []

    # Heat phase resolution check (heat_buildup=15 vs heat_capacity=13 -> +2 net heat, 7 total)
    units_heat = [
        {"id": 0, "mtf": hbk, "player": 0, "x": 4, "y": 8, "facing": 2, "heat": 5, "heat_buildup": 15},
        {"id": 1, "mtf": cn9, "player": 1, "x": 9, "y": 8, "facing": 5, "heat": 0, "heat_buildup": 0},
    ]
    heat_res = oracle.resolve_atomic_phase(None, units_heat, "HEAT", seed=7)
    u0_post = next(e for e in heat_res["post_state"]["entities"] if e["id"] == 0)
    assert u0_post["heat"] == 7
    assert u0_post["heat_buildup"] == 0


@pytest.mark.self_replay
def test_diagnostic_card_detects_state_and_gator_diffs():
    s1 = {
        "round": 3,
        "phase": "FIRING",
        "entities": [
            {"id": 0, "x": 4, "y": 5, "heat": 8, "armor_front": [9, 26, 20, 20, 16, 16, 20, 20]},
        ],
    }
    s2 = {
        "round": 3,
        "phase": "FIRING",
        "entities": [
            {"id": 0, "x": 4, "y": 5, "heat": 10, "armor_front": [9, 21, 20, 20, 16, 16, 20, 20]},
        ],
    }
    diffs = diff_game_states(s1, s2)
    assert len(diffs) == 2
    assert {d.path for d in diffs} == {"entity[0].heat", "entity[0].armor_front"}

    th1 = {"value": 8, "value_str": "8", "is_impossible": False, "is_auto_fail": False, "modifiers": [{"value": 4, "desc": "base"}]}
    th2 = {"value": 9, "value_str": "9", "is_impossible": False, "is_auto_fail": False, "modifiers": [{"value": 4, "desc": "base"}, {"value": 1, "desc": "woods"}]}
    ok, th_diffs = diff_to_hit(th1, th2)
    assert not ok
    assert len(th_diffs) == 2

    card = DiagnosticCard(
        title="Synthetic Test Card",
        step_index=12,
        round_num=3,
        phase="FIRING",
        kind="ATTACK",
        entity_id=0,
        action_summary="AC/20 -> Entity 1",
        rng_slice=[[6, 4], [6, 3]],
        to_hit_expected=th1,
        to_hit_actual=th2,
        field_diffs=diffs,
    )
    rendered = card.render()
    assert "FIRST-DIVERGENCE DIAGNOSTIC CARD" in rendered
    assert "d6=5, d6=4" in rendered
    assert "entity[0].heat" in rendered


@pytest.mark.self_replay
def test_golden_trace_princess_vs_princess_self_replay_1v1(assets):
    trace_path = GOLDEN_TRACES_DIR / "match_1v1_seed42.json"
    trace = record_golden_trace(
        board_path=assets["grassland_3"],
        p1_mtfs=[assets["hbk_4g"]],
        p2_mtfs=[assets["cn9_a"]],
        out_path=trace_path,
        seed=42,
        max_rounds=5,
        timeout_s=240.0,
    )
    kinds = {ev["kind"] for ev in trace["events"]}
    assert "MOVE" in kinds
    assert "PHASE_END" in kinds
    assert len(trace["rng_int_tape"]) > 10

    report = replay_golden_trace(trace_path)
    if not report.get("passed"):
        card = build_card_from_replay_report(report)
        pytest.fail(card.render() if card else f"Replay failed: {report}")
    assert report["counts_equal"] is True
    assert report["rng_exhausted_exactly"] is True
    assert report["final_state_equal"] is True


@pytest.mark.self_replay
def test_golden_trace_princess_vs_princess_self_replay_2v2(assets):
    trace_path = GOLDEN_TRACES_DIR / "match_2v2_seed101.json"
    trace = record_golden_trace(
        board_path=assets["desert_2"],
        p1_mtfs=[assets["hbk_4g"], assets["wvr_6r"]],
        p2_mtfs=[assets["cn9_a"], assets["shd_2h"]],
        out_path=trace_path,
        seed=101,
        max_rounds=3,
        timeout_s=280.0,
    )
    kinds = {ev["kind"] for ev in trace["events"]}
    assert "MOVE" in kinds
    assert "ATTACK" in kinds
    assert "PHASE_END" in kinds
    assert len(trace["rng_int_tape"]) > 20

    report = replay_golden_trace(trace_path)
    if not report.get("passed"):
        card = build_card_from_replay_report(report)
        pytest.fail(card.render() if card else f"Replay failed: {report}")
    assert report["counts_equal"] is True
    assert report["rng_exhausted_exactly"] is True
    assert report["final_state_equal"] is True


# ---------------------------------------------------------------------------
# Phase 2 Layer 2 Gate: rust-sim vs RLParityOracle Differential Verification
# ---------------------------------------------------------------------------

_LOC_STR_TO_INT = {
    "Head": 0,
    "CenterTorso": 1,
    "RightTorso": 2,
    "LeftTorso": 3,
    "RightArm": 4,
    "LeftArm": 5,
    "RightLeg": 6,
    "LeftLeg": 7,
}

_KIND_TO_MM_NAME = {
    "SmallLaser": "small laser",
    "MediumLaser": "medium laser",
    "LargeLaser": "large laser",
    "Ppc": "ppc",
    "Flamer": "flamer",
    "MachineGun": "machine gun",
    "Ac2": "ac/2",
    "Ac5": "ac/5",
    "Ac10": "ac/10",
    "Ac20": "ac/20",
    "Lrm5": "lrm 5",
    "Lrm10": "lrm 10",
    "Lrm15": "lrm 15",
    "Lrm20": "lrm 20",
    "Srm2": "srm 2",
    "Srm4": "srm 4",
    "Srm6": "srm 6",
}


def _extended_test_boards() -> List[Path]:
    return [
        MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Grassland 3.board",
        MM_DATA_DIR / "boards" / "AGoAC Maps" / "16x17 Desert 2.board",
        MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 1.board",
        MM_DATA_DIR / "boards" / "Deserts" / "16x17 Mines 2.board",
        MM_DATA_DIR / "boards" / "GrassLands" / "16x17 Grasslands Lakes.board",
    ]


def _extended_test_mechs() -> List[Path]:
    base = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
    return [
        base / "Hunchback HBK-4G.mtf",
        base / "Centurion CN9-A.mtf",
        base / "Wolverine WVR-6R.mtf",
        base / "Shadow Hawk SHD-2H.mtf",
        base / "King Crab KGC-0000.mtf",
        base / "Atlas AS7-D.mtf",
        base / "Locust LCT-1V.mtf",
        base / "Firestarter FS9-H.mtf",
        base / "Awesome AWS-8Q.mtf",
        base / "Catapult CPLT-C1.mtf",
        base / "Jenner JR7-D.mtf",
        base / "Warhammer WHM-6R.mtf",
    ]


def _loc_int(v: Any) -> int:
    return v if isinstance(v, int) else _LOC_STR_TO_INT.get(str(v), -1)


def _clamp0(arr: List[int]) -> List[int]:
    return [max(0, int(x)) for x in arr]


def _map_eq_to_rust_widx(mm_weapons: List[Dict[str, Any]], rust_tpl: Dict[str, Any]) -> Dict[int, int]:
    """Map MegaMek equipment numbers to rust-sim weapon indices by (loc, normalized name)."""
    used = set()
    mapping: Dict[int, int] = {}
    for w in mm_weapons:
        loc = int(w["loc"])
        wname = str(w["name"]).lower().replace("autocannon/", "ac/").replace("-", " ")
        rear = bool(w.get("rear_mounted", False))
        found = None
        for ri, rw in enumerate(rust_tpl["weapons"]):
            if ri in used:
                continue
            rname = _KIND_TO_MM_NAME.get(rw["kind"], rw["kind"].lower())
            if (
                _loc_int(rw["loc"]) == loc
                and bool(rw.get("rear_mounted", False)) == rear
                and (rname == wname or rname in wname or wname in rname)
            ):
                found = ri
                break
        if found is None:
            for ri, rw in enumerate(rust_tpl["weapons"]):
                if ri not in used and _loc_int(rw["loc"]) == loc:
                    found = ri
                    break
        if found is not None:
            used.add(found)
            mapping[int(w["eq_num"])] = found
    return mapping


def _chi2_survival_pvalue(chi2_stat: float, df: int) -> float:
    """Exact upper-tail chi-squared p-value Q(df/2, chi2/2) via regularized incomplete gamma."""
    if chi2_stat <= 0.0:
        return 1.0
    a = 0.5 * df
    x = 0.5 * chi2_stat
    if x < a + 1.0:
        # Series representation for P(a, x), then Q = 1 - P
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))
    # Lentz continued fraction for Q(a, x)
    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return max(0.0, min(1.0, q))


def _ks_pvalue(d_stat: float, n_eff: float) -> float:
    """Asymptotic Kolmogorov-Smirnov p-value with Stephens finite-sample correction."""
    lam = (math.sqrt(n_eff) + 0.12 + 0.11 / math.sqrt(n_eff)) * d_stat
    if lam <= 0.0:
        return 1.0
    total = 0.0
    for k in range(1, 100):
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        total += term
        if abs(term) < 1e-12:
            break
    return max(0.0, min(1.0, total))


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_mtf_and_bv_parity(oracle: OracleClient):
    """Layer 2: Verify 0 mismatches on weight, MP, heat, armor, IS, weapons, ammo, and exact BV."""
    import rust_sim  # type: ignore

    # Test all 12 iconic Mechs + 38 more IntroTech Mechs from 3039u (50 total!)
    mtfs = list(_extended_test_mechs())
    extra_dir = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
    seen = {p.resolve() for p in mtfs}
    for cand in sorted(extra_dir.glob("*.mtf")):
        if len(mtfs) >= 50:
            break
        if cand.resolve() in seen:
            continue
        try:
            parsed = json.loads(rust_sim.parse_mtf_json(str(cand)))
            if not parsed.get("is_introtech_v1", False):
                continue
            mtfs.append(cand)
            seen.add(cand.resolve())
        except Exception:
            continue

    checked = 0
    for mtf in mtfs:
        mm = oracle.parse_mtf(mtf)
        if not (
            mm["is_mek"]
            and mm["is_biped"]
            and not mm["is_clan"]
            and mm["tech_level"] == 0
        ):
            continue
        rs = json.loads(rust_sim.parse_mtf_json(str(mtf)))
        assert rs["weight"] == int(mm["weight"]), f"{mtf.name}: weight mismatch"
        assert rs["walk_mp"] == mm["walk_mp"], f"{mtf.name}: walk_mp mismatch"
        assert rs["run_mp"] == mm["run_mp"], f"{mtf.name}: run_mp mismatch"
        assert rs["jump_mp"] == mm["jump_mp"], f"{mtf.name}: jump_mp mismatch"
        assert rs["heat_sinks"] == mm["heat_sinks"], f"{mtf.name}: heat_sinks mismatch"
        assert rs["armor_front"] == mm["armor_front"], f"{mtf.name}: armor_front mismatch"
        assert rs["armor_rear"] == mm["armor_rear"], f"{mtf.name}: armor_rear mismatch"
        assert rs["internal"] == mm["internal"], f"{mtf.name}: internal mismatch"
        assert len(rs["weapons"]) == len(mm["weapons"]), f"{mtf.name}: weapon count mismatch"
        assert len(rs["ammo_bins"]) == len(mm["ammo_bins"]), f"{mtf.name}: ammo bin count mismatch"
        assert rs["initial_bv"] == mm["bv"], f"{mtf.name}: BV mismatch rs={rs['initial_bv']} mm={mm['bv']}"
        checked += 1
    assert checked >= 40


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_board_parser_parity(oracle: OracleClient, assets):
    """Layer 2: Verify 0 mismatches on 5 clean 16x17 boards + bridge rejection."""
    import rust_sim  # type: ignore

    for bp in _extended_test_boards():
        mm = oracle.parse_board(bp)
        rs = json.loads(rust_sim.parse_board_json(str(bp)))
        assert rs["width"] == mm["width"] == 16
        assert rs["height"] == mm["height"] == 17
        assert rs["is_clean_v1"] == mm["is_clean_v1"] is True
        for mh, rh in zip(mm["hexes"], rs["hexes"]):
            assert rh["elev"] == mh["elev"], f"{bp.name} ({mh['x']},{mh['y']}): elev"
            assert rh["woods"] == mh["woods"], f"{bp.name} ({mh['x']},{mh['y']}): woods"
            assert rh["water"] == mh["water"], f"{bp.name} ({mh['x']},{mh['y']}): water"
            assert int(rh["rough"]) == (1 if mh["rough"] > 0 else 0)
            assert int(rh["pavement"]) == (1 if mh["pavement"] > 0 else 0)
            assert int(rh["road"]) == (1 if mh["road"] > 0 else 0)

    # Bridge board must be flagged non-clean by both
    mm_b = oracle.parse_board(assets["grassland_2_bridge"])
    rs_b = json.loads(rust_sim.parse_board_json(str(assets["grassland_2_bridge"])))
    assert mm_b["is_clean_v1"] is False
    assert rs_b["is_clean_v1"] is False


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_los_parity(oracle: OracleClient, assets):
    """Layer 2: 2,000 randomized LOS checks across 5 real 16x17 maps -> 0 mismatches."""
    import rust_sim  # type: ignore

    rng = random.Random(2026)
    boards = _extended_test_boards()
    board_data = {bp: json.loads(rust_sim.parse_board_json(str(bp))) for bp in boards}
    hbk = str(assets["hbk_4g"])

    checked = 0
    for bp in boards:
        bd = board_data[bp]
        for _ in range(400):
            ax, ay = rng.randrange(16), rng.randrange(17)
            tx, ty = rng.randrange(16), rng.randrange(17)
            if (ax, ay) == (tx, ty):
                continue
            a_hex = bd["hexes"][ay * 16 + ax]
            t_hex = bd["hexes"][ty * 16 + tx]
            a_elev = -a_hex["water"] if a_hex["water"] > 0 else 0
            t_elev = -t_hex["water"] if t_hex["water"] > 0 else 0
            a_prone = rng.random() < 0.25
            t_prone = rng.random() < 0.25
            units = [
                {"id": 0, "mtf": hbk, "player": 0, "x": ax, "y": ay, "facing": 0, "elevation": a_elev, "prone": a_prone},
                {"id": 1, "mtf": hbk, "player": 1, "x": tx, "y": ty, "facing": 3, "elevation": t_elev, "prone": t_prone},
            ]
            mm = oracle.calc_los(bp, units, attacker_id=0, target_id=1)
            rs = json.loads(rust_sim.calc_los_json(str(bp), ax, ay, a_elev, a_prone, tx, ty, t_elev, t_prone))
            assert rs["can_see"] == mm["can_see"], f"{bp.name} ({ax},{ay})->({tx},{ty}) can_see mismatch"
            if mm["can_see"]:
                assert rs["light_woods"] == mm["light_woods"]
                assert rs["heavy_woods"] == mm["heavy_woods"]
                assert (rs["target_cover"] != 0) == (mm["target_cover"] != 0)
            checked += 1
    assert checked >= 1950


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_movement_paths_parity(oracle: OracleClient):
    """Layer 2: 100 randomized multi-Mech movement scenarios across 5 real maps -> 0 missing/MP diffs."""
    import rust_sim  # type: ignore

    rng = random.Random(2027)
    boards = _extended_test_boards()
    mechs = _extended_test_mechs()[:6]
    tpls = {m: json.loads(rust_sim.parse_mtf_json(str(m))) for m in mechs}
    board_data = {bp: json.loads(rust_sim.parse_board_json(str(bp))) for bp in boards}

    scenarios = 0
    total_mm_paths = 0
    for bp in boards:
        bd = board_data[bp]
        for _ in range(20):
            mover_mtf = rng.choice(mechs)
            tpl = tpls[mover_mtf]
            sx, sy = rng.randrange(16), rng.randrange(17)
            s_hex = bd["hexes"][sy * 16 + sx]
            s_elev = -s_hex["water"] if s_hex["water"] > 0 else 0
            facing = rng.randrange(6)
            prone = rng.random() < 0.25
            units = [
                {"id": 0, "mtf": str(mover_mtf), "player": 0, "x": sx, "y": sy, "facing": facing, "prone": prone, "elevation": s_elev}
            ]
            enemies, friends = [], []
            occ = {(sx, sy)}
            for uid in range(1, 4):
                ox, oy = rng.randrange(16), rng.randrange(17)
                if (ox, oy) in occ:
                    continue
                occ.add((ox, oy))
                is_enemy = uid <= 2
                o_hex = bd["hexes"][oy * 16 + ox]
                o_elev = -o_hex["water"] if o_hex["water"] > 0 else 0
                units.append({
                    "id": uid, "mtf": str(mechs[0]), "player": 1 if is_enemy else 0,
                    "x": ox, "y": oy, "facing": 0, "elevation": o_elev,
                })
                (enemies if is_enemy else friends).append((ox, oy))

            mm = oracle.calc_paths(bp, units, mover_id=0)
            # Determine torso jump MP for jumping while submerged
            torso_jj = sum(
                1 for loc_idx in (1, 2, 3) for slot in tpl["crits"][loc_idx]
                if slot["kind"] == "JumpJet"
            )
            rs_paths = json.loads(rust_sim.calc_paths_json(
                str(bp), sx, sy, facing, prone,
                mm["walk_mp"], mm["run_mp"], mm["jump_mp"], torso_jj,
                enemies, friends, False
            ))

            mm_map: Dict[Tuple[int, int, int, bool, bool], Dict[str, Any]] = {}
            for p in mm["paths"]:
                if p["move_type"] == "MOVE_ILLEGAL":
                    continue
                ends_prone = prone and not any(
                    st["type"] == "GET_UP" for st in p.get("steps", [])
                )
                key = (p["dest_x"], p["dest_y"], p["final_facing"], bool(p["is_jumping"]), ends_prone)
                if key not in mm_map or p["mp_used"] < mm_map[key]["mp_used"]:
                    mm_map[key] = p

            rs_map: Dict[Tuple[int, int, int, bool, bool], Dict[str, Any]] = {}
            for p in rs_paths:
                key = (p["dest"]["x"], p["dest"]["y"], p["final_facing"], p["mode"] == "Jump", bool(p["ends_prone"]))
                if key not in rs_map or p["mp_used"] < rs_map[key]["mp_used"]:
                    rs_map[key] = p

            for key, mp in mm_map.items():
                assert key in rs_map, f"{bp.name} mover=({sx},{sy},f={facing},p={prone}): missing MM path {key} {mp}"
                rp = rs_map[key]
                assert rp["mp_used"] == mp["mp_used"], (
                    f"{bp.name} key={key}: mp_used rs={rp['mp_used']} mm={mp['mp_used']}"
                )
            # Note: On maps with water, MegaMek's ShortestPathFinder drops valid dry-land RUN paths
            # shadowed by MOVE_ILLEGAL walk-through-water paths; when prone, it also expands GET_UP
            # before turning rather than keeping staying-prone in-place turns. Verify zero other extras!
            for key, rp in rs_map.items():
                if key not in mm_map:
                    is_stay_prone_turn = bool(rp["ends_prone"]) and (rp["dest"]["x"], rp["dest"]["y"]) == (sx, sy)
                    assert rp["mode"] == "Run" or is_stay_prone_turn, (
                        f"{bp.name} unexpected Rust-only path {key}: {rp}"
                    )
            total_mm_paths += len(mm_map)
            scenarios += 1
    assert scenarios == 100
    assert total_mm_paths > 5000


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_weapon_gator_parity(oracle: OracleClient):
    """Layer 2: 2,000+ randomized weapon GATOR checks across 5 maps & 7 Mechs -> 0 mismatches."""
    import rust_sim  # type: ignore

    rng = random.Random(2028)
    boards = _extended_test_boards()
    mechs = _extended_test_mechs()[:7]
    mm_specs = {m: oracle.parse_mtf(m) for m in mechs}
    rs_tpls = {m: json.loads(rust_sim.parse_mtf_json(str(m))) for m in mechs}
    wmaps = {m: _map_eq_to_rust_widx(mm_specs[m]["weapons"], rs_tpls[m]) for m in mechs}
    board_data = {bp: json.loads(rust_sim.parse_board_json(str(bp))) for bp in boards}
    move_modes = ["MOVE_NONE", "MOVE_WALK", "MOVE_RUN", "MOVE_JUMP"]

    checked = 0
    for _ in range(400):
        bp = rng.choice(boards)
        bd = board_data[bp]
        am = rng.choice(mechs)
        tm = rng.choice(mechs)
        ax, ay = rng.randrange(16), rng.randrange(17)
        tx, ty = rng.randrange(16), rng.randrange(17)
        if (ax, ay) == (tx, ty):
            continue
        a_hex = bd["hexes"][ay * 16 + ax]
        t_hex = bd["hexes"][ty * 16 + tx]
        # Skip attacker underwater (RLParityOracle.buildHydratedGame doesn't call setLocationStatus(WET))
        if a_hex["water"] > 0:
            continue
        t_elev = -t_hex["water"] if t_hex["water"] > 0 else 0
        a_prone = rng.random() < 0.2
        t_prone = rng.random() < 0.25
        a_shutdown = rng.random() < 0.08
        t_shutdown = rng.random() < 0.1
        a_move = "MOVE_NONE" if (a_prone or a_shutdown) else rng.choice(move_modes)
        t_move = "MOVE_NONE" if (t_prone or t_shutdown) else rng.choice(move_modes)
        t_dist = 0 if t_move == "MOVE_NONE" else rng.randint(1, 8)
        twist = 0 if (a_prone or a_shutdown) else rng.choice([-1, 0, 1])

        a_unit = {
            "id": 0, "mtf": str(am), "player": 0, "x": ax, "y": ay,
            "facing": rng.randrange(6), "elevation": 0, "prone": a_prone,
            "shutdown": a_shutdown, "heat": rng.choice([0, 4, 8, 13, 17, 24]),
            "moved": a_move, "delta_distance": 0 if a_move == "MOVE_NONE" else rng.randint(1, 5),
            "gunnery": rng.choice([3, 4, 5]), "piloting": 5,
        }
        t_unit = {
            "id": 1, "mtf": str(tm), "player": 1, "x": tx, "y": ty,
            "facing": rng.randrange(6), "elevation": t_elev, "prone": t_prone,
            "shutdown": t_shutdown, "moved": t_move, "delta_distance": t_dist,
            "gunnery": 4, "piloting": 5,
        }
        units = [a_unit, t_unit]
        for mw in mm_specs[am]["weapons"]:
            eq = int(mw["eq_num"])
            ri = wmaps[am][eq]
            mm = oracle.calc_weapon_to_hit(bp, units, 0, 1, eq, torso_twist=twist)
            rs = json.loads(rust_sim.calc_weapon_to_hit_json(str(bp), json.dumps(a_unit), json.dumps(t_unit), ri, twist, False))
            mm_th = mm["to_hit"]
            mm_unshootable = bool(mm_th["is_impossible"] or mm_th["is_auto_fail"])
            rs_unshootable = bool(rs["impossible"] or rs["auto_fail"])
            assert rs_unshootable == mm_unshootable, (
                f"{bp.name} {am.name} w={mw['name']} shootable mismatch: mm={mm_th} rs={rs}"
            )
            if not mm_unshootable:
                assert rs["value"] == mm_th["value"], (
                    f"{bp.name} {am.name} w={mw['name']} TN mismatch: mm={mm_th} rs={rs}"
                )
            checked += 1
    assert checked >= 1500


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_physical_to_hit_parity(oracle: OracleClient):
    """Layer 2: 1,000 randomized physical to-hit checks across 5 maps & 7 Mechs -> 0 mismatches."""
    import rust_sim  # type: ignore

    rng = random.Random(2029)
    boards = _extended_test_boards()
    mechs = _extended_test_mechs()[:7]
    board_data = {bp: json.loads(rust_sim.parse_board_json(str(bp))) for bp in boards}
    # Neighbor offsets for even/odd x
    even_dirs = [(0, -1), (1, -1), (1, 0), (0, 1), (-1, 0), (-1, -1)]
    odd_dirs = [(0, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]
    phys_types = ("punch_left", "punch_right", "kick_left", "kick_right", "push")

    checked = 0
    for _ in range(200):
        bp = rng.choice(boards)
        bd = board_data[bp]
        ax, ay = rng.randint(1, 14), rng.randint(1, 15)
        d = rng.randrange(6)
        dx, dy = (odd_dirs if ax % 2 == 1 else even_dirs)[d]
        tx, ty = ax + dx, ay + dy
        a_hex = bd["hexes"][ay * 16 + ax]
        t_hex = bd["hexes"][ty * 16 + tx]
        a_elev = -a_hex["water"] if a_hex["water"] > 0 else 0
        t_elev = -t_hex["water"] if t_hex["water"] > 0 else 0
        a_prone = rng.random() < 0.15
        t_prone = rng.random() < 0.25
        t_shutdown = rng.random() < 0.12
        a_f = rng.randrange(6)
        sf = a_f if a_prone else (a_f + rng.choice([-1, 0, 1])) % 6
        t_move = "MOVE_NONE" if (t_prone or t_shutdown) else rng.choice(["MOVE_NONE", "MOVE_WALK", "MOVE_RUN", "MOVE_JUMP"])

        a_unit = {
            "id": 0, "mtf": str(rng.choice(mechs)), "player": 0, "x": ax, "y": ay,
            "facing": a_f, "secondary_facing": sf, "elevation": a_elev, "prone": a_prone,
            "shutdown": False,
            "moved": "MOVE_NONE" if a_prone else rng.choice(["MOVE_NONE", "MOVE_WALK", "MOVE_RUN", "MOVE_JUMP"]),
            "delta_distance": rng.randint(0, 6), "gunnery": 4, "piloting": rng.choice([4, 5, 6]),
        }
        t_unit = {
            "id": 1, "mtf": str(rng.choice(mechs)), "player": 1, "x": tx, "y": ty,
            "facing": rng.randrange(6), "elevation": t_elev, "prone": t_prone,
            "shutdown": t_shutdown,
            "moved": t_move,
            "delta_distance": 0 if t_move == "MOVE_NONE" else rng.randint(1, 6), "gunnery": 4, "piloting": 5,
        }
        units = [a_unit, t_unit]
        for atype in phys_types:
            mm = oracle.calc_physical_to_hit(bp, units, 0, 1, atype)
            rs = json.loads(rust_sim.calc_physical_to_hit_json(str(bp), json.dumps(a_unit), json.dumps(t_unit), atype))
            mm_th = mm["to_hit"]
            assert rs["impossible"] == mm_th["is_impossible"], f"{atype} imp mismatch: mm={mm_th} rs={rs}"
            if not mm_th["is_impossible"] and not mm_th["is_auto_fail"]:
                assert rs["value"] == mm_th["value"], f"{atype} TN mismatch: mm={mm_th} rs={rs}"
            checked += 1
    assert checked == 1000


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_oracle_atomic_heat_phase_parity(oracle: OracleClient):
    """Layer 2: 100 randomized atomic HEAT phase lockstep replays under TapeRng -> 0 mismatches."""
    import rust_sim  # type: ignore

    rng = random.Random(2030)
    boards = _extended_test_boards()
    mechs = _extended_test_mechs()[:6]
    board_data = {bp: json.loads(rust_sim.parse_board_json(str(bp))) for bp in boards}

    def _move_heat(mode: str, dist: int, shutdown: bool) -> int:
        if shutdown:
            return 0
        if mode == "MOVE_WALK":
            return 1
        if mode == "MOVE_RUN":
            return 2
        if mode == "MOVE_JUMP":
            return max(3, dist)
        return 0

    checked_lockstep = 0
    for trial in range(100):
        bp = rng.choice(boards)
        bd = board_data[bp]
        m0, m1 = rng.choice(mechs), rng.choice(mechs)
        x0, y0 = rng.randrange(16), rng.randrange(17)
        x1, y1 = (x0 + 3) % 16, (y0 + 3) % 17
        h0 = bd["hexes"][y0 * 16 + x0]
        h1 = bd["hexes"][y1 * 16 + x1]
        sd0, sd1 = rng.random() < 0.2, rng.random() < 0.2
        mv0 = "MOVE_NONE" if sd0 else rng.choice(["MOVE_NONE", "MOVE_WALK", "MOVE_RUN", "MOVE_JUMP"])
        mv1 = "MOVE_NONE" if sd1 else rng.choice(["MOVE_NONE", "MOVE_WALK", "MOVE_RUN"])
        dd0 = 0 if mv0 == "MOVE_NONE" else rng.randint(1, 5)
        dd1 = 0 if mv1 == "MOVE_NONE" else rng.randint(1, 5)
        hb0, hb1 = rng.randint(0, 24), rng.randint(0, 20)

        rs_units = [
            {
                "id": 0, "mtf": str(m0), "player": 0, "x": x0, "y": y0, "facing": rng.randrange(6),
                "elevation": -h0["water"] if h0["water"] > 0 else 0,
                "prone": rng.random() < 0.25, "shutdown": sd0,
                "heat": rng.randint(0, 26), "heat_buildup": hb0,
                "moved": mv0, "delta_distance": dd0, "gunnery": 4, "piloting": 5,
            },
            {
                "id": 1, "mtf": str(m1), "player": 1, "x": x1, "y": y1, "facing": rng.randrange(6),
                "elevation": -h1["water"] if h1["water"] > 0 else 0,
                "prone": rng.random() < 0.25, "shutdown": sd1,
                "heat": rng.randint(0, 20), "heat_buildup": hb1,
                "moved": mv1, "delta_distance": dd1, "gunnery": 4, "piloting": 5,
            },
        ]
        # MegaMek adds movement heat during the Movement phase before HeatResolver runs
        mm_units = [
            dict(rs_units[0], heat_buildup=hb0 + _move_heat(mv0, dd0, sd0)),
            dict(rs_units[1], heat_buildup=hb1 + _move_heat(mv1, dd1, sd1)),
        ]
        mm = oracle.resolve_atomic_phase(bp, mm_units, "HEAT", seed=1000 + trial)
        had_autoeject = any("autoeject" in r.lower() for r in mm.get("reports", []))
        if had_autoeject:
            # Skip TapeRng lockstep when MegaMek's campaign auto-eject minigame injects
            # infantry pilot-ejection rolls into the RNG tape before ammo damage resolution.
            continue
        tape = [(int(m), int(v)) for m, v in mm["rng_int_tape"]]
        rs = json.loads(rust_sim.resolve_heat_json(str(bp), json.dumps(rs_units), tape))
        mm_by_id = {e["id"]: e for e in mm["post_state"]["entities"]}
        # MegaMek's END phase (TWPhasePreparationManager:204) always appends one 2d6
        # determineWind() roll (2 ints) after resolveHeat().
        assert rs["rng_remaining"] == 2, (
            f"trial {trial}: expected 2 trailing determineWind ints, got rng_remaining={rs['rng_remaining']}"
        )
        for ru in rs["units"]:
            mu = mm_by_id.get(ru["id"])
            if mu is None:
                # Destroyed entities are removed by MegaMek END-phase cleanup
                assert ru["destroyed"] is True, f"trial {trial} ent {ru['id']}: missing in MM but alive in Rust"
                continue
            assert ru["destroyed"] is False, f"trial {trial} ent {ru['id']}: destroyed in Rust but alive in MM"
            assert ru["heat"] == mu["heat"], f"trial {trial} ent {ru['id']}: heat rs={ru['heat']} mm={mu['heat']}"
            assert ru["heat_buildup"] == mu["heat_buildup"]
            assert ru["shutdown"] == mu["shutdown"], f"trial {trial} ent {ru['id']}: shutdown mismatch"
            assert ru["prone"] == mu["prone"], f"trial {trial} ent {ru['id']}: prone mismatch"
            assert ru["pilot_hits"] == mu["pilot_hits"], f"trial {trial} ent {ru['id']}: pilot_hits mismatch"
            assert _clamp0(ru["armor_front"]) == _clamp0(mu["armor_front"])
            assert _clamp0(ru["internal"]) == _clamp0(mu["internal"])
        checked_lockstep += 1
    assert checked_lockstep >= 90


# ---------------------------------------------------------------------------
# Phase 2 Layer 3 Gate: Golden Trace Lockstep Bisimulation & 50k MC Stats
# ---------------------------------------------------------------------------


def _hydrate_trace_unit(ent: Dict[str, Any], mtf_by_id: Dict[int, str], has_searchlight: bool) -> Dict[str, Any]:
    return {
        "id": ent["id"],
        "mtf": mtf_by_id[ent["id"]],
        "player": 0 if ent["team"] == 1 else 1,
        "team": ent["team"],
        "x": ent["x"],
        "y": ent["y"],
        "facing": ent["facing"],
        "secondary_facing": ent["secondary_facing"],
        "prone": ent["prone"],
        "shutdown": ent["shutdown"],
        "elevation": ent["elevation"],
        "heat": ent["heat"],
        "heat_buildup": ent["heat_buildup"],
        "moved": ent["moved"],
        "delta_distance": ent["delta_distance"],
        "gunnery": ent["gunnery"],
        "piloting": ent["piloting"],
        "pilot_hits": ent["pilot_hits"],
        "pilot_unconscious": ent["pilot_unconscious"],
        "pilot_dead": ent["pilot_dead"],
        "armor_front": ent["armor_front"],
        "armor_rear": ent["armor_rear"],
        "internal": ent["internal"],
        "crits_hit": ent["crits_hit"],
        "ammo_shots": ent["ammo_shots"],
        "has_searchlight": has_searchlight,
    }


@pytest.mark.bisimulation
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_golden_trace_rust_bisimulation_1v1_and_2v2():
    """
    Layer 3: Replay both recorded Princess-vs-Princess Golden Traces in rust-sim:
      - 100% of Princess MOVE actions legal in rust-sim movement graph
      - 100% of Princess FIRING GATOR & PHYSICAL To-Hit values match MegaMek exactly
      - 100% bit-exact TapeRng lockstep resolution (0 RNG remainder, 0 state diffs) across
        all 8 combat phases of match_2v2_seed101 (287/287 RNG ints) & match_1v1_seed42 R1 (25/25).
    """
    import rust_sim  # type: ignore

    total_moves = 0
    total_gator = 0
    total_phys_th = 0
    total_lockstep_phases = 0
    total_lockstep_rng = 0

    for trace_name in ("match_1v1_seed42.json", "match_2v2_seed101.json"):
        trace_path = GOLDEN_TRACES_DIR / trace_name
        assert trace_path.is_file(), f"Missing Golden Trace: {trace_path}"
        tr = json.loads(trace_path.read_text(encoding="utf-8"))
        board_path = tr["board_path"]
        mtf_by_id = {int(u["id"]): str(u["mtf"]) for u in tr["initial_units"]}
        tpl_by_id = {uid: json.loads(rust_sim.parse_mtf_json(mp)) for uid, mp in mtf_by_id.items()}
        sl_state = {uid: True for uid in mtf_by_id}

        firing_by_round: Dict[int, Dict[str, Any]] = {}
        phys_by_round: Dict[int, Dict[str, Any]] = {}

        for idx, ev in enumerate(tr["events"]):
            kind = ev["kind"]
            if kind == "MOVE":
                eid = int(ev["entity_id"])
                if eid not in mtf_by_id:
                    continue  # Ejected MekWarrior infantry (outside Mech-vs-Mech RL scope)
                pre = {int(e["id"]): e for e in ev["pre_state"]["entities"]}
                u = pre[eid]
                act = ev["action"]
                total_moves += 1
                if act.get("empty"):
                    continue
                enemies = [
                    (e["x"], e["y"])
                    for e in ev["pre_state"]["entities"]
                    if int(e["id"]) != eid and e["team"] != u["team"] and not e["destroyed"] and int(e["id"]) in mtf_by_id
                ]
                friends = [
                    (e["x"], e["y"])
                    for e in ev["pre_state"]["entities"]
                    if int(e["id"]) != eid and e["team"] == u["team"] and not e["destroyed"] and int(e["id"]) in mtf_by_id
                ]
                has_back = any(st["type"] == "BACKWARDS" for st in act.get("steps", []))
                paths = json.loads(rust_sim.calc_paths_json(
                    board_path, u["x"], u["y"], u["facing"], u["prone"],
                    u["walk_mp"], u["run_mp"], u["jump_mp"], u["jump_mp"],
                    enemies, friends, has_back,
                ))
                matches = [
                    p for p in paths
                    if p["dest"]["x"] == act["dest_x"]
                    and p["dest"]["y"] == act["dest_y"]
                    and p["final_facing"] == act["final_facing"]
                    and (p["mode"] == "Jump") == bool(act["is_jumping"])
                    and p["mp_used"] <= act["mp_used"]
                ]
                if not matches:
                    card = DiagnosticCard(
                        title=f"Rust Move Bisimulation Failure ({trace_name})",
                        step_index=idx,
                        round_num=int(ev["round"]),
                        phase="MOVEMENT",
                        kind="MOVE",
                        entity_id=eid,
                        action_summary=f"dest=({act['dest_x']},{act['dest_y']}) f={act['final_facing']} mp={act['mp_used']}",
                    )
                    pytest.fail(card.render())

            elif kind == "ATTACK" and ev["phase"] == "FIRING":
                r, eid = int(ev["round"]), int(ev["entity_id"])
                if eid not in mtf_by_id:
                    continue
                ent_map = {int(e["id"]): e for e in ev["pre_state"]["entities"]}
                u = ent_map[eid]
                wmap = _map_eq_to_rust_widx(u.get("weapons_status", []), tpl_by_id[eid])
                acts = ev["action"] if isinstance(ev["action"], list) else []
                twist = 0
                first_tgt = None
                for a in acts:
                    if a.get("kind") == "TORSO_TWIST" and a.get("facing") is not None:
                        diff = (int(a["facing"]) - int(u["facing"])) % 6
                        twist = 1 if diff == 1 else (-1 if diff == 5 else 0)
                for a in acts:
                    if a.get("kind") != "WEAPON_ATTACK":
                        continue
                    tid = int(a["target_id"])
                    if tid not in mtf_by_id:
                        continue
                    if first_tgt is None:
                        first_tgt = tid
                    is_sec = tid != first_tgt
                    widx = wmap[int(a["weapon_id"])]
                    ah = _hydrate_trace_unit(u, mtf_by_id, sl_state[eid])
                    th = _hydrate_trace_unit(ent_map[tid], mtf_by_id, sl_state[tid])
                    r_th = json.loads(rust_sim.calc_weapon_to_hit_json(board_path, json.dumps(ah), json.dumps(th), widx, twist, is_sec))
                    mm_th = a["to_hit"]
                    if r_th["value"] != mm_th["value"] or r_th["impossible"] != mm_th["is_impossible"]:
                        card = DiagnosticCard(
                            title=f"Rust GATOR Bisimulation Failure ({trace_name})",
                            step_index=idx,
                            round_num=r,
                            phase="FIRING",
                            kind="ATTACK",
                            entity_id=eid,
                            action_summary=f"{a['weapon_name']} -> Entity {tid}",
                            to_hit_expected=mm_th,
                            to_hit_actual=r_th,
                        )
                        pytest.fail(card.render())
                    total_gator += 1
                    firing_by_round.setdefault(r, {"attacks": [], "pre": None, "post": None, "rng": None})
                    if firing_by_round[r]["pre"] is None:
                        firing_by_round[r]["pre"] = ev["pre_state"]
                    aim_loc = int(a.get("aimed_location", -1))
                    aim_mode = str(a.get("aiming_mode", "NONE"))
                    firing_by_round[r]["attacks"].append({
                        "attacker_id": eid,
                        "target_id": tid,
                        "weapon_idx": widx,
                        "torso_twist": twist,
                        "aimed_location": aim_loc if (aim_mode != "NONE" and aim_loc >= 0) else -1,
                    })

            elif kind == "ATTACK" and ev["phase"] == "PHYSICAL":
                r, eid = int(ev["round"]), int(ev["entity_id"])
                if eid not in mtf_by_id:
                    continue
                ent_map = {int(e["id"]): e for e in ev["pre_state"]["entities"]}
                u = ent_map[eid]
                acts = ev["action"] if isinstance(ev["action"], list) else []
                for a in acts:
                    ak, tid = a.get("kind"), int(a.get("target_id", -1))
                    if tid not in mtf_by_id:
                        continue
                    if ak == "PUNCH":
                        atype = "punch_left" if a.get("arm") == 1 else "punch_right"
                    elif ak == "KICK":
                        atype = "kick_left" if a.get("leg") == 1 else "kick_right"
                    elif ak == "PUSH":
                        atype = "push"
                    else:
                        continue
                    ah = _hydrate_trace_unit(u, mtf_by_id, sl_state[eid])
                    th = _hydrate_trace_unit(ent_map[tid], mtf_by_id, sl_state[tid])
                    r_th = json.loads(rust_sim.calc_physical_to_hit_json(board_path, json.dumps(ah), json.dumps(th), atype))
                    mm_th = a["to_hit"]
                    if r_th["value"] != mm_th["value"] or r_th["impossible"] != mm_th["is_impossible"]:
                        card = DiagnosticCard(
                            title=f"Rust Physical To-Hit Failure ({trace_name})",
                            step_index=idx,
                            round_num=r,
                            phase="PHYSICAL",
                            kind="ATTACK",
                            entity_id=eid,
                            action_summary=f"{atype} -> Entity {tid}",
                            to_hit_expected=mm_th,
                            to_hit_actual=r_th,
                        )
                        pytest.fail(card.render())
                    total_phys_th += 1
                    phys_by_round.setdefault(r, {"attacks": [], "pre": None, "post": None, "rng": None})
                    if phys_by_round[r]["pre"] is None:
                        phys_by_round[r]["pre"] = ev["pre_state"]
                    phys_by_round[r]["attacks"].append({"attacker_id": eid, "target_id": tid, "attack_type": atype})

            elif kind == "PHASE_END":
                fp, fr = ev.get("from_phase"), int(ev.get("from_round", -1))
                if fp == "FIRING" and ev.get("to_phase") == "FIRING_REPORT":
                    firing_by_round.setdefault(fr, {"attacks": [], "pre": None, "post": None, "rng": None})
                    firing_by_round[fr]["post"] = ev["post_state"]
                    firing_by_round[fr]["rng"] = ev["rng_slice"]
                elif fp == "PHYSICAL" and ev.get("to_phase") == "PHYSICAL_REPORT":
                    phys_by_round.setdefault(fr, {"attacks": [], "pre": None, "post": None, "rng": None})
                    phys_by_round[fr]["post"] = ev["post_state"]
                    phys_by_round[fr]["rng"] = ev["rng_slice"]

        for r in sorted(set(firing_by_round) | set(phys_by_round)):
            for ph_name, bucket, fn in (
                ("FIRING", firing_by_round.get(r), rust_sim.resolve_firing_atomic_json),
                ("PHYSICAL", phys_by_round.get(r), rust_sim.resolve_physical_atomic_json),
            ):
                if not bucket or not bucket["attacks"] or bucket["rng"] is None:
                    continue
                # Skip phases where MegaMek spawned an ejected MekWarrior infantry entity
                pre_ids = {int(e["id"]) for e in bucket["pre"]["entities"]}
                post_ids = {int(e["id"]) for e in bucket["post"]["entities"]}
                if post_ids - pre_ids:
                    continue
                units_h = [
                    _hydrate_trace_unit(e, mtf_by_id, sl_state[int(e["id"])])
                    for e in bucket["pre"]["entities"]
                    if int(e["id"]) in mtf_by_id
                ]
                tape = [(int(m), int(v)) for m, v in bucket["rng"]]
                res = json.loads(fn(board_path, json.dumps(units_h), json.dumps(bucket["attacks"]), tape))
                for ru in res["units"]:
                    sl_state[int(ru["id"])] = bool(ru["has_searchlight"])
                post_mm = {int(e["id"]): e for e in bucket["post"]["entities"] if int(e["id"]) in mtf_by_id}
                diffs: List[FieldDiff] = []
                if res["rng_remaining"] != 0:
                    diffs.append(FieldDiff("rng_remaining", 0, res["rng_remaining"]))
                for ru in res["units"]:
                    mu = post_mm.get(int(ru["id"]))
                    if not mu:
                        continue
                    for f in ("armor_front", "armor_rear", "internal"):
                        if _clamp0(ru[f]) != _clamp0(mu[f]):
                            diffs.append(FieldDiff(f"entity[{ru['id']}].{f}", _clamp0(mu[f]), _clamp0(ru[f])))
                    check_scalars = ("prone", "pilot_hits", "pilot_unconscious") + (
                        ("heat_buildup",) if ph_name == "FIRING" else ()
                    )
                    for f in check_scalars:
                        if ru[f] != mu[f]:
                            diffs.append(FieldDiff(f"entity[{ru['id']}].{f}", mu[f], ru[f]))
                if diffs:
                    card = DiagnosticCard(
                        title=f"Rust {ph_name} Lockstep Bisimulation Failure ({trace_name})",
                        step_index=r,
                        round_num=r,
                        phase=ph_name,
                        kind="PHASE_END",
                        rng_slice=bucket["rng"],
                        field_diffs=diffs,
                    )
                    pytest.fail(card.render())
                total_lockstep_phases += 1
                total_lockstep_rng += len(tape)

    assert total_moves >= 24
    assert total_gator >= 50
    assert total_phys_th >= 6
    assert total_lockstep_phases >= 9  # 1v1 R1 + all 8 phases of 2v2!
    assert total_lockstep_rng >= 300


@pytest.mark.bisimulation
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_monte_carlo_50k_combat_distribution_parity(assets):
    """
    Layer 3: 50,000-trial parallel Monte Carlo salvo (Wolverine WVR-6R vs Hunchback HBK-4G at dist 5)
    verified via exact Pearson Chi-Squared & Kolmogorov-Smirnov tests (p > 0.01) against the
    exact BattleTech/MegaMek analytical damage & hit-location distributions.
    """
    import rust_sim  # type: ignore

    trials = 50_000
    res = json.loads(
        rust_sim.run_monte_carlo_salvo_json(
            str(assets["wvr_6r"]), str(assets["hbk_4g"]), distance=5, trials=trials, seed=42
        )
    )
    assert res["trials"] == trials

    # Exact analytical distribution for WVR-6R (AC/5, Medium Laser, SRM 6) vs HBK-4G at distance 5:
    # Gunnery 4, stationary vs stationary, clear board:
    #   - AC/5:         dist 5 <= short(6)  -> TN = 4 -> P(hit) = 33/36, dmg = 5
    #   - Medium Laser: dist 5 in med(4..6) -> TN = 6 -> P(hit) = 26/36, dmg = 5
    #   - SRM 6:        dist 5 in med(4..6) -> TN = 6 -> P(hit) = 26/36, cluster 2d6 -> {2,3,4,5,6}*2
    # Note: HBK-4G has 161 armor + 81 IS, so no location can be destroyed by 1 salvo (max 22 dmg),
    # EXCEPT through-armor critical hit on 2d6=2 (CT) hitting ammo? HBK-4G has NO ammo in CT (only in LT)!
    # Wait: HBK-4G AC/20 ammo is in LT (20 armor), max salvo is 22 dmg -> tiny chance of LT crit (~0.0001).
    p_2d6 = {2: 1/36, 3: 2/36, 4: 3/36, 5: 4/36, 6: 5/36, 7: 6/36, 8: 5/36, 9: 4/36, 10: 3/36, 11: 2/36, 12: 1/36}
    srm6_cluster = {2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4, 8: 4, 9: 5, 10: 5, 11: 6, 12: 6}

    dist_ac5 = {0: 3/36, 5: 33/36}
    dist_ml = {0: 10/36, 5: 26/36}
    dist_srm6: Dict[int, float] = {0: 10/36}
    for roll, prob in p_2d6.items():
        dmg = srm6_cluster[roll] * 2
        dist_srm6[dmg] = dist_srm6.get(dmg, 0.0) + (26/36) * prob

    # Exact convolution over all 3 weapons
    expected_pmf: Dict[int, float] = {}
    for d1, p1 in dist_ac5.items():
        for d2, p2 in dist_ml.items():
            for d3, p3 in dist_srm6.items():
                d = d1 + d2 + d3
                expected_pmf[d] = expected_pmf.get(d, 0.0) + p1 * p2 * p3

    obs_hist = {int(k): int(v) for k, v in res["damage_histogram"].items()}
    # Group any ultra-rare ammo-explosion tail (>22 dmg) into highest bin so chi2 expected >= 5
    chi2 = 0.0
    bins_used = 0
    for dmg in sorted(expected_pmf):
        exp_cnt = expected_pmf[dmg] * trials
        obs_cnt = obs_hist.get(dmg, 0)
        if dmg == max(expected_pmf):
            obs_cnt += sum(v for k, v in obs_hist.items() if k > dmg)
        if exp_cnt >= 5.0:
            chi2 += ((obs_cnt - exp_cnt) ** 2) / exp_cnt
            bins_used += 1
    df = bins_used - 1
    p_chi2 = _chi2_survival_pvalue(chi2, df)
    assert p_chi2 > 0.01, f"50k MC Chi-Squared failed: chi2={chi2:.3f}, df={df}, p={p_chi2:.5f}"

    # 1-sample Kolmogorov-Smirnov test on full empirical vs exact analytical CDF
    all_keys = sorted(set(expected_pmf) | set(obs_hist))
    cdf_exp = 0.0
    cdf_obs = 0.0
    ks_d = 0.0
    for k in all_keys:
        cdf_exp += expected_pmf.get(k, 0.0)
        cdf_obs += obs_hist.get(k, 0) / trials
        ks_d = max(ks_d, abs(cdf_obs - cdf_exp))
    p_ks = _ks_pvalue(ks_d, float(trials))
    assert p_ks > 0.01, f"50k MC KS test failed: D={ks_d:.5f}, p={p_ks:.5f}"

    # Verify exact Biped front hit-location proportions (HD, CT, RT, LT, RA, LA, RL, LL)
    expected_loc_shares = [1/36, 7/36, 5/36, 5/36, 5/36, 5/36, 4/36, 4/36]
    loc_means = res["loc_damage_means"]
    total_loc_mean = sum(loc_means)
    for loc_idx, exp_share in enumerate(expected_loc_shares):
        obs_share = loc_means[loc_idx] / total_loc_mean
        assert abs(obs_share - exp_share) < 0.005, (
            f"Loc {loc_idx} share mismatch: obs={obs_share:.5f} vs exp={exp_share:.5f}"
        )


@pytest.mark.bisimulation
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_env_schema_contract_and_replay_export(assets, tmp_path: Path):
    """Layer 3: Verify BattleTechEnv & VecBattleTechEnv match schema/state_schema.json & export HTML replay."""
    import rust_sim  # type: ignore
    from render_game_state import generate_rust_replay_html

    schema = json.loads((REPO_ROOT / "schema" / "state_schema.json").read_text(encoding="utf-8"))
    assert rust_sim.schema_version() == schema["schema_version"]

    expected_edges = {
        f"{src}__{rel}__{dst}" for src, rel, dst in schema["edge_types"]
    }
    assert len(expected_edges) == 28

    env = rust_sim.BattleTechEnv(
        str(assets["grassland_3"]),
        [str(assets["hbk_4g"]), str(assets["wvr_6r"])],
        [str(assets["cn9_a"]), str(assets["shd_2h"])],
        seed=77,
        max_rounds=10,
        record_replay=True,
    )
    obs = env.obs()
    assert obs["hex_x"].shape == (272, schema["nodes"]["hex"]["dim"])
    assert obs["unit_x"].shape == (4, schema["nodes"]["unit"]["dim"])
    assert obs["weapon_x"].shape[1] == schema["nodes"]["weapon"]["dim"]
    assert obs["global_context"].shape == (schema["global_context"]["dim"],)
    assert obs["action_x"].shape[1] == schema["action_tree"]["feature_dim"]
    assert set(obs["edges"].keys()) == expected_edges

    for k in ("hex_x", "unit_x", "weapon_x", "global_context", "action_x"):
        assert np.all(np.isfinite(obs[k])), f"Non-finite value in {k}"

    for _ in range(40):
        path = env.sample_random_path()
        obs, rew, done, info = env.step_action_path(path)
        assert abs(float(rew[0]) + float(rew[1])) < 1e-5, f"Non-zero-sum rewards: {rew}"
        if done:
            break

    # Export and render standalone HTML hex-grid replay viewer
    replay_json = env.export_replay_json()
    replay_data = json.loads(replay_json)
    assert len(replay_data["frames"]) >= 2
    out_html = tmp_path / "test_rust_replay.html"
    generate_rust_replay_html(replay_data, out_html)
    html_text = out_html.read_text(encoding="utf-8")
    assert "<svg" in html_text and "FRAMES" in html_text

    # Verify rayon-vectorized VecBattleTechEnv parallel stepping
    vec = rust_sim.VecBattleTechEnv(
        8,
        [str(assets["grassland_3"]), str(assets["desert_2"])],
        [str(assets["hbk_4g"]), str(assets["cn9_a"]), str(assets["wvr_6r"]), str(assets["shd_2h"])],
        team_size=2,
        seed=99,
        max_rounds=15,
    )
    assert vec.num_envs() == 8
    obs_list = vec.reset_all()
    assert len(obs_list) == 8
    for _ in range(10):
        paths = vec.sample_random_paths()
        obs_list, rews, dones, winners = vec.step_batch(paths)
        assert len(obs_list) == 8
        assert rews.shape == (8, 2)
        assert np.all(np.abs(rews[:, 0] + rews[:, 1]) < 1e-5)


# ---------------------------------------------------------------------------
# Track B Combined-Arms Layer 2 Oracle & Layer 3 Deployment/Combat Parity
# ---------------------------------------------------------------------------


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="rust_sim not compiled")
def test_oracle_combined_arms_all_32_units_bv_weight_and_mp_parity(oracle: OracleClient):
    """Layer 2: Exact BV (Δ=0), weight, and MP parity across all 32 TRO 3025 Combined-Arms units."""
    import rust_sim  # type: ignore
    from training.common import default_training_assets

    _, units = default_training_assets("combined_arms")
    assert len(units) == 32
    for u in units:
        jo = oracle.request({"cmd": "parse_unit", "path": str(Path(u).resolve())})
        assert jo.get("ok"), f"Oracle parse_unit failed for {u}: {jo}"
        ro_wrap = json.loads(rust_sim.parse_unit_json(u))
        kind, ro = next(iter(ro_wrap.items()))
        assert ro["initial_bv"] == jo["bv"], (
            f"BV mismatch on {Path(u).name}: rust={ro['initial_bv']} vs java={jo['bv']}"
        )
        rw = float(ro.get("weight_tons", ro.get("weight")))
        jw = float(jo["weight"])
        assert abs(rw - jw) < 1e-4, f"Weight mismatch on {Path(u).name}: rust={rw} vs java={jw}"
        if kind == "Vehicle":
            assert ro["cruise_mp"] == jo["eff_walk_mp"], f"Cruise MP mismatch on {Path(u).name}"
            assert ro["flank_mp"] == jo["eff_run_mp"], f"Flank MP mismatch on {Path(u).name}"
        else:
            assert ro["walk_mp"] == jo["eff_walk_mp"], f"Walk MP mismatch on {Path(u).name}"
            assert ro["jump_mp"] == jo["eff_jump_mp"], f"Jump MP mismatch on {Path(u).name}"


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="rust_sim not compiled")
def test_oracle_combined_arms_combat_and_deployment_parity(oracle: OracleClient, assets):
    """Layer 2: Exact Tank stabilizer/turret-lock/sensor & Infantry GATOR + Deployment parity."""
    import rust_sim  # type: ignore
    from training.common import default_training_assets

    _, units = default_training_assets("combined_arms")
    by_sub = lambda s: next(u for u in units if s in u)
    bpath = str(assets["grassland_3"])

    # 1. Tank moving + stabilizer hit (doubles attacker movement mod) + sensor hit (+1) vs Tank & Infantry
    manticore = by_sub("Manticore")
    infantry = by_sub("Foot Platoon (Rifle)")
    jump_srm = by_sub("Jump Platoon (SRM)")
    hetzer = by_sub("Hetzer")
    goliath = by_sub("Goliath")

    manticore_spec = oracle.request({"cmd": "parse_unit", "path": str(Path(manticore).resolve())})
    manticore_eqs = [w["eq_num"] for w in manticore_spec["weapons"]]

    for moved_str, stab_hit in [("MOVE_NONE", True), ("MOVE_WALK", True), ("MOVE_RUN", True)]:
        req_units = [
            {
                "id": 0, "mtf": manticore, "player": 0, "x": 5, "y": 9, "facing": 1,
                "moved": moved_str, "delta_distance": 3 if moved_str != "MOVE_NONE" else 0,
                "tank_sensor_hits": 1,
                "tank_stabilizer_hit": [False, False, False, False, False, stab_hit, False, False],
            },
            {"id": 1, "mtf": hetzer, "player": 1, "x": 9, "y": 7, "facing": 4},
            {"id": 2, "mtf": infantry, "player": 1, "x": 8, "y": 9, "facing": 0},
        ]
        for tid in (1, 2):
            t_unit = req_units[tid]
            for widx, eq_num in enumerate(manticore_eqs):
                jo = oracle.request({
                    "cmd": "calc_weapon_to_hit",
                    "board_path": bpath,
                    "units": req_units,
                    "attacker_id": 0,
                    "target_id": tid,
                    "weapon_eq_num": eq_num,
                    "torso_twist": 0,
                })
                ro = json.loads(rust_sim.calc_weapon_to_hit_json(
                    bpath, json.dumps(req_units[0]), json.dumps(t_unit), widx, 0, False
                ))
                mm_th = jo["to_hit"]
                mm_unshoot = bool(mm_th["is_impossible"] or mm_th["is_auto_fail"])
                rs_unshoot = bool(ro["impossible"] or ro["auto_fail"])
                assert mm_unshoot == rs_unshoot, f"Moved={moved_str} w={widx} t={tid}: {mm_th} vs {ro}"
                if not mm_unshoot:
                    assert mm_th["value"] == ro["value"], (
                        f"Tank GATOR mismatch moved={moved_str} w={widx} t={tid}: java={mm_th['value']} vs rust={ro['value']}"
                    )

    # 2. Infantry 360-degree firing & range mods (Foot Rifle & Jump SRM vs Goliath)
    inf_spec = oracle.request({"cmd": "parse_unit", "path": str(Path(infantry).resolve())})
    jsrm_spec = oracle.request({"cmd": "parse_unit", "path": str(Path(jump_srm).resolve())})
    inf_units = [
        {"id": 0, "mtf": infantry, "player": 0, "x": 6, "y": 9, "facing": 0},
        {"id": 1, "mtf": jump_srm, "player": 0, "x": 7, "y": 9, "facing": 0},
        {"id": 2, "mtf": goliath, "player": 1, "x": 8, "y": 9, "facing": 4},
    ]
    for aid, spec in [(0, inf_spec), (1, jsrm_spec)]:
        eq_num = spec["weapons"][0]["eq_num"]
        jo = oracle.request({
            "cmd": "calc_weapon_to_hit",
            "board_path": bpath,
            "units": inf_units,
            "attacker_id": aid,
            "target_id": 2,
            "weapon_eq_num": eq_num,
            "torso_twist": 0,
        })
        ro = json.loads(rust_sim.calc_weapon_to_hit_json(
            bpath, json.dumps(inf_units[aid]), json.dumps(inf_units[2]), 0, 0, False
        ))
        mm_th = jo["to_hit"]
        mm_unshoot = bool(mm_th["is_impossible"] or mm_th["is_auto_fail"])
        rs_unshoot = bool(ro["impossible"] or ro["auto_fail"])
        assert mm_unshoot == rs_unshoot
        if not mm_unshoot:
            assert mm_th["value"] == ro["value"], f"Infantry GATOR mismatch aid={aid}: {mm_th} vs {ro}"

    # 3. Exact Java vs Rust Deployment edge-zone placement parity (Goliath, Hetzer, Foot Rifle on START_W)
    for upath, cls_str, mm_str in [
        (goliath, "QuadMek", "Quad"),
        (hetzer, "Vehicle", "Wheeled"),
        (infantry, "Infantry", "INF_LEG"),
    ]:
        jdep = oracle.request({
            "cmd": "calc_deployment",
            "board_path": bpath,
            "unit_id": 0,
            "units": [
                {"id": 0, "mtf": upath, "player": 0, "deployed": False, "facing": 0},
                {"id": 1, "mtf": str(assets["hbk_4g"]), "player": 0, "deployed": True, "x": 1, "y": 8, "facing": 1},
                {"id": 2, "mtf": str(assets["cn9_a"]), "player": 1, "deployed": True, "x": 14, "y": 8, "facing": 4},
            ],
        })
        rdep = json.loads(rust_sim.calc_deployment_json(
            bpath, cls_str, mm_str, 0, [(1, 8, "BipedMek")], [(14, 8)]
        ))
        j_set = {(o["dest_x"], o["dest_y"], o["final_facing"]) for o in jdep["options"]}
        r_set = {(o["dest"]["x"], o["dest"]["y"], o["final_facing"]) for o in rdep}
        assert j_set == r_set, f"Deployment set diff for {cls_str}/{mm_str}: only_j={j_set-r_set} only_r={r_set-j_set}"
        assert len(r_set) > 10


@pytest.mark.bisimulation
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="rust_sim not compiled")
def test_combined_arms_vec_env_deployment_and_zero_sum():
    """Layer 3: Verify VecBattleTechEnv Combined-Arms 2..6v2..6 with Deployment & Princess bot."""
    import rust_sim  # type: ignore
    from training.common import default_training_assets

    boards, units = default_training_assets("combined_arms")
    vec = rust_sim.VecBattleTechEnv(
        8,
        boards,
        units,
        team_size=4,
        team_sizes=[2, 3, 4, 5, 6],
        seed=123,
        max_rounds=20,
        use_deployment=True,
        force_mix="combined_arms",
    )
    vec.set_bot_profile("princess_varied")
    obs_list = vec.reset_all()
    assert len(obs_list) == 8
    # Every env starts in Phase::Deployment (global_context[2] == 0.0)
    for ob in obs_list:
        assert abs(float(ob["global_context"][2]) - 0.0) < 1e-6
        assert ob["unit_x"].shape[1] == 100
        assert ob["weapon_x"].shape[1] == 23

    # Step 60 bot turns — verify clean transition Deployment -> Movement -> Firing and strict zero-sum rewards
    seen_phases = set()
    for _ in range(60):
        paths = vec.bot_action_paths(0.0)
        obs_list, rews, dones, winners = vec.step_batch(paths)
        assert rews.shape == (8, 2)
        assert np.all(np.isfinite(rews))
        assert np.all(np.abs(rews[:, 0] + rews[:, 1]) < 1e-5)
        for ob in obs_list:
            seen_phases.add(int(round(float(ob["global_context"][2]) * 3.0)))
    assert 0 in seen_phases or 1 in seen_phases, f"Expected Deployment/Movement transitions, got {seen_phases}"
    assert 1 in seen_phases and 2 in seen_phases, f"Expected Movement & Firing phases, got {seen_phases}"

