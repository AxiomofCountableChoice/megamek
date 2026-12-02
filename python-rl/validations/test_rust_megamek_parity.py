"""
4-Layer Parity Verification Suite for MegaMek <-> rust-sim.

Pytest markers:
  - self_replay  (Phase 1.5 gate): MegaMek RLParityOracle queries, DiagnosticCard engine,
                                   and 0-diff MegaMek-vs-MegaMek Princess Golden Trace self-replay.
  - oracle       (Phase 2 L2 gate): rust-sim vs RLParityOracle differential checks.
  - bisimulation (Phase 2 L3 gate): rust-sim replay of Princess Golden Traces & 50k MC stats.
"""

from __future__ import annotations

import pytest

from parity_diagnostics import (
    GOLDEN_TRACES_DIR,
    DiagnosticCard,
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

        return hasattr(rust_sim, "parse_mtf")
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
# Phase 2 Gates (Scaffolded now, activated once rust-sim implements rules)
# ---------------------------------------------------------------------------


@pytest.mark.oracle
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_rust_vs_megamek_oracle_placeholder(oracle: OracleClient):
    """Phase 2 Layer 2 gate: MTF, board, LOS, paths, GATOR, and Physical parity."""
    assert oracle.ping()["ok"] is True


@pytest.mark.bisimulation
@pytest.mark.skipif(not _has_rust_sim_rules(), reason="Phase 2 rust-sim rules not implemented yet")
def test_rust_vs_megamek_golden_trace_bisimulation_placeholder():
    """Phase 2 Layer 3 gate: Golden Trace lockstep replay + 50k MC KS/Chi-Squared."""
    assert GOLDEN_TRACES_DIR.is_dir()
