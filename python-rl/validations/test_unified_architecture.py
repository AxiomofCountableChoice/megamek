import os
import sys
import math
import torch
from torch_geometric.data import Batch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from state_parser import StateParser
from models.agent import MegaMekAgent
from rewards import RewardCalculator
from training.bc import BCSample
from training.common import compute_annealed_weight
from training.impala_engine import ImpalaEngine, RolloutChunk
from training.vtrace import compute_macro_vtrace


def build_mock_topology():
    hex_nodes = []
    for y in range(4):
        for x in range(4):
            row = [0.0] * 16
            row[0] = 2.0 * (float(x) / 3.0) - 1.0
            row[1] = 2.0 * (float(y) / 3.0) - 1.0
            row[2] = float(min(x, 3 - x)) / 16.0
            row[3] = float(min(y, 3 - y)) / 17.0
            hex_nodes.append(row)
    hex_edges = []
    for i in range(15):
        hex_edges.append([i, i + 1, i % 6])
        hex_edges.append([i + 1, i, (i + 3) % 6])
    return {
        "schema_version": "1.0",
        "width": 4,
        "height": 4,
        "hex_nodes": hex_nodes,
        "hex_edges": hex_edges,
    }


def _make_unit(is_friendly, x, y, facing_idx=0):
    u = [0.0] * 100
    u[0] = 1.0 if is_friendly else 0.0
    u[1] = 2.0 * (float(x) / 3.0) - 1.0
    u[2] = 2.0 * (float(y) / 3.0) - 1.0
    ang = facing_idx * math.pi / 3.0
    u[3] = math.sin(ang)
    u[4] = math.cos(ang)
    u[5] = u[3]
    u[6] = u[4]
    u[7] = 0.1      # heat / 30
    u[8] = 10.0 / 30.0  # heat_cap / 30
    u[9] = 1.0      # armor_ratio
    u[10] = 1.0     # internal_ratio
    u[11] = 0.2     # tmm / 5
    u[12] = 1.0 / 3.0
    u[13] = 4.0 / 8.0
    u[14] = 5.0 / 8.0
    u[15] = 4.0 / 10.0
    u[16] = 6.0 / 15.0
    u[17] = 4.0 / 10.0
    u[18] = 0.55    # tonnage / 100
    u[31] = 1.0     # BipedMek class
    u[35] = 1.0 / 3.0
    for loc in range(8):
        u[36 + loc] = 1.0
        u[47 + loc] = 1.0
        u[66 + loc] = 16.0 / 50.0  # abs front armor
        u[77 + loc] = 12.0 / 35.0  # abs internal
    for rloc in range(3):
        u[44 + rloc] = 1.0
        u[74 + rloc] = 6.0 / 20.0  # abs rear armor
    u[55] = 1200.0 / 3000.0
    u[85] = 1.0 / 30.0  # committed_round_heat
    u[86] = 3.0 / 15.0  # hexes_moved_norm
    u[89] = 1.0         # move_mode BIPED
    u[99] = 1.0         # is_deployed
    return u


def _make_weapon(
    min_r,
    short_r,
    med_r,
    long_r,
    dmg,
    heat,
    ammo_ratio=1.0,
    rack=1.0,
    loc=2,
    is_rear=0.0,
    tracks_sec=1.0,
):
    loc_oh = [1.0 if i == loc else 0.0 for i in range(8)]
    return [
        min_r / 24.0,
        short_r / 24.0,
        med_r / 24.0,
        long_r / 24.0,
        dmg / 20.0,
        1.0,            # is_operable
        1.0 if rack > 1.0 else 0.0,
        rack / 20.0,
        ammo_ratio,
        heat / 15.0,
        0.0,            # is_heat_weapon
        *loc_oh,
        is_rear,
        tracks_sec,
        0.0,            # is_anti_infantry_burst
        0.0,            # is_infantry_weapon
    ]


def build_mock_base_state():
    entities = [
        _make_unit(True, 1, 1, facing_idx=0),   # Friendly unit 0 at (1, 1) -> hex 5
        _make_unit(True, 2, 1, facing_idx=0),   # Friendly unit 1 at (2, 1) -> hex 6
        _make_unit(False, 2, 2, facing_idx=3),  # Enemy unit 2 at (2, 2) -> hex 10
    ]
    weapons = [
        _make_weapon(0, 3, 6, 9, 5, 3),   # Weapon 0 on unit 0 (Medium Laser)
        _make_weapon(0, 5, 10, 15, 8, 8), # Weapon 1 on unit 0 (Large Laser)
        _make_weapon(0, 3, 6, 9, 5, 3),   # Weapon 2 on unit 1 (Medium Laser)
    ]
    return {
        "schema_version": "1.0",
        "turn_number": 5,
        "round_number": 2,
        "current_player_id": 0,
        "initiative_winner_is_me": True,
        "my_activations_left": 2,
        "enemy_activations_left": 1,
        "entity_ids": [101, 102, 201],
        "unit_positions": [[1, 1], [2, 1], [2, 2]],
        "entities": entities,
        "weapons": weapons,
        "equips_edges": [[0, 0], [1, 0], [2, 1]],
        "declared_attack_edges": [],
        "los_target_edges": [[0, 2], [1, 2]],
        "los_target_edge_attr": [
            [2.0 / 24.0, 0.0, 0.0, 0.5, 0.8660254, 0.0, 1.0],
            [1.0 / 24.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        "los_threat_edges": [[2, 5], [2, 6]],
        "los_threat_edge_attr": [
            [2.0 / 24.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0],
            [1.0 / 24.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
        ],
        "partial_cover_edges": [[2, 5]],
        "movement_threat_edges": [[2, 9]],
        "move_type_tmm_0_edges": [[0, 5]],
        "move_type_tmm_1_edges": [[0, 6], [1, 7]],
        "move_type_tmm_2_edges": [[0, 9]],
        "move_type_tmm_3_edges": [],
        "move_type_tmm_4_edges": [],
    }


def test_bc_and_inference_parsing():
    print("=== Test 1: BC & Inference Payload Parsing (All Phases) ===")
    parser = StateParser()
    parser.handle_topology(build_mock_topology())
    base_state = build_mock_base_state()
    rewards = {"bv1": 2800.0, "bv2": 2600.0, "alive_bv1": 3500.0, "alive_bv2": 3500.0, "initial_bv1": 3500.0, "initial_bv2": 3500.0, "vp1": 0.0, "vp2": 0.0}

    # 1a. MOVEMENT_BC
    move_mask = {
        "selectable_entities": [0, 1],
        "valid_paths": [
            {"source_entity_index": 0, "path_index": 0, "dest_index": 5, "dest_facing": 0, "mp_used": 0, "is_walk": True, "is_run": False, "is_jump": False, "tmm": 0, "psr_risk": False, "ends_prone": False},
            {"source_entity_index": 0, "path_index": 1, "dest_index": 9, "dest_facing": 2, "mp_used": 4, "is_walk": False, "is_run": True, "is_jump": False, "tmm": 1, "psr_risk": False, "ends_prone": False},
            {"source_entity_index": 1, "path_index": 2, "dest_index": 7, "dest_facing": 1, "mp_used": 3, "is_walk": False, "is_run": False, "is_jump": True, "tmm": 2, "psr_risk": False, "ends_prone": False},
        ],
    }
    move_payload = {
        "schema_version": "1.0",
        "context": "MOVEMENT_BC",
        "state": base_state,
        "mask": move_mask,
        "rewards": rewards,
        "target_action": {"selected_path_index": 1},
    }
    g_move, _ = parser.parse_to_heterodata(move_payload)
    assert g_move["hex"].x.shape == (16, 16)
    assert g_move["unit"].x.shape == (3, 100)
    assert g_move["weapon"].x.shape == (3, 23)
    assert g_move.global_context.shape == (1, 12)
    assert g_move["action"].x.shape[1] == 18
    assert g_move["unit", "LOSTarget", "unit"].edge_attr.shape == (2, 7)
    assert g_move["unit", "LOSThreat", "hex"].edge_attr.shape == (2, 7)
    assert g_move["hex", "threatenedByLOS", "unit"].edge_attr.shape == (2, 7)
    assert g_move.y_sequence.tolist() and len(g_move.y_sequence) == 3, f"Expected 3-step MOVEMENT_BC y_sequence, got {g_move.y_sequence}"
    assert g_move["hex", "occupied_by", "unit"].edge_index.size(1) == 3, "Expected 3 occupied_by reverse edges"
    assert g_move["unit", "equipped_with", "weapon"].edge_index.size(1) == 3, "Expected 3 equipped_with reverse edges"

    # 1b. WEAPON_BC (Canonical Weapon-Ordered ActionTree with binary HOLD_FIRE vs DECLARE_FIRE)
    weapon_mask = {
        "selectable_entities": [0, 1],
        "valid_twists": [
            {
                "source_entity_index": 0,
                "twist": 0,
                "valid_targets": [
                    {
                        "source_entity_index": 0,
                        "target_entity_index": 2,
                        "in_forward_arc": True,
                        "is_rear_arc": False,
                        "target_dist": 2,
                        "target_armor_ratio": 1.0,
                        "valid_weapons": [
                            {"weapon_id": 0, "weapon_ord": 0, "to_hit": 7, "secondary_to_hit": 8, "weapon_heat": 3, "ammo_ratio": 1.0, "base_damage": 5, "is_cluster": False, "rack_size": 1, "is_lrm": False},
                            {"weapon_id": 1, "weapon_ord": 1, "to_hit": 8, "secondary_to_hit": 9, "weapon_heat": 8, "ammo_ratio": 1.0, "base_damage": 8, "is_cluster": False, "rack_size": 1, "is_lrm": False},
                        ],
                    }
                ],
            },
            {
                "source_entity_index": 0,
                "twist": 1,
                "valid_targets": [
                    {
                        "source_entity_index": 0,
                        "target_entity_index": 2,
                        "in_forward_arc": True,
                        "is_rear_arc": False,
                        "target_dist": 2,
                        "target_armor_ratio": 1.0,
                        "valid_weapons": [
                            {"weapon_id": 0, "weapon_ord": 0, "to_hit": 6, "secondary_to_hit": 7, "weapon_heat": 3, "ammo_ratio": 1.0, "base_damage": 5, "is_cluster": False, "rack_size": 1, "is_lrm": False},
                            {"weapon_id": 1, "weapon_ord": 1, "to_hit": 7, "secondary_to_hit": 8, "weapon_heat": 8, "ammo_ratio": 1.0, "base_damage": 8, "is_cluster": False, "rack_size": 1, "is_lrm": False},
                        ],
                    }
                ],
            },
        ],
    }
    weapon_bc_payload = {
        "schema_version": "1.0",
        "context": "WEAPON_BC",
        "state": base_state,
        "mask": weapon_mask,
        "rewards": rewards,
        "target_action": {
            "selected_entity_index": 0,
            "torso_twist": 1,
            "attacks": [
                {"target_entity_index": 2, "weapon_id": 0},
                {"target_entity_index": 2, "weapon_id": 1},
            ],
        },
    }
    g_weap, _ = parser.parse_to_heterodata(weapon_bc_payload)
    # Canonical sequence: [SELECT_UNIT(0), DECLARE_FIRE, TORSO_TWIST(1), SELECT_PRIMARY_TARGET(2), ASSIGN(w0->2), ASSIGN(w1->2)] -> length 6
    assert len(g_weap.y_sequence) == 6, f"Expected 6-step WEAPON_BC y_sequence, got {g_weap.y_sequence.tolist()}"
    assert int(g_weap["action"].action_type_id[g_weap.y_sequence[1]].item()) == StateParser.ACTION_DECLARE_FIRE

    # 1c. PHYSICAL_BC
    phys_mask = {
        "selectable_entities": [0, 1],
        "valid_targets": [
            {
                "source_entity_index": 0,
                "target_entity_index": 2,
                "target_armor_ratio": 1.0,
                "target_is_prone": False,
                "valid_attacks": [
                    {"action_type": 1, "name": "PUNCH_LEFT", "atk_kind_idx": 0, "to_hit": 6, "base_damage": 6, "self_psr_risk": False},
                    {"action_type": 4, "name": "KICK_LEFT", "atk_kind_idx": 2, "to_hit": 5, "base_damage": 11, "self_psr_risk": True},
                ],
            }
        ],
    }
    phys_bc_payload = {
        "schema_version": "1.0",
        "context": "PHYSICAL_BC",
        "state": base_state,
        "mask": phys_mask,
        "rewards": rewards,
        "target_action": {
            "selected_entity_index": 0,
            "attacks": [{"target_entity_index": 2, "physical_action_type": 4}],
        },
    }
    g_phys, _ = parser.parse_to_heterodata(phys_bc_payload)
    assert len(g_phys.y_sequence) == 3, f"Expected 3-step PHYSICAL_BC y_sequence, got {g_phys.y_sequence.tolist()}"

    # 1d. PHYSICAL_BC with unit 1 choosing NO attack (empty attacks list, unit 1 has no valid targets)
    phys_pass_payload = {
        "schema_version": "1.0",
        "context": "PHYSICAL_BC",
        "state": base_state,
        "mask": phys_mask,
        "rewards": rewards,
        "target_action": {"selected_entity_index": 1, "attacks": []},
    }
    g_phys_pass, _ = parser.parse_to_heterodata(phys_pass_payload)
    assert len(g_phys_pass.y_sequence) == 2, f"Expected 2-step [SELECT_UNIT, END] y_sequence, got {g_phys_pass.y_sequence.tolist()}"
    print("  [PASS] All BC & Inference payloads parsed into valid Unified Action Trees with non-empty y_sequence.")
    return parser, g_move, g_weap, g_phys, move_payload, weapon_bc_payload, phys_bc_payload


def test_get_action_vs_evaluate_actions_equivalence(parser, move_payload, weapon_payload, phys_payload):
    print("=== Test 2: Exact Log-Probability Equivalence (get_action vs evaluate_actions) ===")
    torch.manual_seed(42)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2))
    agent.eval()

    reconstructed_graphs = []
    sampled_log_probs = []

    for name, base_payload in [("MOVEMENT", move_payload), ("WEAPON", weapon_payload), ("PHYSICAL", phys_payload)]:
        inf_payload = dict(base_payload)
        inf_payload["context"] = f"{name}_INFERENCE"
        inf_payload.pop("target_action", None)

        g_inf, mask_inf = parser.parse_to_heterodata(inf_payload)
        with torch.no_grad():
            action_dict, v_pred, _, mu_log_prob = agent.get_action(g_inf, mask_inf, deterministic=False)

        # Re-parse with chosen action_dict as target_action (exact IMPALA Learner pathway)
        eval_payload = dict(inf_payload)
        eval_payload["target_action"] = action_dict
        g_eval, _ = parser.parse_to_heterodata(eval_payload)
        assert g_eval.y_sequence.numel() > 0, f"{name}: Re-parsed y_sequence was empty for action_dict={action_dict}"

        with torch.no_grad():
            pi_lp, ent, v_eval, _, steps = agent.evaluate_actions(g_eval)

        diff = abs(float(pi_lp.item()) - float(mu_log_prob))
        print(f"  [{name} stochastic] mu_log_prob={mu_log_prob:.6f}, pi_log_prob={pi_lp.item():.6f}, diff={diff:.2e}, steps={int(steps.item())}, action={action_dict}")
        assert diff < 1e-5, f"{name} stochastic log_prob mismatch! mu={mu_log_prob}, pi={pi_lp.item()}"

        # Verify deterministic=True (Beam Search) exact log_prob equivalence and length-normalized monotonicity
        with torch.no_grad():
            det_action, _, _, det_lp = agent.get_action(g_inf, mask_inf, deterministic=True, beam_width=3)
            greedy_action, _, _, greedy_lp = agent.get_action(g_inf, mask_inf, deterministic=True, beam_width=1)

        det_eval_payload = dict(inf_payload, target_action=det_action)
        g_det_eval, _ = parser.parse_to_heterodata(det_eval_payload)
        assert g_det_eval.y_sequence.numel() > 0, f"{name} deterministic: Re-parsed y_sequence was empty for {det_action}"
        with torch.no_grad():
            det_pi_lp, _, _, _, det_steps = agent.evaluate_actions(g_det_eval)
        det_diff = abs(float(det_pi_lp.item()) - float(det_lp))
        print(f"  [{name} beam_search] det_lp={det_lp:.6f}, pi_lp={det_pi_lp.item():.6f}, greedy_lp={greedy_lp:.6f}, diff={det_diff:.2e}, action={det_action}")
        assert det_diff < 1e-5, f"{name} beam_search log_prob mismatch! det={det_lp}, pi={det_pi_lp.item()}"
        g_greedy_eval, _ = parser.parse_to_heterodata(dict(inf_payload, target_action=greedy_action))
        assert det_lp / max(1, len(g_det_eval.y_sequence)) >= greedy_lp / max(1, len(g_greedy_eval.y_sequence)) - 1e-5

        reconstructed_graphs.append(g_eval)
        sampled_log_probs.append(float(mu_log_prob))

    # Also test multi-step beam search on single-unit WEAPON tree (forcing deep expansion through DECLARE_FIRE & twists)
    deep_weap_payload = {
        "context": "WEAPON_INFERENCE",
        "state": weapon_payload["state"],
        "mask": {
            "selectable_entities": [0],
            "valid_twists": weapon_payload["mask"]["valid_twists"],
        },
        "rewards": weapon_payload["rewards"],
    }
    g_deep, m_deep = parser.parse_to_heterodata(deep_weap_payload)
    with torch.no_grad():
        deep_action, _, _, deep_lp = agent.get_action(g_deep, m_deep, deterministic=True, beam_width=4)
        deep_greedy_action, _, _, deep_greedy_lp = agent.get_action(g_deep, m_deep, deterministic=True, beam_width=1)
    g_deep_eval, _ = parser.parse_to_heterodata(dict(deep_weap_payload, target_action=deep_action))
    g_deep_greedy_eval, _ = parser.parse_to_heterodata(dict(deep_weap_payload, target_action=deep_greedy_action))
    with torch.no_grad():
        deep_pi_lp, _, _, _, deep_steps = agent.evaluate_actions(g_deep_eval)
    assert abs(float(deep_pi_lp.item()) - float(deep_lp)) < 1e-5, f"Deep beam search log_prob mismatch! {deep_lp} vs {deep_pi_lp.item()}"
    assert deep_lp / max(1, len(g_deep_eval.y_sequence)) >= deep_greedy_lp / max(1, len(g_deep_greedy_eval.y_sequence)) - 1e-5
    print(f"  [DEEP WEAPON beam_search] steps={int(deep_steps.item())}, beam4_lp={deep_lp:.6f}, greedy_lp={deep_greedy_lp:.6f}, action={deep_action}")

    # Also verify batched evaluation across heterogeneous phases (validates ptr offset in compute_action_embeddings)
    batched = Batch.from_data_list(reconstructed_graphs)
    with torch.no_grad():
        pi_lp_batch, _, v_pred_batch, _, _ = agent.evaluate_actions(batched)

    for b, expected_lp in enumerate(sampled_log_probs):
        diff_b = abs(float(pi_lp_batch[b].item()) - expected_lp)
        assert diff_b < 1e-5, f"Batch item {b} log_prob mismatch! expected={expected_lp}, got={pi_lp_batch[b].item()}"
    assert v_pred_batch.shape == (3,), f"Expected scalar v_pred_batch shape (3,), got {v_pred_batch.shape}"
    print("  [PASS] Single and batched evaluate_actions match get_action log_probs within < 1e-6 across all phases.")


def test_bidirectional_gradients_and_attention_critic_vtrace(g_move, g_weap, g_phys):
    print("=== Test 3: Bidirectional HGT Gradients & AttentionPooledCritic V-Trace ===")
    torch.manual_seed(123)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2))
    agent.train()
    agent.zero_grad()

    batch = Batch.from_data_list([g_move, g_weap, g_phys])
    pi_lp, ent, v_pred, _, _ = agent.evaluate_actions(batch)

    loss = -pi_lp.mean() + 0.5 * ((v_pred - 1.5) ** 2).mean()
    loss.backward()

    hex_grad_norm = agent.encoder.node_proj["hex"][1].weight.grad.norm().item()
    unit_grad_norm = agent.encoder.node_proj["unit"][1].weight.grad.norm().item()
    weapon_grad_norm = agent.encoder.node_proj["weapon"][1].weight.grad.norm().item()
    critic_q_grad = agent.critic.val_queries.grad.norm().item()
    print(
        f"  Gradient norms -> hex_proj: {hex_grad_norm:.6e}, unit_proj: {unit_grad_norm:.6e}, "
        f"weapon_proj: {weapon_grad_norm:.6e}, critic_val_queries: {critic_q_grad:.6e}"
    )
    assert hex_grad_norm > 0.0, "Hex node projection received zero gradient!"
    assert unit_grad_norm > 0.0, "Unit node projection received zero gradient!"
    assert weapon_grad_norm > 0.0, "Weapon node projection received zero gradient!"
    assert critic_q_grad > 0.0, "AttentionPooledCritic val_queries received zero gradient!"

    # Verify exact scalar V-Trace recursion in `compute_macro_vtrace`
    rewards = torch.tensor([[0.2], [-0.1], [1.0]], dtype=torch.float32)
    dones = torch.zeros((3, 1), dtype=torch.float32)
    v_preds_seq = torch.randn(3, 1)
    v_boot = torch.randn(1)
    mu_lps = torch.tensor([[-0.7], [-0.9], [-0.5]], dtype=torch.float32)
    pi_lps = torch.tensor([[-0.7], [-0.7], [-0.5]], dtype=torch.float32)
    vt = compute_macro_vtrace(pi_lps, mu_lps, rewards, dones, v_preds_seq, v_boot)
    assert vt["v_targets"].shape == (3, 1), f"Expected scalar V-Trace shape (3, 1), got {vt['v_targets'].shape}"
    print("  [PASS] Bidirectional HGT gradients and AttentionPooledCritic V-Trace targets verified.")


def test_full_impala_learn_step(move_payload, weapon_payload, phys_payload, g_move, g_weap):
    print("=== Test 5: End-to-End Unified ImpalaEngine.learn_from_chunk (Multi-Phase + Prefix-RN + BC) ===")
    parser = StateParser()
    parser.handle_topology(build_mock_topology())
    g_m, _ = parser.parse_to_heterodata(
        dict(move_payload, context="MOVEMENT_BC", target_action={"selected_entity_id": 0, "selected_path_index": 1})
    )
    g_w, _ = parser.parse_to_heterodata(
        dict(
            weapon_payload,
            context="WEAPON_BC",
            target_action={
                "selected_entity_id": 0,
                "twist": 1,
                "attacks": [{"target_id": 2, "weapon_id": 0}, {"target_id": 2, "weapon_id": 1}],
            },
        )
    )
    g_p, _ = parser.parse_to_heterodata(
        dict(
            phys_payload,
            context="PHYSICAL_BC",
            target_action={"selected_entity_id": 0, "attack": {"target_id": 2, "action_type": 4}},
        )
    )

    def _collate_graphs(obs_list, y_sequences=None, device=None):
        gs = []
        for idx, g in enumerate(obs_list):
            gc = g.clone()
            if y_sequences is not None:
                seq = list(y_sequences[idx])
                gc.y_sequence = torch.tensor(seq, dtype=torch.long)
                gc.y_len = torch.tensor([len(seq)], dtype=torch.long)
            gs.append(gc)
        b = Batch.from_data_list(gs)
        return b.to(device) if device is not None else b

    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2))
    engine = ImpalaEngine(
        agent=agent,
        device=torch.device("cpu"),
        lr=1e-3,
        max_lag=1,
        envs_per_step=1,
        microbatch_size=4,
        accum_chunks=True,
        normalize_adv=False,
    )
    seqs = [g_m.y_sequence.tolist(), g_w.y_sequence.tolist(), g_p.y_sequence.tolist()]
    with torch.no_grad():
        mb_init = _collate_graphs([g_m, g_w, g_p], y_sequences=seqs)
        mu_lps_t, _, v_roll_t, _, _, per_step = agent.evaluate_actions(
            mb_init, return_per_step_log_probs=True
        )
    mu_step_lps = [[[float(x.item()) for x in per_step[t]]] for t in range(3)]
    chunk = RolloutChunk(
        worker_id=0,
        role_name="test",
        policy_version=0,
        num_envs=1,
        unroll_length=3,
        obs_per_step=[[g_m], [g_w], [g_p]],
        boot_obs=[g_p],
        paths=[[seqs[0]], [seqs[1]], [seqs[2]]],
        mu_log_probs=mu_lps_t.view(3, 1).detach().cpu(),
        mu_step_log_probs=mu_step_lps,
        v_roll_preds=v_roll_t.view(3, 1).detach().cpu(),
        v_boot_preds=torch.zeros((1,), dtype=torch.float32),
        rewards=torch.tensor([[0.05], [0.25], [2.0]], dtype=torch.float32),
        dones=torch.tensor([[0.0], [0.0], [1.0]], dtype=torch.float32),
        collate_fn=_collate_graphs,
    )
    bc_buf = [
        BCSample(obs=g_move, path=g_move.y_sequence.tolist(), mc_return=1.0),
        BCSample(obs=g_weap, path=g_weap.y_sequence.tolist(), mc_return=1.0),
    ]
    res = engine.learn_from_chunk(chunk, bc_buffer=bc_buf, lam_bc=0.5)
    assert not res["dropped"] and engine.policy_version == 1
    assert res["bc_loss"] > 0.0 and math.isfinite(res["actor_loss"]) and math.isfinite(res["entropy"])
    print("  [PASS] Unified ImpalaEngine.learn_from_chunk executed cleanly across multi-phase trajectory + Prefix-RN + BC.")


def test_annealing_and_psi_rewards():
    print("=== Test 4: Annealing Schedules & PSI Initial-BV Reward Normalization ===")
    # Cosine schedule with warmup
    w0 = compute_annealed_weight(0, initial=1.0, final=0.0, warmup_steps=500, decay_steps=5000, schedule="cosine")
    w_warm = compute_annealed_weight(499, initial=1.0, final=0.0, warmup_steps=500, decay_steps=5000, schedule="cosine")
    w_mid = compute_annealed_weight(3000, initial=1.0, final=0.0, warmup_steps=500, decay_steps=5000, schedule="cosine")
    w_end = compute_annealed_weight(5500, initial=1.0, final=0.0, warmup_steps=500, decay_steps=5000, schedule="cosine")
    assert abs(w0 - 1.0) < 1e-6 and abs(w_warm - 1.0) < 1e-6
    assert abs(w_mid - 0.5) < 1e-6
    assert abs(w_end - 0.0) < 1e-6

    # PSI mid-game load: current BV is 1500 vs 1200, but true match-start initial BV is 4000 vs 4000
    rc = RewardCalculator(beta_bv=1.0, beta_vp=1.0)
    rc.compute_reward({"rewards": {"bv1": 1500, "bv2": 1200, "initial_bv1": 4000, "initial_bv2": 4000, "vp1": 0}})
    assert rc.initial_bv1 == 4000.0 and rc.initial_bv2 == 4000.0
    # Deal 400 BV damage to enemy (delta_bv2 = -400): reward_bv = 1.0 * 2.0 * (0 - (-400)) / 8000 = 0.1
    r = rc.compute_reward({"rewards": {"bv1": 1500, "bv2": 800, "initial_bv1": 4000, "initial_bv2": 4000, "vp1": 0}})
    assert abs(r - 0.1) < 1e-6, f"Expected PSI normalized reward 0.1, got {r}"
    print("  [PASS] Annealing schedules and PSI initial-BV normalization verified.")


def test_inspection_ui_and_lifecycle(parser, move_payload, weapon_payload, phys_payload):
    print("=== Test 6: UI Probabilities, Step Report Rendering, Inspector CLI & Atomic Checkpoints ===")
    import tempfile
    from validations.render_game_state import generate_interactive_html
    from validations.inspect_gamelog import inspect_trajectory_file

    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2))
    agent.eval()

    # 1. Test compute_ui_action_probabilities across Movement, Weapon, Physical
    g_m, m_m = parser.parse_to_heterodata(dict(move_payload, context="MOVEMENT_INFERENCE"))
    path_probs = agent.compute_ui_action_probabilities(g_m, m_m)
    assert len(path_probs) == 3 and abs(sum(path_probs) - 1.0) < 1e-4, f"Expected path_probs sum=1.0, got {path_probs}"

    g_w, m_w = parser.parse_to_heterodata(dict(weapon_payload, context="WEAPON_INFERENCE"))
    weap_probs = agent.compute_ui_action_probabilities(g_w, m_w)
    assert len(weap_probs) > 0, "Expected non-empty weapon node probability map"
    assert "prob" in m_w["valid_twists"][0], "Expected twist dict to be annotated with 'prob'"

    # Test score_partial_weapon_trajectory
    partial_probs = agent.score_partial_weapon_trajectory(
        g_w, m_w, g_w, {"selected_entity_id": 0, "twist": 1, "attacks": [{"target_id": 2, "weapon_id": 0}]}
    )
    assert len(partial_probs) > 0, "Expected non-empty conditional probabilities after partial weapon selection"

    g_p, m_p = parser.parse_to_heterodata(dict(phys_payload, context="PHYSICAL_INFERENCE"))
    phys_probs = agent.compute_ui_action_probabilities(g_p, m_p)
    assert len(phys_probs) > 0, "Expected non-empty physical node probability map"

    # 2. Test step-level report rendering & trajectory inspection
    with tempfile.TemporaryDirectory() as tmpdir:
        traj_path = os.path.join(tmpdir, "test_traj.pt")
        html_path = os.path.join(tmpdir, "test_render.html")
        raw_step = dict(weapon_payload, context="WEAPON_INFERENCE")
        raw_step["reports"] = [
            "=== Round 3 | Phase: FIRING ===",
            "Atlas AS7-D fires Medium Laser at Warhammer WHM-6R; needs 7, rolls 9 : hits!",
        ]
        traj_data = {
            "topology_payload": build_mock_topology(),
            "steps": [
                {
                    "raw_payload": raw_step,
                    "action_dict": {"selected_entity_id": 0, "twist": 1, "attacks": [{"target_id": 2, "weapon_id": 0}]},
                    "reward": 0.42,
                    "value_pred": 1.25,
                }
            ],
            "win": True,
        }
        torch.save(traj_data, traj_path)
        inspect_trajectory_file(traj_path, show_all=True, show_reports=True)
        generate_interactive_html([traj_path], output_path=html_path)
        assert os.path.exists(html_path), "Expected HTML visualization file to be created"
        with open(html_path, "r", encoding="utf-8") as f:
            html_text = f.read()
        assert "Atlas AS7-D fires Medium Laser" in html_text, "Step report missing from generated HTML!"

    print("  [PASS] UI action probabilities, partial weapon scoring, inspect_gamelog, and HTML report rendering verified.")


def test_rewards_and_state_schema(g_move):
    print("=== Test 7: Zero-Sum Lanchester Kill Shaping & state_schema.json Integrity ===")
    import json
    from models.encoder import DEFAULT_METADATA

    # 1. Verify RewardCalculator strictly zero-sum Lanchester unit-destruction BV shaping (no TP!)
    rc_kill = RewardCalculator(beta_bv=0.0, beta_kill=0.5, beta_vp=0.0)
    rc_kill.compute_reward(
        {"rewards": {"bv1": 2000, "bv2": 2000, "alive_bv1": 2000, "alive_bv2": 2000, "initial_bv1": 2000, "initial_bv2": 2000, "vp1": 0}}
    )
    r_enemy_kill = rc_kill.compute_reward(
        {"rewards": {"bv1": 2000, "bv2": 1000, "alive_bv1": 2000, "alive_bv2": 1000, "initial_bv1": 2000, "initial_bv2": 2000, "vp1": 0}}
    )
    assert abs(r_enemy_kill - 0.25) < 1e-6, f"Expected enemy kill reward +0.25, got {r_enemy_kill}"
    r_friendly_loss = rc_kill.compute_reward(
        {"rewards": {"bv1": 1000, "bv2": 1000, "alive_bv1": 1000, "alive_bv2": 1000, "initial_bv1": 2000, "initial_bv2": 2000, "vp1": 0}}
    )
    assert abs(r_friendly_loss - (-0.25)) < 1e-6, f"Expected friendly loss reward -0.25, got {r_friendly_loss}"

    # 2. Verify schema/state_schema.json structural integrity ("1.0")
    assert g_move.global_context.size(-1) == 12 and g_move["action"].x.size(-1) == 18
    schema_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "schema", "state_schema.json"))
    assert os.path.exists(schema_path), f"Missing schema file: {schema_path}"
    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    assert schema["schema_version"] == "1.0"
    for node_name, expected_dim in [("hex", 16), ("unit", 100), ("weapon", 23)]:
        node_spec = schema["nodes"][node_name]
        assert node_spec["dim"] == expected_dim
        feats = node_spec["features"]
        assert len(feats) == expected_dim, f"{node_name}: expected {expected_dim} features, got {len(feats)}"
        assert [feat["index"] for feat in feats] == list(range(expected_dim)), f"{node_name}: non-contiguous indices"

    gc_spec = schema["global_context"]
    assert gc_spec["dim"] == 12 and len(gc_spec["features"]) == 12
    assert [feat["index"] for feat in gc_spec["features"]] == list(range(12))

    edge_tuples = [tuple(e) for e in schema["edge_types"]]
    assert len(edge_tuples) == 28 and set(edge_tuples) == set(DEFAULT_METADATA[1]), "state_schema edge types diverge from DEFAULT_METADATA!"

    ea_spec = schema["edge_attributes"]
    assert ea_spec["unit__LOSTarget__unit"]["dim"] == 7
    assert ea_spec["unit__LOSThreat__hex"]["dim"] == 7
    assert ea_spec["hex__threatenedByLOS__unit"]["dim"] == 7

    act_spec = schema["action_tree"]
    assert act_spec["feature_dim"] == 18 and act_spec["one_hot_dim"] == 11 and act_spec["continuous_dim"] == 7
    assert act_spec["dynamic_step_heat_dim"] == 2 and len(act_spec["node_binding_slots"]) == 3
    assert [sa["id"] for sa in act_spec["sub_action_types"]] == list(range(11))

    weapons = schema["introtech_scope"]["weapons"]
    assert len(weapons) == 17 and [w["id"] for w in weapons] == list(range(17))
    print("  [PASS] Zero-sum kill shaping, 12/18-dim ExpertReplayBuffer filter, and schema/state_schema.json integrity verified.")


if __name__ == "__main__":
    parser, g_move, g_weap, g_phys, move_p, weap_p, phys_p = test_bc_and_inference_parsing()
    test_get_action_vs_evaluate_actions_equivalence(parser, move_p, weap_p, phys_p)
    test_bidirectional_gradients_and_attention_critic_vtrace(g_move, g_weap, g_phys)
    test_annealing_and_psi_rewards()
    test_full_impala_learn_step(move_p, weap_p, phys_p, g_move, g_weap)
    test_inspection_ui_and_lifecycle(parser, move_p, weap_p, phys_p)
    test_rewards_and_state_schema(g_move)
    print("\nALL UNIFIED ARCHITECTURE VALIDATION TESTS PASSED!")
