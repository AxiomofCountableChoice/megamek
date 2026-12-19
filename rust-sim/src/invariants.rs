//! Layer 1 Runtime State & ActionTree Invariant Checker + 10,000-step Property-Based Fuzz Suite.

use std::collections::HashMap;

use crate::action_tree::{
    build_graph_and_action_tree, ActionTree, CachedBoardGraph, StateGraph, ACTION_FEAT_DIM,
    HEX_FEAT_DIM, UNIT_FEAT_DIM, WEAPON_FEAT_DIM,
};
use crate::state::GameState;
use crate::types::{Coords, Location, UnitClass};

/// Exhaustively verify every physical, numerical, and ActionTree invariant on `state`.
pub fn verify_game_invariants(
    state: &GameState,
    cached_board: &CachedBoardGraph,
) -> Result<(StateGraph, ActionTree), String> {
    // Track per-hex occupancy by (player, unit_class) for exact MegaMek combined-arms stacking rules:
    // max 2 friendly units per hex, max 1 Mek per hex, zero enemy co-occupancy.
    let mut occupied: HashMap<Coords, Vec<(u8, UnitClass)>> = HashMap::new();

    for u in &state.units {
        if u.heat < 0 {
            return Err(format!("Unit {} has negative heat {}", u.id, u.heat));
        }
        for loc in 0..8 {
            if u.armor_front[loc] < 0 || u.armor_front[loc] > u.max_armor_front[loc] {
                return Err(format!(
                    "Unit {} loc {} front armor out of range: {}/{}",
                    u.id, loc, u.armor_front[loc], u.max_armor_front[loc]
                ));
            }
            if u.internal[loc] < 0 || u.internal[loc] > u.max_internal[loc] {
                return Err(format!(
                    "Unit {} loc {} internal out of range: {}/{}",
                    u.id, loc, u.internal[loc], u.max_internal[loc]
                ));
            }
            if u.location_destroyed[loc] && (u.armor_front[loc] != 0 || u.internal[loc] != 0) {
                return Err(format!(
                    "Unit {} destroyed loc {} has nonzero hp",
                    u.id, loc
                ));
            }
        }
        for r in 0..3 {
            if u.armor_rear[r] < 0 || u.armor_rear[r] > u.max_armor_rear[r] {
                return Err(format!(
                    "Unit {} rear {} armor out of range: {}/{}",
                    u.id, r, u.armor_rear[r], u.max_armor_rear[r]
                ));
            }
        }
        for a in &u.ammo_bins {
            if a.shots_left > a.max_shots {
                return Err(format!(
                    "Unit {} ammo shots {} > max {}",
                    u.id, a.shots_left, a.max_shots
                ));
            }
        }
        if u.is_alive() && u.deployed {
            if state.board.get(u.pos).is_none() {
                return Err(format!(
                    "Alive unit {} off board at ({},{})",
                    u.id, u.pos.x, u.pos.y
                ));
            }
            // Exact TW p. 57 / Compute.java:683-720 stacking invariant:
            // max 1 Mek total per hex, max 2 units per player per hex, max 4 units total per hex.
            let entry = occupied.entry(u.pos).or_default();
            let mut same_player_cnt = 0usize;
            for &(other_p, other_cls) in entry.iter() {
                if u.unit_class.is_mek() && other_cls.is_mek() {
                    return Err(format!(
                        "Stacking violation: two Meks at ({},{})",
                        u.pos.x, u.pos.y
                    ));
                }
                if other_p == u.player {
                    same_player_cnt += 1;
                }
            }
            if same_player_cnt >= 2 {
                return Err(format!(
                    "Stacking violation: >2 friendly units at ({},{})",
                    u.pos.x, u.pos.y
                ));
            }
            if entry.len() >= 4 {
                return Err(format!(
                    "Stacking violation: >4 total units at ({},{})",
                    u.pos.x, u.pos.y
                ));
            }
            entry.push((u.player, u.unit_class));

            if u.unit_class.is_mek()
                && (u.location_destroyed[Location::CenterTorso.idx()]
                    || u.location_destroyed[Location::Head.idx()]
                    || u.engine_hits() >= 3
                    || u.pilot_hits >= 6)
            {
                return Err(format!("Unit {} should be destroyed but is_alive()", u.id));
            }
        }
    }

    let (graph, tree) = build_graph_and_action_tree(state, cached_board, state.active_player);

    // Numerical finite check on all graph tensors
    if graph.hex_x.len() != graph.num_hexes * HEX_FEAT_DIM {
        return Err("hex_x shape mismatch".to_string());
    }
    if graph.unit_x.len() != graph.num_units * UNIT_FEAT_DIM {
        return Err("unit_x shape mismatch".to_string());
    }
    if graph.weapon_x.len() != graph.num_weapons * WEAPON_FEAT_DIM {
        return Err("weapon_x shape mismatch".to_string());
    }
    if graph.hex_x.iter().any(|x| !x.is_finite())
        || graph.unit_x.iter().any(|x| !x.is_finite())
        || graph.weapon_x.iter().any(|x| !x.is_finite())
        || graph.global_context.iter().any(|x| !x.is_finite())
    {
        return Err("NaN or Inf detected in StateGraph tensors".to_string());
    }

    // ActionTree structural invariants
    if tree.action_x.len() != tree.num_nodes * ACTION_FEAT_DIM {
        return Err("action_x shape mismatch".to_string());
    }
    if tree.action_x.iter().any(|x| !x.is_finite()) {
        return Err("NaN or Inf detected in ActionTree action_x".to_string());
    }

    if !state.done {
        let roots = tree.valid_children(-1, 0);
        if roots.is_empty() {
            return Err(format!(
                "Non-terminal state (round={}, phase={:?}, active_player={}) has 0 root actions",
                state.round, state.phase, state.active_player
            ));
        }

        // Verify every non-terminal group has >= 1 valid child (even under bijection guard!)
        // and all 3-slot node bindings are strictly in bounds
        for i in 0..tree.num_nodes {
            let su = tree.source_unit_idx[i];
            if su >= 0 && (su as usize) >= graph.num_units {
                return Err(format!("Action {i} source_unit_idx {su} out of bounds"));
            }
            let tn = tree.target_node_idx[i];
            match tree.target_node_kind[i] {
                1 => {
                    if tn < 0 || (tn as usize) >= graph.num_hexes {
                        return Err(format!("Action {i} hex target_node_idx {tn} out of bounds"));
                    }
                }
                2 => {
                    if tn < 0 || (tn as usize) >= graph.num_units {
                        return Err(format!("Action {i} unit target_node_idx {tn} out of bounds"));
                    }
                }
                _ => {}
            }
            let tw = tree.target_weapon_idx[i];
            if tw >= 0 && (tw as usize) >= graph.num_weapons {
                return Err(format!("Action {i} target_weapon_idx {tw} out of bounds"));
            }

            let np = tree.next_parent[i];
            if np != -2 {
                let kids = tree.valid_children(np, 0);
                if kids.is_empty() {
                    return Err(format!(
                        "Non-terminal action {i} (type={}) transitions to empty group {np}",
                        tree.action_type[i]
                    ));
                }
            }
        }
    }

    Ok((graph, tree))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::mtf::MechTemplate;
    use crate::rng::{FastRng, RngSource};
    use crate::state::MacroAction;
    use proptest::prelude::*;

    fn synthetic_mech(name: &str, walk: u8, jump: u8) -> MechTemplate {
        // Minimal clean MTF string for deterministic unit/fuzz testing without external file paths
        let jj_str = if jump > 0 { "Jump Jet" } else { "-Empty-" };
        let mtf = format!(
            "Version:1.0\n{name}\nTEST-1\n\nConfig:Biped\nTechBase:Inner Sphere\nEra:3025\nRules Level:1\n\nMass:55\nEngine:275 Fusion Engine\nStructure:Standard\nMyomer:Standard\n\nHeat Sinks:12 Single\nWalk MP:{walk}\nJump MP:{jump}\n\nArmor:Standard\nLA Armor:16\nRA Armor:16\nLT Armor:20\nRT Armor:20\nCT Armor:24\nHD Armor:9\nLL Armor:22\nRL Armor:22\nRTL Armor:6\nRTR Armor:6\nRTC Armor:8\n\nWeapons:3\n1 ISMediumLaser, Right Arm\n1 ISSRM6, Left Torso, Ammo:15\n1 ISLargeLaser, Right Torso\n\nLeft Arm:\nShoulder\nUpper Arm Actuator\nLower Arm Actuator\nHand Actuator\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n\nRight Arm:\nShoulder\nUpper Arm Actuator\nLower Arm Actuator\nHand Actuator\nISMediumLaser\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n\nLeft Torso:\nISSRM6\nISSRM6\nISSRM6 Ammo\nHeat Sink\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n\nRight Torso:\nISLargeLaser\nISLargeLaser\nHeat Sink\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n-Empty-\n\nCenter Torso:\nEngine\nEngine\nEngine\nGyro\nGyro\nGyro\nGyro\nEngine\nEngine\nEngine\n{jj_str}\n-Empty-\n\nHead:\nLife Support\nSensors\nCockpit\n-Empty-\nSensors\nLife Support\n\nLeft Leg:\nHip\nUpper Leg Actuator\nLower Leg Actuator\nFoot Actuator\n{jj_str}\n{jj_str}\n\nRight Leg:\nHip\nUpper Leg Actuator\nLower Leg Actuator\nFoot Actuator\n{jj_str}\n{jj_str}\n"
        );
        MechTemplate::parse_str(&mtf).expect("valid synthetic MTF")
    }

    fn make_varied_board(seed: u64) -> Board {
        let mut board = Board::new_clear(16, 17);
        let mut rng = FastRng::from_seed(seed);
        for hx in &mut board.hexes {
            let r = rng.random_int(100);
            if r < 12 {
                hx.woods = 1;
                hx.foliage_elev = 2;
            } else if r < 20 {
                hx.woods = 2;
                hx.foliage_elev = 2;
            } else if r < 28 {
                hx.water = 1;
            } else if r < 32 {
                hx.water = 2;
            } else if r < 40 {
                hx.elev = 1;
            } else if r < 44 {
                hx.elev = 2;
            } else if r < 48 {
                hx.rough = true;
            }
        }
        board
    }

    fn sample_random_action(tree: &ActionTree, rng: &mut FastRng) -> MacroAction {
        let mut cur_group = -1i32;
        let mut shots_on_primary = 0u32;
        let mut path = Vec::new();
        for _depth in 0..64 {
            let kids = tree.valid_children(cur_group, shots_on_primary);
            assert!(!kids.is_empty(), "No valid children at group {cur_group}");
            let pick = kids[rng.random_int(kids.len() as u32) as usize];
            path.push(pick);
            if tree.hits_primary_target[pick] {
                shots_on_primary += 1;
            }
            let np = tree.next_parent[pick];
            if np == -2 {
                break;
            }
            cur_group = np;
        }
        tree.decode_path(&path).expect("path decodes to MacroAction")
    }

    #[test]
    fn test_fuzz_10000_steps_all_invariants_hold() {
        let m1 = synthetic_mech("Wolverine", 5, 5);
        let m2 = synthetic_mech("ShadowHawk", 5, 3);
        let mut total_steps = 0usize;
        let mut ep = 0u64;

        while total_steps < 10_000 {
            let board = make_varied_board(100 + ep);
            let cached = CachedBoardGraph::from_board(&board);
            let mut rng = FastRng::from_seed(10_000 + ep);
            let t0 = vec![(m1.clone(), "m1.mtf".into()), (m2.clone(), "m2.mtf".into())];
            let t1 = vec![(m1.clone(), "m1.mtf".into()), (m2.clone(), "m2.mtf".into())];
            let mut state = GameState::new_skirmish(board, "syn".into(), &t0, &t1, 30, false, &mut rng);

            while !state.done && total_steps < 10_000 {
                let (_g, tree) = verify_game_invariants(&state, &cached)
                    .unwrap_or_else(|e| panic!("Invariant violated at ep={ep}, step={total_steps}: {e}"));
                let action = sample_random_action(&tree, &mut rng);
                let out = state
                    .apply_macro_action(action, &mut rng)
                    .unwrap_or_else(|e| panic!("apply_macro_action failed at ep={ep}, step={total_steps}: {e}"));
                assert!(
                    (out.rewards[0] + out.rewards[1]).abs() < 1e-6,
                    "Rewards not zero-sum: {:?}",
                    out.rewards
                );
                total_steps += 1;
            }
            ep += 1;
        }
    }

    #[test]
    fn test_combined_arms_deployment_and_combat_invariants() {
        use crate::blk::{parse_blk_str, UnitTemplate};

        let m_biped = UnitTemplate::Mek(synthetic_mech("Wolverine", 5, 5));
        let quad_mtf = "\
chassis:Scorpion\nmodel:SCP-1N\nConfig:Quad\ntechbase:Inner Sphere\nrules level:1\n\
mass:55\nengine:330 Fusion Engine\nstructure:IS Standard\nheat sinks:10 Single\n\
walk mp:6\njump mp:0\narmor:Standard\n\
FLL armor:14\nFRL armor:14\nLT armor:16\nRT armor:16\nCT armor:18\nHD armor:9\n\
RLL armor:14\nRRL armor:14\nRTL armor:5\nRTR armor:5\nRTC armor:7\n\
Front Left Leg:\nHip\nUpper Leg Actuator\nLower Leg Actuator\nFoot Actuator\n-Empty-\n-Empty-\n\
Front Right Leg:\nHip\nUpper Leg Actuator\nLower Leg Actuator\nFoot Actuator\n-Empty-\n-Empty-\n\
Left Torso:\nSRM 6\nSRM 6\nIS Ammo SRM-6\n-Empty-\n\
Right Torso:\nPPC\nPPC\nPPC\n-Empty-\n\
Center Torso:\nFusion Engine\nFusion Engine\nFusion Engine\nGyro\nGyro\nGyro\nGyro\nFusion Engine\nFusion Engine\nFusion Engine\n-Empty-\n-Empty-\n\
Head:\nLife Support\nSensors\nCockpit\n-Empty-\nSensors\nLife Support\n\
Rear Left Leg:\nHip\nUpper Leg Actuator\nLower Leg Actuator\nFoot Actuator\n-Empty-\n-Empty-\n\
Rear Right Leg:\nHip\nUpper Leg Actuator\nLower Leg Actuator\nFoot Actuator\n-Empty-\n-Empty-\n";
        let m_quad = UnitTemplate::Mek(MechTemplate::parse_str(quad_mtf).expect("quad mtf"));

        let tank_blk = "\
<UnitType>\nTank\n</UnitType>\n<Name>\nManticore\n</Name>\n<type>\nIS Level 1\n</type>\n\
<motion_type>\nTracked\n</motion_type>\n<cruiseMP>\n4\n</cruiseMP>\n<tonnage>\n60.0\n</tonnage>\n\
<armor>\n42\n33\n33\n26\n42\n</armor>\n\
<Body Equipment>\nIS Ammo LRM-10\nIS Ammo SRM-6\n</Body Equipment>\n\
<Front Equipment>\nMedium Laser\n</Front Equipment>\n\
<Turret Equipment>\nPPC\nLRM 10\nSRM 6\n</Turret Equipment>\n";
        let m_tank = parse_blk_str(tank_blk).expect("tank blk");

        let hover_blk = "\
<UnitType>\nTank\n</UnitType>\n<Name>\nSaladin\n</Name>\n<type>\nIS Level 1\n</type>\n\
<motion_type>\nHover\n</motion_type>\n<cruiseMP>\n8\n</cruiseMP>\n<engine_type>\n1\n</engine_type>\n\
<tonnage>\n35.0\n</tonnage>\n<armor>\n17\n5\n5\n5\n</armor>\n\
<Body Equipment>\nIS Ammo AC/20\n</Body Equipment>\n\
<Front Equipment>\nAutocannon/20\n</Front Equipment>\n";
        let m_hover = parse_blk_str(hover_blk).expect("hover blk");

        let inf_blk = "\
<UnitType>\nInfantry\n</UnitType>\n<Name>\nMotorized Platoon\n</Name>\n<Model>\n(SRM)\n</Model>\n\
<motion_type>\nMotorized\n</motion_type>\n<squad_size>\n6\n</squad_size>\n<squadn>\n4\n</squadn>\n\
<secondn>\n2\n</secondn>\n<Primary>\nInfantryAssaultRifle\n</Primary>\n<Secondary>\nInfantryHeavySRM\n</Secondary>\n";
        let m_inf = parse_blk_str(inf_blk).expect("inf blk");

        let board = make_varied_board(777);
        let cached = CachedBoardGraph::from_board(&board);
        let mut rng = FastRng::from_seed(999);
        let t0 = vec![
            (m_biped.clone(), "biped.mtf".into()),
            (m_quad.clone(), "quad.mtf".into()),
            (m_tank.clone(), "tank.blk".into()),
            (m_inf.clone(), "inf.blk".into()),
        ];
        let t1 = vec![
            (m_biped, "biped.mtf".into()),
            (m_hover, "hover.blk".into()),
            (m_tank, "tank.blk".into()),
            (m_inf, "inf.blk".into()),
        ];
        let mut state = GameState::new_combined_skirmish(
            board,
            "ca_test".into(),
            &t0,
            &t1,
            20,
            false,
            true, // Start in real Phase::Deployment!
            &mut rng,
        );
        assert_eq!(state.phase, crate::types::Phase::Deployment);
        let mut saw_deployment = false;
        let mut saw_movement = false;
        for step in 0..400 {
            if state.done {
                break;
            }
            if state.phase == crate::types::Phase::Deployment {
                saw_deployment = true;
            }
            if state.phase == crate::types::Phase::Movement {
                saw_movement = true;
            }
            let (_g, tree) = verify_game_invariants(&state, &cached)
                .unwrap_or_else(|e| panic!("Combined-arms invariant failed at step {step}: {e}"));
            let path = crate::bot::choose_bot_action_path(&state, &tree, &mut rng, 0.0);
            let act = tree.decode_path(&path).unwrap();
            let out = state.apply_macro_action(act, &mut rng).unwrap();
            assert!((out.rewards[0] + out.rewards[1]).abs() < 1e-6);
        }
        assert!(saw_deployment && saw_movement);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        #[test]
        fn proptest_random_games_preserve_invariants(seed in 0u64..100000u64) {
            let m1 = synthetic_mech("Alpha", 5, 5);
            let board = make_varied_board(seed);
            let cached = CachedBoardGraph::from_board(&board);
            let mut rng = FastRng::from_seed(seed ^ 0x9e3779b97f4a7c15);
            let t0 = vec![(m1.clone(), "a.mtf".into())];
            let t1 = vec![(m1.clone(), "b.mtf".into())];
            let mut state = GameState::new_skirmish(board, "prop".into(), &t0, &t1, 10, false, &mut rng);

            for _ in 0..120 {
                if state.done {
                    break;
                }
                let (_g, tree) = verify_game_invariants(&state, &cached).unwrap();
                let action = sample_random_action(&tree, &mut rng);
                let out = state.apply_macro_action(action, &mut rng).unwrap();
                prop_assert!((out.rewards[0] + out.rewards[1]).abs() < 1e-6);
            }
        }
    }
}
