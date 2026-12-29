//! rust_sim: Verified 3025 IntroTech Classic BattleTech Simulator (`schema/state_schema.json`).

pub mod action_tree;
pub mod blk;
pub mod board;
pub mod bot;
pub mod bv;
pub mod combat;
pub mod heat;
pub mod invariants;
pub mod los;
pub mod matchup;
pub mod movement;
pub mod mtf;
pub mod physical;
pub mod rng;
pub mod state;
pub mod types;
pub mod unit;

#[cfg(feature = "python")]
pub mod py_bindings;

#[cfg(kani)]
mod kani_proofs;

/// Canonical tensor & action-tree contract version matching `schema/state_schema.json`.
pub const SCHEMA_VERSION: &str = "1.0";

pub fn schema_version() -> &'static str {
    SCHEMA_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{coords_distance, coords_translate, intervening_hexes};
    use crate::rng::{FastRng, RngSource, TapeRng};
    use crate::types::{
        cluster_hits, heat_scale_effects, prob_2d6_gte, Coords, Facing, Location, WeaponKind,
    };

    #[test]
    fn test_schema_version_matches_contract() {
        assert_eq!(schema_version(), "1.0");
    }

    #[test]
    fn test_facing_and_damage_transfer() {
        assert_eq!(Facing::new(0).rotate(-1).as_u8(), 5);
        assert_eq!(Facing::new(5).rotate(2).as_u8(), 1);
        assert_eq!(Facing::new(1).turn_steps(Facing::new(4)), 3);
        assert_eq!(
            Location::LeftArm.damage_transfer_next(),
            Some(Location::LeftTorso)
        );
        assert_eq!(
            Location::LeftTorso.damage_transfer_next(),
            Some(Location::CenterTorso)
        );
        assert_eq!(Location::CenterTorso.damage_transfer_next(), None);

        let serialized = serde_json::to_string(&Location::CenterTorso).unwrap();
        let roundtrip: Location = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, Location::CenterTorso);
    }

    #[test]
    fn test_tables_and_rng() {
        assert_eq!(WeaponKind::ALL.len(), 17);
        assert_eq!(cluster_hits(20, 7), 12);
        assert_eq!(cluster_hits(6, 12), 6);
        assert!((prob_2d6_gte(7) - 21.0 / 36.0).abs() < 1e-6);
        let he = heat_scale_effects(30);
        assert!(he.auto_shutdown);
        assert_eq!(he.mp_penalty, 5);
        assert_eq!(he.fire_modifier, 4);

        let mut tape = TapeRng::new(vec![(6, 3), (6, 5)]);
        assert_eq!(tape.d6_2(), 10);
        assert_eq!(tape.remaining(), 0);

        let mut fast = FastRng::from_seed(42);
        let r = fast.d6_2();
        assert!((2..=12).contains(&r));
    }

    #[test]
    fn test_hex_geometry_sanity() {
        // Odd column (5, 8) -> dir 1 (NE) = (6, 8)
        let a = Coords::new(5, 8);
        let b = coords_translate(a, 1, 1);
        assert_eq!(b, Coords::new(6, 8));
        assert_eq!(coords_distance(a, b), 1);

        let line = intervening_hexes(Coords::new(2, 2), Coords::new(6, 5), false);
        assert_eq!(*line.first().unwrap(), Coords::new(2, 2));
        assert_eq!(*line.last().unwrap(), Coords::new(6, 5));
    }

    #[test]
    fn test_r180_board_automorphism_and_se2_los_target_invariance() {
        use crate::action_tree::{
            build_graph_and_action_tree, CachedBoardGraph, LOS_TARGET_ATTR_DIM,
        };
        use crate::board::{Board, Hex};
        use crate::mtf::MechTemplate;
        use crate::state::GameState;
        use crate::unit::Unit;

        // Build a non-trivial 16x17 board with elevation, woods, water, and roads
        let mut board = Board::new_clear(16, 17);
        board.hexes[3 * 16 + 4] = Hex {
            elev: 2,
            woods: 1,
            foliage_elev: 2,
            road: true,
            road_exits: 0b000110, // dirs 1 and 2
            ..Hex::default()
        };
        board.hexes[8 * 16 + 9] = Hex {
            elev: -1,
            water: 1,
            ..Hex::default()
        };
        let rot = board.rotated_180();
        // Double R_180 must be exact identity
        assert_eq!(rot.rotated_180(), board);

        // Verify odd-q neighbor adjacency is preserved identically under R_180:
        // R_180(translate(c, dir, 1)) == translate(R_180(c), (dir + 3) % 6, 1)
        for y in 1..16i16 {
            for x in 1..15i16 {
                let c = Coords::new(x, y);
                let rc = Coords::new(15 - x, 16 - y);
                for d in 0..6u8 {
                    let nb = coords_translate(c, d, 1);
                    let r_nb = Coords::new(15 - nb.x, 16 - nb.y);
                    let nb_r = coords_translate(rc, (d + 3) % 6, 1);
                    assert_eq!(r_nb, nb_r, "R_180 mismatch at {:?} dir {}", c, d);
                }
            }
        }

        // Verify SE(2) invariance of LOSTarget 7-dim edge_attr under exact R_180
        let mtf = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../mm-data/data/mekfiles/meks/3039u/Hunchback HBK-4G.mtf");
        if mtf.is_file() {
            let tpl = MechTemplate::from_file(&mtf).unwrap();
            let u0 = Unit::from_template(
                1,
                0,
                1,
                &tpl,
                String::new(),
                Coords::new(4, 5),
                Facing::new(1),
                Some(&board),
            );
            let u1 = Unit::from_template(
                2,
                1,
                2,
                &tpl,
                String::new(),
                Coords::new(10, 8),
                Facing::new(4),
                Some(&board),
            );
            let mut rng1 = FastRng::from_seed(7);
            let st1 = GameState::new(board.clone(), String::new(), vec![u0, u1], 30, false, &mut rng1);
            let c1 = CachedBoardGraph::from_board(&board);
            let (g1, _) = build_graph_and_action_tree(&st1, &c1, 0);

            let ru0 = Unit::from_template(
                1,
                0,
                1,
                &tpl,
                String::new(),
                Coords::new(15 - 4, 16 - 5),
                Facing::new((1 + 3) % 6),
                Some(&rot),
            );
            let ru1 = Unit::from_template(
                2,
                1,
                2,
                &tpl,
                String::new(),
                Coords::new(15 - 10, 16 - 8),
                Facing::new((4 + 3) % 6),
                Some(&rot),
            );
            let mut rng2 = FastRng::from_seed(7);
            let st2 = GameState::new(rot.clone(), String::new(), vec![ru0, ru1], 30, false, &mut rng2);
            let c2 = CachedBoardGraph::from_board(&rot);
            let (g2, _) = build_graph_and_action_tree(&st2, &c2, 0);

            assert_eq!(g1.edges[25].src, g2.edges[25].src);
            assert_eq!(g1.edges[25].dst, g2.edges[25].dst);
            assert_eq!(g1.los_target_attr.len(), g1.edges[25].src.len() * LOS_TARGET_ATTR_DIM);
            for (a, b) in g1.los_target_attr.iter().zip(g2.los_target_attr.iter()) {
                assert!((a - b).abs() < 1e-5, "SE(2) LOSTarget invariance violated: {} vs {}", a, b);
            }
        }
    }

    #[test]
    fn test_b22_asymmetric_archetype_pools_and_bv2_balance() {
        use std::sync::Arc;
        use crate::blk::{load_unit_template, UnitTemplate};
        use crate::matchup::{
            sample_asymmetric_lances_with_skills, AsymmetricArchetype, UnitArchetypePools,
        };
        use crate::types::bv_skill_multiplier;

        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../mm-data/data/mekfiles");
        let unit_files = [
            "meks/3039u/Atlas AS7-D.mtf",
            "meks/3039u/Awesome AWS-8Q.mtf",
            "meks/3039u/Catapult CPLT-C1.mtf",
            "meks/3039u/Centurion CN9-A.mtf",
            "meks/3039u/Griffin GRF-1N.mtf",
            "meks/3039u/Hunchback HBK-4G.mtf",
            "meks/3039u/Jenner JR7-D.mtf",
            "meks/3039u/Panther PNT-9R.mtf",
            "meks/3039u/Shadow Hawk SHD-2H.mtf",
            "meks/3039u/Thunderbolt TDR-5S.mtf",
            "meks/3039u/Warhammer WHM-6R.mtf",
            "meks/3039u/Wolverine WVR-6R.mtf",
            "meks/3039u/Goliath GOL-1H.mtf",
            "meks/3039u/Scorpion SCP-1N.mtf",
            "vehicles/3039u/Demolisher Heavy Tank (Mk. II).blk",
            "vehicles/3039u/Schrek PPC Carrier.blk",
            "vehicles/3039u/Manticore Heavy Tank.blk",
            "vehicles/3039u/Bulldog Medium Tank.blk",
            "vehicles/3039u/Scorpion Light Tank.blk",
            "vehicles/3039u/Vedette Medium Tank.blk",
            "vehicles/3039u/LRM Carrier.blk",
            "vehicles/3039u/SRM Carrier.blk",
            "vehicles/3039u/Hetzer Wheeled Assault Gun.blk",
            "vehicles/3039u/Striker Light Tank.blk",
            "vehicles/3039u/Pegasus Scout Hover Tank.blk",
            "vehicles/3039u/Saladin Assault Hover Tank.blk",
            "infantry/TW/IS Platoons/Foot Platoon (Rifle).blk",
            "infantry/TW/IS Platoons/Foot Platoon (Laser).blk",
            "infantry/TW/IS Platoons/Motorized Platoon (SRM).blk",
            "infantry/TW/IS Platoons/Motorized Platoon (MG).blk",
            "infantry/TW/IS Platoons/Jump Platoon (Laser).blk",
            "infantry/TW/IS Platoons/Jump Platoon (SRM).blk",
        ];
        let mut mechs: Vec<Arc<(UnitTemplate, String, f32)>> = Vec::new();
        for rel in unit_files {
            let p = root.join(rel);
            assert!(p.is_file(), "Missing unit file {:?}", p);
            let tpl = load_unit_template(&p).unwrap();
            let bv = (tpl.initial_bv().max(1)) as f32;
            mechs.push(Arc::new((tpl, rel.to_string(), bv)));
        }
        assert_eq!(mechs.len(), 32);

        let pools = UnitArchetypePools::from_templates(&mechs);
        assert!(!pools.sniper.is_empty() && !pools.brawler.is_empty());
        assert!(!pools.cavalry.is_empty() && !pools.anvil.is_empty());
        assert!(!pools.glass_cannon.is_empty() && !pools.zombie.is_empty());
        assert!(!pools.pure_mek.is_empty() && !pools.armor_infantry.is_empty());
        assert!(!pools.heavy_elite.is_empty() && !pools.light_swarm.is_empty());

        let mut rng = FastRng::from_seed(202604);
        let mut max_rel_bv = 0.0f32;
        let mut uneven_seen = 0usize;
        for arch in AsymmetricArchetype::ALL {
            for trial in 0..40 {
                let ts = 2 + (trial % 4);
                let (t0, t1, sk0, sk1, got) = sample_asymmetric_lances_with_skills(
                    &mechs,
                    &pools,
                    ts,
                    true,
                    Some(arch),
                    &mut rng,
                );
                assert_eq!(got, arch);
                assert_eq!(t0.len(), sk0.len());
                assert_eq!(t1.len(), sk1.len());
                if t0.len() != t1.len() {
                    uneven_seen += 1;
                }
                let bv_fn = |ids: &[usize], sks: &[(u8, u8)]| -> f32 {
                    ids.iter()
                        .zip(sks.iter())
                        .map(|(&i, &(g, p))| {
                            let is_inf = matches!(mechs[i].0, UnitTemplate::Infantry(_));
                            mechs[i].2 * bv_skill_multiplier(g, p, is_inf)
                        })
                        .sum()
                };
                let b0 = bv_fn(&t0, &sk0);
                let b1 = bv_fn(&t1, &sk1);
                let rel = (b0 - b1).abs() / b0.max(b1).max(1.0);
                max_rel_bv = max_rel_bv.max(rel);
                assert!(
                    rel <= 0.12,
                    "Archetype {:?} produced excessive BV2 gap {:.3} ({:.0} vs {:.0})",
                    arch,
                    rel,
                    b0,
                    b1
                );
            }
        }
        assert!(uneven_seen >= 80, "Expected abundant uneven unit-count matchups, saw {}", uneven_seen);
        assert!(max_rel_bv <= 0.12);
    }

    #[test]
    fn test_b22_cumulative_center_control_tiebreaker_r180_and_zero_sum() {
        use crate::board::Board;
        use crate::mtf::MechTemplate;
        use crate::state::{GameState, MacroAction};
        use crate::unit::Unit;

        let mtf = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../mm-data/data/mekfiles/meks/3039u/Hunchback HBK-4G.mtf");
        assert!(mtf.is_file(), "Missing Hunchback MTF at {:?}", mtf);
        let tpl = MechTemplate::from_file(&mtf).unwrap();
        let board = Board::new_clear(32, 17);
        let rot = board.rotated_180();

        // 1. Exact R_180 invariance of IdealHex center distance across all hexes of 32x17 board
        let mk_state = |b: &Board, p0_pos: Coords, p1_pos: Coords, max_r: u16, alpha: f32| {
            let u0 = Unit::from_template(1, 0, 1, &tpl, String::new(), p0_pos, Facing::new(1), Some(b));
            let u1 = Unit::from_template(2, 1, 2, &tpl, String::new(), p1_pos, Facing::new(4), Some(b));
            let mut rng = FastRng::from_seed(11);
            let mut gs = GameState::new(b.clone(), String::new(), vec![u0, u1], max_r, false, &mut rng);
            gs.bv_weight = 0.0;
            gs.kill_weight = 0.0;
            gs.shaping_gamma = 1.0;
            gs.prev_potential = 0.0;
            gs.center_control_weight = alpha;
            gs
        };

        // P0 near center (14, 8), P1 edge-camping at (30, 8)
        let mut s_orig = mk_state(&board, Coords::new(14, 8), Coords::new(30, 8), 2, 0.5);
        let d_orig = s_orig.team_center_distances();
        assert!(d_orig[0] + 10.0 < d_orig[1], "Expected P0 much closer to center: {:?}", d_orig);

        // Under R_180 rotation, P0 at R_180(30,8)=(1,8) edge-camps while P1 at R_180(14,8)=(17,8) holds center
        let mut s_rot = mk_state(&rot, Coords::new(31 - 30, 16 - 8), Coords::new(31 - 14, 16 - 8), 2, 0.5);
        let d_rot = s_rot.team_center_distances();
        assert!(
            (d_orig[0] - d_rot[1]).abs() < 1e-10 && (d_orig[1] - d_rot[0]).abs() < 1e-10,
            "Center distance R_180 invariance violated: orig={:?} vs rot={:?}",
            d_orig,
            d_rot
        );

        // Run both states passively to max_rounds=2 -> exact zero intermediate reward, exact ±0.5 terminal payoff,
        // and exact R_180 winner flip (P0 wins orig, P1 wins rot)
        let run_passive = |gs: &mut GameState| -> (Vec<[f32; 2]>, Option<u8>) {
            let mut rng = FastRng::from_seed(99);
            let mut rews = Vec::new();
            while !gs.done {
                let uid = gs.units[gs.eligible_unit_indices(gs.active_player)[0]].id;
                let out = gs
                    .apply_macro_action(MacroAction::Pass { unit_id: uid }, &mut rng)
                    .unwrap();
                assert!((out.rewards[0] + out.rewards[1]).abs() < 1e-7, "Strict zero-sum violated");
                rews.push(out.rewards);
            }
            (rews, gs.winner)
        };
        let (r_orig, w_orig) = run_passive(&mut s_orig);
        let (r_rot, w_rot) = run_passive(&mut s_rot);
        assert_eq!(w_orig, Some(0));
        assert_eq!(w_rot, Some(1));
        assert_eq!(s_orig.center_dist_rounds, 2);
        // Zero intermediate rewards on every non-terminal step!
        for r in &r_orig[..r_orig.len() - 1] {
            assert_eq!(r[0], 0.0);
        }
        assert!((r_orig.last().unwrap()[0] - 0.5).abs() < 1e-6);
        assert!((r_rot.last().unwrap()[0] + 0.5).abs() < 1e-6);

        // 2. Combat BV difference >= 2% MUST strictly override center control with full ±1.0 payoff!
        let mut s_combat = mk_state(&board, Coords::new(15, 8), Coords::new(30, 8), 1, 0.5);
        // Damage P0 armor by > 10% so P1 leads on combat BV despite P0 holding center
        s_combat.units[0].armor_front[1] = 0;
        s_combat.units[0].armor_front[2] = 0;
        let (r_comb, w_comb) = run_passive(&mut s_combat);
        assert_eq!(w_comb, Some(1), "Real combat BV lead must override center tiebreak");
        assert!((r_comb.last().unwrap()[0] + 1.0).abs() < 1e-6, "Real combat win must pay full -1.0");

        // 3. When alpha_cc == 0.0, exact MegaMek BV-only tie remains Draw (winner=Some(2), reward=0.0)
        let mut s_legacy = mk_state(&board, Coords::new(14, 8), Coords::new(30, 8), 1, 0.0);
        let (r_leg, w_leg) = run_passive(&mut s_legacy);
        assert_eq!(w_leg, Some(2));
        assert_eq!(r_leg.last().unwrap()[0], 0.0);
    }
}
