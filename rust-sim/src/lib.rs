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
}
