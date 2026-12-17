//! rust_sim: Verified 3025 IntroTech Classic BattleTech Simulator (`schema/state_schema.json`).

pub mod action_tree;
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
}
