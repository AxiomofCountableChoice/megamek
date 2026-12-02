//! rust_sim: Verified 3025 IntroTech Classic BattleTech Simulator (v2 shared contract).

pub mod types;

#[cfg(kani)]
mod kani_proofs;

/// Frozen v2 tensor & action-tree contract version matching `schema/v2_schema.json`.
pub const SCHEMA_VERSION: &str = "2.0";

pub fn schema_version() -> &'static str {
    SCHEMA_VERSION
}

#[cfg(feature = "python")]
mod py_bindings {
    use pyo3::prelude::*;

    #[pyfunction]
    fn schema_version() -> &'static str {
        crate::schema_version()
    }

    #[pymodule]
    fn rust_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(schema_version, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Facing, Location};

    #[test]
    fn test_schema_version_matches_v2() {
        assert_eq!(schema_version(), "2.0");
    }

    #[test]
    fn test_facing_and_damage_transfer() {
        assert_eq!(Facing::new(0).rotate(-1).as_u8(), 5);
        assert_eq!(Facing::new(5).rotate(2).as_u8(), 1);
        assert_eq!(Location::LeftArm.damage_transfer_next(), Some(Location::LeftTorso));
        assert_eq!(Location::LeftTorso.damage_transfer_next(), Some(Location::CenterTorso));
        assert_eq!(Location::CenterTorso.damage_transfer_next(), None);

        let serialized = serde_json::to_string(&Location::CenterTorso).unwrap();
        let roundtrip: Location = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, Location::CenterTorso);
    }
}
