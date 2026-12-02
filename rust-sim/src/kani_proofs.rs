//! Layer 1 AWS Kani SMT formal proof harnesses for pure BattleTech rule kernels.

use crate::types::{Facing, Location};

#[kani::proof]
fn prove_facing_rotation_in_bounds() {
    let raw: u8 = kani::any();
    kani::assume(raw < 6);
    let delta: i8 = kani::any();

    let rotated = Facing::new(raw).rotate(delta);
    assert!(rotated.as_u8() < 6);

    // Round-trip rotation by +6 is identity
    assert_eq!(rotated.rotate(6), rotated);
    assert_eq!(rotated.rotate(-6), rotated);
}

#[kani::proof]
fn prove_damage_transfer_dag_acyclic_and_terminates() {
    let loc_idx: u8 = kani::any();
    kani::assume(loc_idx < 8);
    let start = Location::from_u8(loc_idx).unwrap();

    let mut cur = start;
    let mut hops: u8 = 0;
    while let Some(next) = cur.damage_transfer_next() {
        assert_ne!(next, cur);
        assert_ne!(next, start);
        cur = next;
        hops += 1;
        assert!(hops <= 2);
    }

    assert!(matches!(cur, Location::CenterTorso | Location::Head));
}
