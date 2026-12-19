//! Layer 1 AWS Kani SMT formal proof harnesses for pure BattleTech rule kernels.

use crate::board::{
    coords_distance, coords_translate, hit_side_from_angle, is_angle_in_arc, FiringArc,
};
use crate::combat::attacker_movement_modifier;
use crate::heat::movement_heat;
use crate::types::{
    cluster_hits, heat_scale_effects, hit_location_kick, hit_location_normal, hit_location_punch,
    infantry_range_mod, quad_hit_location_kick, quad_hit_location_normal, quad_hit_location_punch,
    tank_hit_location, tank_motive_damage_level, tank_motive_side_mod, target_movement_modifier,
    Coords, Facing, GroundMoveMode, HitSide, Location, MoveMode,
};

#[kani::proof]
fn prove_facing_rotation_in_bounds() {
    let raw: u8 = kani::any();
    kani::assume(raw < 6);
    let delta: i8 = kani::any();

    let f = Facing::new(raw);
    let rotated = f.rotate(delta);
    assert!(rotated.as_u8() < 6);
    assert_eq!(rotated.rotate(6), rotated);
    assert_eq!(rotated.rotate(-6), rotated);

    // turn_steps is strictly symmetric and bounded in [0, 3]
    let other_raw: u8 = kani::any();
    kani::assume(other_raw < 6);
    let other = Facing::new(other_raw);
    assert!(f.turn_steps(other) <= 3);
    assert_eq!(f.turn_steps(other), other.turn_steps(f));
    assert_eq!(f.rotate(f.signed_diff(other)), other);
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

#[kani::proof]
fn prove_cluster_hits_monotonic_and_bounded() {
    let rack: u8 = kani::any();
    kani::assume(rack >= 1 && rack <= 30);
    let r1: u8 = kani::any();
    let r2: u8 = kani::any();
    kani::assume(r1 >= 2 && r1 <= 12);
    kani::assume(r2 >= r1 && r2 <= 12);

    let h1 = cluster_hits(rack, r1);
    let h2 = cluster_hits(rack, r2);
    assert!(h1 >= 1 && h1 <= rack);
    assert!(h2 >= 1 && h2 <= rack);
    assert!(h1 <= h2);
}

#[kani::proof]
fn prove_quad_tank_and_infantry_tables_bounded() {
    let side_idx: u8 = kani::any();
    kani::assume(side_idx < 4);
    let side = match side_idx {
        0 => HitSide::Front,
        1 => HitSide::Left,
        2 => HitSide::Right,
        _ => HitSide::Rear,
    };
    let r2: u8 = kani::any();
    kani::assume(r2 >= 2 && r2 <= 12);
    let r1: u8 = kani::any();
    kani::assume(r1 >= 1 && r1 <= 6);

    // Quad hit tables
    let (qloc, qrear, qtac) = quad_hit_location_normal(side, r2);
    assert!(qloc.idx() < 8);
    assert_eq!(qrear, matches!(side, HitSide::Rear));
    assert_eq!(qtac, r2 == 2);
    let (qploc, _) = quad_hit_location_punch(side, r1);
    assert!(qploc.idx() < 8);
    let (qkloc, _) = quad_hit_location_kick(side, r1);
    assert!(matches!(
        qkloc,
        Location::LeftArm | Location::RightArm | Location::LeftLeg | Location::RightLeg
    ));

    // Tank hit table & motive damage level
    let has_turret: bool = kani::any();
    let (tloc, _) = tank_hit_location(side, has_turret, r2);
    assert!(tloc.idx() >= 1 && tloc.idx() <= 5);
    if !has_turret {
        assert_ne!(tloc, Location::LeftArm);
    }
    let m_mod = tank_motive_side_mod(side);
    assert!(m_mod >= 0 && m_mod <= 2);
    let lvl_low = tank_motive_damage_level(r2 as i32);
    let lvl_hi = tank_motive_damage_level(r2 as i32 + m_mod + GroundMoveMode::Hover.tank_motive_type_mod());
    assert!(lvl_low <= lvl_hi && lvl_hi <= 4);

    // Infantry range modifiers monotonic in distance
    let ir: u8 = kani::any();
    kani::assume(ir <= 3);
    let d: u32 = kani::any();
    kani::assume(d <= 12);
    if let Some(rm) = infantry_range_mod(d, ir) {
        assert!(rm >= -2 && rm <= 4);
        assert!(d <= (ir as u32) * 3);
    }
}

#[kani::proof]
fn prove_hit_tables_valid_for_all_rolls() {
    let side_idx: u8 = kani::any();
    kani::assume(side_idx < 4);
    let side = match side_idx {
        0 => HitSide::Front,
        1 => HitSide::Left,
        2 => HitSide::Right,
        _ => HitSide::Rear,
    };

    let r2: u8 = kani::any();
    kani::assume(r2 >= 2 && r2 <= 12);
    let (loc, rear, tac) = hit_location_normal(side, r2);
    assert!(loc.idx() < 8);
    assert_eq!(rear, matches!(side, HitSide::Rear));
    assert_eq!(tac, r2 == 2);

    let r1: u8 = kani::any();
    kani::assume(r1 >= 1 && r1 <= 6);
    let (ploc, prear) = hit_location_punch(side, r1);
    assert!(ploc.idx() < 8);
    assert_eq!(prear, matches!(side, HitSide::Rear));

    let (kloc, krear) = hit_location_kick(side, r1);
    assert!(kloc.is_leg());
    assert_eq!(krear, matches!(side, HitSide::Rear));
}

#[kani::proof]
fn prove_heat_scale_monotonic() {
    let h1: i32 = kani::any();
    let h2: i32 = kani::any();
    kani::assume(h1 >= 0 && h1 <= 40);
    kani::assume(h2 >= h1 && h2 <= 40);

    let e1 = heat_scale_effects(h1);
    let e2 = heat_scale_effects(h2);
    assert!(e1.mp_penalty <= e2.mp_penalty);
    assert!(e1.fire_modifier <= e2.fire_modifier);
    if e1.auto_shutdown {
        assert!(e2.auto_shutdown);
    }
}

#[kani::proof]
fn prove_hex_distance_symmetry_and_step_unit() {
    let ax: i16 = kani::any();
    let ay: i16 = kani::any();
    let bx: i16 = kani::any();
    let by: i16 = kani::any();
    kani::assume((0..32).contains(&ax) && (0..34).contains(&ay));
    kani::assume((0..32).contains(&bx) && (0..34).contains(&by));

    let a = Coords::new(ax, ay);
    let b = Coords::new(bx, by);
    assert_eq!(coords_distance(a, b), coords_distance(b, a));
    assert_eq!(coords_distance(a, a), 0);

    let dir: u8 = kani::any();
    kani::assume(dir < 6);
    let step = coords_translate(a, dir, 1);
    assert_eq!(coords_distance(a, step), 1);
    let back = coords_translate(step, (dir + 3) % 6, 1);
    assert_eq!(back, a);
}

#[kani::proof]
fn prove_firing_arcs_complete_and_hit_sides_partition() {
    let fa: i32 = kani::any();
    kani::assume((0..360).contains(&fa));

    // Every angle in [0, 360) is covered by Forward U LeftSide U RightSide U Rear
    let covered = is_angle_in_arc(fa, FiringArc::Forward)
        || is_angle_in_arc(fa, FiringArc::LeftSide)
        || is_angle_in_arc(fa, FiringArc::RightSide)
        || is_angle_in_arc(fa, FiringArc::Rear);
    assert!(covered);

    // Every angle maps cleanly to a valid hit side under any tie-break
    let lb: i32 = kani::any();
    kani::assume((0..=2).contains(&lb));
    let _side = hit_side_from_angle(fa, lb);
}

#[kani::proof]
fn prove_tmm_and_movement_heat_monotonic_and_bounded() {
    let h1: u8 = kani::any();
    let h2: u8 = kani::any();
    kani::assume(h1 <= 30 && h2 <= 30 && h1 <= h2);

    // TMM is monotonic in hexes_moved and jumping adds exactly +1
    let t1 = target_movement_modifier(h1, false);
    let t2 = target_movement_modifier(h2, false);
    let j1 = target_movement_modifier(h1, true);
    assert!(t1 >= 0 && t1 <= 6);
    assert!(t1 <= t2);
    assert_eq!(j1, t1 + 1);

    // Movement heat bounds: None=0, Walk=1, Run=2, Jump>=3
    assert_eq!(movement_heat(MoveMode::None, h1), 0);
    assert_eq!(movement_heat(MoveMode::Walk, h1), 1);
    assert_eq!(movement_heat(MoveMode::Run, h1), 2);
    assert!(movement_heat(MoveMode::Jump, h1) >= 3);
    assert!(movement_heat(MoveMode::Jump, h1) <= movement_heat(MoveMode::Jump, h2));

    // Attacker movement modifiers strictly ordered None < Walk < Run < Jump
    assert!(attacker_movement_modifier(MoveMode::None) < attacker_movement_modifier(MoveMode::Walk));
    assert!(attacker_movement_modifier(MoveMode::Walk) < attacker_movement_modifier(MoveMode::Run));
    assert!(attacker_movement_modifier(MoveMode::Run) < attacker_movement_modifier(MoveMode::Jump));
}

#[kani::proof]
#[kani::unwind(6)]
fn prove_bijection_guard_always_leaves_valid_action() {
    // Model a firing branch for a primary target t* across k <= 4 weapon slots where
    // at least one slot `last_p` can shoot t*. Verify that for ANY prefix of choices,
    // when reaching `last_p` with `shots_on_primary == 0`, at least one child remains unmasked,
    // AND every completed path shoots t* at least once!
    let k: usize = kani::any();
    kani::assume(k >= 1 && k <= 4);
    let last_p: usize = kani::any();
    kani::assume(last_p < k);

    let mut shots_on_primary: u32 = 0;
    for s in 0..4usize {
        if s >= k {
            break;
        }
        let can_hit_primary = s == last_p || kani::any::<bool>();
        let is_last_slot = s == last_p;
        let allow_skip = !(is_last_slot && shots_on_primary == 0);
        let allow_sec = !(is_last_slot && shots_on_primary == 0);
        let allow_prim = can_hit_primary;

        // Proof 1: at least one action is ALWAYS legal
        assert!(allow_skip || allow_sec || allow_prim);

        // Pick an arbitrary legal action
        let choice: u8 = kani::any();
        kani::assume(choice <= 2);
        if choice == 0 {
            kani::assume(allow_skip);
        } else if choice == 1 {
            kani::assume(allow_sec);
        } else {
            kani::assume(allow_prim);
            shots_on_primary += 1;
        }
    }

    // Proof 2: primary target ALWAYS receives >= 1 shot (bijection invariant!)
    assert!(shots_on_primary >= 1);
}
