//! Exact MegaMek 3025 IntroTech Biped Mech Battle Value (BV 2.0) calculator
//! matching `MekBVCalculator.java`, `HeatTrackingBVCalculator.java`, and `BVCalculator.java`.

use std::collections::HashMap;

use crate::mtf::{AmmoBin, WeaponMount};
use crate::types::{target_movement_modifier, MoveMode, WeaponKind};

/// Compute exact MegaMek base BV (`ignoreC3 = true, ignoreSkill = true`) for a 3025 IntroTech Biped Mech.
#[allow(clippy::too_many_arguments)]
pub fn calculate_mech_bv(
    weight: u16,
    armor_front: &[i16; 8],
    armor_rear: &[i16; 3],
    internal: &[i16; 8],
    run_mp: u8,
    jump_mp: u8,
    heat_capacity: i32,
    engine_hits: u8,
    weapons: &[WeaponMount],
    ammo_bins: &[AmmoBin],
    is_destroyed: bool,
) -> i32 {
    if is_destroyed {
        return 0;
    }

    // -----------------------------------------------------------------------
    // 1. Defensive Battle Rating
    // -----------------------------------------------------------------------
    let total_armor: i32 = armor_front.iter().map(|&v| v.max(0) as i32).sum::<i32>()
        + armor_rear.iter().map(|&v| v.max(0) as i32).sum::<i32>();
    let total_internal: i32 = internal.iter().map(|&v| v.max(0) as i32).sum();

    let mut defensive_value = (total_armor as f64) * 2.5
        + (total_internal as f64) * 1.5
        + (weight as f64) * 0.5;

    // Explosive equipment penalty (-15 per live non-empty ammo bin slot; no CASE in 3025 IntroTech)
    for bin in ammo_bins {
        if !bin.destroyed && bin.shots > 0 {
            defensive_value -= 15.0;
        }
    }
    if defensive_value < 1.0 {
        defensive_value = 1.0;
    }

    let tmm_run = if run_mp == 0 {
        0
    } else {
        target_movement_modifier(run_mp, false)
    };
    let tmm_jump = if jump_mp == 0 {
        0
    } else {
        target_movement_modifier(jump_mp, true)
    };
    let def_factor = 1.0 + (tmm_run.max(tmm_jump) as f64) / 10.0;
    defensive_value *= def_factor;

    // -----------------------------------------------------------------------
    // 2. Offensive Battle Rating
    // -----------------------------------------------------------------------
    let mut front_bv = 0.0_f64;
    let mut rear_bv = 0.0_f64;
    for w in weapons {
        if w.destroyed {
            continue;
        }
        if !w.loc.is_arm() {
            let bv = w.kind.spec().bv;
            if w.rear_mounted {
                rear_bv += bv;
            } else {
                front_bv += bv;
            }
        }
    }
    let switch_rear_and_front = front_bv < rear_bv;

    // Compute each operable weapon's pre-overheat BV (applying 0.5x for nominal rear) and heat
    let mut records: Vec<(f64, i32)> = Vec::with_capacity(weapons.len());
    for w in weapons {
        if w.destroyed {
            continue;
        }
        let spec = w.kind.spec();
        if spec.bv <= 0.0 {
            continue;
        }
        let is_nominal_rear = !w.loc.is_arm() && (switch_rear_and_front ^ w.rear_mounted);
        let eff_bv = if is_nominal_rear { spec.bv * 0.5 } else { spec.bv };
        records.push((eff_bv, spec.heat));
    }

    // Sort: 0-heat weapons first, then descending by BV, tie-break ascending by heat
    records.sort_by(|a, b| {
        if a.1 == 0 && b.1 > 0 {
            std::cmp::Ordering::Less
        } else if a.1 > 0 && b.1 == 0 {
            std::cmp::Ordering::Greater
        } else if a.1 == 0 && b.1 == 0 {
            std::cmp::Ordering::Equal
        } else if (a.0 - b.0).abs() < 1e-12 {
            a.1.cmp(&b.1)
        } else {
            b.0.total_cmp(&a.0)
        }
    });

    let run_heat = 2;
    let jump_heat = if jump_mp > 0 {
        MoveMode::Jump.movement_heat(jump_mp)
    } else {
        0
    };
    let move_heat = if jump_mp > 0 && jump_heat > run_heat {
        jump_heat
    } else {
        run_heat
    };
    let heat_efficiency = 6 + heat_capacity - move_heat - (engine_hits as i32) * 5;

    let mut offensive_value = 0.0_f64;
    let mut heat_sum = 0_i32;
    let mut heat_exceeded = heat_efficiency <= 0;

    for (bv, heat) in records {
        heat_sum += heat;
        if heat_exceeded {
            offensive_value += bv * 0.5;
        } else {
            offensive_value += bv;
        }
        if heat_sum >= heat_efficiency {
            heat_exceeded = true;
        }
    }

    // Ammo BV capped per ammo type by total operable weapon BV of that type
    let mut ammo_bv_by_kind: HashMap<WeaponKind, f64> = HashMap::new();
    let mut weapon_bv_by_kind: HashMap<WeaponKind, f64> = HashMap::new();

    for bin in ammo_bins {
        if !bin.destroyed && bin.shots > 0 {
            let full_bv = bin.kind.spec().ammo_bv;
            let bin_bv = if bin.is_half_ton { full_bv * 0.5 } else { full_bv };
            *ammo_bv_by_kind.entry(bin.kind).or_insert(0.0) += bin_bv;
        }
    }
    for w in weapons {
        if !w.destroyed && w.kind.uses_ammo() {
            *weapon_bv_by_kind.entry(w.kind).or_insert(0.0) += w.kind.spec().bv;
        }
    }
    for (kind, ammo_bv) in ammo_bv_by_kind {
        let cap = weapon_bv_by_kind.get(&kind).copied().unwrap_or(0.0);
        offensive_value += ammo_bv.min(cap);
    }

    // Weight bonus
    offensive_value += weight as f64;

    // Speed factor (TM p. 316, matching BVCalculator.java lines 1107-1116)
    let sf_mp = (run_mp as i32) + ((jump_mp as i32) + 1) / 2;
    let speed_factor = (((1.0 + ((sf_mp - 5) as f64) / 10.0).powf(1.2)) * 100.0).round() / 100.0;
    offensive_value *= speed_factor;

    // Java Math.round(double) == floor(x + 0.5) for non-negative values
    ((defensive_value + offensive_value) + 0.5).floor() as i32
}

/// Compute exact MegaMek running MP from walk MP (`ceil(walk * 1.5)`).
#[inline]
pub const fn run_mp_from_walk(walk_mp: u8) -> u8 {
    (walk_mp * 3 + 1) / 2
}
