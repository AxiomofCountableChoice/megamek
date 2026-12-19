//! Classic BattleTech / MegaMek Physical Attacks (`Punch`, `Kick`, `Push`)
//! matching `PunchAttackAction.java`, `KickAttackAction.java`, `PushAttackAction.java`,
//! and `PhysicalAttackAction.java`.

use crate::board::{
    coords_distance, coords_direction, coords_translate, hit_side, is_in_arc, Board, FiringArc,
};
use crate::combat::{
    apply_fall, apply_infantry_damage, apply_single_weapon_hit, apply_single_weapon_hit_with_psrs,
    attacker_movement_modifier, displace_unit_one_hex, resolve_phase_psrs, roll_psr,
    target_woods_modifier, PendingPsr, ToHitModifier, ToHitResult,
};
use crate::rng::RngSource;
use crate::types::{
    target_movement_modifier, Coords, Facing, HitTable, Location, MoveMode, PhysicalKind,
    SystemCrit, UnitClass,
};
use crate::unit::Unit;

/// Exact `PunchAttackAction.getDamageFor` (`PunchAttackAction.java:397-472`).
pub fn punch_damage(board: &Board, attacker: &Unit, arm_loc: Location) -> i32 {
    if attacker.location_destroyed[arm_loc.idx()]
        || !attacker.has_working_system(SystemCrit::Shoulder, arm_loc)
    {
        return 0;
    }
    let base = (attacker.weight as i32 + 9) / 10; // ceil(weight / 10.0)
    let mut mult = 1.0f32;
    if !attacker.has_working_system(SystemCrit::UpperArm, arm_loc) {
        mult /= 2.0;
    }
    if !attacker.has_working_system(SystemCrit::LowerArm, arm_loc) {
        mult /= 2.0;
    }
    let mut dmg = (base as f32 * mult).floor() as i32;
    if attacker.is_location_wet(board, arm_loc) {
        dmg = (dmg as f32 * 0.5).ceil() as i32;
    }
    dmg
}

/// Exact `KickAttackAction.getDamageFor` (`KickAttackAction.java:94-143`).
pub fn kick_damage(board: &Board, attacker: &Unit, leg_loc: Location) -> i32 {
    if attacker.location_destroyed[leg_loc.idx()]
        || !attacker.has_working_system(SystemCrit::Hip, leg_loc)
    {
        return 0;
    }
    let base = attacker.weight as i32 / 5; // floor(weight / 5.0)
    let mut mult = 1.0f32;
    if !attacker.has_working_system(SystemCrit::UpperLeg, leg_loc) {
        mult /= 2.0;
    }
    if !attacker.has_working_system(SystemCrit::LowerLeg, leg_loc) {
        mult /= 2.0;
    }
    let mut dmg = (base as f32 * mult).floor() as i32;
    if attacker.is_location_wet(board, leg_loc) {
        dmg = (dmg as f32 * 0.5).ceil() as i32;
    }
    dmg
}

/// Shared physical modifiers (`PhysicalAttackAction.setCommonModifiers`).
fn apply_common_physical_mods(
    res: &mut ToHitResult,
    board: &Board,
    attacker: &Unit,
    target: &Unit,
    water_cover_mod: i32,
) {
    // Attacker movement
    let amod = attacker_movement_modifier(attacker.moved_this_round);
    if amod != 0 {
        res.add_mod(amod, "attacker movement");
    }

    // Target hex woods (`Compute.getTargetTerrainModifier`)
    let tw = target_woods_modifier(board, target);
    if tw > 0 {
        res.add_mod(tw, "target in woods");
    }

    // Target immobile (-4) vs target movement (TMM)
    if target.is_immobile() {
        res.add_mod(-4, "target immobile");
    } else {
        let tmm = target_movement_modifier(
            target.hexes_moved,
            target.moved_this_round == MoveMode::Jump,
        );
        if tmm != 0 {
            res.add_mod(tmm, "target movement");
        }
    }

    // Target prone (-2 adjacent)
    if target.prone {
        res.add_mod(-2, "target prone");
    }

    // Water partial cover (`+1` punch/kick, `+3` push)
    let target_water = board.get(target.pos).map(|h| h.water).unwrap_or(0);
    if target.height() > 0 && target.elevation == -1 && target_water == target.height() as u8 {
        res.add_mod(water_cover_mod, "target has water partial cover");
    }
}

/// Exact MegaMek Physical To-Hit calculation for Punch (L/R), Kick (L/R), and Push.
pub fn calc_physical_to_hit(
    board: &Board,
    attacker: &Unit,
    target: &Unit,
    kind: PhysicalKind,
) -> ToHitResult {
    if !attacker.is_alive() {
        return ToHitResult::impossible("Attacker destroyed");
    }
    if !attacker.unit_class.is_mek() {
        return ToHitResult::impossible("Only BattleMechs perform physical attacks");
    }
    if !target.is_alive() {
        return ToHitResult::impossible("Target destroyed");
    }
    if attacker.id == target.id {
        return ToHitResult::impossible("Cannot target self");
    }
    if attacker.team == target.team {
        return ToHitResult::impossible("Cannot target friendly unit");
    }
    if attacker.is_immobile() {
        return ToHitResult::impossible("Attacker is shut down or unconscious");
    }

    let dist = coords_distance(attacker.pos, target.pos);
    if dist != 1 {
        return ToHitResult::impossible("Target not adjacent");
    }

    let att_elev = attacker.abs_elevation(board);
    let att_height = attacker.abs_height(board);
    let targ_elev = target.abs_elevation(board);
    let targ_height = target.abs_height(board);

    match kind {
        PhysicalKind::PunchLeft | PhysicalKind::PunchRight => {
            if attacker.unit_class == UnitClass::QuadMek {
                return ToHitResult::impossible("Quad Meks cannot punch");
            }
            if target.unit_class == UnitClass::Infantry {
                return ToHitResult::impossible("Cannot punch infantry");
            }
            let is_right = kind == PhysicalKind::PunchRight;
            let arm_loc = if is_right {
                Location::RightArm
            } else {
                Location::LeftArm
            };
            let arm_idx = if is_right { 1 } else { 0 };
            let arm_arc = if is_right {
                FiringArc::RightArm
            } else {
                FiringArc::LeftArm
            };

            if attacker.arms_flipped {
                return ToHitResult::impossible("Arms flipped to rear");
            }
            if attacker.location_destroyed[arm_loc.idx()] {
                return ToHitResult::impossible("Arm missing");
            }
            if !attacker.has_working_system(SystemCrit::Shoulder, arm_loc) {
                return ToHitResult::impossible("Shoulder destroyed");
            }
            if attacker.arm_fired_this_round[arm_idx] {
                return ToHitResult::impossible("Weapons fired from arm this turn");
            }
            if attacker.prone {
                return ToHitResult::impossible("Attacker is prone");
            }
            if targ_elev > att_height || targ_height < att_height {
                return ToHitResult::impossible("Target elevation not in range");
            }
            if target.prone && targ_elev != att_elev + 1 {
                return ToHitResult::impossible("Prone Mech can only be punched from 1 level below");
            }
            if !is_in_arc(attacker.pos, attacker.secondary_facing, target.pos, arm_arc) {
                return ToHitResult::impossible("Target not in arm arc");
            }

            let base = attacker.piloting as i32;
            let hit_table = if att_height == targ_elev {
                if target.height() == 0 {
                    HitTable::Normal
                } else {
                    HitTable::Kick
                }
            } else {
                HitTable::Punch
            };
            let mut res = ToHitResult {
                impossible: false,
                auto_fail: false,
                value: base,
                reason: None,
                modifiers: vec![ToHitModifier {
                    value: base,
                    desc: "piloting skill".to_string(),
                }],
                hit_table,
                hit_side: hit_side(target.pos, target.facing, attacker.pos),
                partial_cover: false,
                upper_cover: false,
            };

            apply_common_physical_mods(&mut res, board, attacker, target, 1);

            if !attacker.has_working_system(SystemCrit::UpperArm, arm_loc) {
                res.add_mod(2, "Upper arm actuator destroyed");
            }
            if !attacker.has_working_system(SystemCrit::LowerArm, arm_loc) {
                res.add_mod(2, "Lower arm actuator missing or destroyed");
            }
            if !attacker.has_working_system(SystemCrit::Hand, arm_loc) {
                res.add_mod(1, "Hand actuator missing or destroyed");
            }
            res
        }

        PhysicalKind::KickLeft | PhysicalKind::KickRight => {
            let is_right = kind == PhysicalKind::KickRight;
            let leg_loc = if attacker.unit_class == UnitClass::QuadMek {
                if is_right {
                    Location::RightArm // Front Right Leg
                } else {
                    Location::LeftArm // Front Left Leg
                }
            } else if is_right {
                Location::RightLeg
            } else {
                Location::LeftLeg
            };
            let leg_idx = if is_right { 1 } else { 0 };

            if attacker.unit_class == UnitClass::QuadMek {
                if attacker.destroyed_leg_count() > 0 {
                    return ToHitResult::impossible("Quad missing a leg cannot kick");
                }
                if !attacker.has_working_system(SystemCrit::Hip, leg_loc) {
                    return ToHitResult::impossible("Hip destroyed");
                }
            } else {
                if attacker.location_destroyed[Location::LeftLeg.idx()]
                    || attacker.location_destroyed[Location::RightLeg.idx()]
                {
                    return ToHitResult::impossible("Leg missing");
                }
                if !attacker.has_working_system(SystemCrit::Hip, Location::LeftLeg)
                    || !attacker.has_working_system(SystemCrit::Hip, Location::RightLeg)
                {
                    return ToHitResult::impossible("Hip destroyed");
                }
            }
            if attacker.leg_fired_this_round[leg_idx] {
                return ToHitResult::impossible("Weapons fired from leg this turn");
            }
            if attacker.prone {
                return ToHitResult::impossible("Attacker is prone");
            }
            if att_elev < targ_elev || att_elev > targ_height {
                return ToHitResult::impossible("Target elevation not in range");
            }
            if target.prone && targ_elev != att_elev {
                return ToHitResult::impossible("Prone Mech can only be kicked on same level");
            }
            if !is_in_arc(attacker.pos, attacker.facing, target.pos, FiringArc::Forward) {
                return ToHitResult::impossible("Target not in forward leg arc");
            }

            let base = attacker.piloting as i32;
            let hit_table = if att_elev < targ_height {
                HitTable::Kick
            } else if target.height() > 0 {
                HitTable::Punch
            } else {
                HitTable::Normal
            };
            let mut res = ToHitResult {
                impossible: false,
                auto_fail: false,
                value: base,
                reason: None,
                modifiers: vec![ToHitModifier {
                    value: base,
                    desc: "piloting skill".to_string(),
                }],
                hit_table,
                hit_side: hit_side(target.pos, target.facing, attacker.pos),
                partial_cover: false,
                upper_cover: false,
            };

            res.add_mod(-2, "Kick");
            apply_common_physical_mods(&mut res, board, attacker, target, 1);

            if !attacker.has_working_system(SystemCrit::UpperLeg, leg_loc) {
                res.add_mod(2, "Upper leg actuator destroyed");
            }
            if !attacker.has_working_system(SystemCrit::LowerLeg, leg_loc) {
                res.add_mod(2, "Lower leg actuator destroyed");
            }
            if !attacker.has_working_system(SystemCrit::Foot, leg_loc) {
                res.add_mod(1, "Foot actuator destroyed");
            }
            res
        }

        PhysicalKind::Push => {
            if attacker.unit_class == UnitClass::QuadMek {
                return ToHitResult::impossible("Quad Meks cannot push");
            }
            if !target.unit_class.is_mek() {
                return ToHitResult::impossible("Can only push BattleMechs");
            }
            if attacker.arms_flipped {
                return ToHitResult::impossible("Arms flipped to rear");
            }
            if attacker.location_destroyed[Location::LeftArm.idx()]
                || attacker.location_destroyed[Location::RightArm.idx()]
            {
                return ToHitResult::impossible("Arm missing");
            }
            if attacker.arm_fired_this_round[0] || attacker.arm_fired_this_round[1] {
                return ToHitResult::impossible("Weapons fired from arm this turn");
            }
            if attacker.prone {
                return ToHitResult::impossible("Attacker is prone");
            }
            if target.prone {
                return ToHitResult::impossible("Target is prone");
            }
            if att_elev != targ_elev {
                return ToHitResult::impossible("Target not at same elevation");
            }
            if target.pos != coords_translate(attacker.pos, attacker.facing.as_u8(), 1) {
                return ToHitResult::impossible("Target not directly ahead of feet");
            }

            let base = attacker.piloting as i32;
            let mut res = ToHitResult {
                impossible: false,
                auto_fail: false,
                value: base,
                reason: None,
                modifiers: vec![ToHitModifier {
                    value: base,
                    desc: "piloting skill".to_string(),
                }],
                hit_table: HitTable::Normal,
                hit_side: hit_side(target.pos, target.facing, attacker.pos),
                partial_cover: false,
                upper_cover: false,
            };

            res.add_mod(-1, "Push");
            apply_common_physical_mods(&mut res, board, attacker, target, 3);

            if !attacker.has_working_system(SystemCrit::Shoulder, Location::RightArm) {
                res.add_mod(2, "Right Shoulder destroyed");
            }
            if !attacker.has_working_system(SystemCrit::Shoulder, Location::LeftArm) {
                res.add_mod(2, "Left Shoulder destroyed");
            }
            res
        }
    }
}

/// Resolve a single physical attack (Punch, Kick, or Push) between `attacker` and `target`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_physical_attack(
    board: &Board,
    attacker: &mut Unit,
    target: &mut Unit,
    kind: PhysicalKind,
    other_occupied: &[Coords],
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) -> bool {
    let to_hit = calc_physical_to_hit(board, attacker, target, kind);
    if to_hit.impossible {
        return false;
    }

    let hit_roll = rng.d6_2();
    let hit = (hit_roll as i32) >= to_hit.value;
    reports.push(format!(
        "{} {:?} vs {} (needs {}, rolled {} -> {}).",
        attacker.short_name,
        kind,
        target.short_name,
        to_hit.value,
        hit_roll,
        if hit { "HIT!" } else { "MISS" }
    ));

    match kind {
        PhysicalKind::PunchLeft | PhysicalKind::PunchRight => {
            if hit {
                let arm_loc = if kind == PhysicalKind::PunchRight {
                    Location::RightArm
                } else {
                    Location::LeftArm
                };
                let dmg = punch_damage(board, attacker, arm_loc);
                if dmg > 0 {
                    apply_single_weapon_hit(target, &to_hit, dmg, rng, reports);
                }
            }
        }
        PhysicalKind::KickLeft | PhysicalKind::KickRight => {
            if hit {
                let leg_loc = if attacker.unit_class == UnitClass::QuadMek {
                    if kind == PhysicalKind::KickRight {
                        Location::RightArm
                    } else {
                        Location::LeftArm
                    }
                } else if kind == PhysicalKind::KickRight {
                    Location::RightLeg
                } else {
                    Location::LeftLeg
                };
                let dmg = kick_damage(board, attacker, leg_loc);
                if dmg > 0 {
                    if target.unit_class == UnitClass::Infantry {
                        apply_infantry_damage(board, target, dmg, None, false, rng, reports);
                    } else {
                        apply_single_weapon_hit(target, &to_hit, dmg, rng, reports);
                    }
                }
                if target.is_alive() && target.unit_class.is_mek() {
                    roll_psr(board, target, 0, "kicked", rng, reports);
                }
            } else {
                // Missed kick forces self-PSR!
                roll_psr(board, attacker, 0, "missed kick", rng, reports);
            }
        }
        PhysicalKind::Push => {
            if hit {
                let push_dir = Facing::new(coords_direction(attacker.pos, target.pos));
                let mut occ: Vec<Coords> = other_occupied.to_vec();
                occ.push(attacker.pos);
                let _displaced =
                    displace_unit_one_hex(board, target, push_dir, &occ, rng, reports);
            }
        }
    }

    hit
}

/// Request entry for simultaneous two-pass Physical Phase resolution (`resolve_physical_batch`).
#[derive(Debug, Clone)]
pub struct PhysicalAttackRequest {
    pub attacker_id: u32,
    pub target_id: u32,
    pub kind: PhysicalKind,
}

/// Exact two-pass simultaneous Physical Phase resolution matching `TWGameManager.resolvePhysicalAttacks`
/// + `TWPhaseEndManager.case PHYSICAL`:
/// - Pass 1 (`preTreatPhysicalAttack`): compute `ToHitResult`, pre-calculate damage, and pre-roll
///   `2d6` to-hit for every declared physical attack BEFORE anyone falls or takes damage.
/// - Pass 2 (`resolvePhysicalAttack`): apply Punch/Kick damage or Push displacement and queue PSRs
///   (kicked / missed kick / pushed / leg destroyed / gyro / actuator).
/// - Pass 3 (`checkForPSRFromDamage` + `resolvePilotingRolls`): resolve all queued PSRs.
///
/// Returns `(attacker_id, target_id, kind, hit)` for each resolved attack.
pub fn resolve_physical_batch(
    board: &Board,
    units: &mut [Unit],
    attacks: &[PhysicalAttackRequest],
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) -> Vec<(u32, u32, PhysicalKind, bool)> {
    for u in units.iter_mut() {
        u.damage_taken_this_phase = 0;
    }

    struct PreparedPhysical {
        ai: usize,
        ti: usize,
        attacker_id: u32,
        target_id: u32,
        kind: PhysicalKind,
        to_hit: ToHitResult,
        damage: i32,
        hit_roll: u8,
    }

    // Pass 1: `preTreatPhysicalAttack` — pre-roll 2d6 & pre-calculate to-hit and damage!
    let mut prepared: Vec<PreparedPhysical> = Vec::with_capacity(attacks.len());
    for atk in attacks {
        let Some(ai) = units.iter().position(|u| u.id == atk.attacker_id) else {
            continue;
        };
        let Some(ti) = units.iter().position(|u| u.id == atk.target_id) else {
            continue;
        };
        if ai == ti {
            continue;
        }
        let to_hit = calc_physical_to_hit(board, &units[ai], &units[ti], atk.kind);
        if to_hit.impossible {
            continue;
        }
        let hit_roll = rng.d6_2();
        let damage = match atk.kind {
            PhysicalKind::PunchLeft => punch_damage(board, &units[ai], Location::LeftArm),
            PhysicalKind::PunchRight => punch_damage(board, &units[ai], Location::RightArm),
            PhysicalKind::KickLeft => {
                let leg = if units[ai].unit_class == UnitClass::QuadMek {
                    Location::LeftArm
                } else {
                    Location::LeftLeg
                };
                kick_damage(board, &units[ai], leg)
            }
            PhysicalKind::KickRight => {
                let leg = if units[ai].unit_class == UnitClass::QuadMek {
                    Location::RightArm
                } else {
                    Location::RightLeg
                };
                kick_damage(board, &units[ai], leg)
            }
            PhysicalKind::Push => 0,
        };
        prepared.push(PreparedPhysical {
            ai,
            ti,
            attacker_id: atk.attacker_id,
            target_id: atk.target_id,
            kind: atk.kind,
            to_hit,
            damage,
            hit_roll,
        });
    }

    // Pass 2: `resolvePhysicalAttack` — resolve damage/displacement and queue PSRs
    let mut pending_psrs: Vec<PendingPsr> = Vec::new();
    let mut outcomes: Vec<(u32, u32, PhysicalKind, bool)> = Vec::with_capacity(prepared.len());

    for act in prepared {
        let a_name = units[act.ai].short_name.clone();
        let t_name = units[act.ti].short_name.clone();
        let hit = !act.to_hit.auto_fail
            && act.to_hit.value <= 12
            && (act.hit_roll as i32) >= act.to_hit.value;
        reports.push(format!(
            "{} {:?} vs {} (needs {}, rolled {} -> {}).",
            a_name,
            act.kind,
            t_name,
            act.to_hit.value,
            act.hit_roll,
            if hit { "HIT!" } else { "MISS" }
        ));
        outcomes.push((act.attacker_id, act.target_id, act.kind, hit));

        match act.kind {
            PhysicalKind::PunchLeft | PhysicalKind::PunchRight => {
                if hit && act.damage > 0 {
                    apply_single_weapon_hit_with_psrs(
                        &mut units[act.ti],
                        &act.to_hit,
                        act.damage,
                        Some(&mut pending_psrs),
                        rng,
                        reports,
                    );
                }
            }
            PhysicalKind::KickLeft | PhysicalKind::KickRight => {
                if hit {
                    if act.damage > 0 {
                        if units[act.ti].unit_class == UnitClass::Infantry {
                            apply_infantry_damage(
                                board,
                                &mut units[act.ti],
                                act.damage,
                                None,
                                false,
                                rng,
                                reports,
                            );
                        } else {
                            apply_single_weapon_hit_with_psrs(
                                &mut units[act.ti],
                                &act.to_hit,
                                act.damage,
                                Some(&mut pending_psrs),
                                rng,
                                reports,
                            );
                        }
                    }
                    if units[act.ti].is_alive()
                        && !units[act.ti].prone
                        && units[act.ti].unit_class.is_mek()
                    {
                        pending_psrs.push(PendingPsr {
                            unit_id: act.target_id,
                            extra_mod: 0,
                            auto_fail: false,
                            reason: "was kicked",
                        });
                    }
                } else if units[act.ai].is_alive() && !units[act.ai].prone {
                    pending_psrs.push(PendingPsr {
                        unit_id: act.attacker_id,
                        extra_mod: 0,
                        auto_fail: false,
                        reason: "missed a kick",
                    });
                }
            }
            PhysicalKind::Push => {
                if hit {
                    let push_dir =
                        Facing::new(coords_direction(units[act.ai].pos, units[act.ti].pos));
                    let occ: Vec<Coords> = units
                        .iter()
                        .filter(|u| u.is_alive() && u.id != act.target_id)
                        .map(|u| u.pos)
                        .collect();
                    let dest = coords_translate(units[act.ti].pos, push_dir.as_u8(), 1);
                    if let Some(dest_hex) = board.get(dest) {
                        let src_floor = board
                            .get(units[act.ti].pos)
                            .map(|h| h.floor())
                            .unwrap_or(0);
                        let dest_floor = dest_hex.floor();
                        if !occ.contains(&dest) && dest_floor - src_floor <= 2 {
                            units[act.ti].pos = dest;
                            units[act.ti].elevation = if dest_hex.water > 0 {
                                -(dest_hex.water as i32)
                            } else {
                                0
                            };
                            reports.push(format!(
                                "{} displaced to ({}, {}).",
                                units[act.ti].short_name, dest.x, dest.y
                            ));
                            let drop = src_floor - dest_floor;
                            if drop > 2 {
                                apply_fall(board, &mut units[act.ti], drop, 0, rng, reports);
                            } else {
                                pending_psrs.push(PendingPsr {
                                    unit_id: act.target_id,
                                    extra_mod: 0,
                                    auto_fail: false,
                                    reason: "was pushed",
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // Pass 3: Resolve all queued PSRs + 20+ damage PSRs
    resolve_phase_psrs(board, units, &pending_psrs, rng, reports);

    outcomes
}
