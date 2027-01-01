//! Classic BattleTech / MegaMek Weapon GATOR To-Hit, Firing Resolution, Damage Transfer DAG,
//! Critical Hit Resolution, Piloting Skill Rolls (PSR), and Falling.

use serde::{Deserialize, Serialize};

use crate::board::{
    coords_distance, coords_translate, hit_side, is_in_arc, Board, FiringArc,
};
use crate::los::calculate_los;
use crate::rng::RngSource;
use crate::types::{
    cluster_hits, crit_count_for_roll, hit_location_kick, hit_location_normal, hit_location_punch,
    infantry_range_mod, quad_hit_location_kick, quad_hit_location_normal, quad_hit_location_punch,
    tank_hit_location, tank_motive_damage_level, tank_motive_side_mod, target_movement_modifier,
    CritSlotKind, Facing, HitSide, HitTable, Location, MoveMode, SystemCrit, TankCrit,
    TankHitEffect, UnitClass, WeaponKind,
};
use crate::unit::Unit;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToHitModifier {
    pub value: i32,
    pub desc: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToHitResult {
    pub impossible: bool,
    pub auto_fail: bool,
    pub value: i32,
    pub reason: Option<String>,
    pub modifiers: Vec<ToHitModifier>,
    pub hit_table: HitTable,
    pub hit_side: HitSide,
    pub partial_cover: bool,
    pub upper_cover: bool,
}

impl ToHitResult {
    pub fn impossible(reason: impl Into<String>) -> Self {
        Self {
            impossible: true,
            auto_fail: false,
            value: i32::MAX,
            reason: Some(reason.into()),
            modifiers: Vec::new(),
            hit_table: HitTable::Normal,
            hit_side: HitSide::Front,
            partial_cover: false,
            upper_cover: false,
        }
    }

    pub fn auto_fail(reason: impl Into<String>) -> Self {
        Self {
            impossible: false,
            auto_fail: true,
            value: 13,
            reason: Some(reason.into()),
            modifiers: Vec::new(),
            hit_table: HitTable::Normal,
            hit_side: HitSide::Front,
            partial_cover: false,
            upper_cover: false,
        }
    }

    pub fn is_valid(&self) -> bool {
        !self.impossible && !self.auto_fail
    }

    pub fn add_mod(&mut self, value: i32, desc: impl Into<String>) {
        self.value += value;
        self.modifiers.push(ToHitModifier {
            value,
            desc: desc.into(),
        });
    }
}

/// Exact MegaMek underwater range brackets `(min, short, med, long)` for the 17 IntroTech weapons.
/// Returns `None` if the weapon cannot fire underwater.
pub fn underwater_ranges(kind: WeaponKind) -> Option<(u8, u8, u8, u8)> {
    match kind {
        WeaponKind::SmallLaser => Some((0, 1, 2, 2)),
        WeaponKind::MediumLaser => Some((0, 2, 4, 6)),
        WeaponKind::LargeLaser => Some((0, 3, 6, 9)),
        WeaponKind::Ppc => Some((3, 4, 7, 10)),
        _ => None,
    }
}

/// Exact MegaMek attacker movement modifier (`Compute.getAttackerMovementModifier`).
pub fn attacker_movement_modifier(mode: MoveMode) -> i32 {
    match mode {
        MoveMode::None => 0,
        MoveMode::Walk => 1,
        MoveMode::Run => 2,
        MoveMode::Jump => 3,
    }
}

/// Exact MegaMek target hex woods modifier (`Compute.getTargetTerrainModifier`).
pub fn target_woods_modifier(board: &Board, target: &Unit) -> i32 {
    let Some(hex) = board.get(target.pos) else {
        return 0;
    };
    if hex.woods == 0 {
        return 0;
    }
    // Compute.java:3144: isAboveWoods = (target.relHeight() + 1 > foliage_elev)
    let rel_height = target.elevation + target.height();
    let foliage_top = if hex.foliage_elev > 0 {
        hex.foliage_elev as i32
    } else {
        2
    };
    if rel_height + 1 > foliage_top {
        return 0;
    }
    if hex.woods == 1 { 1 } else { hex.woods as i32 }
}

/// Compute exact MegaMek GATOR `ToHitResult` for `attacker.weapons[weapon_idx]` firing at `target`.
///
/// Matches `WeaponAttackAction.toHit` -> `ComputeToHit.toHitCalc` for 3025 IntroTech Biped Mechs.
pub fn calc_weapon_to_hit(
    board: &Board,
    attacker: &Unit,
    target: &Unit,
    weapon_idx: usize,
    is_secondary_target: bool,
    other_arm_fired_while_prone: bool,
) -> ToHitResult {
    if !attacker.is_alive() {
        return ToHitResult::impossible("Attacker destroyed");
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
    match attacker.unit_class {
        UnitClass::BipedMek | UnitClass::QuadMek => {
            if attacker.is_immobile() {
                return ToHitResult::impossible("Attacker is shut down or unconscious");
            }
            if attacker.sensor_hits() >= 2 {
                return ToHitResult::impossible("Attacker sensors destroyed");
            }
        }
        UnitClass::Vehicle => {
            if attacker.stunned_turns > 0 || attacker.pilot_dead {
                return ToHitResult::impossible("Attacker crew stunned or dead");
            }
            if attacker.sensor_hits() >= 4 {
                return ToHitResult::impossible("Attacker sensors destroyed");
            }
        }
        UnitClass::Infantry => {
            if attacker.infantry_shooting_strength() == 0 {
                return ToHitResult::impossible("No surviving troopers");
            }
        }
    }
    if weapon_idx >= attacker.weapons.len() {
        return ToHitResult::impossible("Invalid weapon index");
    }

    let w = &attacker.weapons[weapon_idx];
    let spec = w.kind.spec();
    let is_infantry_wpn = w.infantry_weapon.is_some();

    if w.destroyed
        || w.jammed
        || attacker.location_destroyed[w.location.idx()]
        || w.second_location
            .map(|sl| attacker.location_destroyed[sl.idx()])
            .unwrap_or(false)
    {
        return ToHitResult::impossible("Weapon destroyed or jammed");
    }
    if w.fired_this_round {
        return ToHitResult::impossible("Weapon already fired this round");
    }
    if !is_infantry_wpn && spec.uses_ammo() && attacker.ammo_shots_for(w.kind) == 0 {
        return ToHitResult::impossible("Out of ammo");
    }

    // Distance check
    let dist = coords_distance(attacker.pos, target.pos);
    if dist == 0 {
        return ToHitResult::impossible("Target in same hex");
    }

    // Firing arc check (`Mek`/`QuadMek`/`Tank`/`Infantry` `getWeaponArc` + `isSecondaryArcWeapon`)
    let arc = attacker.weapon_arc(weapon_idx);
    let arc_facing = attacker.weapon_facing(weapon_idx);
    if !is_in_arc(attacker.pos, arc_facing, target.pos, arc) {
        return ToHitResult::impossible("Target not in firing arc");
    }

    // Underwater & range check (`Compute.getRangeMods` / `Compute.getInfantryRangeMods`)
    let weapon_underwater =
        attacker.unit_class.is_mek() && attacker.is_location_wet(board, w.location);
    let target_hex = board.get(target.pos);
    let target_water = target_hex.map(|h| h.water).unwrap_or(0);
    let target_top = target.elevation + target.height();
    let target_in_partial_water = target_water > 0 && target.elevation < 0 && target_top >= 0;
    let target_underwater = target_water > 0 && target.elevation < 0 && target_top < 0;

    let (min_r, short_r, med_r, long_r) = if let Some(iw) = w.infantry_weapon {
        if target_underwater {
            return ToHitResult::impossible("Target underwater, but not weapon");
        }
        let ir = iw.spec().infantry_range;
        (0, ir, ir * 2, ir * 3)
    } else if weapon_underwater {
        let Some(wr) = underwater_ranges(w.kind) else {
            return ToHitResult::impossible("Weapon cannot fire underwater");
        };
        if !target_underwater && !target_in_partial_water {
            return ToHitResult::impossible("Weapon underwater, but not target");
        }
        wr
    } else if target_underwater {
        return ToHitResult::impossible("Target underwater, but not weapon");
    } else {
        (spec.min_range, spec.short_range, spec.med_range, spec.long_range)
    };

    // LOS check (height == 0 for Tanks, Infantry, and prone Meks; height == 1 for standing Meks)
    let los = calculate_los(
        board,
        attacker.pos,
        attacker.elevation,
        attacker.height() == 0,
        target.pos,
        target.elevation,
        target.height() == 0,
    );
    if !los.can_see {
        return ToHitResult::impossible("No line of sight");
    }

    if let Some(iw) = w.infantry_weapon {
        if infantry_range_mod(dist as u32, iw.spec().infantry_range).is_none() {
            return ToHitResult::auto_fail("Target out of range");
        }
    } else if dist > long_r as u16 {
        return ToHitResult::auto_fail("Target out of range");
    }

    // Attacker prone checks (`Compute.getProneMods`, Compute.java:2437-2486)
    if attacker.prone && attacker.unit_class.is_mek() {
        if attacker.unit_class == UnitClass::BipedMek {
            if attacker.location_destroyed[Location::RightArm.idx()]
                || attacker.location_destroyed[Location::LeftArm.idx()]
            {
                return ToHitResult::impossible("Prone Mech missing an arm cannot fire");
            }
            if w.location.is_leg() {
                return ToHitResult::impossible("Prone Mech cannot fire leg-mounted weapon");
            }
            if (w.location.is_arm()
                || w.second_location.map(|l| l.is_arm()).unwrap_or(false))
                && other_arm_fired_while_prone
            {
                return ToHitResult::impossible("Prone Mech already firing from other arm");
            }
        } else {
            // Quad prone: cannot fire leg-mounted weapons (none on Goliath/Scorpion), needs >= 3 intact legs
            if attacker.location_is_leg(w.location) {
                return ToHitResult::impossible("Prone Quad cannot fire leg-mounted weapon");
            }
            if attacker.destroyed_leg_count() > 1 {
                return ToHitResult::impossible("Prone Quad missing 2+ legs cannot fire");
            }
        }
    }

    // Start building GATOR ToHitResult
    let mut res = ToHitResult {
        impossible: false,
        auto_fail: false,
        value: attacker.gunnery as i32,
        reason: None,
        modifiers: vec![ToHitModifier {
            value: attacker.gunnery as i32,
            desc: "gunnery skill".to_string(),
        }],
        hit_table: HitTable::Normal,
        hit_side: hit_side(target.pos, target.facing, attacker.pos),
        partial_cover: false,
        upper_cover: false,
    };

    // 1. Attacker movement (`Compute.java:2797`: Infantry get 0 attacker movement mod!)
    if attacker.unit_class != UnitClass::Infantry {
        let amod = attacker_movement_modifier(attacker.moved_this_round);
        if amod != 0 {
            res.add_mod(amod, "attacker movement");
        }
    }

    // 2. Attacker prone (+2)
    if attacker.prone && attacker.unit_class.is_mek() {
        res.add_mod(2, "attacker is prone");
    }

    // 3. Secondary target (+1 forward arc, +2 non-forward arc)
    if is_secondary_target {
        let in_fwd = is_in_arc(
            attacker.pos,
            attacker.secondary_facing,
            target.pos,
            FiringArc::Forward,
        );
        let smod = if in_fwd { 1 } else { 2 };
        res.add_mod(smod, "secondary target");
    }

    // 4. Attacker heat firing modifier (Meks only)
    let hmod = attacker.heat_fire_modifier();
    if hmod != 0 {
        res.add_mod(hmod, "heat");
    }

    // 5. Attacker actuator, stabilizer & sensor damage (`Compute.getDamageWeaponMods`)
    match attacker.unit_class {
        UnitClass::BipedMek => {
            let act_loc = if w.second_location.is_some() {
                match w.location {
                    Location::LeftTorso => Location::LeftArm,
                    Location::RightTorso => Location::RightArm,
                    other => other,
                }
            } else {
                w.location
            };
            if act_loc.is_arm() {
                if attacker.bad_system_crits(SystemCrit::Shoulder, act_loc) > 0 {
                    res.add_mod(4, "shoulder actuator destroyed");
                } else {
                    let mut act_hits = 0i32;
                    if attacker.bad_system_crits(SystemCrit::UpperArm, act_loc) > 0 {
                        act_hits += 1;
                    }
                    if attacker.bad_system_crits(SystemCrit::LowerArm, act_loc) > 0 {
                        act_hits += 1;
                    }
                    if act_hits > 0 {
                        res.add_mod(act_hits, "destroyed arm actuators");
                    }
                }
            }
            if attacker.sensor_hits() > 0 {
                res.add_mod(2, "attacker sensors damaged");
            }
        }
        UnitClass::QuadMek => {
            if attacker.sensor_hits() > 0 {
                res.add_mod(2, "attacker sensors damaged");
            }
        }
        UnitClass::Vehicle => {
            if attacker.tank_stabilizer_hit[w.location.idx()] {
                // Exact ComputeAttackerToHitMods.java:366-369: doubles attacker movement modifier!
                let stab_mod = attacker_movement_modifier(attacker.moved_this_round);
                if stab_mod != 0 {
                    res.add_mod(stab_mod, "stabiliser damage");
                }
            }
            if attacker.tank_sensor_hits > 0 {
                res.add_mod(attacker.tank_sensor_hits as i32, "attacker sensors damaged");
            }
        }
        UnitClass::Infantry => {}
    }

    // 6. Target prone (`-2` adjacent, `+1` at range > 1)
    if target.prone {
        if dist <= 1 {
            res.add_mod(-2, "target prone and adjacent");
        } else {
            res.add_mod(1, "target prone");
        }
    }

    // 7. Target movement modifier (TMM) — immobile targets have TMM 0 + immobile -4 (not for Infantry)
    if target.is_immobile() && target.unit_class != UnitClass::Infantry {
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

    // 8. Range bracket + minimum range (`Compute.getRangeMods` / `Compute.getInfantryRangeMods`)
    if let Some(iw) = w.infantry_weapon {
        if let Some(rmod) = infantry_range_mod(dist as u32, iw.spec().infantry_range) {
            if rmod != 0 {
                res.add_mod(rmod, "infantry range");
            }
        }
    } else if dist <= short_r as u16 {
        if min_r > 0 && dist <= min_r as u16 {
            let min_pen = (min_r as i32 - dist as i32) + 1;
            res.add_mod(min_pen, "minimum range");
        }
    } else if dist <= med_r as u16 {
        res.add_mod(2, "medium range");
    } else {
        res.add_mod(4, "long range");
    }

    // 9. LOS intervening woods + partial cover (`LosEffects.losModifiers`)
    if los.light_woods > 0 {
        res.add_mod(los.light_woods as i32, "intervening light woods");
    }
    if los.heavy_woods > 0 {
        res.add_mod(los.heavy_woods as i32 * 2, "intervening heavy woods");
    }
    let has_los_cover = los.target_cover != 0;
    if has_los_cover {
        res.add_mod(1, "target has partial cover");
    }

    // 10. Target hex woods (`Compute.getTargetTerrainModifier`)
    let tw = target_woods_modifier(board, target);
    if tw > 0 {
        res.add_mod(tw, "target in woods");
    }

    // 11. Partial cover hit table & TW p.102 +1 water cover mod (ComputeTerrainMods.java:256-296)
    let water_partial = target.unit_class.is_mek()
        && target_in_partial_water
        && target_water == 1
        && target_top == 0
        && target.height() > 0;
    if has_los_cover || water_partial {
        res.partial_cover = true;
        res.hit_table = HitTable::PartialCover;
        if weapon_underwater && water_partial {
            res.upper_cover = true;
        } else if water_partial && !has_los_cover {
            res.add_mod(1, "target has partial cover (water)");
        }
    }

    res
}

/// Apply pilot hits and roll immediate consciousness checks (`Mek` TW p.41: 1..5 -> TN 3,5,7,10,11; 6 -> dead).
pub fn apply_pilot_damage(
    unit: &mut Unit,
    hits: u8,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if hits == 0 || unit.pilot_dead {
        return;
    }
    for _ in 0..hits {
        unit.pilot_hits = unit.pilot_hits.saturating_add(1);
        if unit.pilot_hits >= 6 {
            unit.pilot_dead = true;
            unit.pilot_unconscious = true;
            unit.destroyed = true;
            reports.push(format!("{} pilot killed (6 hits)!", unit.short_name));
            return;
        }
        let tn = match unit.pilot_hits {
            1 => 3,
            2 => 5,
            3 => 7,
            4 => 10,
            _ => 11,
        };
        if !unit.pilot_unconscious {
            let roll = rng.d6_2();
            if roll < tn {
                unit.pilot_unconscious = true;
                reports.push(format!(
                    "{} pilot takes hit ({}/6), consciousness roll {} < {} -> UNCONSCIOUS!",
                    unit.short_name, unit.pilot_hits, roll, tn
                ));
            } else {
                reports.push(format!(
                    "{} pilot takes hit ({}/6), consciousness roll {} >= {} -> stays conscious.",
                    unit.short_name, unit.pilot_hits, roll, tn
                ));
            }
        }
    }
}

/// Roll a Piloting Skill Roll (`Compute.getBasePilotingRoll` + extra_mod) matching Total Warfare
/// for both Biped and Quad BattleMechs (`QuadMek.java:460-520`).
pub fn compute_base_psr_tn(unit: &Unit) -> (i32, bool) {
    if !unit.unit_class.is_mek() {
        return (2, false);
    }
    let legs_gone = unit.destroyed_leg_count();
    let max_fail_legs = if unit.unit_class == UnitClass::QuadMek { 3 } else { 2 };
    if unit.pilot_unconscious || unit.pilot_dead || legs_gone >= max_fail_legs {
        return (99, true);
    }
    let mut tn = unit.piloting as i32;
    let gh = unit.gyro_hits();
    if gh == 1 {
        tn += 3;
    } else if gh >= 2 {
        return (99, true);
    }
    if unit.unit_class == UnitClass::QuadMek {
        if legs_gone == 0 {
            tn -= 2; // Quad 4-leg stability bonus
        } else if legs_gone == 2 {
            tn += 5;
        }
        for leg in [
            Location::RightLeg,
            Location::LeftLeg,
            Location::RightArm,
            Location::LeftArm,
        ] {
            if unit.location_destroyed[leg.idx()] {
                continue;
            }
            if unit.bad_system_crits(SystemCrit::Hip, leg) > 0 {
                tn += 2;
            } else {
                for act in [SystemCrit::UpperLeg, SystemCrit::LowerLeg, SystemCrit::Foot] {
                    if unit.has_system(act, leg) && !unit.has_working_system(act, leg) {
                        tn += 1;
                    }
                }
            }
        }
    } else {
        if legs_gone == 1 {
            tn += 5;
        }
        for leg in [Location::LeftLeg, Location::RightLeg] {
            if unit.location_destroyed[leg.idx()] {
                continue;
            }
            if unit.bad_system_crits(SystemCrit::Hip, leg) > 0 {
                tn += 2;
            } else {
                for act in [SystemCrit::UpperLeg, SystemCrit::LowerLeg, SystemCrit::Foot] {
                    if unit.has_system(act, leg) && !unit.has_working_system(act, leg) {
                        tn += 1;
                    }
                }
            }
        }
    }
    (tn, false)
}

/// Roll a PSR and apply a fall if failed. Returns true if passed (always true for Vehicles/Infantry).
pub fn roll_psr(
    board: &Board,
    unit: &mut Unit,
    extra_mod: i32,
    reason: &str,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) -> bool {
    if !unit.is_alive() || unit.prone || !unit.unit_class.is_mek() {
        return true;
    }
    let (base_tn, auto_fail) = compute_base_psr_tn(unit);
    let tn = base_tn + extra_mod;
    let passed = if auto_fail {
        reports.push(format!(
            "{} automatically fails PSR ({})!",
            unit.short_name, reason
        ));
        false
    } else {
        let roll = rng.d6_2();
        let ok = (roll as i32) >= tn;
        reports.push(format!(
            "{} PSR ({}): needs {}, rolled {} -> {}",
            unit.short_name,
            reason,
            tn,
            roll,
            if ok { "PASSED" } else { "FAILED" }
        ));
        ok
    };
    if !passed {
        apply_fall(board, unit, 0, extra_mod, rng, reports);
    }
    passed
}

/// Apply falling damage and prone state (`TWGameManager.doEntityFallsInto`).
pub fn apply_fall(
    board: &Board,
    unit: &mut Unit,
    levels_fallen: i32,
    psr_extra_mod: i32,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if !unit.is_alive() {
        return;
    }
    unit.prone = true;
    let facing_roll = rng.d6();
    let new_facing = unit.facing.rotate((facing_roll - 1) as i8);
    unit.facing = new_facing;
    unit.secondary_facing = new_facing;

    let hit_side = match facing_roll {
        1 => HitSide::Front,
        2 | 3 => HitSide::Right,
        4 => HitSide::Rear,
        _ => HitSide::Left,
    };

    // Total Warfare p.68: fall damage = ceil(weight / 10) * (levels_fallen + 1)
    let mut total_dmg = ((unit.weight as i32 + 9) / 10) * (levels_fallen.max(0) + 1);
    // Water halves falling damage (rounded down)
    let water = board.get(unit.pos).map(|h| h.water).unwrap_or(0);
    if water > 0 {
        total_dmg /= 2;
    }
    reports.push(format!(
        "{} falls (facing {}, {} side) for {} damage!",
        unit.short_name,
        new_facing.as_u8(),
        format!("{:?}", hit_side),
        total_dmg
    ));

    let mut rem = total_dmg;
    while rem > 0 && unit.is_alive() {
        let cluster = rem.min(5);
        rem -= cluster;
        let loc_roll = rng.d6_2();
        let (loc, rear, tac) = if unit.unit_class == UnitClass::QuadMek {
            quad_hit_location_normal(hit_side, loc_roll)
        } else {
            hit_location_normal(hit_side, loc_roll)
        };
        apply_damage(unit, loc, rear, cluster, tac, false, rng, reports);
        // Prone in water: hull breach check on wet location (TW p. 78)
        if water > 0 && unit.is_alive() && !unit.location_destroyed[loc.idx()] {
            let breach_roll = rng.d6_2();
            if breach_roll == 12 {
                reports.push(format!("  HULL BREACH in {}!", loc.abbr()));
                unit.destroy_location(loc);
            }
        }
    }

    // Seatbelt check: uses original PSR modifiers + levels_fallen (TWGameManager.java:24960-25027)
    if unit.is_alive() && !unit.pilot_unconscious {
        let (base_tn, auto_fail) = compute_base_psr_tn(unit);
        let tn = base_tn + psr_extra_mod + levels_fallen.max(0);
        let failed_belt = if auto_fail {
            true
        } else {
            (rng.d6_2() as i32) < tn
        };
        if failed_belt {
            apply_pilot_damage(unit, 1, rng, reports);
        }
    }
}

/// Deferred end-of-phase Piloting Skill Roll queued during Firing or Physical resolution
/// (`TWGameManager.java` `game.addPSR(...)` -> `resolvePilotingRolls()`).
#[derive(Debug, Clone)]
pub struct PendingPsr {
    pub unit_id: u32,
    pub extra_mod: i32,
    pub auto_fail: bool,
    pub reason: &'static str,
}

/// Request entry for simultaneous two-pass Firing Phase resolution (`resolve_firing_batch`).
#[derive(Debug, Clone)]
pub struct WeaponAttackRequest {
    pub attacker_id: u32,
    pub target_id: u32,
    pub weapon_idx: usize,
    pub is_secondary: bool,
    pub other_arm_fired_while_prone: bool,
    pub torso_twist: Option<i8>,
    pub aimed_location: Option<Location>,
}

/// Apply `dmg` points of damage to `unit` at `(start_loc, rear)` following the exact
/// BattleTech damage transfer DAG, location destruction, and critical hit resolution.
#[allow(clippy::too_many_arguments)]
pub fn apply_damage(
    unit: &mut Unit,
    start_loc: Location,
    rear: bool,
    dmg: i32,
    through_armor_crit: bool,
    is_internal_only: bool,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    apply_damage_with_psrs(
        unit,
        start_loc,
        rear,
        dmg,
        through_armor_crit,
        is_internal_only,
        None,
        rng,
        reports,
    );
}

/// Internal damage resolver that optionally appends triggered leg/gyro/actuator PSRs to `pending_psrs`.
#[allow(clippy::too_many_arguments)]
pub fn apply_damage_with_psrs(
    unit: &mut Unit,
    start_loc: Location,
    rear: bool,
    dmg: i32,
    through_armor_crit: bool,
    is_internal_only: bool,
    mut pending_psrs: Option<&mut Vec<PendingPsr>>,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if dmg <= 0 || !unit.is_alive() {
        return;
    }
    unit.damage_taken_this_phase += dmg;

    let mut remaining = dmg;
    let mut cur_loc = start_loc;
    let mut cur_rear = rear;

    // Head hits always inflict 1 pilot damage (even if absorbed by armor) unless internal-only ammo explosion
    if cur_loc == Location::Head && !is_internal_only {
        apply_pilot_damage(unit, 1, rng, reports);
        if !unit.is_alive() {
            return;
        }
    }

    let mut pending_crit_locs: Vec<Location> = Vec::new();
    if through_armor_crit && !unit.location_destroyed[cur_loc.idx()] {
        pending_crit_locs.push(cur_loc);
    }

    loop {
        if remaining <= 0 || !unit.is_alive() {
            break;
        }

        // If location is already destroyed, immediately transfer inward!
        if unit.location_destroyed[cur_loc.idx()] {
            if let Some(next_loc) = cur_loc.damage_transfer_next() {
                cur_loc = next_loc;
                continue;
            } else {
                unit.destroyed = true;
                break;
            }
        }

        // 0. MegaMek external searchlight check (`TWDamageManager.java:835-861`):
        //    Torso hits on a Mech with an intact searchlight roll 2d6 >= 7 to destroy it.
        if unit.has_searchlight
            && matches!(
                cur_loc,
                Location::CenterTorso | Location::RightTorso | Location::LeftTorso
            )
        {
            if rng.d6_2() >= 7 {
                unit.has_searchlight = false;
            }
        }

        let mut internal_dmg = remaining;

        // 1. Armor absorption (TW p. 123: external damage transferred inward hits armor first;
        //    only internal-only damage such as ammo explosions bypasses armor)
        if !is_internal_only {
            let armor_slot = if cur_rear {
                if let Some(ri) = cur_loc.rear_index() {
                    &mut unit.armor_rear[ri]
                } else {
                    &mut unit.armor_front[cur_loc.idx()]
                }
            } else {
                &mut unit.armor_front[cur_loc.idx()]
            };

            if *armor_slot > 0 {
                let absorbed = (*armor_slot).min(remaining);
                *armor_slot -= absorbed;
                internal_dmg = remaining - absorbed;
            }
        }

        if internal_dmg <= 0 {
            break;
        }

        // 2. Internal structure absorption
        let cur_is = unit.internal[cur_loc.idx()];
        let is_taken = cur_is.min(internal_dmg);
        unit.internal[cur_loc.idx()] = (cur_is - internal_dmg).max(0);
        let overflow = internal_dmg - is_taken;

        if unit.internal[cur_loc.idx()] <= 0 {
            reports.push(format!(
                "{} {} DESTROYED!",
                unit.short_name,
                cur_loc.abbr()
            ));
            let was_leg = unit.location_is_leg(cur_loc);
            // TW p. 123 / TWGameManager.damageEntity: destroying a non-vital location via internal
            // damage still rolls a critical hit check on that location before transferring overflow
            // (so ammo in the destroyed location can still explode!).
            if cur_loc != Location::CenterTorso
                && cur_loc != Location::Head
                && has_hittable_crit_slot(unit, cur_loc)
            {
                resolve_critical_check_with_psrs(
                    unit,
                    cur_loc,
                    pending_psrs.as_deref_mut(),
                    rng,
                    reports,
                );
            }
            unit.destroy_location(cur_loc);
            if was_leg && unit.is_alive() && unit.unit_class == UnitClass::BipedMek {
                if let Some(psrs) = pending_psrs.as_deref_mut() {
                    psrs.push(PendingPsr {
                        unit_id: unit.id,
                        extra_mod: 0,
                        auto_fail: true,
                        reason: "leg destroyed",
                    });
                }
            } else if was_leg && unit.is_alive() && unit.unit_class == UnitClass::QuadMek {
                if let Some(psrs) = pending_psrs.as_deref_mut() {
                    psrs.push(PendingPsr {
                        unit_id: unit.id,
                        extra_mod: 0,
                        auto_fail: unit.destroyed_leg_count() >= 2,
                        reason: "quad leg destroyed",
                    });
                }
            }
            if !unit.is_alive() {
                return;
            }
            // Transfer overflow damage inward along DAG (stays front unless originally rear torso)
            remaining = overflow;
            if let Some(next_loc) = cur_loc.damage_transfer_next() {
                cur_loc = next_loc;
                cur_rear = cur_rear && next_loc.rear_index().is_some();
                continue;
            } else {
                unit.destroyed = true;
                return;
            }
        } else {
            // Internal structure damaged but location survived -> trigger critical hit check!
            pending_crit_locs.push(cur_loc);
            break;
        }
    }

    // Resolve critical hit checks (note: if ammo explodes, recursively apply internal damage)
    for crit_loc in pending_crit_locs {
        if !unit.is_alive() || unit.location_destroyed[crit_loc.idx()] {
            continue;
        }
        resolve_critical_check_with_psrs(
            unit,
            crit_loc,
            pending_psrs.as_deref_mut(),
            rng,
            reports,
        );
    }
}

/// Roll 2d6 critical check on `loc` and apply resulting critical slot hits (matching TWGameManager).
pub fn resolve_critical_check(
    unit: &mut Unit,
    loc: Location,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    resolve_critical_check_with_psrs(unit, loc, None, rng, reports);
}

fn resolve_critical_check_with_psrs(
    unit: &mut Unit,
    loc: Location,
    mut pending_psrs: Option<&mut Vec<PendingPsr>>,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if !unit.is_alive() || unit.location_destroyed[loc.idx()] {
        return;
    }
    let roll = rng.d6_2();
    let count = crit_count_for_roll(roll);
    if count == 0 {
        return;
    }

    // Roll of 12 on Head, Arms, or Legs blows off the entire location!
    if roll == 12 && (loc == Location::Head || loc.is_arm() || loc.is_leg()) {
        reports.push(format!(
            "{} {} suffers critical roll 12 -> LIMB BLOWN OFF!",
            unit.short_name,
            loc.abbr()
        ));
        let was_leg = loc.is_leg();
        unit.destroy_location(loc);
        if was_leg && unit.is_alive() {
            if let Some(psrs) = pending_psrs.as_deref_mut() {
                psrs.push(PendingPsr {
                    unit_id: unit.id,
                    extra_mod: 0,
                    auto_fail: true,
                    reason: "leg destroyed",
                });
            }
        }
        return;
    }

    let mut target_loc = loc;
    for _ in 0..count {
        if !unit.is_alive() {
            return;
        }
        // Find a location with at least 1 hittable slot (transferring inward if empty!)
        while !has_hittable_crit_slot(unit, target_loc) {
            if let Some(next) = target_loc.damage_transfer_next() {
                target_loc = next;
            } else {
                return;
            }
        }

        let n_slots = unit.crits[target_loc.idx()].len();
        let chosen_idx = loop {
            // MegaMek uses `Compute.randomInt(entity.getNumberOfCriticalSlots(loc))` (bound 6 or 12)
            let idx = rng.random_int(n_slots as u32) as usize;
            if idx < n_slots && unit.crits[target_loc.idx()][idx].is_rollable() {
                break idx;
            }
        };

        let slot_kind = unit.crits[target_loc.idx()][chosen_idx].kind;
        unit.mark_crit_hit(target_loc, chosen_idx);

        reports.push(format!(
            "{} critical hit in {} slot {}: {:?}",
            unit.short_name,
            target_loc.abbr(),
            chosen_idx,
            slot_kind
        ));

        match slot_kind {
            CritSlotKind::Ammo(aidx) => {
                let equip_idx = aidx as usize;
                if equip_idx < unit.ammo_bins.len() {
                    let bin = &mut unit.ammo_bins[equip_idx];
                    if !bin.exploded && bin.shots_left > 0 {
                        let shots = bin.shots_left as i32;
                        let dmg_per_shot = bin.kind.spec().ammo_explosion_damage_per_shot();
                        let exp_dmg = shots * dmg_per_shot;
                        bin.shots_left = 0;
                        bin.exploded = true;
                        bin.destroyed = true;
                        reports.push(format!(
                            "BOOM! {} {:?} ammo explodes in {} for {} internal damage!",
                            unit.short_name,
                            bin.kind,
                            target_loc.abbr(),
                            exp_dmg
                        ));
                        // TW / MegaMek applies 2 pilot hits BEFORE applying internal explosion damage
                        apply_pilot_damage(unit, 2, rng, reports);
                        apply_damage_with_psrs(
                            unit,
                            target_loc,
                            false,
                            exp_dmg,
                            false,
                            true,
                            pending_psrs.as_deref_mut(),
                            rng,
                            reports,
                        );
                    }
                }
            }
            CritSlotKind::System(SystemCrit::Gyro) => {
                if unit.is_alive() {
                    let destroyed = unit.gyro_hits() >= 2;
                    if destroyed {
                        reports.push(format!("{} GYRO DESTROYED!", unit.short_name));
                    }
                    if let Some(psrs) = pending_psrs.as_deref_mut() {
                        psrs.push(PendingPsr {
                            unit_id: unit.id,
                            extra_mod: 0,
                            auto_fail: destroyed,
                            reason: if destroyed { "gyro destroyed" } else { "gyro hit" },
                        });
                    } else if destroyed {
                        unit.prone = true;
                    }
                }
            }
            CritSlotKind::System(SystemCrit::Hip) => {
                if unit.is_alive() {
                    if let Some(psrs) = pending_psrs.as_deref_mut() {
                        psrs.push(PendingPsr {
                            unit_id: unit.id,
                            extra_mod: 0,
                            auto_fail: false,
                            reason: "hip actuator hit",
                        });
                    }
                }
            }
            CritSlotKind::System(SystemCrit::UpperLeg | SystemCrit::LowerLeg | SystemCrit::Foot) => {
                if unit.is_alive() {
                    if let Some(psrs) = pending_psrs.as_deref_mut() {
                        psrs.push(PendingPsr {
                            unit_id: unit.id,
                            extra_mod: 0,
                            auto_fail: false,
                            reason: "leg/foot actuator hit",
                        });
                    }
                }
            }
            CritSlotKind::System(SystemCrit::Engine) => {
                if unit.engine_hits() >= 3 {
                    unit.destroyed = true;
                    reports.push(format!("{} ENGINE DESTROYED!", unit.short_name));
                    return;
                }
            }
            _ => {}
        }
    }
}

fn has_hittable_crit_slot(unit: &Unit, loc: Location) -> bool {
    if unit.location_destroyed[loc.idx()] {
        return false;
    }
    unit.crits[loc.idx()].iter().any(|s| s.is_rollable())
}

/// Resolve a single weapon attack from `attacker.weapons[weapon_idx]` against `target`.
/// Consumes ammo, adds weapon heat to `attacker.heat_buildup`, marks weapon/arm/leg fired,
/// and applies hits/clusters/damage/crits to `target`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_weapon_attack(
    board: &Board,
    attacker: &mut Unit,
    target: &mut Unit,
    weapon_idx: usize,
    is_secondary: bool,
    other_arm_fired_while_prone: bool,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) -> bool {
    let to_hit = calc_weapon_to_hit(
        board,
        attacker,
        target,
        weapon_idx,
        is_secondary,
        other_arm_fired_while_prone,
    );
    if to_hit.impossible {
        return false;
    }

    let w_kind = attacker.weapons[weapon_idx].kind;
    let w_loc = attacker.weapons[weapon_idx].location;
    let w_second_loc = attacker.weapons[weapon_idx].second_location;
    let spec = w_kind.spec();

    // Mark fired, add heat, consume ammo
    attacker.weapons[weapon_idx].fired_this_round = true;
    attacker.heat_buildup += spec.heat;
    if spec.uses_ammo() {
        attacker.consume_ammo(w_kind);
    }
    if w_loc == Location::LeftArm || w_second_loc == Some(Location::LeftArm) {
        attacker.arm_fired_this_round[0] = true;
    }
    if w_loc == Location::RightArm || w_second_loc == Some(Location::RightArm) {
        attacker.arm_fired_this_round[1] = true;
    }
    if w_loc == Location::LeftLeg {
        attacker.leg_fired_this_round[0] = true;
    }
    if w_loc == Location::RightLeg {
        attacker.leg_fired_this_round[1] = true;
    }

    if to_hit.auto_fail || to_hit.value > 12 {
        reports.push(format!(
            "{} fires {:?} at {} (needs {} -> auto-miss).",
            attacker.short_name, w_kind, target.short_name, to_hit.value
        ));
        return false;
    }

    let hit_roll = rng.d6_2();
    if (hit_roll as i32) < to_hit.value {
        reports.push(format!(
            "{} fires {:?} at {} (needs {}, rolled {} -> MISS).",
            attacker.short_name, w_kind, target.short_name, to_hit.value, hit_roll
        ));
        return false;
    }

    reports.push(format!(
        "{} fires {:?} at {} (needs {}, rolled {} -> HIT!).",
        attacker.short_name, w_kind, target.short_name, to_hit.value, hit_roll
    ));

    // Apply damage according to weapon class (direct fire vs SRM vs LRM)
    if spec.is_lrm() {
        let cluster_roll = rng.d6_2();
        let missiles = cluster_hits(spec.rack_size, cluster_roll) as i32;
        let mut rem = missiles;
        while rem > 0 && target.is_alive() {
            let group = rem.min(5);
            rem -= group;
            apply_single_weapon_hit(target, &to_hit, group, rng, reports);
        }
    } else if spec.is_srm() {
        let cluster_roll = rng.d6_2();
        let missiles = cluster_hits(spec.rack_size, cluster_roll);
        for _ in 0..missiles {
            if !target.is_alive() {
                break;
            }
            apply_single_weapon_hit(target, &to_hit, 2, rng, reports);
        }
    } else {
        // Direct fire weapon (including Flamer default 2 damage)
        apply_single_weapon_hit(target, &to_hit, spec.damage, rng, reports);
    }
    true
}

/// Roll one hit location under `to_hit.hit_table` / `to_hit.hit_side` and apply damage (blocking legs under partial cover).
pub fn apply_single_weapon_hit(
    target: &mut Unit,
    to_hit: &ToHitResult,
    dmg: i32,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    apply_single_weapon_hit_with_psrs(target, to_hit, dmg, None, rng, reports);
}

/// Same as `apply_single_weapon_hit` while recording triggered leg/gyro/actuator PSRs in `pending_psrs`.
pub fn apply_single_weapon_hit_with_psrs(
    target: &mut Unit,
    to_hit: &ToHitResult,
    dmg: i32,
    pending_psrs: Option<&mut Vec<PendingPsr>>,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    apply_single_weapon_hit_aimed(target, to_hit, dmg, None, pending_psrs, rng, reports);
}

/// Exact MegaMek `Tank.getCriticalEffect` (`Tank.java:1827-2050`) + effect application.
pub fn resolve_tank_critical(
    target: &mut Unit,
    loc: Location,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if !target.is_alive() || target.unit_class != UnitClass::Vehicle {
        return;
    }
    let roll = rng.d6_2();
    if roll < 6 {
        return;
    }
    let has_unjammed_wpn = |u: &Unit, l: Location| {
        u.weapons
            .iter()
            .any(|w| w.location == l && !w.destroyed && !w.jammed)
    };
    let has_any_wpn = |u: &Unit, l: Location| {
        u.weapons.iter().any(|w| w.location == l && !w.destroyed)
    };
    let has_loc_wpn = |u: &Unit, l: Location| u.weapons.iter().any(|w| w.location == l);
    let has_live_ammo = |u: &Unit| u.ammo_bins.iter().any(|b| !b.destroyed && b.shots_left > 0);

    let mut chosen = TankCrit::None;
    for pass in 0..2 {
        let mut r = if pass == 0 { roll } else { 6 };
        // Fall-through table matching `Tank.getCriticalEffect`
        if loc == Location::CenterTorso {
            // Tank.LOC_FRONT = 1
            while r <= 12 {
                match r {
                    6 if !target.pilot_dead => {
                        chosen = if !target.driver_hit {
                            TankCrit::Driver
                        } else if !target.commander_hit {
                            TankCrit::CrewStunned
                        } else {
                            TankCrit::CrewKilled
                        };
                        break;
                    }
                    7 if has_unjammed_wpn(target, loc) => {
                        chosen = TankCrit::WeaponJam;
                        break;
                    }
                    8 if !target.tank_stabilizer_hit[loc.idx()] && has_loc_wpn(target, loc) => {
                        chosen = TankCrit::Stabilizer;
                        break;
                    }
                    9 if target.tank_sensor_hits < 4 => {
                        chosen = TankCrit::Sensor;
                        break;
                    }
                    10 if !target.pilot_dead => {
                        chosen = if !target.commander_hit {
                            TankCrit::Commander
                        } else if !target.driver_hit {
                            TankCrit::CrewStunned
                        } else {
                            TankCrit::CrewKilled
                        };
                        break;
                    }
                    11 if has_any_wpn(target, loc) => {
                        chosen = TankCrit::WeaponDestroyed;
                        break;
                    }
                    12 if !target.pilot_dead => {
                        chosen = TankCrit::CrewKilled;
                        break;
                    }
                    _ => r += 1,
                }
            }
        } else if loc == Location::RightArm {
            // Tank.LOC_REAR = 4
            while r <= 12 {
                match r {
                    6 if has_unjammed_wpn(target, loc) => {
                        chosen = TankCrit::WeaponJam;
                        break;
                    }
                    8 if !target.tank_stabilizer_hit[loc.idx()] && has_loc_wpn(target, loc) => {
                        chosen = TankCrit::Stabilizer;
                        break;
                    }
                    9 if has_any_wpn(target, loc) => {
                        chosen = TankCrit::WeaponDestroyed;
                        break;
                    }
                    10 if !target.tank_engine_hit => {
                        chosen = TankCrit::Engine;
                        break;
                    }
                    11 if has_live_ammo(target) => {
                        chosen = TankCrit::Ammo;
                        break;
                    }
                    12 => {
                        if !target.is_ice_engine && !target.tank_engine_hit {
                            chosen = TankCrit::Engine;
                        } else if target.is_ice_engine {
                            chosen = TankCrit::FuelTank;
                        }
                        break;
                    }
                    _ => r += 1,
                }
            }
        } else if loc == Location::LeftArm {
            // Tank.LOC_TURRET = 5
            while r <= 12 {
                match r {
                    6 if !target.tank_stabilizer_hit[loc.idx()] && has_loc_wpn(target, loc) => {
                        chosen = TankCrit::Stabilizer;
                        break;
                    }
                    7 if !target.turret_locked => {
                        chosen = TankCrit::TurretJam;
                        break;
                    }
                    8 if has_unjammed_wpn(target, loc) => {
                        chosen = TankCrit::WeaponJam;
                        break;
                    }
                    9 if !target.turret_locked => {
                        chosen = TankCrit::TurretLock;
                        break;
                    }
                    10 if has_any_wpn(target, loc) => {
                        chosen = TankCrit::WeaponDestroyed;
                        break;
                    }
                    11 if has_live_ammo(target) => {
                        chosen = TankCrit::Ammo;
                        break;
                    }
                    12 => {
                        chosen = TankCrit::TurretDestroyed;
                        break;
                    }
                    _ => r += 1,
                }
            }
        } else {
            // Tank.LOC_RIGHT (2) / LOC_LEFT (3)
            while r <= 12 {
                match r {
                    7 if has_unjammed_wpn(target, loc) => {
                        chosen = TankCrit::WeaponJam;
                        break;
                    }
                    8 if !target.pilot_dead => {
                        chosen = if target.commander_hit && target.driver_hit {
                            TankCrit::CrewKilled
                        } else {
                            TankCrit::CrewStunned
                        };
                        break;
                    }
                    9 if !target.tank_stabilizer_hit[loc.idx()] && has_loc_wpn(target, loc) => {
                        chosen = TankCrit::Stabilizer;
                        break;
                    }
                    10 if has_any_wpn(target, loc) => {
                        chosen = TankCrit::WeaponDestroyed;
                        break;
                    }
                    11 if !target.tank_engine_hit => {
                        chosen = TankCrit::Engine;
                        break;
                    }
                    12 => {
                        if !target.is_ice_engine && !target.tank_engine_hit {
                            chosen = TankCrit::Engine;
                        } else if target.is_ice_engine {
                            chosen = TankCrit::FuelTank;
                        }
                        break;
                    }
                    _ => r += 1,
                }
            }
        }
        if chosen != TankCrit::None {
            break;
        }
    }

    match chosen {
        TankCrit::None => {}
        TankCrit::Driver => {
            target.driver_hit = true;
            reports.push(format!("{} Tank CRIT: Driver Hit!", target.short_name));
        }
        TankCrit::Commander => {
            target.commander_hit = true;
            reports.push(format!("{} Tank CRIT: Commander Hit!", target.short_name));
        }
        TankCrit::CrewStunned => {
            target.stunned_turns = target.stunned_turns.max(2);
            reports.push(format!("{} Tank CRIT: Crew Stunned!", target.short_name));
        }
        TankCrit::CrewKilled => {
            target.pilot_dead = true;
            target.destroyed = true;
            reports.push(format!("{} Tank CRIT: Crew Killed -> DESTROYED!", target.short_name));
        }
        TankCrit::WeaponJam => {
            if let Some(w) = target
                .weapons
                .iter_mut()
                .find(|w| w.location == loc && !w.destroyed && !w.jammed)
            {
                w.jammed = true;
                reports.push(format!("{} Tank CRIT: Weapon Jammed!", target.short_name));
            }
        }
        TankCrit::WeaponDestroyed => {
            if let Some(w) = target
                .weapons
                .iter_mut()
                .find(|w| w.location == loc && !w.destroyed)
            {
                w.destroyed = true;
                reports.push(format!("{} Tank CRIT: Weapon Destroyed!", target.short_name));
            }
        }
        TankCrit::Stabilizer => {
            target.tank_stabilizer_hit[loc.idx()] = true;
            reports.push(format!("{} Tank CRIT: Stabilizer Hit!", target.short_name));
        }
        TankCrit::Sensor => {
            target.tank_sensor_hits = (target.tank_sensor_hits + 1).min(4);
            reports.push(format!("{} Tank CRIT: Sensor Hit!", target.short_name));
        }
        TankCrit::TurretJam | TankCrit::TurretLock => {
            target.turret_locked = true;
            reports.push(format!("{} Tank CRIT: Turret Locked!", target.short_name));
        }
        TankCrit::TurretDestroyed => {
            target.turret_locked = true;
            target.armor_front[Location::LeftArm.idx()] = 0;
            for w in &mut target.weapons {
                if w.location == Location::LeftArm {
                    w.destroyed = true;
                }
            }
            reports.push(format!("{} Tank CRIT: Turret Blown Off!", target.short_name));
        }
        TankCrit::Engine => {
            target.tank_engine_hit = true;
            target.immobilized = true;
            reports.push(format!("{} Tank CRIT: Engine Hit -> IMMOBILIZED!", target.short_name));
        }
        TankCrit::Ammo | TankCrit::FuelTank => {
            target.destroyed = true;
            reports.push(format!(
                "{} Tank CRIT: {:?} EXPLOSION -> DESTROYED!",
                target.short_name, chosen
            ));
        }
    }
}

/// Apply direct damage to a Conventional Infantry platoon matching `Compute.directBlowInfantryDamage`.
#[allow(clippy::too_many_arguments)]
pub fn apply_infantry_damage(
    board: &Board,
    target: &mut Unit,
    raw_dmg: i32,
    weapon_kind: Option<WeaponKind>,
    is_infantry_attacker: bool,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if !target.is_alive() || target.unit_class != UnitClass::Infantry {
        return;
    }
    let hex = board.get(target.pos);
    let in_open = hex.map(|h| h.woods == 0 && !h.rough).unwrap_or(true);

    let base_troopers: f64 = if is_infantry_attacker {
        raw_dmg.max(0) as f64
    } else if let Some(wk) = weapon_kind {
        match wk {
            WeaponKind::MachineGun => rng.d6_2() as f64,
            WeaponKind::Flamer => {
                (rng.d6_2() as i32 + rng.d6_2() as i32) as f64
            }
            WeaponKind::SmallLaser => rng.d6() as f64,
            wk if wk.spec().is_cluster => (raw_dmg as f64) / 5.0,
            _ => (raw_dmg as f64) / 10.0,
        }
    } else {
        // Physical attack vs infantry: ceil(dmg / 10)
        (raw_dmg as f64) / 10.0
    };

    let scaled = if in_open {
        base_troopers * 2.0
    } else {
        base_troopers
    };
    let casualties = scaled.ceil().max(0.0) as i32;
    if casualties <= 0 {
        return;
    }
    target.internal[0] = (target.internal[0] - casualties).max(0);
    target.weight_tons = target.current_weight_tons();
    reports.push(format!(
        "{} takes {} trooper casualties ({} remaining){}.",
        target.short_name,
        casualties,
        target.internal[0],
        if in_open { " [2x open]" } else { "" }
    ));
    if target.internal[0] <= 0 {
        target.destroyed = true;
        target.pilot_dead = true;
        reports.push(format!("{} platoon ELIMINATED!", target.short_name));
    }
}

/// Exact hit-location & damage dispatch for BipedMek, QuadMek, Vehicle, and Infantry targets.
#[allow(clippy::too_many_arguments)]
pub fn apply_single_weapon_hit_aimed(
    target: &mut Unit,
    to_hit: &ToHitResult,
    dmg: i32,
    aimed_location: Option<Location>,
    pending_psrs: Option<&mut Vec<PendingPsr>>,
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    if !target.is_alive() || dmg <= 0 {
        return;
    }

    // Combat Vehicle damage & motive/crit resolution (`Tank.java:1165-1280`)
    if target.unit_class == UnitClass::Vehicle {
        let r = rng.d6_2();
        let (loc, effect) = tank_hit_location(to_hit.hit_side, target.has_turret, r);
        target.damage_taken_this_phase += dmg;
        let mut internal_dmg = dmg;
        if target.armor_front[loc.idx()] > 0 {
            let absorbed = target.armor_front[loc.idx()].min(dmg);
            target.armor_front[loc.idx()] -= absorbed;
            internal_dmg = dmg - absorbed;
        }
        let mut trigger_crit = effect == TankHitEffect::Critical;
        if internal_dmg > 0 {
            target.internal[loc.idx()] = (target.internal[loc.idx()] - internal_dmg).max(0);
            if target.internal[loc.idx()] <= 0 {
                reports.push(format!(
                    "{} {} internal breached -> VEHICLE DESTROYED!",
                    target.short_name,
                    loc.abbr()
                ));
                target.destroy_location(loc);
                return;
            }
            trigger_crit = true;
        }
        if effect == TankHitEffect::MotiveDamage && target.is_alive() {
            let m_roll = rng.d6_2() as i32
                + tank_motive_side_mod(to_hit.hit_side)
                + target.move_mode.tank_motive_type_mod();
            let level = tank_motive_damage_level(m_roll);
            if level > 0 {
                target.apply_tank_motive_damage(level);
                reports.push(format!(
                    "{} suffers motive damage level {} (roll {}) -> MP={}",
                    target.short_name,
                    level,
                    m_roll,
                    target.effective_walk_mp()
                ));
            }
        }
        if trigger_crit && target.is_alive() {
            resolve_tank_critical(target, loc, rng, reports);
        }
        return;
    }

    // Infantry fallback (direct trooper damage when called outside batch helper)
    if target.unit_class == UnitClass::Infantry {
        let casualties = ((dmg as f64) / 10.0).ceil().max(1.0) as i32;
        target.internal[0] = (target.internal[0] - casualties).max(0);
        target.weight_tons = target.current_weight_tons();
        if target.internal[0] <= 0 {
            target.destroyed = true;
            target.pilot_dead = true;
        }
        return;
    }

    if let Some(aim_loc) = aimed_location {
        let aim_roll = rng.d6_2();
        if (6..=8).contains(&aim_roll) {
            let rear = matches!(to_hit.hit_side, HitSide::Rear);
            apply_damage_with_psrs(target, aim_loc, rear, dmg, false, false, pending_psrs, rng, reports);
            return;
        }
    }
    let is_quad = target.unit_class == UnitClass::QuadMek;
    match to_hit.hit_table {
        HitTable::Punch => {
            let r = rng.d6();
            let (loc, rear) = if is_quad {
                quad_hit_location_punch(to_hit.hit_side, r)
            } else {
                hit_location_punch(to_hit.hit_side, r)
            };
            apply_damage_with_psrs(target, loc, rear, dmg, false, false, pending_psrs, rng, reports);
        }
        HitTable::Kick => {
            let r = rng.d6();
            let (loc, rear) = if is_quad {
                quad_hit_location_kick(to_hit.hit_side, r)
            } else {
                hit_location_kick(to_hit.hit_side, r)
            };
            apply_damage_with_psrs(target, loc, rear, dmg, false, false, pending_psrs, rng, reports);
        }
        HitTable::Normal | HitTable::PartialCover => {
            let r = rng.d6_2();
            let (loc, rear, tac) = if is_quad {
                quad_hit_location_normal(to_hit.hit_side, r)
            } else {
                hit_location_normal(to_hit.hit_side, r)
            };
            if to_hit.partial_cover {
                let is_leg = target.location_is_leg(loc);
                if to_hit.upper_cover && !is_leg {
                    reports.push(format!(
                        "  Hit on {} blocked by water surface cover.",
                        loc.abbr()
                    ));
                    return;
                }
                if !to_hit.upper_cover && is_leg {
                    reports.push(format!(
                        "  Hit on {} absorbed by partial cover.",
                        loc.abbr()
                    ));
                    return;
                }
            }
            apply_damage_with_psrs(target, loc, rear, dmg, tac, false, pending_psrs, rng, reports);
        }
    }
}

/// Resolve all deferred end-of-phase Piloting Skill Rolls (`TWGameManager.checkForPSRFromDamage`
/// + `resolvePilotingRolls`): checks `20+ damage` PSR, combines cumulative extra modifiers per
/// entity, and halts further rolls for an entity as soon as it falls.
pub fn resolve_phase_psrs(
    board: &Board,
    units: &mut [Unit],
    pending_psrs: &[PendingPsr],
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) {
    for u in units.iter_mut() {
        let dmg_phase = u.damage_taken_this_phase;
        u.damage_taken_this_phase = 0;
        if !u.is_alive() || u.prone || !u.unit_class.is_mek() {
            continue;
        }
        let mut rolls: Vec<(i32, bool, &'static str)> = pending_psrs
            .iter()
            .filter(|p| p.unit_id == u.id)
            .map(|p| (p.extra_mod, p.auto_fail, p.reason))
            .collect();
        if dmg_phase >= 20 {
            rolls.push((1, false, "20+ damage in phase"));
        }
        if rolls.is_empty() {
            continue;
        }

        let (base_tn, base_auto_fail) = compute_base_psr_tn(u);
        // Cumulative modifiers & automatic-fail reasons from all queued PSRs for this entity apply
        // to every PSR (`TWGameManager.java:17918-17924`)
        let total_extra: i32 = rolls.iter().map(|r| r.0).sum();
        let any_auto_fail = base_auto_fail || rolls.iter().any(|r| r.1);
        if any_auto_fail {
            let reason = rolls
                .iter()
                .find(|r| r.1)
                .map(|r| r.2)
                .unwrap_or(rolls[0].2);
            reports.push(format!(
                "{} automatically fails PSR ({})!",
                u.short_name, reason
            ));
            apply_fall(board, u, 0, total_extra, rng, reports);
            continue;
        }

        for (_em, _psr_auto_fail, reason) in rolls {
            if !u.is_alive() || u.prone {
                break;
            }
            let tn = base_tn + total_extra;
            let roll = rng.d6_2();
            let ok = (roll as i32) >= tn;
            reports.push(format!(
                "{} PSR ({}): needs {}, rolled {} -> {}",
                u.short_name,
                reason,
                tn,
                roll,
                if ok { "PASSED" } else { "FAILED" }
            ));
            if !ok {
                apply_fall(board, u, 0, total_extra, rng, reports);
                break;
            }
        }
    }
}

/// Exact two-pass simultaneous Firing Phase resolution matching `TWPhaseEndManager.case FIRING`:
/// - Pass 1 (`resolveOnlyWeaponAttacks` / `WeaponHandler` ctor): compute `ToHitResult`, mark weapon
///   fired, add heat, consume ammo, and pre-roll `2d6` to-hit for every declared weapon attack.
/// - Pass 2 (`handleAttacks`): resolve cluster counts, hit locations, damage, crits, and queue PSRs.
/// - Pass 3 (`checkForPSRFromDamage` + `resolvePilotingRolls`): resolve all queued + 20-dmg PSRs.
///
/// Returns `(attacker_id, target_id, weapon_idx, hit)` for each request.
pub fn resolve_firing_batch(
    board: &Board,
    units: &mut [Unit],
    attacks: &[WeaponAttackRequest],
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) -> Vec<(u32, u32, usize, bool)> {
    for u in units.iter_mut() {
        u.damage_taken_this_phase = 0;
    }

    struct PreparedShot {
        ai: usize,
        ti: usize,
        attacker_id: u32,
        target_id: u32,
        weapon_idx: usize,
        kind: WeaponKind,
        is_infantry_wpn: bool,
        infantry_shooters: u8,
        infantry_dmg_per_trooper: f64,
        to_hit: ToHitResult,
        hit_roll: u8,
        aimed_location: Option<Location>,
    }

    // Apply any requested torso twists before computing firing arcs (simultaneous declarations)
    for atk in attacks {
        if let Some(tw) = atk.torso_twist {
            if let Some(ai) = units.iter().position(|u| u.id == atk.attacker_id) {
                if units[ai].can_change_secondary_facing() {
                    let f = units[ai].facing;
                    units[ai].secondary_facing = f.rotate(tw);
                }
            }
        }
    }

    // Pass 1: Pre-compute to-hit, spend heat/ammo, and roll 2d6 to-hit UP FRONT!
    let mut prepared: Vec<PreparedShot> = Vec::with_capacity(attacks.len());
    for atk in attacks {
        let Some(ai) = units.iter().position(|u| u.id == atk.attacker_id) else {
            continue;
        };
        let Some(ti) = units.iter().position(|u| u.id == atk.target_id) else {
            continue;
        };
        if ai == ti || atk.weapon_idx >= units[ai].weapons.len() {
            continue;
        }
        let to_hit = calc_weapon_to_hit(
            board,
            &units[ai],
            &units[ti],
            atk.weapon_idx,
            atk.is_secondary,
            atk.other_arm_fired_while_prone,
        );
        if to_hit.impossible {
            continue;
        }

        let w_kind = units[ai].weapons[atk.weapon_idx].kind;
        let is_infantry_wpn = units[ai].weapons[atk.weapon_idx].infantry_weapon.is_some();
        let inf_shooters = units[ai].infantry_shooting_strength();
        let inf_dpt = units[ai].infantry_damage_per_trooper;
        let w_loc = units[ai].weapons[atk.weapon_idx].location;
        let w_second_loc = units[ai].weapons[atk.weapon_idx].second_location;
        let spec = w_kind.spec();

        units[ai].weapons[atk.weapon_idx].fired_this_round = true;
        if units[ai].unit_class.is_mek() {
            units[ai].heat_buildup += spec.heat;
            if w_loc == Location::LeftArm || w_second_loc == Some(Location::LeftArm) {
                units[ai].arm_fired_this_round[0] = true;
            }
            if w_loc == Location::RightArm || w_second_loc == Some(Location::RightArm) {
                units[ai].arm_fired_this_round[1] = true;
            }
            if w_loc == Location::LeftLeg {
                units[ai].leg_fired_this_round[0] = true;
            }
            if w_loc == Location::RightLeg {
                units[ai].leg_fired_this_round[1] = true;
            }
        }
        if !is_infantry_wpn && spec.uses_ammo() {
            units[ai].consume_ammo(w_kind);
        }

        let hit_roll = rng.d6_2();
        prepared.push(PreparedShot {
            ai,
            ti,
            attacker_id: atk.attacker_id,
            target_id: atk.target_id,
            weapon_idx: atk.weapon_idx,
            kind: w_kind,
            is_infantry_wpn,
            infantry_shooters: inf_shooters,
            infantry_dmg_per_trooper: inf_dpt,
            to_hit,
            hit_roll,
            aimed_location: atk.aimed_location,
        });
    }

    // Pass 2: Resolve hits, clusters, damage, crits, and queue PSRs
    let mut pending_psrs: Vec<PendingPsr> = Vec::new();
    let mut outcomes: Vec<(u32, u32, usize, bool)> = Vec::with_capacity(prepared.len());

    for shot in prepared {
        let a_name = units[shot.ai].short_name.clone();
        let t_name = units[shot.ti].short_name.clone();
        let spec = shot.kind.spec();

        if shot.to_hit.auto_fail
            || shot.to_hit.value > 12
            || (shot.hit_roll as i32) < shot.to_hit.value
        {
            reports.push(format!(
                "{} fires {} at {} (needs {}, rolled {} -> MISS).",
                a_name,
                if shot.is_infantry_wpn {
                    "Infantry"
                } else {
                    spec.name
                },
                t_name,
                shot.to_hit.value,
                shot.hit_roll
            ));
            outcomes.push((shot.attacker_id, shot.target_id, shot.weapon_idx, false));
            continue;
        }

        reports.push(format!(
            "{} fires {} at {} (needs {}, rolled {} -> HIT!).",
            a_name,
            if shot.is_infantry_wpn {
                "Infantry"
            } else {
                spec.name
            },
            t_name,
            shot.to_hit.value,
            shot.hit_roll
        ));
        outcomes.push((shot.attacker_id, shot.target_id, shot.weapon_idx, true));

        let target = &mut units[shot.ti];
        if shot.is_infantry_wpn {
            // Exact TW Infantry Weapon Handler (`InfantryWeaponHandler.java:103-118`)
            let cluster_roll = rng.d6_2();
            let troopers_hit = cluster_hits(shot.infantry_shooters, cluster_roll);
            let total_dmg =
                ((troopers_hit as f64) * shot.infantry_dmg_per_trooper).round() as i32;
            if total_dmg > 0 {
                if target.unit_class == UnitClass::Infantry {
                    apply_infantry_damage(board, target, total_dmg, None, true, rng, reports);
                } else {
                    let mut rem = total_dmg;
                    while rem > 0 && target.is_alive() {
                        let group = rem.min(2);
                        rem -= group;
                        apply_single_weapon_hit_with_psrs(
                            target,
                            &shot.to_hit,
                            group,
                            Some(&mut pending_psrs),
                            rng,
                            reports,
                        );
                    }
                }
            }
        } else if target.unit_class == UnitClass::Infantry {
            // Non-infantry weapon hitting Infantry (`Compute.directBlowInfantryDamage`)
            let raw_dmg = if spec.is_lrm() {
                cluster_hits(spec.rack_size, rng.d6_2()) as i32
            } else if spec.is_srm() {
                (cluster_hits(spec.rack_size, rng.d6_2()) as i32) * 2
            } else {
                spec.damage
            };
            apply_infantry_damage(
                board,
                target,
                raw_dmg,
                Some(shot.kind),
                false,
                rng,
                reports,
            );
        } else if spec.is_lrm() {
            let cluster_roll = rng.d6_2();
            let missiles = cluster_hits(spec.rack_size, cluster_roll) as i32;
            let mut rem = missiles;
            while rem > 0 && target.is_alive() {
                let group = rem.min(5);
                rem -= group;
                apply_single_weapon_hit_with_psrs(
                    target,
                    &shot.to_hit,
                    group,
                    Some(&mut pending_psrs),
                    rng,
                    reports,
                );
            }
        } else if spec.is_srm() {
            let cluster_roll = rng.d6_2();
            let missiles = cluster_hits(spec.rack_size, cluster_roll);
            for _ in 0..missiles {
                if !target.is_alive() {
                    break;
                }
                apply_single_weapon_hit_with_psrs(
                    target,
                    &shot.to_hit,
                    2,
                    Some(&mut pending_psrs),
                    rng,
                    reports,
                );
            }
        } else {
            apply_single_weapon_hit_aimed(
                target,
                &shot.to_hit,
                spec.damage,
                shot.aimed_location,
                Some(&mut pending_psrs),
                rng,
                reports,
            );
        }
    }

    // Pass 3: Resolve all queued PSRs + 20+ damage PSRs
    resolve_phase_psrs(board, units, &pending_psrs, rng, reports);

    outcomes
}

/// Helper to displace a Mech 1 hex in `dir` (used by Push). Returns true if displacement succeeded.
pub fn displace_unit_one_hex(
    board: &Board,
    target: &mut Unit,
    dir: Facing,
    occupied_positions: &[crate::types::Coords],
    rng: &mut impl RngSource,
    reports: &mut Vec<String>,
) -> bool {
    let dest = coords_translate(target.pos, dir.as_u8(), 1);
    let Some(dest_hex) = board.get(dest) else {
        return false;
    };
    if occupied_positions.contains(&dest) {
        return false;
    }
    let src_floor = board.get(target.pos).map(|h| h.floor()).unwrap_or(0);
    let dest_floor = dest_hex.floor();
    // Cannot push up a cliff > 2 levels
    if dest_floor - src_floor > 2 {
        return false;
    }
    target.pos = dest;
    target.elevation = if dest_hex.water > 0 {
        -(dest_hex.water as i32)
    } else {
        0
    };
    reports.push(format!(
        "{} displaced to ({}, {}).",
        target.short_name, dest.x, dest.y
    ));
    let drop = src_floor - dest_floor;
    if drop > 2 {
        apply_fall(board, target, drop, 0, rng, reports);
    } else {
        roll_psr(board, target, 0, "pushed", rng, reports);
    }
    true
}
