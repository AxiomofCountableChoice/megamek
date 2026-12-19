//! MegaMek `.mtf` parser for 3025 IntroTech Inner Sphere Biped Mechs.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::bv::{calculate_mech_bv, run_mp_from_walk};
use crate::types::{
    internal_structure_for_quad_tonnage, internal_structure_for_tonnage, CritSlot, CritSlotKind,
    Location, SystemCrit, WeaponKind,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeaponMount {
    pub id: u16,
    pub kind: WeaponKind,
    pub loc: Location,
    pub rear_mounted: bool,
    pub crit_slots: u8,
    pub destroyed: bool,
    pub jammed: bool,
    pub used_this_round: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmmoBin {
    pub id: u16,
    pub kind: WeaponKind,
    pub loc: Location,
    pub shots: u16,
    pub max_shots: u16,
    pub is_half_ton: bool,
    pub destroyed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MechTemplate {
    pub chassis: String,
    pub model: String,
    pub short_name: String,
    pub config: String,
    pub is_quad: bool,
    pub techbase: String,
    pub rules_level: u8,
    pub role: String,
    pub weight: u16,
    pub walk_mp: u8,
    pub run_mp: u8,
    pub jump_mp: u8,
    pub heat_sinks: u16,
    pub is_double_heat_sinks: bool,
    pub armor_front: [i16; 8],
    pub armor_rear: [i16; 3],
    pub internal: [i16; 8],
    pub weapons: Vec<WeaponMount>,
    pub ammo_bins: Vec<AmmoBin>,
    pub crits: [[CritSlot; 12]; 8],
    pub initial_bv: i32,
    pub is_introtech_v1: bool,
    pub unsupported_reason: Option<String>,
}

impl MechTemplate {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let content = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed to read MTF {:?}: {}", path.as_ref(), e))?;
        Self::parse_str(&content)
    }

    pub fn parse_str(content: &str) -> Result<Self, String> {
        let mut chassis = String::new();
        let mut model = String::new();
        let mut config = String::new();
        let mut techbase = String::new();
        let mut rules_level: u8 = 0;
        let mut role = String::new();
        let mut weight: u16 = 0;
        let mut walk_mp: u8 = 0;
        let mut jump_mp: u8 = 0;
        let mut heat_sinks: u16 = 10;
        let mut is_double_heat_sinks = false;

        let mut armor_front = [0i16; 8];
        let mut armor_rear = [0i16; 3];

        // Raw critical slot lines per location
        let mut raw_crits: [Vec<String>; 8] = Default::default();
        let mut current_loc: Option<Location> = None;
        let mut in_weapons_block = false;
        let mut weapons_remaining: usize = 0;

        let mut unsupported_reason: Option<String> = None;

        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            // Check location block headers
            if let Some(loc) = parse_location_header(line) {
                current_loc = Some(loc);
                in_weapons_block = false;
                continue;
            }

            if let Some(loc) = current_loc {
                // Non-crit trailing metadata keys (e.g. overview:, capabilities:, manufacturer:)
                if line.contains(':')
                    && !line.starts_with("IS")
                    && !line.starts_with("CL")
                    && !line.starts_with('-')
                    && is_trailing_metadata_key(line)
                {
                    current_loc = None;
                    continue;
                }
                let max_slots = loc.num_crit_slots();
                if raw_crits[loc.idx()].len() < max_slots {
                    raw_crits[loc.idx()].push(line.to_string());
                }
                continue;
            }

            if in_weapons_block {
                if weapons_remaining > 0 {
                    weapons_remaining -= 1;
                    if weapons_remaining == 0 {
                        in_weapons_block = false;
                    }
                    continue;
                }
                in_weapons_block = false;
            }

            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "chassis" => chassis = val.to_string(),
                    "model" => model = val.to_string(),
                    "config" => config = val.to_string(),
                    "techbase" => techbase = val.to_string(),
                    "rules level" => rules_level = val.parse().unwrap_or(0),
                    "role" => role = val.to_string(),
                    "mass" => weight = val.parse().unwrap_or(0),
                    "walk mp" => walk_mp = val.parse().unwrap_or(0),
                    "jump mp" => jump_mp = val.parse().unwrap_or(0),
                    "heat sinks" => {
                        let mut parts = val.split_whitespace();
                        if let Some(num) = parts.next() {
                            heat_sinks = num.parse().unwrap_or(10);
                        }
                        if val.to_ascii_lowercase().contains("double") {
                            is_double_heat_sinks = true;
                        }
                    }
                    "structure" => {
                        let lower = val.to_ascii_lowercase();
                        if !lower.contains("standard") {
                            unsupported_reason.get_or_insert_with(|| format!("structure: {}", val));
                        }
                    }
                    "engine" => {
                        let lower = val.to_ascii_lowercase();
                        if !lower.contains("fusion") || lower.contains("xl") || lower.contains("light") || lower.contains("compact") {
                            unsupported_reason.get_or_insert_with(|| format!("engine: {}", val));
                        }
                    }
                    "armor" => {
                        let lower = val.to_ascii_lowercase();
                        if !lower.starts_with("standard") {
                            unsupported_reason.get_or_insert_with(|| format!("armor: {}", val));
                        }
                    }
                    "hd armor" => armor_front[Location::Head.idx()] = val.parse().unwrap_or(0),
                    "ct armor" => armor_front[Location::CenterTorso.idx()] = val.parse().unwrap_or(0),
                    "rt armor" => armor_front[Location::RightTorso.idx()] = val.parse().unwrap_or(0),
                    "lt armor" => armor_front[Location::LeftTorso.idx()] = val.parse().unwrap_or(0),
                    "ra armor" | "frl armor" => armor_front[Location::RightArm.idx()] = val.parse().unwrap_or(0),
                    "la armor" | "fll armor" => armor_front[Location::LeftArm.idx()] = val.parse().unwrap_or(0),
                    "rl armor" | "rrl armor" => armor_front[Location::RightLeg.idx()] = val.parse().unwrap_or(0),
                    "ll armor" | "rll armor" => armor_front[Location::LeftLeg.idx()] = val.parse().unwrap_or(0),
                    "rtc armor" => armor_rear[0] = val.parse().unwrap_or(0),
                    "rtr armor" => armor_rear[1] = val.parse().unwrap_or(0),
                    "rtl armor" => armor_rear[2] = val.parse().unwrap_or(0),
                    "weapons" => {
                        weapons_remaining = val.parse().unwrap_or(0);
                        in_weapons_block = weapons_remaining > 0;
                    }
                    _ => {}
                }
            }
        }

        if weight < 20 || weight > 100 || weight % 5 != 0 {
            return Err(format!("Unsupported/missing Mech weight: {}", weight));
        }

        let is_quad = config.eq_ignore_ascii_case("Quad");
        let internal = if is_quad {
            internal_structure_for_quad_tonnage(weight)
        } else {
            internal_structure_for_tonnage(weight)
        };
        let run_mp = run_mp_from_walk(walk_mp);

        // Parse critical slot tables into weapons, ammo_bins, and crits
        let mut crits = [[CritSlot::EMPTY; 12]; 8];
        let mut weapons: Vec<WeaponMount> = Vec::new();
        let mut ammo_bins: Vec<AmmoBin> = Vec::new();

        for loc in Location::ALL {
            let loc_idx = loc.idx();
            let slots = &raw_crits[loc_idx];
            let max_loc_slots = if is_quad && loc.is_arm() {
                6
            } else {
                loc.num_crit_slots()
            };
            let mut slot_i = 0usize;
            while slot_i < slots.len() && slot_i < max_loc_slots {
                let entry = slots[slot_i].trim();
                let lower = entry.to_ascii_lowercase();

                if lower == "-empty-" || lower.is_empty() {
                    crits[loc_idx][slot_i] = CritSlot::EMPTY;
                    slot_i += 1;
                    continue;
                }

                if let Some(sys) = parse_system_crit(&lower) {
                    crits[loc_idx][slot_i] = CritSlot {
                        kind: CritSlotKind::System(sys),
                        hit: false,
                        hittable: true,
                    };
                    slot_i += 1;
                    continue;
                }

                if lower == "heat sink" || lower == "is heat sink" {
                    crits[loc_idx][slot_i] = CritSlot {
                        kind: CritSlotKind::HeatSink,
                        hit: false,
                        hittable: true,
                    };
                    slot_i += 1;
                    continue;
                }

                if lower == "jump jet" || lower == "is jump jet" {
                    crits[loc_idx][slot_i] = CritSlot {
                        kind: CritSlotKind::JumpJet,
                        hit: false,
                        hittable: true,
                    };
                    slot_i += 1;
                    continue;
                }

                // Ammo bin (always 1 crit slot in 3025 IntroTech)
                if let Some((ammo_kind, shots)) = WeaponKind::ammo_from_mtf_name(entry) {
                    let bin_id = ammo_bins.len() as u16;
                    let is_half = lower.contains("half");
                    ammo_bins.push(AmmoBin {
                        id: bin_id,
                        kind: ammo_kind,
                        loc,
                        shots,
                        max_shots: shots,
                        is_half_ton: is_half,
                        destroyed: false,
                    });
                    crits[loc_idx][slot_i] = CritSlot {
                        kind: CritSlotKind::Ammo(bin_id),
                        hit: false,
                        hittable: true,
                    };
                    slot_i += 1;
                    continue;
                }

                // Weapon (may span multiple consecutive identical crit slots, or split across adjacent locations like King Crab AC/20!)
                if let Some(w_kind) = WeaponKind::from_mtf_name(entry) {
                    let rear_mounted = lower.ends_with("(r)") || lower.contains("(r)");
                    let expected_slots = introtech_weapon_crit_slots(w_kind) as usize;

                    // Check if this continues an already-started split weapon of the same kind in an adjacent location
                    let split_partner = weapons.iter().position(|w| {
                        w.kind == w_kind
                            && w.rear_mounted == rear_mounted
                            && (w.crit_slots as usize) < expected_slots
                            && locations_adjacent_for_split(w.loc, loc)
                    });

                    let max_take = if let Some(idx) = split_partner {
                        expected_slots - (weapons[idx].crit_slots as usize)
                    } else {
                        expected_slots
                    };

                    let mut consumed = 1usize;
                    while consumed < max_take
                        && slot_i + consumed < slots.len()
                        && slots[slot_i + consumed].trim().eq_ignore_ascii_case(entry)
                    {
                        consumed += 1;
                    }

                    let w_id = if let Some(idx) = split_partner {
                        weapons[idx].crit_slots += consumed as u8;
                        // MegaMek assigns split Arm+Torso weapons to the Torso location
                        if weapons[idx].loc.is_arm() && !loc.is_arm() {
                            weapons[idx].loc = loc;
                        }
                        idx as u16
                    } else {
                        let id = weapons.len() as u16;
                        weapons.push(WeaponMount {
                            id,
                            kind: w_kind,
                            loc,
                            rear_mounted,
                            crit_slots: consumed as u8,
                            destroyed: false,
                            jammed: false,
                            used_this_round: false,
                        });
                        id
                    };

                    for k in 0..consumed {
                        crits[loc_idx][slot_i + k] = CritSlot {
                            kind: CritSlotKind::Weapon(w_id),
                            hit: false,
                            hittable: true,
                        };
                    }
                    slot_i += consumed;
                    continue;
                }

                // Unrecognized equipment in IntroTech crit table
                unsupported_reason.get_or_insert_with(|| format!("equipment: {}", entry));
                crits[loc_idx][slot_i] = CritSlot {
                    kind: CritSlotKind::OtherEquip,
                    hit: false,
                    hittable: true,
                };
                slot_i += 1;
            }
        }

        if rules_level != 1 {
            unsupported_reason.get_or_insert_with(|| format!("rules_level: {}", rules_level));
        }
        if !config.eq_ignore_ascii_case("Biped") && !config.eq_ignore_ascii_case("Quad") {
            unsupported_reason.get_or_insert_with(|| format!("config: {}", config));
        }
        if !techbase.eq_ignore_ascii_case("Inner Sphere") {
            unsupported_reason.get_or_insert_with(|| format!("techbase: {}", techbase));
        }
        if is_double_heat_sinks {
            unsupported_reason.get_or_insert_with(|| "double heat sinks".to_string());
        }

        let heat_capacity = (heat_sinks as i32) * if is_double_heat_sinks { 2 } else { 1 };
        let initial_bv = calculate_mech_bv(
            weight,
            &armor_front,
            &armor_rear,
            &internal,
            run_mp,
            jump_mp,
            heat_capacity,
            0,
            &weapons,
            &ammo_bins,
            false,
        );

        let short_name = if model.is_empty() {
            chassis.clone()
        } else {
            format!("{} {}", chassis, model)
        };

        let is_introtech_v1 = unsupported_reason.is_none();

        Ok(Self {
            chassis,
            model,
            short_name,
            config,
            is_quad,
            techbase,
            rules_level,
            role,
            weight,
            walk_mp,
            run_mp,
            jump_mp,
            heat_sinks,
            is_double_heat_sinks,
            armor_front,
            armor_rear,
            internal,
            weapons,
            ammo_bins,
            crits,
            initial_bv,
            is_introtech_v1,
            unsupported_reason,
        })
    }
}

fn locations_adjacent_for_split(a: Location, b: Location) -> bool {
    matches!(
        (a, b),
        (Location::LeftArm, Location::LeftTorso)
            | (Location::LeftTorso, Location::LeftArm)
            | (Location::RightArm, Location::RightTorso)
            | (Location::RightTorso, Location::RightArm)
            | (Location::LeftTorso, Location::CenterTorso)
            | (Location::CenterTorso, Location::LeftTorso)
            | (Location::RightTorso, Location::CenterTorso)
            | (Location::CenterTorso, Location::RightTorso)
    )
}

fn parse_location_header(line: &str) -> Option<Location> {
    match line.to_ascii_lowercase().as_str() {
        "head:" => Some(Location::Head),
        "center torso:" => Some(Location::CenterTorso),
        "right torso:" => Some(Location::RightTorso),
        "left torso:" => Some(Location::LeftTorso),
        "right arm:" | "front right leg:" => Some(Location::RightArm),
        "left arm:" | "front left leg:" => Some(Location::LeftArm),
        "right leg:" | "rear right leg:" => Some(Location::RightLeg),
        "left leg:" | "rear left leg:" => Some(Location::LeftLeg),
        _ => None,
    }
}

fn is_trailing_metadata_key(line: &str) -> bool {
    if let Some((k, _)) = line.split_once(':') {
        let kl = k.trim().to_ascii_lowercase();
        matches!(
            kl.as_str(),
            "manufacturer"
                | "primaryfactory"
                | "systemmanufacturer"
                | "overview"
                | "capabilities"
                | "deployment"
                | "history"
                | "notes"
                | "imagefile"
        )
    } else {
        false
    }
}

fn parse_system_crit(lower: &str) -> Option<SystemCrit> {
    match lower {
        "life support" => Some(SystemCrit::LifeSupport),
        "sensors" => Some(SystemCrit::Sensors),
        "cockpit" => Some(SystemCrit::Cockpit),
        "fusion engine" => Some(SystemCrit::Engine),
        "gyro" => Some(SystemCrit::Gyro),
        "shoulder" => Some(SystemCrit::Shoulder),
        "upper arm actuator" => Some(SystemCrit::UpperArm),
        "lower arm actuator" => Some(SystemCrit::LowerArm),
        "hand actuator" => Some(SystemCrit::Hand),
        "hip" => Some(SystemCrit::Hip),
        "upper leg actuator" => Some(SystemCrit::UpperLeg),
        "lower leg actuator" => Some(SystemCrit::LowerLeg),
        "foot actuator" => Some(SystemCrit::Foot),
        _ => None,
    }
}

/// Exact critical-slot footprint for the 17 IntroTech 3025 Inner Sphere weapons.
pub const fn introtech_weapon_crit_slots(kind: WeaponKind) -> u8 {
    match kind {
        WeaponKind::SmallLaser
        | WeaponKind::MediumLaser
        | WeaponKind::Flamer
        | WeaponKind::MachineGun
        | WeaponKind::Ac2
        | WeaponKind::Lrm5
        | WeaponKind::Srm2
        | WeaponKind::Srm4 => 1,
        WeaponKind::LargeLaser | WeaponKind::Lrm10 | WeaponKind::Srm6 => 2,
        WeaponKind::Ppc | WeaponKind::Lrm15 => 3,
        WeaponKind::Ac5 => 4,
        WeaponKind::Lrm20 => 5,
        WeaponKind::Ac10 => 7,
        WeaponKind::Ac20 => 10,
    }
}
