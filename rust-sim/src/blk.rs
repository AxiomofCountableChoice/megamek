//! Pure-Rust MegaMek `.blk` parser for TRO 3025 Ground Combat Vehicles (`Tank`)
//! and Conventional Infantry Platoons (`Infantry`), plus unified `UnitTemplate`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::bv::{calculate_infantry_bv, calculate_vehicle_bv, run_mp_from_walk};
use crate::mtf::{AmmoBin, MechTemplate, WeaponMount};
use crate::types::{
    internal_structure_for_vehicle, GroundMoveMode, InfantryWeaponKind, Location, WeaponKind,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TankTemplate {
    pub chassis: String,
    pub model: String,
    pub short_name: String,
    pub rules_level: u8,
    pub role: String,
    pub move_mode: GroundMoveMode,
    pub weight: u16,
    pub cruise_mp: u8,
    pub flank_mp: u8,
    pub has_turret: bool,
    pub is_ice_engine: bool,
    /// Armor indexed by canonical `Location` matching `Tank.LOC_*`:
    /// `0=BODY(0), 1=FRONT, 2=RIGHT, 3=LEFT, 4=REAR, 5=TURRET, 6=0, 7=0`.
    pub armor: [i16; 8],
    pub internal: [i16; 8],
    pub weapons: Vec<WeaponMount>,
    pub ammo_bins: Vec<AmmoBin>,
    pub initial_bv: i32,
    pub is_supported: bool,
    pub unsupported_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InfantryTemplate {
    pub chassis: String,
    pub model: String,
    pub short_name: String,
    pub role: String,
    pub move_mode: GroundMoveMode,
    pub squad_size: u8,
    pub squad_count: u8,
    pub total_troopers: u8,
    pub secondary_per_squad: u8,
    pub primary_weapon: InfantryWeaponKind,
    pub secondary_weapon: Option<InfantryWeaponKind>,
    /// The weapon mounted in MegaMek's `entity.getWeaponList().get(0)` (secondary if `secondn > 1`, else primary).
    pub active_weapon: InfantryWeaponKind,
    pub damage_per_trooper: f64,
    pub walk_mp: u8,
    pub jump_mp: u8,
    pub weight_tons: f32,
    pub has_anti_mek_gear: bool,
    pub initial_bv: i32,
    pub is_supported: bool,
    pub unsupported_reason: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UnitTemplate {
    Mek(MechTemplate),
    Vehicle(TankTemplate),
    Infantry(InfantryTemplate),
}

impl UnitTemplate {
    pub fn short_name(&self) -> &str {
        match self {
            UnitTemplate::Mek(t) => &t.short_name,
            UnitTemplate::Vehicle(t) => &t.short_name,
            UnitTemplate::Infantry(t) => &t.short_name,
        }
    }

    pub fn initial_bv(&self) -> i32 {
        match self {
            UnitTemplate::Mek(t) => t.initial_bv,
            UnitTemplate::Vehicle(t) => t.initial_bv,
            UnitTemplate::Infantry(t) => t.initial_bv,
        }
    }

    pub fn is_supported(&self) -> bool {
        match self {
            UnitTemplate::Mek(t) => t.is_introtech_v1,
            UnitTemplate::Vehicle(t) => t.is_supported,
            UnitTemplate::Infantry(t) => t.is_supported,
        }
    }
}

/// Load any supported `.mtf` (Biped/Quad Mek) or `.blk` (Ground Vehicle / Conventional Infantry) file.
pub fn load_unit_template<P: AsRef<Path>>(path: P) -> Result<UnitTemplate, String> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "mtf" {
        Ok(UnitTemplate::Mek(MechTemplate::from_file(p)?))
    } else if ext == "blk" {
        parse_blk_file(p)
    } else {
        Err(format!("Unsupported unit file extension: {:?}", p))
    }
}

/// Parse XML-like `<Tag> ... </Tag>` blocks from a MegaMek `.blk` file.
fn parse_blk_blocks(content: &str) -> HashMap<String, Vec<String>> {
    let mut blocks: HashMap<String, Vec<String>> = HashMap::new();
    let mut current_tag: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("</") {
            if rest.ends_with('>') {
                current_tag = None;
                continue;
            }
        }
        if line.starts_with('<') && line.ends_with('>') && !line.starts_with("</") {
            let tag = line[1..line.len() - 1].trim().to_ascii_lowercase();
            blocks.entry(tag.clone()).or_default();
            current_tag = Some(tag);
            continue;
        }
        if let Some(ref tag) = current_tag {
            blocks.entry(tag.clone()).or_default().push(line.to_string());
        }
    }
    blocks
}

pub fn parse_blk_file<P: AsRef<Path>>(path: P) -> Result<UnitTemplate, String> {
    let content = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("Failed to read BLK {:?}: {}", path.as_ref(), e))?;
    parse_blk_str(&content)
}

pub fn parse_blk_str(content: &str) -> Result<UnitTemplate, String> {
    let blocks = parse_blk_blocks(content);
    let unit_type = blocks
        .get("unittype")
        .and_then(|v| v.first())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    match unit_type.as_str() {
        "tank" => Ok(UnitTemplate::Vehicle(parse_tank_blocks(&blocks)?)),
        "infantry" => Ok(UnitTemplate::Infantry(parse_infantry_blocks(&blocks)?)),
        other => Err(format!("Unsupported BLK UnitType: '{}'", other)),
    }
}

fn first_str(blocks: &HashMap<String, Vec<String>>, key: &str) -> String {
    blocks
        .get(key)
        .and_then(|v| v.first())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn parse_tank_blocks(blocks: &HashMap<String, Vec<String>>) -> Result<TankTemplate, String> {
    let chassis = first_str(blocks, "name");
    let model = first_str(blocks, "model");
    let short_name = if model.is_empty() {
        chassis.clone()
    } else {
        format!("{} {}", chassis, model)
    };
    let role = first_str(blocks, "role");
    let type_str = first_str(blocks, "type");
    let rules_level: u8 = if type_str.to_ascii_lowercase().contains("level 1") {
        1
    } else if type_str.to_ascii_lowercase().contains("level 2") {
        2
    } else {
        3
    };

    let mut unsupported_reason: Option<String> = None;

    let motion_str = first_str(blocks, "motion_type");
    let move_mode = match GroundMoveMode::from_blk_motion(&motion_str) {
        Some(m @ (GroundMoveMode::Tracked | GroundMoveMode::Wheeled | GroundMoveMode::Hover)) => m,
        _ => {
            return Err(format!("Unsupported Tank motion_type: '{}'", motion_str));
        }
    };

    let weight: u16 = first_str(blocks, "tonnage")
        .parse::<f64>()
        .unwrap_or(0.0)
        .round() as u16;
    if weight == 0 || weight > 100 {
        return Err(format!("Unsupported Tank tonnage: {}", weight));
    }

    let cruise_mp: u8 = first_str(blocks, "cruisemp").parse().unwrap_or(0);
    let flank_mp = run_mp_from_walk(cruise_mp);

    // MegaMek engine_type: 0 = Fusion, 1 = ICE (Combat Vehicle)
    let engine_type: i32 = first_str(blocks, "engine_type").parse().unwrap_or(0);
    let is_ice_engine = engine_type == 1;
    if engine_type != 0 && engine_type != 1 {
        unsupported_reason.get_or_insert_with(|| format!("engine_type: {}", engine_type));
    }

    let armor_type: i32 = first_str(blocks, "armor_type").parse().unwrap_or(0);
    if armor_type != 0 {
        unsupported_reason.get_or_insert_with(|| format!("armor_type: {}", armor_type));
    }

    // Parse <armor>: 4 values (F, R, L, Rear) = turretless; 5 values (+Turret) = turreted
    let armor_lines = blocks.get("armor").cloned().unwrap_or_default();
    let armor_vals: Vec<i16> = armor_lines
        .iter()
        .filter_map(|s| s.trim().parse::<i16>().ok())
        .collect();
    if armor_vals.len() != 4 && armor_vals.len() != 5 {
        return Err(format!(
            "Unsupported Tank armor count ({}) for {}",
            armor_vals.len(),
            short_name
        ));
    }
    let has_turret = armor_vals.len() == 5;
    let mut armor = [0i16; 8];
    // Tank.LOC_FRONT=1 (CT), LOC_RIGHT=2 (RT), LOC_LEFT=3 (LT), LOC_REAR=4 (RA), LOC_TURRET=5 (LA)
    armor[Location::CenterTorso.idx()] = armor_vals[0];
    armor[Location::RightTorso.idx()] = armor_vals[1];
    armor[Location::LeftTorso.idx()] = armor_vals[2];
    armor[Location::RightArm.idx()] = armor_vals[3];
    if has_turret {
        armor[Location::LeftArm.idx()] = armor_vals[4];
    }

    let internal = internal_structure_for_vehicle(weight, has_turret);

    // Parse equipment in MegaMek BLKTankFile load order:
    // Body, Front, Right, Left, Rear, Turret
    let mut weapons: Vec<WeaponMount> = Vec::new();
    let mut ammo_bins: Vec<AmmoBin> = Vec::new();

    let loc_blocks: [(&str, Location); 6] = [
        ("body equipment", Location::Head),          // Tank.LOC_BODY = 0
        ("front equipment", Location::CenterTorso),  // Tank.LOC_FRONT = 1
        ("right equipment", Location::RightTorso),   // Tank.LOC_RIGHT = 2
        ("left equipment", Location::LeftTorso),     // Tank.LOC_LEFT = 3
        ("rear equipment", Location::RightArm),      // Tank.LOC_REAR = 4
        ("turret equipment", Location::LeftArm),     // Tank.LOC_TURRET = 5
    ];

    for (tag, loc) in loc_blocks {
        if let Some(entries) = blocks.get(tag) {
            for entry in entries {
                let trimmed = entry.trim();
                if trimmed.is_empty() {
                    continue;
                }
                // Handle MegaMek BLK quantity prefix like "SRM 6:2" if ever present, else single item
                let (name_part, count) = split_blk_item_count(trimmed);
                let lower = name_part.to_ascii_lowercase();

                if let Some((ammo_kind, shots)) = WeaponKind::ammo_from_mtf_name(name_part) {
                    let is_half = lower.contains("half");
                    for _ in 0..count {
                        let bin_id = ammo_bins.len() as u16;
                        ammo_bins.push(AmmoBin {
                            id: bin_id,
                            kind: ammo_kind,
                            loc,
                            shots,
                            max_shots: shots,
                            is_half_ton: is_half,
                            destroyed: false,
                        });
                    }
                    continue;
                }

                if let Some(w_kind) = WeaponKind::from_mtf_name(name_part) {
                    for _ in 0..count {
                        let w_id = weapons.len() as u16;
                        weapons.push(WeaponMount {
                            id: w_id,
                            kind: w_kind,
                            loc,
                            rear_mounted: loc == Location::RightArm, // Tank.LOC_REAR
                            crit_slots: 1,
                            destroyed: false,
                            jammed: false,
                            used_this_round: false,
                        });
                    }
                    continue;
                }

                // Ignore non-combat misc like searchlight/comms/infantry bay; flag unknown weapons
                if !is_ignorable_tank_misc(&lower) {
                    unsupported_reason
                        .get_or_insert_with(|| format!("tank equipment: {}", name_part));
                }
            }
        }
    }

    if rules_level != 1 {
        unsupported_reason.get_or_insert_with(|| format!("rules_level: {}", rules_level));
    }
    if !type_str.to_ascii_lowercase().starts_with("is") {
        unsupported_reason.get_or_insert_with(|| format!("type: {}", type_str));
    }

    let initial_bv = calculate_vehicle_bv(
        weight,
        move_mode,
        &armor,
        &internal,
        flank_mp,
        &weapons,
        &ammo_bins,
        false,
    );

    let is_supported = unsupported_reason.is_none();

    Ok(TankTemplate {
        chassis,
        model,
        short_name,
        rules_level,
        role,
        move_mode,
        weight,
        cruise_mp,
        flank_mp,
        has_turret,
        is_ice_engine,
        armor,
        internal,
        weapons,
        ammo_bins,
        initial_bv,
        is_supported,
        unsupported_reason,
    })
}

fn split_blk_item_count(s: &str) -> (&str, usize) {
    // Some BLK lines have ":size" or " (R)" — only split if trailing ":<digits>" exists
    if let Some((left, right)) = s.rsplit_once(':') {
        if let Ok(n) = right.trim().parse::<usize>() {
            if n > 0 && n <= 20 {
                return (left.trim(), n);
            }
        }
    }
    (s, 1)
}

fn is_ignorable_tank_misc(lower: &str) -> bool {
    lower.contains("infantry compartment")
        || lower.contains("cargo")
        || lower.contains("communications")
        || lower.contains("searchlight")
        || lower.contains("flotation")
        || lower.contains("armored motive")
        || lower.contains("pintle")
}

fn parse_infantry_blocks(blocks: &HashMap<String, Vec<String>>) -> Result<InfantryTemplate, String> {
    let chassis = first_str(blocks, "name");
    let model = first_str(blocks, "model");
    let short_name = if model.is_empty() {
        chassis.clone()
    } else {
        format!("{} {}", chassis, model)
    };
    let role = first_str(blocks, "role");

    let motion_str = first_str(blocks, "motion_type");
    let move_mode = match GroundMoveMode::from_blk_motion(&motion_str) {
        Some(m @ (GroundMoveMode::InfLeg | GroundMoveMode::InfMotorized | GroundMoveMode::InfJump)) => m,
        _ => {
            return Err(format!("Unsupported Infantry motion_type: '{}'", motion_str));
        }
    };

    let squad_size: u8 = first_str(blocks, "squad_size").parse().unwrap_or(7);
    let squad_count: u8 = first_str(blocks, "squadn").parse().unwrap_or(4);
    let total_troopers = squad_size.saturating_mul(squad_count);
    if total_troopers == 0 || total_troopers > 30 {
        return Err(format!(
            "Invalid Infantry trooper count {} for {}",
            total_troopers, short_name
        ));
    }

    let secondary_per_squad: u8 = if blocks.contains_key("secondary") {
        first_str(blocks, "secondn").parse().unwrap_or(0)
    } else {
        0
    };

    let primary_str = first_str(blocks, "primary");
    let primary_weapon = InfantryWeaponKind::from_blk_name(&primary_str)
        .ok_or_else(|| format!("Unsupported Infantry Primary weapon: '{}'", primary_str))?;

    let secondary_weapon = if blocks.contains_key("secondary") {
        let sec_str = first_str(blocks, "secondary");
        if sec_str.is_empty() {
            None
        } else {
            Some(
                InfantryWeaponKind::from_blk_name(&sec_str).ok_or_else(|| {
                    format!("Unsupported Infantry Secondary weapon: '{}'", sec_str)
                })?,
            )
        }
    } else {
        None
    };

    let has_anti_mek_gear = blocks
        .get("troopers equipment")
        .map(|v| {
            v.iter()
                .any(|s| s.to_ascii_lowercase().contains("antimekgear"))
        })
        .unwrap_or(false);

    // Active weapon matches BLKInfantryFile.java:138-146
    let active_weapon = if secondary_per_squad > 1 {
        secondary_weapon.unwrap_or(primary_weapon)
    } else {
        primary_weapon
    };

    // Exact Infantry.getDamagePerTrooper() (Infantry.java:2439-2452): primary capped at 0.6
    let pri_dmg = primary_weapon.spec().infantry_damage.min(0.6);
    let mut squad_dmg = pri_dmg * (squad_size.saturating_sub(secondary_per_squad) as f64);
    if let Some(sw) = secondary_weapon {
        squad_dmg += sw.spec().infantry_damage * (secondary_per_squad as f64);
    }
    let damage_per_trooper = squad_dmg / (squad_size.max(1) as f64);

    // Base MP from Infantry.java + BLKInfantryFile defaults:
    // Leg: walk=1, jump=0; Motorized: walk=3, jump=0; Jump: walk=1, jump=3
    let (orig_walk, orig_jump): (u8, u8) = match move_mode {
        GroundMoveMode::InfLeg => (1, 0),
        GroundMoveMode::InfMotorized => (3, 0),
        GroundMoveMode::InfJump => (1, 3),
        _ => (1, 0),
    };

    // Exact Infantry.getWalkMP / getJumpMP support-weapon encumbrance (Infantry.java:507, 616)
    let has_heavy_support_encumbrance = secondary_per_squad > 1
        && secondary_weapon
            .map(|sw| sw.spec().is_support)
            .unwrap_or(false);

    let walk_mp = if has_heavy_support_encumbrance && move_mode != GroundMoveMode::InfJump {
        orig_walk.saturating_sub(1)
    } else {
        orig_walk
    };
    let jump_mp = if has_heavy_support_encumbrance && move_mode == GroundMoveMode::InfJump {
        orig_jump.saturating_sub(1)
    } else {
        orig_jump
    };

    // Exact TestInfantry.getWeight (TestInfantry.java:510-610): half-ton ceiling!
    let mut weight_mult = match move_mode {
        GroundMoveMode::InfLeg => 0.085_f64,
        GroundMoveMode::InfMotorized => 0.195_f64,
        GroundMoveMode::InfJump => 0.165_f64,
        _ => 0.085_f64,
    };
    if has_anti_mek_gear {
        weight_mult += 0.015;
    }
    let exact_weight = (total_troopers as f64) * weight_mult;
    let weight_tons = ((exact_weight * 2.0).ceil() / 2.0) as f32;

    // Exact Infantry.canMakeAntiMekAttacks() (Infantry.java:2582):
    // !isMechanized() && !isArmorEncumbering() && !hasActiveFieldWeapon() -> true for all Foot/Mot/Jump!
    let can_make_anti_mek = matches!(
        move_mode,
        GroundMoveMode::InfLeg | GroundMoveMode::InfMotorized | GroundMoveMode::InfJump
    );
    let initial_bv = calculate_infantry_bv(
        total_troopers,
        total_troopers,
        walk_mp,
        jump_mp,
        primary_weapon,
        secondary_weapon,
        secondary_per_squad,
        squad_count,
        can_make_anti_mek,
    );

    Ok(InfantryTemplate {
        chassis,
        model,
        short_name,
        role,
        move_mode,
        squad_size,
        squad_count,
        total_troopers,
        secondary_per_squad,
        primary_weapon,
        secondary_weapon,
        active_weapon,
        damage_per_trooper,
        walk_mp,
        jump_mp,
        weight_tons,
        has_anti_mek_gear,
        initial_bv,
        is_supported: true,
        unsupported_reason: None,
    })
}
