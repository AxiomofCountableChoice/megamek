//! Core strong newtypes and exact Classic BattleTech / MegaMek 3025 IntroTech lookup tables.

use serde::{Deserialize, Serialize};

/// 0-indexed odd-q offset hex coordinates (exact MegaMek `Coords(x, y)` convention).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Coords {
    pub x: i16,
    pub y: i16,
}

impl Coords {
    #[inline]
    pub const fn new(x: i16, y: i16) -> Self {
        Self { x, y }
    }
}

/// Row-major index into a board (`y * width + x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct HexIdx(pub u16);

/// Hex facing in MegaMek convention: 0=N, 1=NE, 2=SE, 3=S, 4=SW, 5=NW.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Facing(u8);

impl Facing {
    #[inline]
    pub const fn new(raw: u8) -> Self {
        Self(raw % 6)
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Rotate facing by a signed delta (clockwise positive, counter-clockwise negative).
    #[inline]
    pub const fn rotate(self, delta: i8) -> Self {
        let d = (delta as i16).rem_euclid(6) as u8;
        Self((self.0 + d) % 6)
    }

    /// Opposite facing (180 degrees).
    #[inline]
    pub const fn opposite(self) -> Self {
        Self((self.0 + 3) % 6)
    }

    /// Minimal signed step delta in `{-2, -1, 0, 1, 2, 3}` from `self` to `other`.
    #[inline]
    pub const fn signed_diff(self, other: Facing) -> i8 {
        let raw = (other.0 as i8 - self.0 as i8).rem_euclid(6);
        if raw > 3 { raw - 6 } else { raw }
    }

    /// Minimal turn cost in `{0, 1, 2, 3}` hex sides.
    #[inline]
    pub const fn turn_steps(self, other: Facing) -> u8 {
        let d = self.signed_diff(other);
        if d < 0 { (-d) as u8 } else { d as u8 }
    }
}

/// Biped Mech hit locations in exact MegaMek `Mek.LOC_*` ordering (`0..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Location {
    Head = 0,
    CenterTorso = 1,
    RightTorso = 2,
    LeftTorso = 3,
    RightArm = 4,
    LeftArm = 5,
    RightLeg = 6,
    LeftLeg = 7,
}

impl Location {
    pub const ALL: [Location; 8] = [
        Location::Head,
        Location::CenterTorso,
        Location::RightTorso,
        Location::LeftTorso,
        Location::RightArm,
        Location::LeftArm,
        Location::RightLeg,
        Location::LeftLeg,
    ];

    pub const REAR_LOCS: [Location; 3] = [
        Location::CenterTorso,
        Location::RightTorso,
        Location::LeftTorso,
    ];

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_u8(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Location::Head),
            1 => Some(Location::CenterTorso),
            2 => Some(Location::RightTorso),
            3 => Some(Location::LeftTorso),
            4 => Some(Location::RightArm),
            5 => Some(Location::LeftArm),
            6 => Some(Location::RightLeg),
            7 => Some(Location::LeftLeg),
            _ => None,
        }
    }

    #[inline]
    pub const fn rear_index(self) -> Option<usize> {
        match self {
            Location::CenterTorso => Some(0),
            Location::RightTorso => Some(1),
            Location::LeftTorso => Some(2),
            _ => None,
        }
    }

    #[inline]
    pub const fn abbr(self) -> &'static str {
        match self {
            Location::Head => "HD",
            Location::CenterTorso => "CT",
            Location::RightTorso => "RT",
            Location::LeftTorso => "LT",
            Location::RightArm => "RA",
            Location::LeftArm => "LA",
            Location::RightLeg => "RL",
            Location::LeftLeg => "LL",
        }
    }

    #[inline]
    pub const fn num_crit_slots(self) -> usize {
        match self {
            Location::Head | Location::RightLeg | Location::LeftLeg => 6,
            _ => 12,
        }
    }

    #[inline]
    pub const fn is_leg(self) -> bool {
        matches!(self, Location::RightLeg | Location::LeftLeg)
    }

    #[inline]
    pub const fn is_arm(self) -> bool {
        matches!(self, Location::RightArm | Location::LeftArm)
    }

    /// Classic BattleTech inward damage transfer DAG (Total Warfare p. 122).
    #[inline]
    pub const fn damage_transfer_next(self) -> Option<Location> {
        match self {
            Location::LeftArm | Location::LeftLeg => Some(Location::LeftTorso),
            Location::RightArm | Location::RightLeg => Some(Location::RightTorso),
            Location::LeftTorso | Location::RightTorso => Some(Location::CenterTorso),
            Location::CenterTorso | Location::Head => None,
        }
    }

    /// Blowing off a side torso destroys the attached arm as well.
    #[inline]
    pub const fn attached_arm(self) -> Option<Location> {
        match self {
            Location::LeftTorso => Some(Location::LeftArm),
            Location::RightTorso => Some(Location::RightArm),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HitSide {
    Front,
    Left,
    Right,
    Rear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HitTable {
    Normal,
    Punch,
    Kick,
    PartialCover,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum MoveMode {
    None = 0,
    Walk = 1,
    Run = 2,
    Jump = 3,
}

impl MoveMode {
    pub fn as_megamek_str(self) -> &'static str {
        match self {
            MoveMode::None => "MOVE_NONE",
            MoveMode::Walk => "MOVE_WALK",
            MoveMode::Run => "MOVE_RUN",
            MoveMode::Jump => "MOVE_JUMP",
        }
    }

    pub fn from_megamek_str(s: &str) -> Self {
        match s {
            "MOVE_WALK" => MoveMode::Walk,
            "MOVE_RUN" => MoveMode::Run,
            "MOVE_JUMP" => MoveMode::Jump,
            _ => MoveMode::None,
        }
    }

    pub const fn attacker_to_hit_mod(self) -> i32 {
        match self {
            MoveMode::None => 0,
            MoveMode::Walk => 1,
            MoveMode::Run => 2,
            MoveMode::Jump => 3,
        }
    }

    pub const fn movement_heat(self, jump_hexes: u8) -> i32 {
        match self {
            MoveMode::None => 0,
            MoveMode::Walk => 1,
            MoveMode::Run => 2,
            MoveMode::Jump => {
                if jump_hexes < 3 { 3 } else { jump_hexes as i32 }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Phase {
    Deployment = 0,
    Movement = 1,
    Firing = 2,
    Physical = 3,
    Heat = 4,
    Victory = 5,
}

impl Phase {
    /// Normalized phase ID (`phase / 3.0`) for `global_context[2]` and ActionTree nodes.
    #[inline]
    pub const fn norm_id(self) -> f32 {
        match self {
            Phase::Deployment => 0.0,
            Phase::Movement => 1.0 / 3.0,
            Phase::Firing => 2.0 / 3.0,
            Phase::Physical => 1.0,
            Phase::Heat => 1.0,
            Phase::Victory => 1.0,
        }
    }
}

/// High-level ground unit class matching `unit.x[31..35]` one-hot ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum UnitClass {
    BipedMek = 0,
    Vehicle = 1,
    Infantry = 2,
    QuadMek = 3,
}

impl UnitClass {
    #[inline]
    pub const fn is_mek(self) -> bool {
        matches!(self, UnitClass::BipedMek | UnitClass::QuadMek)
    }

    #[inline]
    pub const fn is_quad(self) -> bool {
        matches!(self, UnitClass::QuadMek)
    }

    #[inline]
    pub const fn is_vehicle(self) -> bool {
        matches!(self, UnitClass::Vehicle)
    }

    #[inline]
    pub const fn is_infantry(self) -> bool {
        matches!(self, UnitClass::Infantry)
    }
}

/// Exact BattleTech TechManual p. 315 / MegaMek `BVCalculator.java` BV2 pilot-skill
/// multiplier table indexed by `[gunnery.min(8)][piloting.min(8)]`.
pub const BV_SKILL_MULTIPLIERS: [[f32; 9]; 9] = [
    [2.42, 2.31, 2.21, 2.10, 1.93, 1.75, 1.68, 1.59, 1.50], // G=0
    [2.21, 2.11, 2.02, 1.92, 1.76, 1.60, 1.54, 1.46, 1.38], // G=1
    [1.93, 1.85, 1.76, 1.68, 1.54, 1.40, 1.35, 1.28, 1.21], // G=2
    [1.66, 1.58, 1.51, 1.44, 1.32, 1.20, 1.16, 1.10, 1.04], // G=3
    [1.38, 1.32, 1.26, 1.20, 1.10, 1.00, 0.95, 0.90, 0.85], // G=4
    [1.31, 1.19, 1.13, 1.08, 0.99, 0.90, 0.86, 0.81, 0.77], // G=5
    [1.24, 1.12, 1.07, 1.02, 0.94, 0.85, 0.81, 0.77, 0.72], // G=6
    [1.17, 1.06, 1.01, 0.96, 0.88, 0.80, 0.76, 0.72, 0.68], // G=7
    [1.10, 0.99, 0.95, 0.90, 0.83, 0.75, 0.71, 0.68, 0.64], // G=8
];

/// TechManual p. 315 BV2 pilot skill multiplier (non-Anti-Mek Infantry uses `P=5` per MegaMek).
#[inline]
pub fn bv_skill_multiplier(gunnery: u8, piloting: u8, is_infantry: bool) -> f32 {
    let g = (gunnery as usize).min(8);
    let p = if is_infantry {
        5
    } else {
        (piloting as usize).min(8)
    };
    BV_SKILL_MULTIPLIERS[g][p]
}

#[cfg(test)]
mod b17_skill_tests {
    use super::*;

    #[test]
    fn test_bv_skill_multiplier_techmanual_p315() {
        assert!((bv_skill_multiplier(4, 5, false) - 1.00).abs() < 1e-6);
        assert!((bv_skill_multiplier(3, 4, false) - 1.32).abs() < 1e-6);
        assert!((bv_skill_multiplier(5, 6, false) - 0.86).abs() < 1e-6);
        assert!((bv_skill_multiplier(2, 3, false) - 1.68).abs() < 1e-6);
        // Non-Anti-Mek Infantry uses P=5 regardless of piloting column (MegaMek BVCalculator.java)
        assert!((bv_skill_multiplier(3, 8, true) - 1.20).abs() < 1e-6);
        assert!((bv_skill_multiplier(4, 8, true) - 1.00).abs() < 1e-6);
    }
}

/// Ground movement mode matching MegaMek `EntityMovementMode` and `unit.x[89..96]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GroundMoveMode {
    Biped = 0,
    Quad = 1,
    Tracked = 2,
    Wheeled = 3,
    Hover = 4,
    InfLeg = 5,
    InfMotorized = 6,
    InfJump = 7,
}

impl GroundMoveMode {
    /// Index into `unit.x[89..96]` (`InfJump` maps to `INF_LEG` + `jump_mp > 0`).
    #[inline]
    pub const fn feature_slot(self) -> usize {
        match self {
            GroundMoveMode::Biped => 0,
            GroundMoveMode::Quad => 1,
            GroundMoveMode::Tracked => 2,
            GroundMoveMode::Wheeled => 3,
            GroundMoveMode::Hover => 4,
            GroundMoveMode::InfLeg | GroundMoveMode::InfJump => 5,
            GroundMoveMode::InfMotorized => 6,
        }
    }

    #[inline]
    pub const fn tank_motive_type_mod(self) -> i32 {
        match self {
            GroundMoveMode::Tracked => 0,
            GroundMoveMode::Wheeled => 2,
            GroundMoveMode::Hover => 3,
            _ => 0,
        }
    }

    #[inline]
    pub const fn vehicle_bv_type_mod(self) -> f64 {
        match self {
            GroundMoveMode::Tracked => 0.9,
            GroundMoveMode::Wheeled => 0.8,
            GroundMoveMode::Hover => 0.7,
            _ => 0.6,
        }
    }

    pub fn from_blk_motion(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tracked" => Some(GroundMoveMode::Tracked),
            "wheeled" => Some(GroundMoveMode::Wheeled),
            "hover" => Some(GroundMoveMode::Hover),
            "leg" | "foot" | "inf_leg" => Some(GroundMoveMode::InfLeg),
            "motorized" | "inf_motorized" => Some(GroundMoveMode::InfMotorized),
            "jump" | "inf_jump" => Some(GroundMoveMode::InfJump),
            _ => None,
        }
    }
}

/// Vehicle hit-location secondary effect matching `Tank.rollHitLocation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TankHitEffect {
    None,
    MotiveDamage,
    Critical,
}

/// Vehicle critical hit outcomes matching `Tank.CRIT_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TankCrit {
    None,
    Driver,
    WeaponJam,
    WeaponDestroyed,
    Stabilizer,
    Sensor,
    Commander,
    CrewKilled,
    CrewStunned,
    Engine,
    FuelTank,
    Ammo,
    TurretJam,
    TurretLock,
    TurretDestroyed,
}

/// Conventional Infantry platoon weapon types (TW IS Platoons).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum InfantryWeaponKind {
    AutoRifle = 0,
    LaserRifle = 1,
    HeavySrm = 2,
    PortableMg = 3,
    PortableFlamer = 4,
    InfantryLrm = 5,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InfantryWeaponSpec {
    pub kind: InfantryWeaponKind,
    pub name: &'static str,
    pub infantry_damage: f64,
    pub infantry_range: u8,
    pub bv: f64,
    pub is_support: bool,
    pub is_burst: bool,
    pub is_flamer: bool,
    pub is_encumbering: bool,
    pub explicit_short: u8,
    pub explicit_med: u8,
    pub explicit_long: u8,
}

impl InfantryWeaponKind {
    pub const fn spec(self) -> InfantryWeaponSpec {
        match self {
            InfantryWeaponKind::AutoRifle => InfantryWeaponSpec {
                kind: self,
                name: "Auto-Rifle (Modern, Generic)",
                infantry_damage: 0.52,
                infantry_range: 1,
                bv: 1.59,
                is_support: false,
                is_burst: false,
                is_flamer: false,
                is_encumbering: false,
                explicit_short: 1,
                explicit_med: 2,
                explicit_long: 3,
            },
            InfantryWeaponKind::LaserRifle => InfantryWeaponSpec {
                kind: self,
                name: "Laser Rifle",
                infantry_damage: 0.28,
                infantry_range: 2,
                bv: 1.43,
                is_support: false,
                is_burst: false,
                is_flamer: false,
                is_encumbering: false,
                explicit_short: 0,
                explicit_med: 0,
                explicit_long: 6,
            },
            InfantryWeaponKind::HeavySrm => InfantryWeaponSpec {
                kind: self,
                name: "SRM Launcher (Heavy)",
                infantry_damage: 0.57,
                infantry_range: 2,
                bv: 2.91,
                is_support: true,
                is_burst: false,
                is_flamer: false,
                is_encumbering: true,
                explicit_short: 0,
                explicit_med: 0,
                explicit_long: 6,
            },
            InfantryWeaponKind::PortableMg => InfantryWeaponSpec {
                kind: self,
                name: "Machine Gun (Portable)",
                infantry_damage: 0.65,
                infantry_range: 1,
                bv: 1.99,
                is_support: true,
                is_burst: true,
                is_flamer: false,
                is_encumbering: true,
                explicit_short: 1,
                explicit_med: 2,
                explicit_long: 3,
            },
            InfantryWeaponKind::PortableFlamer => InfantryWeaponSpec {
                kind: self,
                name: "Flamer (Man-Portable)",
                infantry_damage: 0.55,
                infantry_range: 0,
                bv: 0.50,
                is_support: true,
                is_burst: false,
                is_flamer: true,
                is_encumbering: true,
                explicit_short: 0,
                explicit_med: 0,
                explicit_long: 0,
            },
            InfantryWeaponKind::InfantryLrm => InfantryWeaponSpec {
                kind: self,
                name: "LRM Launcher (Corean Farshot)",
                infantry_damage: 0.48,
                infantry_range: 3,
                bv: 3.44,
                is_support: true,
                is_burst: false,
                is_flamer: false,
                is_encumbering: true,
                explicit_short: 0,
                explicit_med: 0,
                explicit_long: 9,
            },
        }
    }

    pub fn from_blk_name(raw: &str) -> Option<Self> {
        let lower = raw.trim().to_ascii_lowercase();
        match lower.as_str() {
            "infantryassaultrifle" | "auto-rifle (modern, generic)" | "auto rifle" | "auto-rifle"
            | "infantry automatic rifle" | "infantryautorifle" | "infantry auto rifle" => {
                Some(InfantryWeaponKind::AutoRifle)
            }
            "laser rifle" | "infantrylaserrifle" => Some(InfantryWeaponKind::LaserRifle),
            "infantryheavysrm" | "srm launcher (heavy)" | "infantry heavy srm launcher"
            | "srm launcher (hvy, one-shot)" => Some(InfantryWeaponKind::HeavySrm),
            "machine gun (portable)" | "infantrymgportable" | "infantry mg portable"
            | "infantrymg" => Some(InfantryWeaponKind::PortableMg),
            "flamer (man-portable)" | "infantryportableflamer" | "portable flamer"
            | "flamer (man-pack)" => Some(InfantryWeaponKind::PortableFlamer),
            "infantrylrm" | "lrm launcher (corean farshot)" | "lrm launcher"
            | "lrm launcher (farshot)" => Some(InfantryWeaponKind::InfantryLrm),
            _ => None,
        }
    }

    /// Exact MegaMek `InfantryWeapon.getShortRange/getMediumRange/getLongRange` for tensor parity.
    /// Note: `LaserRifle`, `HeavySrm`, `PortableFlamer`, `InfantryLrm` leave short/med at `0` in MegaMek!
    #[inline]
    pub const fn tensor_ranges(self) -> (u8, u8, u8) {
        let s = self.spec();
        (s.explicit_short, s.explicit_med, s.explicit_long)
    }

    /// Combat short/med/long bracket boundaries from `infantry_range`.
    #[inline]
    pub const fn combat_long_range(self) -> u8 {
        self.spec().infantry_range * 3
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PhysicalKind {
    PunchLeft,
    PunchRight,
    KickLeft,
    KickRight,
    Push,
}

/// Core IntroTech Mech system critical types matching MegaMek `Mek.SYSTEM_*` & `Mek.ACTUATOR_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SystemCrit {
    LifeSupport = 0,
    Sensors = 1,
    Cockpit = 2,
    Engine = 3,
    Gyro = 4,
    Shoulder = 7,
    UpperArm = 8,
    LowerArm = 9,
    Hand = 10,
    Hip = 11,
    UpperLeg = 12,
    LowerLeg = 13,
    Foot = 14,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CritSlotKind {
    Empty,
    System(SystemCrit),
    Weapon(u16), // index into Unit.weapons
    Ammo(u16),   // index into Unit.ammo_bins
    HeatSink,
    JumpJet,
    OtherEquip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CritSlot {
    pub kind: CritSlotKind,
    pub hit: bool,
    pub hittable: bool,
}

impl CritSlot {
    pub const EMPTY: CritSlot = CritSlot {
        kind: CritSlotKind::Empty,
        hit: false,
        hittable: false,
    };

    #[inline]
    pub const fn is_rollable(self) -> bool {
        self.hittable && !self.hit && !matches!(self.kind, CritSlotKind::Empty)
    }
}

/// Canonical 17 IntroTech 3025 weapons matching `schema/state_schema.json` IDs `0..=16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum WeaponKind {
    SmallLaser = 0,
    MediumLaser = 1,
    LargeLaser = 2,
    Ppc = 3,
    Flamer = 4,
    MachineGun = 5,
    Ac2 = 6,
    Ac5 = 7,
    Ac10 = 8,
    Ac20 = 9,
    Lrm5 = 10,
    Lrm10 = 11,
    Lrm15 = 12,
    Lrm20 = 13,
    Srm2 = 14,
    Srm4 = 15,
    Srm6 = 16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeaponSpec {
    pub kind: WeaponKind,
    pub id: u8,
    pub name: &'static str,
    pub heat: i32,
    pub damage: i32,
    pub min_range: u8,
    pub short_range: u8,
    pub med_range: u8,
    pub long_range: u8,
    pub is_cluster: bool,
    pub rack_size: u8,
    pub damage_per_missile: i32,
    pub cluster_group_size: i32,
    pub ammo_per_ton: u16,
    pub is_heat_weapon: bool,
    pub bv: f64,
    pub ammo_bv: f64,
}

impl WeaponSpec {
    #[inline]
    pub const fn uses_ammo(&self) -> bool {
        self.ammo_per_ton > 0
    }

    #[inline]
    pub const fn is_lrm(&self) -> bool {
        matches!(
            self.kind,
            WeaponKind::Lrm5 | WeaponKind::Lrm10 | WeaponKind::Lrm15 | WeaponKind::Lrm20
        )
    }

    #[inline]
    pub const fn is_srm(&self) -> bool {
        matches!(
            self.kind,
            WeaponKind::Srm2 | WeaponKind::Srm4 | WeaponKind::Srm6
        )
    }

    /// Damage per shot when an ammo bin of this weapon explodes (TW p. 127).
    #[inline]
    pub const fn ammo_explosion_damage_per_shot(&self) -> i32 {
        if self.is_lrm() {
            self.rack_size as i32
        } else if self.is_srm() {
            self.rack_size as i32 * 2
        } else {
            self.damage
        }
    }
}

impl WeaponKind {
    pub const ALL: [WeaponKind; 17] = [
        WeaponKind::SmallLaser,
        WeaponKind::MediumLaser,
        WeaponKind::LargeLaser,
        WeaponKind::Ppc,
        WeaponKind::Flamer,
        WeaponKind::MachineGun,
        WeaponKind::Ac2,
        WeaponKind::Ac5,
        WeaponKind::Ac10,
        WeaponKind::Ac20,
        WeaponKind::Lrm5,
        WeaponKind::Lrm10,
        WeaponKind::Lrm15,
        WeaponKind::Lrm20,
        WeaponKind::Srm2,
        WeaponKind::Srm4,
        WeaponKind::Srm6,
    ];

    pub const fn spec(self) -> WeaponSpec {
        match self {
            WeaponKind::SmallLaser => WeaponSpec {
                kind: self, id: 0, name: "Small Laser", heat: 1, damage: 3,
                min_range: 0, short_range: 1, med_range: 2, long_range: 3,
                is_cluster: false, rack_size: 1, damage_per_missile: 3, cluster_group_size: 3,
                ammo_per_ton: 0, is_heat_weapon: false, bv: 9.0, ammo_bv: 0.0,
            },
            WeaponKind::MediumLaser => WeaponSpec {
                kind: self, id: 1, name: "Medium Laser", heat: 3, damage: 5,
                min_range: 0, short_range: 3, med_range: 6, long_range: 9,
                is_cluster: false, rack_size: 1, damage_per_missile: 5, cluster_group_size: 5,
                ammo_per_ton: 0, is_heat_weapon: false, bv: 46.0, ammo_bv: 0.0,
            },
            WeaponKind::LargeLaser => WeaponSpec {
                kind: self, id: 2, name: "Large Laser", heat: 8, damage: 8,
                min_range: 0, short_range: 5, med_range: 10, long_range: 15,
                is_cluster: false, rack_size: 1, damage_per_missile: 8, cluster_group_size: 8,
                ammo_per_ton: 0, is_heat_weapon: false, bv: 123.0, ammo_bv: 0.0,
            },
            WeaponKind::Ppc => WeaponSpec {
                kind: self, id: 3, name: "PPC", heat: 10, damage: 10,
                min_range: 3, short_range: 6, med_range: 12, long_range: 18,
                is_cluster: false, rack_size: 1, damage_per_missile: 10, cluster_group_size: 10,
                ammo_per_ton: 0, is_heat_weapon: false, bv: 176.0, ammo_bv: 0.0,
            },
            WeaponKind::Flamer => WeaponSpec {
                kind: self, id: 4, name: "Flamer", heat: 3, damage: 2,
                min_range: 0, short_range: 1, med_range: 2, long_range: 3,
                is_cluster: false, rack_size: 1, damage_per_missile: 2, cluster_group_size: 2,
                ammo_per_ton: 0, is_heat_weapon: true, bv: 6.0, ammo_bv: 0.0,
            },
            WeaponKind::MachineGun => WeaponSpec {
                kind: self, id: 5, name: "Machine Gun", heat: 0, damage: 2,
                min_range: 0, short_range: 1, med_range: 2, long_range: 3,
                is_cluster: false, rack_size: 1, damage_per_missile: 2, cluster_group_size: 2,
                ammo_per_ton: 200, is_heat_weapon: false, bv: 5.0, ammo_bv: 1.0,
            },
            WeaponKind::Ac2 => WeaponSpec {
                kind: self, id: 6, name: "AC/2", heat: 1, damage: 2,
                min_range: 4, short_range: 8, med_range: 16, long_range: 24,
                is_cluster: false, rack_size: 1, damage_per_missile: 2, cluster_group_size: 2,
                ammo_per_ton: 45, is_heat_weapon: false, bv: 37.0, ammo_bv: 5.0,
            },
            WeaponKind::Ac5 => WeaponSpec {
                kind: self, id: 7, name: "AC/5", heat: 1, damage: 5,
                min_range: 3, short_range: 6, med_range: 12, long_range: 18,
                is_cluster: false, rack_size: 1, damage_per_missile: 5, cluster_group_size: 5,
                ammo_per_ton: 20, is_heat_weapon: false, bv: 70.0, ammo_bv: 9.0,
            },
            WeaponKind::Ac10 => WeaponSpec {
                kind: self, id: 8, name: "AC/10", heat: 3, damage: 10,
                min_range: 0, short_range: 5, med_range: 10, long_range: 15,
                is_cluster: false, rack_size: 1, damage_per_missile: 10, cluster_group_size: 10,
                ammo_per_ton: 10, is_heat_weapon: false, bv: 123.0, ammo_bv: 15.0,
            },
            WeaponKind::Ac20 => WeaponSpec {
                kind: self, id: 9, name: "AC/20", heat: 7, damage: 20,
                min_range: 0, short_range: 3, med_range: 6, long_range: 9,
                is_cluster: false, rack_size: 1, damage_per_missile: 20, cluster_group_size: 20,
                ammo_per_ton: 5, is_heat_weapon: false, bv: 178.0, ammo_bv: 22.0,
            },
            WeaponKind::Lrm5 => WeaponSpec {
                kind: self, id: 10, name: "LRM 5", heat: 2, damage: 5,
                min_range: 6, short_range: 7, med_range: 14, long_range: 21,
                is_cluster: true, rack_size: 5, damage_per_missile: 1, cluster_group_size: 5,
                ammo_per_ton: 24, is_heat_weapon: false, bv: 45.0, ammo_bv: 6.0,
            },
            WeaponKind::Lrm10 => WeaponSpec {
                kind: self, id: 11, name: "LRM 10", heat: 4, damage: 10,
                min_range: 6, short_range: 7, med_range: 14, long_range: 21,
                is_cluster: true, rack_size: 10, damage_per_missile: 1, cluster_group_size: 5,
                ammo_per_ton: 12, is_heat_weapon: false, bv: 90.0, ammo_bv: 11.0,
            },
            WeaponKind::Lrm15 => WeaponSpec {
                kind: self, id: 12, name: "LRM 15", heat: 5, damage: 15,
                min_range: 6, short_range: 7, med_range: 14, long_range: 21,
                is_cluster: true, rack_size: 15, damage_per_missile: 1, cluster_group_size: 5,
                ammo_per_ton: 8, is_heat_weapon: false, bv: 136.0, ammo_bv: 17.0,
            },
            WeaponKind::Lrm20 => WeaponSpec {
                kind: self, id: 13, name: "LRM 20", heat: 6, damage: 20,
                min_range: 6, short_range: 7, med_range: 14, long_range: 21,
                is_cluster: true, rack_size: 20, damage_per_missile: 1, cluster_group_size: 5,
                ammo_per_ton: 6, is_heat_weapon: false, bv: 181.0, ammo_bv: 23.0,
            },
            WeaponKind::Srm2 => WeaponSpec {
                kind: self, id: 14, name: "SRM 2", heat: 2, damage: 4,
                min_range: 0, short_range: 3, med_range: 6, long_range: 9,
                is_cluster: true, rack_size: 2, damage_per_missile: 2, cluster_group_size: 2,
                ammo_per_ton: 50, is_heat_weapon: false, bv: 21.0, ammo_bv: 3.0,
            },
            WeaponKind::Srm4 => WeaponSpec {
                kind: self, id: 15, name: "SRM 4", heat: 3, damage: 8,
                min_range: 0, short_range: 3, med_range: 6, long_range: 9,
                is_cluster: true, rack_size: 4, damage_per_missile: 2, cluster_group_size: 2,
                ammo_per_ton: 25, is_heat_weapon: false, bv: 39.0, ammo_bv: 5.0,
            },
            WeaponKind::Srm6 => WeaponSpec {
                kind: self, id: 16, name: "SRM 6", heat: 4, damage: 12,
                min_range: 0, short_range: 3, med_range: 6, long_range: 9,
                is_cluster: true, rack_size: 6, damage_per_missile: 2, cluster_group_size: 2,
                ammo_per_ton: 15, is_heat_weapon: false, bv: 59.0, ammo_bv: 7.0,
            },
        }
    }

    /// True if weapon consumes ammunition.
    #[inline]
    pub const fn uses_ammo(self) -> bool {
        self.spec().ammo_per_ton > 0
    }

    /// True if weapon deals anti-infantry burst dice damage (TW p. 215 / `WeaponType.WEAPON_BURST_*`).
    #[inline]
    pub const fn is_anti_infantry_burst(self) -> bool {
        matches!(
            self,
            WeaponKind::SmallLaser | WeaponKind::Flamer | WeaponKind::MachineGun
        )
    }

    /// Parse weapon kind from MegaMek `.mtf` or `.blk` equipment line (case-insensitive, stripped).
    pub fn from_mtf_name(raw: &str) -> Option<Self> {
        let s = raw.trim();
        // Strip rear marker like "(R)" before matching
        let clean = s
            .strip_suffix("(R)")
            .or_else(|| s.strip_suffix("(r)"))
            .unwrap_or(s)
            .trim();
        let lower = clean.to_ascii_lowercase();
        match lower.as_str() {
            "small laser" | "issmalllaser" | "small laser (r)" | "is small laser" => {
                Some(WeaponKind::SmallLaser)
            }
            "medium laser" | "ismediumlaser" | "medium laser (r)" | "is medium laser" => {
                Some(WeaponKind::MediumLaser)
            }
            "large laser" | "islargelaser" | "large laser (r)" | "is large laser" => {
                Some(WeaponKind::LargeLaser)
            }
            "ppc" | "isppc" | "is ppc" | "particle cannon" => Some(WeaponKind::Ppc),
            "flamer" | "isflamer" | "is flamer" | "vehicle flamer" | "isvehicleflamer" => {
                Some(WeaponKind::Flamer)
            }
            "machine gun" | "ismachinegun" | "is machine gun" | "mg" => {
                Some(WeaponKind::MachineGun)
            }
            "autocannon/2" | "ac/2" | "isac2" | "is ac/2" | "is autocannon/2" => {
                Some(WeaponKind::Ac2)
            }
            "autocannon/5" | "ac/5" | "isac5" | "is ac/5" | "is autocannon/5" => {
                Some(WeaponKind::Ac5)
            }
            "autocannon/10" | "ac/10" | "isac10" | "is ac/10" | "is autocannon/10" => {
                Some(WeaponKind::Ac10)
            }
            "autocannon/20" | "ac/20" | "isac20" | "is ac/20" | "is autocannon/20" => {
                Some(WeaponKind::Ac20)
            }
            "lrm 5" | "lrm-5" | "islrm5" | "is lrm 5" | "is lrm-5" => Some(WeaponKind::Lrm5),
            "lrm 10" | "lrm-10" | "islrm10" | "is lrm 10" | "is lrm-10" => Some(WeaponKind::Lrm10),
            "lrm 15" | "lrm-15" | "islrm15" | "is lrm 15" | "is lrm-15" => Some(WeaponKind::Lrm15),
            "lrm 20" | "lrm-20" | "islrm20" | "is lrm 20" | "is lrm-20" => Some(WeaponKind::Lrm20),
            "srm 2" | "srm-2" | "issrm2" | "is srm 2" | "is srm-2" => Some(WeaponKind::Srm2),
            "srm 4" | "srm-4" | "issrm4" | "is srm 4" | "is srm-4" => Some(WeaponKind::Srm4),
            "srm 6" | "srm-6" | "issrm6" | "is srm 6" | "is srm-6" => Some(WeaponKind::Srm6),
            _ => None,
        }
    }

    /// Parse ammo bin kind + shots (including half-ton MG ammo!) from MegaMek `.mtf` crit line.
    pub fn ammo_from_mtf_name(raw: &str) -> Option<(Self, u16)> {
        let lower = raw.trim().to_ascii_lowercase();
        let is_half = lower.contains("(half)") || lower.contains("half");
        let is_ammo = lower.contains("ammo");
        if !is_ammo {
            return None;
        }
        let kind = if lower.contains("lrm 20") || lower.contains("lrm-20") || lower.contains("lrm20") {
            WeaponKind::Lrm20
        } else if lower.contains("lrm 15") || lower.contains("lrm-15") || lower.contains("lrm15") {
            WeaponKind::Lrm15
        } else if lower.contains("lrm 10") || lower.contains("lrm-10") || lower.contains("lrm10") {
            WeaponKind::Lrm10
        } else if lower.contains("lrm 5") || lower.contains("lrm-5") || lower.contains("lrm5") {
            WeaponKind::Lrm5
        } else if lower.contains("srm 6") || lower.contains("srm-6") || lower.contains("srm6") {
            WeaponKind::Srm6
        } else if lower.contains("srm 4") || lower.contains("srm-4") || lower.contains("srm4") {
            WeaponKind::Srm4
        } else if lower.contains("srm 2") || lower.contains("srm-2") || lower.contains("srm2") {
            WeaponKind::Srm2
        } else if lower.contains("ac/20") || lower.contains("ac20") || lower.contains("autocannon/20") {
            WeaponKind::Ac20
        } else if lower.contains("ac/10") || lower.contains("ac10") || lower.contains("autocannon/10") {
            WeaponKind::Ac10
        } else if lower.contains("ac/5") || lower.contains("ac5") || lower.contains("autocannon/5") {
            WeaponKind::Ac5
        } else if lower.contains("ac/2") || lower.contains("ac2") || lower.contains("autocannon/2") {
            WeaponKind::Ac2
        } else if lower.contains("mg") || lower.contains("machine gun") {
            WeaponKind::MachineGun
        } else {
            return None;
        };
        let full = kind.spec().ammo_per_ton;
        let shots = if is_half { full / 2 } else { full };
        Some((kind, shots))
    }
}

/// Exact probability `P(2d6 >= target)`.
#[inline]
pub const fn prob_2d6_gte(target: i32) -> f32 {
    match target {
        ..=2 => 1.0,
        3 => 35.0 / 36.0,
        4 => 33.0 / 36.0,
        5 => 30.0 / 36.0,
        6 => 26.0 / 36.0,
        7 => 21.0 / 36.0,
        8 => 15.0 / 36.0,
        9 => 10.0 / 36.0,
        10 => 6.0 / 36.0,
        11 => 3.0 / 36.0,
        12 => 1.0 / 36.0,
        13.. => 0.0,
    }
}

/// Exact MegaMek `Compute.clusterHitsTable` for rack/trooper sizes `1..=30` and 2d6 rolls `2..=12`.
pub const fn cluster_hits(rack_size: u8, roll_2d6: u8) -> u8 {
    let r = if roll_2d6 < 2 {
        0usize
    } else if roll_2d6 > 12 {
        10usize
    } else {
        (roll_2d6 - 2) as usize
    };
    const TABLE: [[u8; 11]; 30] = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],       // 1
        [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2],       // 2
        [1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3],       // 3
        [1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4],       // 4
        [1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5],       // 5
        [2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6],       // 6
        [2, 2, 3, 4, 4, 4, 4, 6, 6, 7, 7],       // 7
        [2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8],       // 8
        [3, 3, 4, 5, 5, 5, 5, 7, 7, 9, 9],       // 9
        [3, 3, 4, 6, 6, 6, 6, 8, 8, 10, 10],     // 10
        [4, 4, 5, 7, 7, 7, 7, 9, 9, 11, 11],     // 11
        [4, 4, 5, 8, 8, 8, 8, 10, 10, 12, 12],   // 12
        [4, 4, 5, 8, 8, 8, 8, 11, 11, 13, 13],   // 13
        [5, 5, 6, 9, 9, 9, 9, 11, 11, 14, 14],   // 14
        [5, 5, 6, 9, 9, 9, 9, 12, 12, 15, 15],   // 15
        [5, 5, 7, 10, 10, 10, 10, 13, 13, 16, 16], // 16
        [5, 5, 7, 10, 10, 10, 10, 14, 14, 17, 17], // 17
        [6, 6, 8, 11, 11, 11, 11, 14, 14, 18, 18], // 18
        [6, 6, 8, 11, 11, 11, 11, 15, 15, 19, 19], // 19
        [6, 6, 9, 12, 12, 12, 12, 16, 16, 20, 20], // 20
        [7, 7, 9, 13, 13, 13, 13, 17, 17, 21, 21], // 21
        [7, 7, 9, 14, 14, 14, 14, 18, 18, 22, 22], // 22
        [7, 7, 10, 15, 15, 15, 15, 19, 19, 23, 23], // 23
        [8, 8, 10, 16, 16, 16, 16, 20, 20, 24, 24], // 24
        [8, 8, 10, 16, 16, 16, 16, 21, 21, 25, 25], // 25
        [9, 9, 11, 17, 17, 17, 17, 21, 21, 26, 26], // 26
        [9, 9, 11, 17, 17, 17, 17, 22, 22, 27, 27], // 27
        [9, 9, 11, 17, 17, 17, 17, 23, 23, 28, 28], // 28
        [10, 10, 12, 18, 18, 18, 18, 23, 23, 29, 29], // 29
        [10, 10, 12, 18, 18, 18, 18, 24, 24, 30, 30], // 30
    ];
    if rack_size == 0 {
        0
    } else if rack_size <= 30 {
        TABLE[(rack_size - 1) as usize][r]
    } else {
        rack_size
    }
}

/// Expected number of missiles hitting on 2d6 for a cluster weapon.
pub fn expected_cluster_hits(rack_size: u8) -> f32 {
    const WEIGHTS: [f32; 11] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
    let mut sum = 0.0_f32;
    for (i, &w) in WEIGHTS.iter().enumerate() {
        sum += w * (cluster_hits(rack_size, (i as u8) + 2) as f32);
    }
    sum / 36.0
}

/// Exact MegaMek `Mek.innerRollHitLocation` for `HIT_NORMAL` / `HIT_PARTIAL_COVER`.
/// Returns `(location, is_rear_armor, is_through_armor_crit)`.
pub const fn hit_location_normal(side: HitSide, roll_2d6: u8) -> (Location, bool, bool) {
    let rear = matches!(side, HitSide::Rear);
    match side {
        HitSide::Front | HitSide::Rear => match roll_2d6 {
            2 => (Location::CenterTorso, rear, true),
            3 | 4 => (Location::RightArm, rear, false),
            5 => (Location::RightLeg, rear, false),
            6 => (Location::RightTorso, rear, false),
            7 => (Location::CenterTorso, rear, false),
            8 => (Location::LeftTorso, rear, false),
            9 => (Location::LeftLeg, rear, false),
            10 | 11 => (Location::LeftArm, rear, false),
            _ => (Location::Head, rear, false), // 12
        },
        HitSide::Left => match roll_2d6 {
            2 => (Location::LeftTorso, false, true),
            3 | 6 => (Location::LeftLeg, false, false),
            4 | 5 => (Location::LeftArm, false, false),
            7 => (Location::LeftTorso, false, false),
            8 => (Location::CenterTorso, false, false),
            9 => (Location::RightTorso, false, false),
            10 => (Location::RightArm, false, false),
            11 => (Location::RightLeg, false, false),
            _ => (Location::Head, false, false),
        },
        HitSide::Right => match roll_2d6 {
            2 => (Location::RightTorso, false, true),
            3 | 6 => (Location::RightLeg, false, false),
            4 | 5 => (Location::RightArm, false, false),
            7 => (Location::RightTorso, false, false),
            8 => (Location::CenterTorso, false, false),
            9 => (Location::LeftTorso, false, false),
            10 => (Location::LeftArm, false, false),
            11 => (Location::LeftLeg, false, false),
            _ => (Location::Head, false, false),
        },
    }
}

/// Exact MegaMek `Mek.innerRollHitLocation` for `HIT_PUNCH` (1d6).
pub const fn hit_location_punch(side: HitSide, roll_1d6: u8) -> (Location, bool) {
    let rear = matches!(side, HitSide::Rear);
    match side {
        HitSide::Front | HitSide::Rear => match roll_1d6 {
            1 => (Location::LeftArm, rear),
            2 => (Location::LeftTorso, rear),
            3 => (Location::CenterTorso, rear),
            4 => (Location::RightTorso, rear),
            5 => (Location::RightArm, rear),
            _ => (Location::Head, rear),
        },
        HitSide::Left => match roll_1d6 {
            1 | 2 => (Location::LeftTorso, false),
            3 => (Location::CenterTorso, false),
            4 | 5 => (Location::LeftArm, false),
            _ => (Location::Head, false),
        },
        HitSide::Right => match roll_1d6 {
            1 | 2 => (Location::RightTorso, false),
            3 => (Location::CenterTorso, false),
            4 | 5 => (Location::RightArm, false),
            _ => (Location::Head, false),
        },
    }
}

/// Exact MegaMek `Mek.innerRollHitLocation` for `HIT_KICK` (1d6).
pub const fn hit_location_kick(side: HitSide, roll_1d6: u8) -> (Location, bool) {
    let rear = matches!(side, HitSide::Rear);
    match side {
        HitSide::Front | HitSide::Rear => {
            if roll_1d6 <= 3 {
                (Location::RightLeg, rear)
            } else {
                (Location::LeftLeg, rear)
            }
        }
        HitSide::Left => (Location::LeftLeg, false),
        HitSide::Right => (Location::RightLeg, false),
    }
}

/// Exact MegaMek `QuadMek.innerRollHitLocation` for `HIT_NORMAL` / `HIT_PARTIAL_COVER`.
/// Note: On Quads, `RightArm` = Front Right Leg (`FRL`), `LeftArm` = Front Left Leg (`FLL`).
pub const fn quad_hit_location_normal(side: HitSide, roll_2d6: u8) -> (Location, bool, bool) {
    match side {
        HitSide::Front => match roll_2d6 {
            2 => (Location::CenterTorso, false, true),
            3 => (Location::LeftLeg, false, false),
            4 | 5 => (Location::LeftArm, false, false),
            6 => (Location::LeftTorso, false, false),
            7 => (Location::CenterTorso, false, false),
            8 => (Location::RightTorso, false, false),
            9 | 10 => (Location::RightArm, false, false),
            11 => (Location::RightLeg, false, false),
            _ => (Location::Head, false, false),
        },
        HitSide::Rear => match roll_2d6 {
            2 => (Location::CenterTorso, true, true),
            3 => (Location::LeftArm, true, false),
            4 | 5 => (Location::LeftLeg, true, false),
            6 => (Location::LeftTorso, true, false),
            7 => (Location::CenterTorso, true, false),
            8 => (Location::RightTorso, true, false),
            9 | 10 => (Location::RightLeg, true, false),
            11 => (Location::RightArm, true, false),
            _ => (Location::Head, true, false),
        },
        HitSide::Left => match roll_2d6 {
            2 => (Location::LeftTorso, false, true),
            3 => (Location::RightArm, false, false),
            4 | 5 => (Location::LeftArm, false, false),
            6 => (Location::RightTorso, false, false),
            7 => (Location::LeftTorso, false, false),
            8 => (Location::CenterTorso, false, false),
            9 | 10 => (Location::LeftLeg, false, false),
            11 => (Location::RightLeg, false, false),
            _ => (Location::Head, false, false),
        },
        HitSide::Right => match roll_2d6 {
            2 => (Location::RightTorso, false, true),
            3 => (Location::LeftArm, false, false),
            4 | 5 => (Location::RightArm, false, false),
            6 => (Location::CenterTorso, false, false),
            7 => (Location::RightTorso, false, false),
            8 => (Location::LeftTorso, false, false),
            9 | 10 => (Location::RightLeg, false, false),
            11 => (Location::LeftLeg, false, false),
            _ => (Location::Head, false, false),
        },
    }
}

/// Exact MegaMek `QuadMek.innerRollHitLocation` for `HIT_PUNCH` (1d6).
pub const fn quad_hit_location_punch(side: HitSide, roll_1d6: u8) -> (Location, bool) {
    match side {
        HitSide::Front => match roll_1d6 {
            1 => (Location::LeftArm, false),
            2 => (Location::LeftTorso, false),
            3 => (Location::CenterTorso, false),
            4 => (Location::RightTorso, false),
            5 => (Location::RightArm, false),
            _ => (Location::Head, false),
        },
        HitSide::Rear => match roll_1d6 {
            1 => (Location::LeftLeg, true),
            2 => (Location::LeftTorso, true),
            3 => (Location::CenterTorso, true),
            4 => (Location::RightTorso, true),
            5 => (Location::RightLeg, true),
            _ => (Location::Head, true),
        },
        HitSide::Left => match roll_1d6 {
            1 | 2 => (Location::LeftTorso, false),
            3 => (Location::CenterTorso, false),
            4 => (Location::LeftArm, false),
            5 => (Location::LeftLeg, false),
            _ => (Location::Head, false),
        },
        HitSide::Right => match roll_1d6 {
            1 | 2 => (Location::RightTorso, false),
            3 => (Location::CenterTorso, false),
            4 => (Location::RightArm, false),
            5 => (Location::RightLeg, false),
            _ => (Location::Head, false),
        },
    }
}

/// Exact MegaMek `QuadMek.innerRollHitLocation` for `HIT_KICK` (1d6).
pub const fn quad_hit_location_kick(side: HitSide, roll_1d6: u8) -> (Location, bool) {
    let left = roll_1d6 <= 3;
    match side {
        HitSide::Front => (if left { Location::LeftArm } else { Location::RightArm }, false),
        HitSide::Rear => (if left { Location::LeftLeg } else { Location::RightLeg }, false),
        HitSide::Left => (if left { Location::LeftLeg } else { Location::LeftArm }, false),
        HitSide::Right => (if left { Location::RightArm } else { Location::RightLeg }, false),
    }
}

/// Exact MegaMek `Tank.rollHitLocation` (`Tank.java:1165-1280`).
/// Uses canonical `Location` indices matching MegaMek `Tank.LOC_*`:
/// `CenterTorso=1 (FRONT), RightTorso=2 (RIGHT), LeftTorso=3 (LEFT), RightArm=4 (REAR), LeftArm=5 (TURRET)`.
pub const fn tank_hit_location(
    side: HitSide,
    has_turret: bool,
    roll_2d6: u8,
) -> (Location, TankHitEffect) {
    let base_loc = match side {
        HitSide::Front => Location::CenterTorso, // Tank.LOC_FRONT = 1
        HitSide::Right => Location::RightTorso,  // Tank.LOC_RIGHT = 2
        HitSide::Left => Location::LeftTorso,    // Tank.LOC_LEFT = 3
        HitSide::Rear => Location::RightArm,     // Tank.LOC_REAR = 4
    };
    let is_side = matches!(side, HitSide::Left | HitSide::Right);
    let is_rear = matches!(side, HitSide::Rear);
    match roll_2d6 {
        2 => (base_loc, TankHitEffect::Critical),
        3 | 4 => (base_loc, TankHitEffect::MotiveDamage),
        5 => {
            let loc = if is_side {
                Location::CenterTorso // FRONT
            } else {
                Location::LeftTorso // LEFT (for both front & rear in Tank.java:1194-1199)
            };
            (loc, TankHitEffect::MotiveDamage)
        }
        6 | 7 => (base_loc, TankHitEffect::None),
        8 => {
            if is_side {
                (base_loc, TankHitEffect::Critical)
            } else {
                (base_loc, TankHitEffect::None)
            }
        }
        9 => {
            let loc = if is_side {
                Location::RightArm // REAR
            } else if is_rear {
                Location::RightTorso // RIGHT
            } else {
                Location::LeftTorso // LEFT
            };
            (loc, TankHitEffect::MotiveDamage)
        }
        10 | 11 => {
            if has_turret {
                (Location::LeftArm, TankHitEffect::None) // TURRET = 5
            } else {
                (base_loc, TankHitEffect::None)
            }
        }
        _ => {
            // 12
            if has_turret {
                (Location::LeftArm, TankHitEffect::Critical) // TURRET = 5
            } else {
                (base_loc, TankHitEffect::Critical)
            }
        }
    }
}

/// Exact `Entity.getMotiveSideMod` (`Entity.java:12576-12589`).
#[inline]
pub const fn tank_motive_side_mod(side: HitSide) -> i32 {
    match side {
        HitSide::Front => 0,
        HitSide::Rear => 1,
        HitSide::Left | HitSide::Right => 2,
    }
}

/// Exact TW Vehicle Motive Damage table (`2d6 + side_mod + type_mod`):
/// returns damage level `0` (none), `1` (minor), `2` (moderate), `3` (heavy), `4` (immobilized).
#[inline]
pub const fn tank_motive_damage_level(modified_roll: i32) -> u8 {
    match modified_roll {
        ..=7 => 0,
        8..=9 => 1,
        10..=11 => 2,
        12..=13 => 3,
        _ => 4,
    }
}

/// Exact MegaMek `Compute.getInfantryRangeMods` (`Compute.java:1770-1885`).
/// Returns `None` if out of range, else `Some(range_mod)`.
pub const fn infantry_range_mod(distance: u32, infantry_range: u8) -> Option<i32> {
    match infantry_range {
        0 => {
            if distance == 0 {
                Some(0)
            } else {
                None
            }
        }
        1 => match distance {
            0 => Some(-2),
            1 => Some(0),
            2 => Some(2),
            3 => Some(4),
            _ => None,
        },
        2 => match distance {
            0 => Some(-2),
            1..=2 => Some(0),
            3..=4 => Some(2),
            5..=6 => Some(4),
            _ => None,
        },
        3 => match distance {
            0 => Some(-2),
            1..=3 => Some(0),
            4..=6 => Some(2),
            7..=9 => Some(4),
            _ => None,
        },
        _ => None,
    }
}

/// Exact Classic BattleTech Quad Mech internal structure table (20..=100 tons):
/// All 4 legs (`RA, LA, RL, LL`) use the Leg internal structure value (`QuadMek.java:436`).
pub const fn internal_structure_for_quad_tonnage(tonnage: u16) -> [i16; 8] {
    let mut is = internal_structure_for_tonnage(tonnage);
    is[Location::RightArm.idx()] = is[Location::RightLeg.idx()];
    is[Location::LeftArm.idx()] = is[Location::LeftLeg.idx()];
    is
}

/// Exact Vehicle internal structure (`ceil(tonnage / 10)` per location, `Tank.autoSetInternal`).
/// Locations: `BODY(0)=0, FRONT(1)=v, RIGHT(2)=v, LEFT(3)=v, REAR(4)=v, TURRET(5)=v if has_turret else 0`.
pub const fn internal_structure_for_vehicle(tonnage: u16, has_turret: bool) -> [i16; 8] {
    let v = ((tonnage + 9) / 10) as i16;
    [
        0,
        v,
        v,
        v,
        v,
        if has_turret { v } else { 0 },
        0,
        0,
    ]
}

/// Determining Critical Hits table (Total Warfare p. 123): 2..7 -> 0, 8..9 -> 1, 10..11 -> 2, 12 -> 3.
#[inline]
pub const fn crit_count_for_roll(roll_2d6: u8) -> u8 {
    match roll_2d6 {
        ..=7 => 0,
        8 | 9 => 1,
        10 | 11 => 2,
        12.. => 3,
    }
}

/// Standard Classic BattleTech Target Movement Modifier for ground/jump hexes moved.
#[inline]
pub const fn target_movement_modifier(hexes_moved: u8, jumped: bool) -> i32 {
    let base = match hexes_moved {
        0..=2 => 0,
        3..=4 => 1,
        5..=6 => 2,
        7..=9 => 3,
        10..=17 => 4,
        18..=24 => 5,
        _ => 6,
    };
    base + if jumped { 1 } else { 0 }
}

/// Exact Classic BattleTech Biped Mech internal structure table (20..=100 tons) in `Mek.LOC_*` order:
/// `[HD, CT, RT, LT, RA, LA, RL, LL]`.
pub const fn internal_structure_for_tonnage(tonnage: u16) -> [i16; 8] {
    match tonnage {
        20 => [3, 6, 5, 5, 3, 3, 4, 4],
        25 => [3, 8, 6, 6, 4, 4, 6, 6],
        30 => [3, 10, 7, 7, 5, 5, 7, 7],
        35 => [3, 11, 8, 8, 6, 6, 8, 8],
        40 => [3, 12, 10, 10, 6, 6, 10, 10],
        45 => [3, 14, 11, 11, 7, 7, 11, 11],
        50 => [3, 16, 12, 12, 8, 8, 12, 12],
        55 => [3, 18, 13, 13, 9, 9, 13, 13],
        60 => [3, 20, 14, 14, 10, 10, 14, 14],
        65 => [3, 21, 15, 15, 10, 10, 15, 15],
        70 => [3, 22, 15, 15, 11, 11, 15, 15],
        75 => [3, 23, 16, 16, 12, 12, 16, 16],
        80 => [3, 25, 17, 17, 13, 13, 17, 17],
        85 => [3, 27, 18, 18, 14, 14, 18, 18],
        90 => [3, 29, 19, 19, 15, 15, 19, 19],
        95 => [3, 30, 20, 20, 16, 16, 20, 20],
        _ => [3, 31, 21, 21, 17, 17, 21, 21], // 100t
    }
}

/// Total Warfare Heat Scale effects (p. 160).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeatEffects {
    pub mp_penalty: u8,
    pub fire_modifier: i32,
    pub shutdown_target: Option<u8>, // 2d6 target to AVOID shutdown (None if auto or no check)
    pub auto_shutdown: bool,
    pub ammo_exp_target: Option<u8>, // 2d6 target to AVOID ammo explosion
}

pub const fn heat_scale_effects(heat: i32) -> HeatEffects {
    let mp_penalty = if heat >= 25 {
        5
    } else if heat >= 20 {
        4
    } else if heat >= 15 {
        3
    } else if heat >= 10 {
        2
    } else if heat >= 5 {
        1
    } else {
        0
    };

    let fire_modifier = if heat >= 24 {
        4
    } else if heat >= 17 {
        3
    } else if heat >= 13 {
        2
    } else if heat >= 8 {
        1
    } else {
        0
    };

    let auto_shutdown = heat >= 30;
    let shutdown_target = if heat >= 30 {
        None
    } else if heat >= 26 {
        Some(10)
    } else if heat >= 22 {
        Some(8)
    } else if heat >= 18 {
        Some(6)
    } else if heat >= 14 {
        Some(4)
    } else {
        None
    };

    let ammo_exp_target = if heat >= 28 {
        Some(8)
    } else if heat >= 23 {
        Some(6)
    } else if heat >= 19 {
        Some(4)
    } else {
        None
    };

    HeatEffects {
        mp_penalty,
        fire_modifier,
        shutdown_target,
        auto_shutdown,
        ammo_exp_target,
    }
}
