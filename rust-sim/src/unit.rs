//! Canonical runtime BattleMech (`Unit`) state shared by Combat, Physical, Heat,
//! GameState, ActionTree, and Oracle parity tests.

use serde::{Deserialize, Serialize};

use crate::blk::{InfantryTemplate, TankTemplate, UnitTemplate};
use crate::board::{Board, FiringArc};
use crate::bv::run_mp_from_walk;
use crate::mtf::MechTemplate;
use crate::types::{
    heat_scale_effects, Coords, CritSlot, CritSlotKind, Facing, GroundMoveMode,
    InfantryWeaponKind, Location, MoveMode, SystemCrit, UnitClass, WeaponKind,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeaponInstance {
    pub eq_num: usize,
    pub kind: WeaponKind,
    /// Present strictly for Conventional Infantry squad-weighted platoon weapons.
    pub infantry_weapon: Option<InfantryWeaponKind>,
    pub location: Location,
    pub second_location: Option<Location>,
    pub rear_mounted: bool,
    pub destroyed: bool,
    pub jammed: bool,
    pub fired_this_round: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmmoBinInstance {
    pub eq_num: usize,
    pub kind: WeaponKind,
    pub location: Location,
    pub shots_left: u16,
    pub max_shots: u16,
    pub destroyed: bool,
    pub exploded: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Unit {
    pub id: u32,
    pub player: u8,
    pub team: u8,
    pub unit_class: UnitClass,
    pub move_mode: GroundMoveMode,
    pub chassis: String,
    pub model: String,
    pub short_name: String,
    pub mtf_path: String,
    pub weight: u16,
    /// Exact tonnage in float (matches `TestInfantry.getWeight` for infantry, `weight as f32` for Meks/Vehicles).
    pub weight_tons: f32,
    pub initial_bv: u32,
    /// False while waiting to deploy in `Phase::Deployment`; true once placed on the board.
    pub deployed: bool,

    // Pilot / crew state
    pub gunnery: u8,
    pub piloting: u8,
    pub pilot_hits: u8,
    pub pilot_unconscious: bool,
    pub pilot_dead: bool,

    // Spatial & pose state
    pub pos: Coords,
    pub facing: Facing,
    pub secondary_facing: Facing,
    pub arms_flipped: bool,
    pub elevation: i32,
    pub prone: bool,
    pub shutdown: bool,
    pub destroyed: bool,

    // Per-round phase & movement tracking
    pub moved_this_round: MoveMode,
    pub hexes_moved: u8,
    pub mp_used: u8,
    pub has_moved_phase: bool,
    pub has_fired_phase: bool,
    pub has_physical_phase: bool,
    pub arm_fired_this_round: [bool; 2], // [LA, RA]
    pub leg_fired_this_round: [bool; 2], // [LL, RL]

    // Base chassis stats
    pub base_walk_mp: u8,
    pub base_jump_mp: u8,
    pub base_heat_sinks: u8,
    /// Number of heat sinks mounted inside the engine (not hittable via crit slots).
    pub engine_internal_sinks: u8,

    // Armor & structure (`Location::ALL` order 0..8; rear order [CT, RT, LT])
    // For Vehicles: `0=BODY, 1=FRONT, 2=RIGHT, 3=LEFT, 4=REAR, 5=TURRET`.
    // For Infantry: `internal[0]` = surviving troopers, `max_internal[0]` = initial troopers.
    pub armor_front: [i32; 8],
    pub max_armor_front: [i32; 8],
    pub armor_rear: [i32; 3],
    pub max_armor_rear: [i32; 3],
    pub internal: [i32; 8],
    pub max_internal: [i32; 8],
    pub location_destroyed: [bool; 8],

    // Critical slots (6 for Head/Legs [and Front Legs on Quad], 12 for Torsos/Arms; empty for Tank/Infantry)
    pub crits: [Vec<CritSlot>; 8],

    // Equipment
    pub weapons: Vec<WeaponInstance>,
    pub ammo_bins: Vec<AmmoBinInstance>,

    // Heat & phase damage tracking
    pub heat: i32,
    pub heat_buildup: i32,
    pub external_heat: i32,
    pub damage_taken_this_phase: i32,
    /// MegaMek external searchlight flag (`TWDamageManager.java:835`: torso hits roll 2d6 >= 7 to destroy).
    pub has_searchlight: bool,

    // Ground Combat Vehicle state
    pub has_turret: bool,
    pub turret_locked: bool,
    pub is_ice_engine: bool,
    pub motive_damage: u8,
    pub motive_penalty: u8,
    pub minor_motive_damage: bool,
    pub moderate_motive_damage: bool,
    pub heavy_motive_damage: bool,
    pub immobilized: bool,
    pub tank_sensor_hits: u8,
    pub tank_engine_hit: bool,
    pub tank_stabilizer_hit: [bool; 8],
    pub driver_hit: bool,
    pub commander_hit: bool,
    pub stunned_turns: u8,

    // Conventional Infantry state
    pub infantry_damage_per_trooper: f64,
    pub infantry_range: u8,
    pub infantry_burst: bool,
    pub infantry_has_anti_mek: bool,
    pub infantry_squad_size: u8,
    pub infantry_squad_count: u8,
    pub infantry_secondary_per_squad: u8,
    pub infantry_primary: Option<InfantryWeaponKind>,
    pub infantry_secondary: Option<InfantryWeaponKind>,
}

impl Unit {
    pub fn from_template(
        id: u32,
        player: u8,
        team: u8,
        tpl: &MechTemplate,
        mtf_path: String,
        pos: Coords,
        facing: Facing,
        board: Option<&Board>,
    ) -> Self {
        let mut weapons = Vec::with_capacity(tpl.weapons.len());
        let mut eq_counter: usize = 0;

        // First enumerate crit-slotted heat sinks to compute engine_internal_sinks
        let mut slotted_sinks: u16 = 0;
        for loc in Location::ALL {
            for slot in tpl.crits[loc.idx()].iter().take(loc.num_crit_slots()) {
                if slot.kind == CritSlotKind::HeatSink {
                    slotted_sinks = slotted_sinks.saturating_add(1);
                }
            }
        }
        let engine_internal_sinks = tpl.heat_sinks.saturating_sub(slotted_sinks) as u8;

        // Assign sequential eq_nums to weapons and ammo bins; detect split-location weapons
        for (wi, w) in tpl.weapons.iter().enumerate() {
            let mut second_loc = None;
            for loc in Location::ALL {
                if loc == w.loc {
                    continue;
                }
                if tpl.crits[loc.idx()]
                    .iter()
                    .take(loc.num_crit_slots())
                    .any(|s| s.kind == CritSlotKind::Weapon(wi as u16))
                {
                    second_loc = Some(loc);
                    break;
                }
            }
            weapons.push(WeaponInstance {
                eq_num: eq_counter,
                kind: w.kind,
                infantry_weapon: None,
                location: w.loc,
                second_location: second_loc,
                rear_mounted: w.rear_mounted,
                destroyed: false,
                jammed: false,
                fired_this_round: false,
            });
            eq_counter += 1;
        }

        let mut ammo_bins = Vec::with_capacity(tpl.ammo_bins.len());
        for a in &tpl.ammo_bins {
            ammo_bins.push(AmmoBinInstance {
                eq_num: eq_counter,
                kind: a.kind,
                location: a.loc,
                shots_left: a.shots,
                max_shots: a.shots,
                destroyed: false,
                exploded: false,
            });
            eq_counter += 1;
        }

        let elev = board
            .and_then(|b| b.get(pos))
            .map(|h| if h.water > 0 { -(h.water as i32) } else { 0 })
            .unwrap_or(0);

        let short_name = tpl.short_name.clone();
        let armor_front = tpl.armor_front.map(|x| x as i32);
        let armor_rear = tpl.armor_rear.map(|x| x as i32);
        let internal = tpl.internal.map(|x| x as i32);
        let is_quad = tpl.is_quad;
        let crits: [Vec<CritSlot>; 8] = std::array::from_fn(|i| {
            let loc = Location::from_u8(i as u8).unwrap();
            let n = if is_quad && loc.is_arm() {
                6
            } else {
                loc.num_crit_slots()
            };
            tpl.crits[i][..n].to_vec()
        });

        Self {
            id,
            player,
            team,
            unit_class: if is_quad {
                UnitClass::QuadMek
            } else {
                UnitClass::BipedMek
            },
            move_mode: if is_quad {
                GroundMoveMode::Quad
            } else {
                GroundMoveMode::Biped
            },
            chassis: tpl.chassis.clone(),
            model: tpl.model.clone(),
            short_name,
            mtf_path,
            weight: tpl.weight,
            weight_tons: tpl.weight as f32,
            initial_bv: tpl.initial_bv.max(0) as u32,
            deployed: true,
            gunnery: 4,
            piloting: 5,
            pilot_hits: 0,
            pilot_unconscious: false,
            pilot_dead: false,
            pos,
            facing,
            secondary_facing: facing,
            arms_flipped: false,
            elevation: elev,
            prone: false,
            shutdown: false,
            destroyed: false,
            moved_this_round: MoveMode::None,
            hexes_moved: 0,
            mp_used: 0,
            has_moved_phase: false,
            has_fired_phase: false,
            has_physical_phase: false,
            arm_fired_this_round: [false; 2],
            leg_fired_this_round: [false; 2],
            base_walk_mp: tpl.walk_mp,
            base_jump_mp: tpl.jump_mp,
            base_heat_sinks: tpl.heat_sinks.min(255) as u8,
            engine_internal_sinks,
            armor_front,
            max_armor_front: armor_front,
            armor_rear,
            max_armor_rear: armor_rear,
            internal,
            max_internal: internal,
            location_destroyed: [false; 8],
            crits,
            weapons,
            ammo_bins,
            heat: 0,
            heat_buildup: 0,
            external_heat: 0,
            damage_taken_this_phase: 0,
            has_searchlight: false,
            has_turret: false,
            turret_locked: false,
            is_ice_engine: false,
            motive_damage: 0,
            motive_penalty: 0,
            minor_motive_damage: false,
            moderate_motive_damage: false,
            heavy_motive_damage: false,
            immobilized: false,
            tank_sensor_hits: 0,
            tank_engine_hit: false,
            tank_stabilizer_hit: [false; 8],
            driver_hit: false,
            commander_hit: false,
            stunned_turns: 0,
            infantry_damage_per_trooper: 0.0,
            infantry_range: 0,
            infantry_burst: false,
            infantry_has_anti_mek: false,
            infantry_squad_size: 0,
            infantry_squad_count: 0,
            infantry_secondary_per_squad: 0,
            infantry_primary: None,
            infantry_secondary: None,
        }
    }

    pub fn from_tank_template(
        id: u32,
        player: u8,
        team: u8,
        tpl: &TankTemplate,
        file_path: String,
        pos: Coords,
        facing: Facing,
        board: Option<&Board>,
    ) -> Self {
        let mut weapons = Vec::with_capacity(tpl.weapons.len());
        let mut eq_counter: usize = 0;
        for w in &tpl.weapons {
            weapons.push(WeaponInstance {
                eq_num: eq_counter,
                kind: w.kind,
                infantry_weapon: None,
                location: w.loc,
                second_location: None,
                rear_mounted: w.rear_mounted,
                destroyed: false,
                jammed: false,
                fired_this_round: false,
            });
            eq_counter += 1;
        }
        let mut ammo_bins = Vec::with_capacity(tpl.ammo_bins.len());
        for a in &tpl.ammo_bins {
            ammo_bins.push(AmmoBinInstance {
                eq_num: eq_counter,
                kind: a.kind,
                location: a.loc,
                shots_left: a.shots,
                max_shots: a.shots,
                destroyed: false,
                exploded: false,
            });
            eq_counter += 1;
        }

        // Hover tanks glide at surface elevation 0 over water; tracked/wheeled cannot enter water.
        let elev = if tpl.move_mode == GroundMoveMode::Hover {
            0
        } else {
            board
                .and_then(|b| b.get(pos))
                .map(|h| if h.water > 0 { -(h.water as i32) } else { 0 })
                .unwrap_or(0)
        };

        let armor_front = tpl.armor.map(|x| x as i32);
        let internal = tpl.internal.map(|x| x as i32);

        Self {
            id,
            player,
            team,
            unit_class: UnitClass::Vehicle,
            move_mode: tpl.move_mode,
            chassis: tpl.chassis.clone(),
            model: tpl.model.clone(),
            short_name: tpl.short_name.clone(),
            mtf_path: file_path,
            weight: tpl.weight,
            weight_tons: tpl.weight as f32,
            initial_bv: tpl.initial_bv.max(0) as u32,
            deployed: true,
            gunnery: 4,
            piloting: 5,
            pilot_hits: 0,
            pilot_unconscious: false,
            pilot_dead: false,
            pos,
            facing,
            secondary_facing: facing,
            arms_flipped: false,
            elevation: elev,
            prone: false,
            shutdown: false,
            destroyed: false,
            moved_this_round: MoveMode::None,
            hexes_moved: 0,
            mp_used: 0,
            has_moved_phase: false,
            has_fired_phase: false,
            has_physical_phase: false,
            arm_fired_this_round: [false; 2],
            leg_fired_this_round: [false; 2],
            base_walk_mp: tpl.cruise_mp,
            base_jump_mp: 0,
            base_heat_sinks: 0,
            engine_internal_sinks: 0,
            armor_front,
            max_armor_front: armor_front,
            armor_rear: [0; 3],
            max_armor_rear: [0; 3],
            internal,
            max_internal: internal,
            location_destroyed: [false; 8],
            crits: std::array::from_fn(|_| Vec::new()),
            weapons,
            ammo_bins,
            heat: 0,
            heat_buildup: 0,
            external_heat: 0,
            damage_taken_this_phase: 0,
            has_searchlight: false,
            has_turret: tpl.has_turret,
            turret_locked: false,
            is_ice_engine: tpl.is_ice_engine,
            motive_damage: 0,
            motive_penalty: 0,
            minor_motive_damage: false,
            moderate_motive_damage: false,
            heavy_motive_damage: false,
            immobilized: false,
            tank_sensor_hits: 0,
            tank_engine_hit: false,
            tank_stabilizer_hit: [false; 8],
            driver_hit: false,
            commander_hit: false,
            stunned_turns: 0,
            infantry_damage_per_trooper: 0.0,
            infantry_range: 0,
            infantry_burst: false,
            infantry_has_anti_mek: false,
            infantry_squad_size: 0,
            infantry_squad_count: 0,
            infantry_secondary_per_squad: 0,
            infantry_primary: None,
            infantry_secondary: None,
        }
    }

    pub fn from_infantry_template(
        id: u32,
        player: u8,
        team: u8,
        tpl: &InfantryTemplate,
        file_path: String,
        pos: Coords,
        _facing: Facing,
        _board: Option<&Board>,
    ) -> Self {
        let mut internal = [0i32; 8];
        internal[0] = tpl.total_troopers as i32; // Infantry.LOC_INFANTRY = 0

        let active_spec = tpl.active_weapon.spec();
        let weapons = vec![WeaponInstance {
            eq_num: 0,
            kind: WeaponKind::SmallLaser, // placeholder; `infantry_weapon` is authoritative
            infantry_weapon: Some(tpl.active_weapon),
            location: Location::Head, // Infantry.LOC_INFANTRY = 0
            second_location: None,
            rear_mounted: false,
            destroyed: false,
            jammed: false,
            fired_this_round: false,
        }];

        Self {
            id,
            player,
            team,
            unit_class: UnitClass::Infantry,
            move_mode: tpl.move_mode,
            chassis: tpl.chassis.clone(),
            model: tpl.model.clone(),
            short_name: tpl.short_name.clone(),
            mtf_path: file_path,
            weight: tpl.weight_tons.round() as u16,
            weight_tons: tpl.weight_tons,
            initial_bv: tpl.initial_bv.max(0) as u32,
            deployed: true,
            gunnery: 4,
            piloting: 5,
            pilot_hits: 0,
            pilot_unconscious: false,
            pilot_dead: false,
            pos,
            facing: Facing::new(0),
            secondary_facing: Facing::new(0),
            arms_flipped: false,
            elevation: 0,
            prone: false,
            shutdown: false,
            destroyed: false,
            moved_this_round: MoveMode::None,
            hexes_moved: 0,
            mp_used: 0,
            has_moved_phase: false,
            has_fired_phase: false,
            has_physical_phase: false,
            arm_fired_this_round: [false; 2],
            leg_fired_this_round: [false; 2],
            base_walk_mp: tpl.walk_mp,
            base_jump_mp: tpl.jump_mp,
            base_heat_sinks: 0,
            engine_internal_sinks: 0,
            armor_front: [0; 8],
            max_armor_front: [0; 8],
            armor_rear: [0; 3],
            max_armor_rear: [0; 3],
            internal,
            max_internal: internal,
            location_destroyed: [false; 8],
            crits: std::array::from_fn(|_| Vec::new()),
            weapons,
            ammo_bins: Vec::new(),
            heat: 0,
            heat_buildup: 0,
            external_heat: 0,
            damage_taken_this_phase: 0,
            has_searchlight: false,
            has_turret: false,
            turret_locked: false,
            is_ice_engine: false,
            motive_damage: 0,
            motive_penalty: 0,
            minor_motive_damage: false,
            moderate_motive_damage: false,
            heavy_motive_damage: false,
            immobilized: false,
            tank_sensor_hits: 0,
            tank_engine_hit: false,
            tank_stabilizer_hit: [false; 8],
            driver_hit: false,
            commander_hit: false,
            stunned_turns: 0,
            infantry_damage_per_trooper: tpl.damage_per_trooper,
            infantry_range: active_spec.infantry_range,
            infantry_burst: active_spec.is_burst,
            infantry_has_anti_mek: tpl.has_anti_mek_gear,
            infantry_squad_size: tpl.squad_size,
            infantry_squad_count: tpl.squad_count,
            infantry_secondary_per_squad: tpl.secondary_per_squad,
            infantry_primary: Some(tpl.primary_weapon),
            infantry_secondary: tpl.secondary_weapon,
        }
    }

    pub fn from_unit_template(
        id: u32,
        player: u8,
        team: u8,
        tpl: &UnitTemplate,
        file_path: String,
        pos: Coords,
        facing: Facing,
        board: Option<&Board>,
    ) -> Self {
        match tpl {
            UnitTemplate::Mek(m) => {
                Self::from_template(id, player, team, m, file_path, pos, facing, board)
            }
            UnitTemplate::Vehicle(v) => {
                Self::from_tank_template(id, player, team, v, file_path, pos, facing, board)
            }
            UnitTemplate::Infantry(inf) => {
                Self::from_infantry_template(id, player, team, inf, file_path, pos, facing, board)
            }
        }
    }

    #[inline]
    pub fn is_alive(&self) -> bool {
        !self.destroyed && !self.pilot_dead
    }

    #[inline]
    pub fn is_immobile(&self) -> bool {
        match self.unit_class {
            UnitClass::BipedMek | UnitClass::QuadMek => {
                self.shutdown || self.pilot_unconscious || self.pilot_dead
            }
            UnitClass::Vehicle => {
                self.immobilized || self.tank_engine_hit || self.pilot_dead
            }
            UnitClass::Infantry => self.pilot_dead || self.destroyed,
        }
    }

    #[inline]
    pub fn is_stunned_or_unconscious(&self) -> bool {
        self.pilot_unconscious || self.stunned_turns > 0
    }

    #[inline]
    pub fn height(&self) -> i32 {
        match self.unit_class {
            UnitClass::BipedMek | UnitClass::QuadMek => {
                if self.prone { 0 } else { 1 }
            }
            UnitClass::Vehicle | UnitClass::Infantry => 0,
        }
    }

    /// True if unit can rotate `secondary_facing` during the Firing Phase.
    #[inline]
    pub fn can_change_secondary_facing(&self) -> bool {
        match self.unit_class {
            UnitClass::BipedMek => !self.prone && !self.is_immobile(),
            UnitClass::QuadMek => false,
            UnitClass::Vehicle => self.has_turret && !self.turret_locked && self.stunned_turns == 0,
            UnitClass::Infantry => false,
        }
    }

    /// Legal relative twist offsets for the Firing Phase ActionTree (`action_tree.rs` & `RLTensorBuilder.java`).
    pub fn valid_twists(&self) -> &'static [i8] {
        match self.unit_class {
            UnitClass::BipedMek => {
                if self.prone || self.is_immobile() {
                    &[0]
                } else {
                    &[-1, 0, 1]
                }
            }
            UnitClass::Vehicle => {
                if self.has_turret && !self.turret_locked && self.stunned_turns == 0 {
                    &[-2, -1, 0, 1, 2, 3]
                } else {
                    &[0]
                }
            }
            UnitClass::QuadMek | UnitClass::Infantry => &[0],
        }
    }

    /// True if location `loc` is a leg on this unit (2 legs for Biped, 4 legs for Quad).
    #[inline]
    pub fn location_is_leg(&self, loc: Location) -> bool {
        match self.unit_class {
            UnitClass::QuadMek => matches!(
                loc,
                Location::RightLeg | Location::LeftLeg | Location::RightArm | Location::LeftArm
            ),
            UnitClass::BipedMek => loc.is_leg(),
            UnitClass::Vehicle | UnitClass::Infantry => false,
        }
    }

    /// Count destroyed legs (0..=2 for Biped, 0..=4 for Quad, 0 otherwise).
    pub fn destroyed_leg_count(&self) -> u8 {
        match self.unit_class {
            UnitClass::QuadMek => [
                Location::RightArm,
                Location::LeftArm,
                Location::RightLeg,
                Location::LeftLeg,
            ]
            .iter()
            .filter(|l| self.location_destroyed[l.idx()])
            .count() as u8,
            UnitClass::BipedMek => [Location::RightLeg, Location::LeftLeg]
                .iter()
                .filter(|l| self.location_destroyed[l.idx()])
                .count() as u8,
            UnitClass::Vehicle | UnitClass::Infantry => 0,
        }
    }

    /// Surviving infantry troopers (`Infantry.getShootingStrength()`).
    #[inline]
    pub fn infantry_shooting_strength(&self) -> u8 {
        if self.unit_class == UnitClass::Infantry {
            self.internal[0].clamp(0, 30) as u8
        } else {
            0
        }
    }

    /// Recompute Infantry weight dynamically as troopers take casualties (matching `TestInfantry.getWeight`).
    pub fn current_weight_tons(&self) -> f32 {
        if self.unit_class == UnitClass::Infantry {
            let mut mult = match self.move_mode {
                GroundMoveMode::InfLeg => 0.085_f64,
                GroundMoveMode::InfMotorized => 0.195_f64,
                GroundMoveMode::InfJump => 0.165_f64,
                _ => 0.085_f64,
            };
            if self.infantry_has_anti_mek {
                mult += 0.015;
            }
            let exact = (self.internal[0].max(0) as f64) * mult;
            ((exact * 2.0).ceil() / 2.0) as f32
        } else {
            self.weight_tons
        }
    }

    /// Tank stabilizer damage fraction: damaged weapon locations / max(weapon locations, 1).
    pub fn stabilizer_damage_frac(&self) -> f32 {
        if self.unit_class != UnitClass::Vehicle {
            return 0.0;
        }
        let mut has_wpn = [false; 8];
        for w in &self.weapons {
            has_wpn[w.location.idx()] = true;
        }
        let mut total_locs = 0usize;
        let mut damaged_locs = 0usize;
        for loc in 0..8 {
            if has_wpn[loc] {
                total_locs += 1;
                if self.tank_stabilizer_hit[loc] {
                    damaged_locs += 1;
                }
            }
        }
        if total_locs == 0 {
            0.0
        } else {
            (damaged_locs as f32) / (total_locs as f32)
        }
    }

    /// Apply Tank motive damage level `1..=4` matching `Tank.addMovementDamage` (`Tank.java:1755-1784`).
    pub fn apply_tank_motive_damage(&mut self, level: u8) {
        if self.unit_class != UnitClass::Vehicle {
            return;
        }
        match level {
            1 => {
                if !self.minor_motive_damage {
                    self.minor_motive_damage = true;
                    self.motive_penalty = self.motive_penalty.saturating_add(1);
                }
            }
            2 => {
                if !self.moderate_motive_damage {
                    self.moderate_motive_damage = true;
                    self.motive_penalty = self.motive_penalty.saturating_add(2);
                }
                self.motive_damage = self.motive_damage.saturating_add(1);
            }
            3 => {
                if !self.heavy_motive_damage {
                    self.heavy_motive_damage = true;
                    self.motive_penalty = self.motive_penalty.saturating_add(3);
                }
                let n_mp = self.base_walk_mp.saturating_sub(self.motive_damage);
                if n_mp > 0 {
                    let half_ceil = (n_mp + 1) / 2;
                    self.motive_damage = self.base_walk_mp.saturating_sub(half_ceil);
                }
            }
            4.. => {
                self.motive_damage = self.base_walk_mp;
                self.immobilized = true;
            }
            _ => {}
        }
        if self.base_walk_mp.saturating_sub(self.motive_damage) == 0 {
            self.immobilized = true;
        }
    }

    #[inline]
    pub fn abs_elevation(&self, board: &Board) -> i32 {
        board.get(self.pos).map(|h| h.elev as i32).unwrap_or(0) + self.elevation
    }

    #[inline]
    pub fn abs_height(&self, board: &Board) -> i32 {
        self.abs_elevation(board) + self.height()
    }

    /// True if the given location is submerged in water (`ILocationExposureStatus.WET` in MegaMek).
    pub fn is_location_wet(&self, board: &Board, loc: Location) -> bool {
        let water = board.get(self.pos).map(|h| h.water).unwrap_or(0);
        if water == 0 || self.elevation >= 0 {
            return false;
        }
        if water >= 2 || self.prone {
            true
        } else {
            // Depth-1 water while standing submerges only the legs
            loc.is_leg()
        }
    }

    /// Count destroyed/hit slots of a given system across one location.
    pub fn bad_system_crits(&self, sys: SystemCrit, loc: Location) -> u8 {
        if self.location_destroyed[loc.idx()] {
            return self.crits[loc.idx()]
                .iter()
                .filter(|s| s.kind == CritSlotKind::System(sys))
                .count() as u8;
        }
        self.crits[loc.idx()]
            .iter()
            .filter(|s| s.kind == CritSlotKind::System(sys) && s.hit)
            .count() as u8
    }

    /// True if the Mech chassis originally mounted this system in `loc`.
    pub fn has_system(&self, sys: SystemCrit, loc: Location) -> bool {
        self.crits[loc.idx()]
            .iter()
            .any(|s| s.kind == CritSlotKind::System(sys))
    }

    /// True if `loc` is intact AND has at least one unhit slot of `sys`.
    pub fn has_working_system(&self, sys: SystemCrit, loc: Location) -> bool {
        if self.location_destroyed[loc.idx()] {
            return false;
        }
        self.crits[loc.idx()]
            .iter()
            .any(|s| s.kind == CritSlotKind::System(sys) && !s.hit)
    }

    pub fn engine_hits(&self) -> u8 {
        match self.unit_class {
            UnitClass::Vehicle => u8::from(self.tank_engine_hit),
            UnitClass::Infantry => 0,
            UnitClass::BipedMek | UnitClass::QuadMek => {
                let mut hits = 0u8;
                for loc in [Location::CenterTorso, Location::RightTorso, Location::LeftTorso] {
                    hits += self.bad_system_crits(SystemCrit::Engine, loc);
                }
                hits
            }
        }
    }

    pub fn gyro_hits(&self) -> u8 {
        if !self.unit_class.is_mek() {
            return 0;
        }
        self.bad_system_crits(SystemCrit::Gyro, Location::CenterTorso)
    }

    pub fn is_gyro_destroyed(&self) -> bool {
        self.unit_class.is_mek() && self.gyro_hits() >= 2
    }

    pub fn sensor_hits(&self) -> u8 {
        match self.unit_class {
            UnitClass::Vehicle => self.tank_sensor_hits,
            UnitClass::Infantry => 0,
            UnitClass::BipedMek | UnitClass::QuadMek => {
                self.bad_system_crits(SystemCrit::Sensors, Location::Head)
            }
        }
    }

    pub fn life_support_hit(&self) -> bool {
        self.unit_class.is_mek() && self.bad_system_crits(SystemCrit::LifeSupport, Location::Head) > 0
    }

    /// Biped Mech can flip arms iff neither arm has LowerArm or Hand actuators (TW p. 107).
    pub fn can_flip_arms(&self) -> bool {
        if self.unit_class != UnitClass::BipedMek {
            return false;
        }
        for arm in [Location::LeftArm, Location::RightArm] {
            if self.has_system(SystemCrit::LowerArm, arm) || self.has_system(SystemCrit::Hand, arm)
            {
                return false;
            }
        }
        true
    }

    /// Exact firing arc matching `Mek.getWeaponArc` / `QuadMek.getWeaponArc` / `Tank.getWeaponArc` / `Infantry.getWeaponArc`.
    pub fn weapon_arc(&self, weapon_idx: usize) -> FiringArc {
        let w = &self.weapons[weapon_idx];
        match self.unit_class {
            UnitClass::Infantry => FiringArc::Arc360,
            UnitClass::QuadMek => {
                if w.rear_mounted {
                    FiringArc::Rear
                } else {
                    FiringArc::Forward
                }
            }
            UnitClass::Vehicle => match w.location {
                Location::Head | Location::CenterTorso | Location::LeftArm => FiringArc::Forward,
                Location::RightTorso => FiringArc::RightSide,
                Location::LeftTorso => FiringArc::LeftSide,
                Location::RightArm => FiringArc::Rear,
                _ => FiringArc::Arc360,
            },
            UnitClass::BipedMek => {
                if w.rear_mounted {
                    return FiringArc::Rear;
                }
                match w.location {
                    Location::Head
                    | Location::CenterTorso
                    | Location::RightTorso
                    | Location::LeftTorso
                    | Location::RightLeg
                    | Location::LeftLeg => FiringArc::Forward,
                    Location::RightArm => {
                        if self.arms_flipped {
                            FiringArc::Rear
                        } else {
                            FiringArc::RightArm
                        }
                    }
                    Location::LeftArm => {
                        if self.arms_flipped {
                            FiringArc::Rear
                        } else {
                            FiringArc::LeftArm
                        }
                    }
                }
            }
        }
    }

    /// Exact secondary-arc weapon check matching MegaMek `isSecondaryArcWeapon`.
    #[inline]
    pub fn weapon_tracks_secondary_facing(&self, weapon_idx: usize) -> bool {
        let loc = self.weapons[weapon_idx].location;
        match self.unit_class {
            UnitClass::BipedMek => !loc.is_leg(),
            UnitClass::QuadMek => !self.location_is_leg(loc),
            UnitClass::Vehicle => loc == Location::LeftArm, // Tank.LOC_TURRET = 5
            UnitClass::Infantry => true,
        }
    }

    /// Facing used by weapon `weapon_idx` when checking arcs.
    pub fn weapon_facing(&self, weapon_idx: usize) -> Facing {
        match self.unit_class {
            UnitClass::BipedMek => {
                if self.weapons[weapon_idx].location.is_leg() {
                    self.facing
                } else {
                    self.secondary_facing
                }
            }
            UnitClass::QuadMek => self.facing,
            UnitClass::Vehicle => {
                if self.weapons[weapon_idx].location == Location::LeftArm {
                    self.secondary_facing
                } else {
                    self.facing
                }
            }
            UnitClass::Infantry => self.facing,
        }
    }

    /// Exact `getWalkMP()` across BipedMek, QuadMek, Tank, and Infantry.
    pub fn effective_walk_mp(&self) -> u8 {
        if self.is_immobile() || !self.is_alive() {
            return 0;
        }
        match self.unit_class {
            UnitClass::Vehicle => {
                if self.stunned_turns > 0 {
                    return 0;
                }
                self.base_walk_mp.saturating_sub(self.motive_damage)
            }
            UnitClass::Infantry => self.base_walk_mp,
            UnitClass::QuadMek => {
                let mut mp = self.base_walk_mp as i32;
                let mut legs_destroyed = 0u8;
                let mut hip_hits = 0u8;
                let mut actuator_hits = 0i32;

                for leg in [
                    Location::RightLeg,
                    Location::LeftLeg,
                    Location::RightArm,
                    Location::LeftArm,
                ] {
                    if self.location_destroyed[leg.idx()] {
                        legs_destroyed += 1;
                    } else if self.bad_system_crits(SystemCrit::Hip, leg) > 0 {
                        hip_hits += 1;
                    } else {
                        for act in [SystemCrit::UpperLeg, SystemCrit::LowerLeg, SystemCrit::Foot] {
                            if self.has_system(act, leg) && !self.has_working_system(act, leg) {
                                actuator_hits += 1;
                            }
                        }
                    }
                }

                if legs_destroyed == 1 {
                    mp -= 1;
                } else if legs_destroyed == 2 {
                    mp = 1;
                } else if legs_destroyed >= 3 {
                    mp = 0;
                }

                if mp > 0 {
                    for _ in 0..hip_hits {
                        mp = (mp + 1) / 2;
                    }
                    mp -= actuator_hits;
                }
                mp -= self.heat / 5;
                mp.max(0) as u8
            }
            UnitClass::BipedMek => {
                let mut mp = self.base_walk_mp as i32;
                let mut legs_destroyed = 0u8;
                let mut hip_hits = 0u8;
                let mut actuator_hits = 0i32;

                for leg in [Location::RightLeg, Location::LeftLeg] {
                    if self.location_destroyed[leg.idx()] {
                        legs_destroyed += 1;
                    } else if self.bad_system_crits(SystemCrit::Hip, leg) > 0 {
                        hip_hits += 1;
                    } else {
                        for act in [SystemCrit::UpperLeg, SystemCrit::LowerLeg, SystemCrit::Foot] {
                            if self.has_system(act, leg) && !self.has_working_system(act, leg) {
                                actuator_hits += 1;
                            }
                        }
                    }
                }

                if legs_destroyed == 2 {
                    mp = 0;
                } else if legs_destroyed == 1 {
                    mp = 1;
                    mp -= actuator_hits;
                } else {
                    if hip_hits == 1 {
                        mp = (mp + 1) / 2;
                    } else if hip_hits >= 2 {
                        mp = 0;
                    }
                    mp -= actuator_hits;
                }

                mp -= self.heat / 5;
                mp.max(0) as u8
            }
        }
    }

    /// Exact `getRunMP()` across BipedMek, QuadMek, Tank (Flank MP), and Infantry (`== walk_mp`).
    pub fn effective_run_mp(&self) -> u8 {
        let walk = self.effective_walk_mp();
        if walk == 0 {
            return 0;
        }
        match self.unit_class {
            UnitClass::Infantry => walk,
            UnitClass::Vehicle => run_mp_from_walk(walk),
            UnitClass::QuadMek => {
                if self.destroyed_leg_count() > 1 || self.is_gyro_destroyed() {
                    walk
                } else {
                    run_mp_from_walk(walk)
                }
            }
            UnitClass::BipedMek => {
                if self.location_destroyed[Location::LeftLeg.idx()]
                    || self.location_destroyed[Location::RightLeg.idx()]
                    || self.is_gyro_destroyed()
                {
                    return walk;
                }
                run_mp_from_walk(walk)
            }
        }
    }

    /// Count working Jump Jets across all locations and in non-leg (torso) locations.
    pub fn working_jump_jets(&self) -> (u8, u8) {
        if self.unit_class == UnitClass::Infantry {
            return (self.base_jump_mp, self.base_jump_mp);
        }
        if !self.unit_class.is_mek() {
            return (0, 0);
        }
        let mut total = 0u8;
        let mut torso = 0u8;
        for loc in Location::ALL {
            if self.location_destroyed[loc.idx()] {
                continue;
            }
            for slot in &self.crits[loc.idx()] {
                if slot.kind == CritSlotKind::JumpJet && !slot.hit {
                    total += 1;
                    if !self.location_is_leg(loc) {
                        torso += 1;
                    }
                }
            }
        }
        (total.min(self.base_jump_mp), torso.min(self.base_jump_mp))
    }

    pub fn effective_jump_mp(&self) -> u8 {
        if self.is_immobile() || !self.is_alive() || self.is_gyro_destroyed() {
            return 0;
        }
        self.working_jump_jets().0
    }

    pub fn effective_torso_jump_mp(&self) -> u8 {
        if self.is_immobile() || !self.is_alive() || self.is_gyro_destroyed() {
            return 0;
        }
        self.working_jump_jets().1
    }

    /// Current intact single heat sink capacity (`0` for Vehicles and Infantry).
    pub fn heat_capacity(&self) -> i32 {
        if !self.unit_class.is_mek() {
            return 0;
        }
        let mut slotted_ok = 0i32;
        for loc in Location::ALL {
            if self.location_destroyed[loc.idx()] {
                continue;
            }
            for slot in &self.crits[loc.idx()] {
                if slot.kind == CritSlotKind::HeatSink && !slot.hit {
                    slotted_ok += 1;
                }
            }
        }
        self.engine_internal_sinks as i32 + slotted_ok
    }

    /// Exact `Mek.getHeatCapacityWithWater()` (`Mek.java:1624-1663`): cap water bonus at 6!
    pub fn heat_capacity_with_water(&self, board: &Board) -> i32 {
        if !self.unit_class.is_mek() {
            return 0;
        }
        let base = self.heat_capacity();
        let water = board.get(self.pos).map(|h| h.water).unwrap_or(0);
        if water == 0 || self.elevation >= 0 {
            return base;
        }
        let sinks_underwater = if self.prone || water >= 2 {
            base
        } else {
            let mut leg_sinks = 0i32;
            for loc in Location::ALL {
                if !self.location_is_leg(loc) || self.location_destroyed[loc.idx()] {
                    continue;
                }
                for slot in &self.crits[loc.idx()] {
                    if slot.kind == CritSlotKind::HeatSink && !slot.hit {
                        leg_sinks += 1;
                    }
                }
            }
            leg_sinks
        };
        base + sinks_underwater.min(6)
    }

    pub fn ammo_shots_for(&self, kind: WeaponKind) -> u32 {
        let mut total = 0u32;
        for bin in &self.ammo_bins {
            if !bin.destroyed && bin.kind == kind {
                total += bin.shots_left as u32;
            }
        }
        total
    }

    pub fn consume_ammo(&mut self, kind: WeaponKind) -> bool {
        // Match MegaMek's default linked ammo: first non-destroyed bin with shots > 0
        for bin in &mut self.ammo_bins {
            if !bin.destroyed && bin.kind == kind && bin.shots_left > 0 {
                bin.shots_left -= 1;
                return true;
            }
        }
        false
    }

    pub fn weapon_ready(&self, weapon_idx: usize) -> bool {
        if !self.is_alive() || self.stunned_turns > 0 {
            return false;
        }
        if self.unit_class == UnitClass::Vehicle && self.tank_sensor_hits >= 4 {
            return false;
        }
        let w = &self.weapons[weapon_idx];
        if w.destroyed
            || w.jammed
            || w.fired_this_round
            || self.location_destroyed[w.location.idx()]
            || w.second_location
                .map(|sl| self.location_destroyed[sl.idx()])
                .unwrap_or(false)
        {
            return false;
        }
        if let Some(_iw) = w.infantry_weapon {
            return self.infantry_shooting_strength() > 0;
        }
        if w.kind.spec().uses_ammo() && self.ammo_shots_for(w.kind) == 0 {
            return false;
        }
        true
    }

    /// Maximum long range (in hexes) across all currently ready/operable weapons on this unit.
    pub fn max_ready_weapon_range(&self) -> u16 {
        let mut max_r = 0u16;
        for (wi, wm) in self.weapons.iter().enumerate() {
            if !self.weapon_ready(wi) {
                continue;
            }
            if let Some(iw) = wm.infantry_weapon {
                let (_, _, lr) = iw.tensor_ranges();
                max_r = max_r.max(lr as u16);
            } else {
                max_r = max_r.max(wm.kind.spec().long_range as u16);
            }
        }
        max_r
    }

    pub fn heat_fire_modifier(&self) -> i32 {
        if !self.unit_class.is_mek() {
            return 0;
        }
        heat_scale_effects(self.heat).fire_modifier
    }

    pub fn total_armor(&self) -> i32 {
        self.armor_front.iter().map(|&a| a.max(0)).sum::<i32>()
            + self.armor_rear.iter().map(|&a| a.max(0)).sum::<i32>()
    }

    pub fn max_total_armor(&self) -> i32 {
        self.max_armor_front.iter().sum::<i32>() + self.max_armor_rear.iter().sum::<i32>()
    }

    pub fn total_internal(&self) -> i32 {
        self.internal.iter().map(|&i| i.max(0)).sum::<i32>()
    }

    pub fn max_total_internal(&self) -> i32 {
        self.max_internal.iter().sum::<i32>()
    }

    /// Surviving base-4/5 BV proxy (fraction of armor+internal remaining weighted by initial_bv, 0 if dead).
    pub fn surviving_bv(&self) -> f32 {
        if !self.is_alive() {
            return 0.0;
        }
        let max_hp = (self.max_total_armor() + self.max_total_internal()).max(1) as f32;
        let cur_hp = (self.total_armor() + self.total_internal()).max(0) as f32;
        self.initial_bv as f32 * (cur_hp / max_hp)
    }

    /// Exact TechManual p. 315 pilot-skill-adjusted initial BV2 (matches MegaMek `calculateBattleValue()`).
    #[inline]
    pub fn adjusted_initial_bv(&self) -> f32 {
        let is_inf = self.unit_class == UnitClass::Infantry;
        (self.initial_bv as f32) * crate::types::bv_skill_multiplier(self.gunnery, self.piloting, is_inf)
    }

    /// Pilot-skill-adjusted surviving BV2 proxy (used for PBRS potential & max-rounds adjudication).
    #[inline]
    pub fn adjusted_surviving_bv(&self) -> f32 {
        if !self.is_alive() {
            return 0.0;
        }
        let max_hp = (self.max_total_armor() + self.max_total_internal()).max(1) as f32;
        let cur_hp = (self.total_armor() + self.total_internal()).max(0) as f32;
        self.adjusted_initial_bv() * (cur_hp / max_hp)
    }

    /// Apply a hit to a specific crit slot (used by crit resolution and Oracle state hydration).
    pub fn mark_crit_hit(&mut self, loc: Location, slot_idx: usize) {
        if slot_idx >= self.crits[loc.idx()].len() {
            return;
        }
        let kind = self.crits[loc.idx()][slot_idx].kind;
        self.crits[loc.idx()][slot_idx].hit = true;
        match kind {
            CritSlotKind::Weapon(widx) => {
                let widx_usize = widx as usize;
                if widx_usize < self.weapons.len() {
                    self.weapons[widx_usize].destroyed = true;
                    // Mark all other slots of this weapon as hit too (including split-loc)
                    for l in 0..8 {
                        for s in &mut self.crits[l] {
                            if s.kind == CritSlotKind::Weapon(widx) {
                                s.hit = true;
                            }
                        }
                    }
                }
            }
            CritSlotKind::Ammo(aidx) => {
                let aidx_usize = aidx as usize;
                if aidx_usize < self.ammo_bins.len() {
                    self.ammo_bins[aidx_usize].destroyed = true;
                }
            }
            CritSlotKind::System(SystemCrit::Cockpit) => {
                self.pilot_dead = true;
                self.destroyed = true;
            }
            CritSlotKind::System(SystemCrit::Engine) => {
                if self.engine_hits() >= 3 {
                    self.destroyed = true;
                }
            }
            _ => {}
        }
    }

    /// Mark an entire location destroyed (destroys all crits, weapons, and ammo inside; cascades RT->RA, LT->LA, CT/HD->dead).
    pub fn destroy_location(&mut self, loc: Location) {
        if self.location_destroyed[loc.idx()] {
            return;
        }
        self.location_destroyed[loc.idx()] = true;
        self.armor_front[loc.idx()] = 0;
        if let Some(ri) = loc.rear_index() {
            self.armor_rear[ri] = 0;
        }
        self.internal[loc.idx()] = 0;

        for s in &mut self.crits[loc.idx()] {
            s.hit = true;
        }
        for w in &mut self.weapons {
            if w.location == loc || w.second_location == Some(loc) {
                w.destroyed = true;
            }
        }
        for a in &mut self.ammo_bins {
            if a.location == loc {
                a.destroyed = true;
                a.shots_left = 0;
            }
        }

        match self.unit_class {
            UnitClass::Vehicle => {
                // Any non-BODY location internal <= 0 destroys a Combat Vehicle (TW p. 193)
                if loc != Location::Head {
                    self.destroyed = true;
                }
            }
            UnitClass::Infantry => {
                if self.internal[0] <= 0 {
                    self.destroyed = true;
                    self.pilot_dead = true;
                }
            }
            UnitClass::BipedMek | UnitClass::QuadMek => match loc {
                Location::Head | Location::CenterTorso => {
                    self.destroyed = true;
                    if loc == Location::Head {
                        self.pilot_dead = true;
                    }
                }
                Location::RightTorso => self.destroy_location(Location::RightArm),
                Location::LeftTorso => self.destroy_location(Location::LeftArm),
                _ => {}
            },
        }
    }

    /// Reset per-round phase flags at the start of a new round (matches `Tank.newRound` & `Mek.newRound`).
    pub fn reset_round_flags(&mut self) {
        self.moved_this_round = MoveMode::None;
        self.hexes_moved = 0;
        self.mp_used = 0;
        self.has_moved_phase = false;
        self.has_fired_phase = false;
        self.has_physical_phase = false;
        // Decrement Tank crew stun at new round (`Tank.java:983`)
        if self.stunned_turns > 0 {
            self.stunned_turns -= 1;
        }
        // Reset secondary_facing to hull/leg facing unless Tank turret is locked (`Tank.java:988`)
        if !(self.unit_class == UnitClass::Vehicle && self.turret_locked) {
            self.secondary_facing = self.facing;
        }
        self.arms_flipped = false;
        self.arm_fired_this_round = [false; 2];
        self.leg_fired_this_round = [false; 2];
        self.damage_taken_this_phase = 0;
        for w in &mut self.weapons {
            w.fired_this_round = false;
        }
    }
}
