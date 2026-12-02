//! Canonical runtime BattleMech (`Unit`) state shared by Combat, Physical, Heat,
//! GameState, ActionTree, and Oracle parity tests.

use serde::{Deserialize, Serialize};

use crate::board::{FiringArc, Board};
use crate::mtf::MechTemplate;
use crate::types::{
    heat_scale_effects, Coords, CritSlot, CritSlotKind, Facing, Location, MoveMode, SystemCrit,
    WeaponKind,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeaponInstance {
    pub eq_num: usize,
    pub kind: WeaponKind,
    pub location: Location,
    pub second_location: Option<Location>,
    pub rear_mounted: bool,
    pub destroyed: bool,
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Unit {
    pub id: u32,
    pub player: u8,
    pub team: u8,
    pub chassis: String,
    pub model: String,
    pub short_name: String,
    pub mtf_path: String,
    pub weight: u16,
    pub initial_bv: u32,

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
    pub armor_front: [i32; 8],
    pub max_armor_front: [i32; 8],
    pub armor_rear: [i32; 3],
    pub max_armor_rear: [i32; 3],
    pub internal: [i32; 8],
    pub max_internal: [i32; 8],
    pub location_destroyed: [bool; 8],

    // Critical slots (6 for Head/Legs, 12 for Torsos/Arms)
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
                location: w.loc,
                second_location: second_loc,
                rear_mounted: w.rear_mounted,
                destroyed: false,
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
        let crits: [Vec<CritSlot>; 8] = std::array::from_fn(|i| {
            let n = Location::from_u8(i as u8).unwrap().num_crit_slots();
            tpl.crits[i][..n].to_vec()
        });

        Self {
            id,
            player,
            team,
            chassis: tpl.chassis.clone(),
            model: tpl.model.clone(),
            short_name,
            mtf_path,
            weight: tpl.weight,
            initial_bv: tpl.initial_bv.max(0) as u32,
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
        }
    }

    #[inline]
    pub fn is_alive(&self) -> bool {
        !self.destroyed && !self.pilot_dead
    }

    #[inline]
    pub fn is_immobile(&self) -> bool {
        self.shutdown || self.pilot_unconscious || self.pilot_dead
    }

    #[inline]
    pub fn height(&self) -> i32 {
        if self.prone { 0 } else { 1 }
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
        let mut hits = 0u8;
        for loc in [Location::CenterTorso, Location::RightTorso, Location::LeftTorso] {
            hits += self.bad_system_crits(SystemCrit::Engine, loc);
        }
        hits
    }

    pub fn gyro_hits(&self) -> u8 {
        self.bad_system_crits(SystemCrit::Gyro, Location::CenterTorso)
    }

    pub fn is_gyro_destroyed(&self) -> bool {
        self.gyro_hits() >= 2
    }

    pub fn sensor_hits(&self) -> u8 {
        self.bad_system_crits(SystemCrit::Sensors, Location::Head)
    }

    pub fn life_support_hit(&self) -> bool {
        self.bad_system_crits(SystemCrit::LifeSupport, Location::Head) > 0
    }

    /// Biped Mech can flip arms iff neither arm has LowerArm or Hand actuators (TW p. 107).
    pub fn can_flip_arms(&self) -> bool {
        for arm in [Location::LeftArm, Location::RightArm] {
            if self.has_system(SystemCrit::LowerArm, arm) || self.has_system(SystemCrit::Hand, arm)
            {
                return false;
            }
        }
        true
    }

    /// Exact `Mek.getWeaponArc` (Mek.java:1854-1878).
    pub fn weapon_arc(&self, weapon_idx: usize) -> FiringArc {
        let w = &self.weapons[weapon_idx];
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

    /// Exact `Mek.isSecondaryArcWeapon` (Mek.java:1884-1889): legs use primary facing; everything else uses secondary.
    pub fn weapon_facing(&self, weapon_idx: usize) -> Facing {
        let loc = self.weapons[weapon_idx].location;
        if loc.is_leg() {
            self.facing
        } else {
            self.secondary_facing
        }
    }

    /// Exact `BipedMek.getWalkMP()` matching `BipedMek.java:106-257`.
    pub fn effective_walk_mp(&self) -> u8 {
        if self.is_immobile() || !self.is_alive() {
            return 0;
        }
        let mut mp = self.base_walk_mp as i32;
        let mut legs_destroyed = 0u8;
        let mut hip_hits = 0u8;
        let mut actuator_hits = 0i32;

        for leg in [Location::RightLeg, Location::LeftLeg] {
            if self.location_destroyed[leg.idx()] {
                legs_destroyed += 1;
            } else if self.bad_system_crits(SystemCrit::Hip, leg) > 0 {
                hip_hits += 1;
                // Under standard TW rules, hip hit replaces individual leg actuator penalties on that leg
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

    /// Exact `Mek.getRunMP()`.
    pub fn effective_run_mp(&self) -> u8 {
        let walk = self.effective_walk_mp();
        if walk == 0 {
            return 0;
        }
        // Destroyed leg or destroyed gyro prevents running
        if self.location_destroyed[Location::LeftLeg.idx()]
            || self.location_destroyed[Location::RightLeg.idx()]
            || self.is_gyro_destroyed()
        {
            return walk;
        }
        ((walk as u16 * 3 + 1) / 2) as u8
    }

    /// Count working Jump Jets across all locations and in non-leg (torso) locations.
    pub fn working_jump_jets(&self) -> (u8, u8) {
        let mut total = 0u8;
        let mut torso = 0u8;
        for loc in Location::ALL {
            if self.location_destroyed[loc.idx()] {
                continue;
            }
            for slot in &self.crits[loc.idx()] {
                if slot.kind == CritSlotKind::JumpJet && !slot.hit {
                    total += 1;
                    if !loc.is_leg() {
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

    /// Current intact single heat sink capacity (`Mek.getHeatCapacity()`).
    pub fn heat_capacity(&self) -> i32 {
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
        let base = self.heat_capacity();
        let water = board.get(self.pos).map(|h| h.water).unwrap_or(0);
        if water == 0 || self.elevation >= 0 {
            return base;
        }
        let sinks_underwater = if self.prone || water >= 2 {
            base
        } else {
            let mut leg_sinks = 0i32;
            for leg in [Location::LeftLeg, Location::RightLeg] {
                if self.location_destroyed[leg.idx()] {
                    continue;
                }
                for slot in &self.crits[leg.idx()] {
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
        let w = &self.weapons[weapon_idx];
        if w.destroyed
            || w.fired_this_round
            || self.location_destroyed[w.location.idx()]
            || w.second_location
                .map(|sl| self.location_destroyed[sl.idx()])
                .unwrap_or(false)
        {
            return false;
        }
        if w.kind.spec().uses_ammo() && self.ammo_shots_for(w.kind) == 0 {
            return false;
        }
        true
    }

    pub fn heat_fire_modifier(&self) -> i32 {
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

    /// Surviving BV proxy (fraction of armor+internal remaining weighted by initial_bv, 0 if dead).
    pub fn surviving_bv(&self) -> f32 {
        if !self.is_alive() {
            return 0.0;
        }
        let max_hp = (self.max_total_armor() + self.max_total_internal()).max(1) as f32;
        let cur_hp = (self.total_armor() + self.total_internal()).max(0) as f32;
        self.initial_bv as f32 * (cur_hp / max_hp)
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

        match loc {
            Location::Head | Location::CenterTorso => {
                self.destroyed = true;
                if loc == Location::Head {
                    self.pilot_dead = true;
                }
            }
            Location::RightTorso => self.destroy_location(Location::RightArm),
            Location::LeftTorso => self.destroy_location(Location::LeftArm),
            _ => {}
        }
    }

    /// Reset per-round phase flags at the start of a new round.
    pub fn reset_round_flags(&mut self) {
        self.moved_this_round = MoveMode::None;
        self.hexes_moved = 0;
        self.mp_used = 0;
        self.has_moved_phase = false;
        self.has_fired_phase = false;
        self.has_physical_phase = false;
        self.secondary_facing = self.facing;
        self.arms_flipped = false;
        self.arm_fired_this_round = [false; 2];
        self.leg_fired_this_round = [false; 2];
        self.damage_taken_this_phase = 0;
        for w in &mut self.weapons {
            w.fired_this_round = false;
        }
    }
}
