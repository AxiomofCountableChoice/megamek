//! Canonical `StateGraph` (hex:16, unit:100, weapon:23, global_context:12, 28 bidirectional HGT
//! edge types) and Canonical Weapon-Ordered `ActionTree` (`action.x: 18`, 11 sub-actions incl.
//! `DECLARE_FIRE` & C6 `TORSO_TWIST`, 3-slot node bindings, `last_primary_capable_slot` + TW p. 109
//! bijection guard, dynamic heat metadata) matching `schema/state_schema.json`.

use std::collections::HashMap;
use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::board::{
    coords_degree, coords_distance, coords_radian, coords_translate, is_in_arc, Board, FiringArc,
};
use crate::combat::calc_weapon_to_hit;
use crate::heat::movement_heat;
use crate::los::calculate_los;
use crate::movement::LegalMove;
use crate::physical::{calc_physical_to_hit, kick_damage, punch_damage};
use crate::state::{GameState, MacroAction};
use crate::types::{
    cluster_hits, prob_2d6_gte, target_movement_modifier, Coords, Facing, Location, MoveMode, Phase,
    PhysicalKind, SystemCrit, UnitClass,
};
use crate::unit::Unit;

pub const HEX_FEAT_DIM: usize = 16;
pub const UNIT_FEAT_DIM: usize = 100;
pub const WEAPON_FEAT_DIM: usize = 23;
pub const GLOBAL_CTX_DIM: usize = 12;
pub const ACTION_CONT_OFFSET: usize = 11;
pub const ACTION_CONT_DIM: usize = 10;
pub const ACTION_FEAT_DIM: usize = ACTION_CONT_OFFSET + ACTION_CONT_DIM;
pub const NUM_EDGE_TYPES: usize = 28;
pub const LOS_TARGET_ATTR_DIM: usize = 7;
pub const LOS_THREAT_ATTR_DIM: usize = 7;

/// Canonical 28 bidirectional HGT edge names matching `schema/state_schema.json`.
pub const EDGE_TYPE_NAMES: [&str; NUM_EDGE_TYPES] = [
    "hex__hexAdj_0__hex",
    "hex__hexAdj_1__hex",
    "hex__hexAdj_2__hex",
    "hex__hexAdj_3__hex",
    "hex__hexAdj_4__hex",
    "hex__hexAdj_5__hex",
    "unit__occupies__hex",
    "hex__occupied_by__unit",
    "weapon__equips__unit",
    "unit__equipped_with__weapon",
    "weapon__targeted__unit",
    "unit__moveTypeTMM_0__hex",
    "unit__moveTypeTMM_1__hex",
    "unit__moveTypeTMM_2__hex",
    "unit__moveTypeTMM_3__hex",
    "unit__moveTypeTMM_4__hex",
    "hex__reachableTMM_0__unit",
    "hex__reachableTMM_1__unit",
    "hex__reachableTMM_2__unit",
    "hex__reachableTMM_3__unit",
    "hex__reachableTMM_4__unit",
    "unit__movementThreat__hex",
    "hex__threatenedByMove__unit",
    "unit__LOSThreat__hex",
    "hex__threatenedByLOS__unit",
    "unit__LOSTarget__unit",
    "unit__partialCover__hex",
    "hex__providesCoverAgainst__unit",
];

/// Sub-action type IDs (`0..=10`) matching `schema/state_schema.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SubActionType {
    SelectUnit = 0,
    MoveHex = 1,
    MovePath = 2,
    TorsoTwist = 3,
    SelectPrimaryTarget = 4,
    WeaponAssignTarget = 5,
    WeaponSkip = 6,
    SelectPhysicalTarget = 7,
    PhysicalAttack = 8,
    EndOrHoldFire = 9,
    DeclareFire = 10,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActionPayload {
    SelectUnit {
        unit_id: u32,
    },
    MoveHex {
        unit_id: u32,
        dest: Coords,
    },
    MovePath {
        unit_id: u32,
        dest: Coords,
        final_facing: Facing,
        mp_used: u8,
        hexes_moved: u8,
        mode: MoveMode,
        ends_prone: bool,
        psr_risk: bool,
        is_deploy: bool,
    },
    TorsoTwist {
        unit_id: u32,
        twist: i8,
    },
    SelectPrimaryTarget {
        unit_id: u32,
        twist: i8,
        target_id: u32,
    },
    WeaponAssignTarget {
        unit_id: u32,
        weapon_idx: usize,
        target_id: u32,
    },
    WeaponSkip {
        unit_id: u32,
        weapon_idx: usize,
    },
    SelectPhysicalTarget {
        unit_id: u32,
        target_id: u32,
    },
    PhysicalAttack {
        unit_id: u32,
        target_id: u32,
        kind: PhysicalKind,
    },
    EndOrHoldFire {
        unit_id: u32,
    },
    DeclareFire {
        unit_id: u32,
    },
}

/// Flat row-major canonical heterogeneous `StateGraph` ready for zero-copy NumPy/PyTorch transfer.
#[derive(Debug, Clone)]
pub struct StateGraph {
    pub num_hexes: usize,
    pub num_units: usize,
    pub num_weapons: usize,
    /// Flattened `[num_hexes * 16]`
    pub hex_x: Vec<f32>,
    /// Flattened `[num_units * 100]`
    pub unit_x: Vec<f32>,
    /// Flattened `[num_weapons * 23]`
    pub weapon_x: Vec<f32>,
    /// `[12]`
    pub global_context: [f32; GLOBAL_CTX_DIM],
    /// For each of the 28 edge types: `(src_indices, dst_indices)`
    pub edges: [EdgeList; NUM_EDGE_TYPES],
    /// Flattened `[E_los_target * 7]` SE(2)-invariant relative geometry on `LOSTarget` (edge 25)
    pub los_target_attr: Vec<f32>,
    /// Flattened `[E_los_threat * 4]` SE(2)-invariant relative geometry on `LOSThreat` (edge 23)
    pub los_threat_attr: Vec<f32>,
    /// Flattened `[E_threat_by_los * 4]` SE(2)-invariant relative geometry on `threatenedByLOS` (edge 24)
    pub threatened_by_los_attr: Vec<f32>,
    /// Mapping `(unit_idx, local_weapon_idx) -> global weapon node index`
    pub weapon_node_offset: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct EdgeList {
    pub src: Vec<i64>,
    pub dst: Vec<i64>,
}

impl EdgeList {
    #[inline]
    pub fn push(&mut self, s: usize, d: usize) {
        self.src.push(s as i64);
        self.dst.push(d as i64);
    }

    /// Canonically sort edges lexicographically by `(src, dst)` for exact element-wise parity.
    pub fn sort_canonical(&mut self) {
        if self.src.len() <= 1 {
            return;
        }
        let mut pairs: Vec<(i64, i64)> = self
            .src
            .iter()
            .copied()
            .zip(self.dst.iter().copied())
            .collect();
        pairs.sort_unstable();
        for (i, (s, d)) in pairs.into_iter().enumerate() {
            self.src[i] = s;
            self.dst[i] = d;
        }
    }

    /// Canonically sort `(src, dst)` together with row-major `attr` of width `attr_dim`.
    pub fn sort_canonical_with_attr(&mut self, attr: &mut Vec<f32>, attr_dim: usize) {
        let n = self.src.len();
        if n <= 1 {
            return;
        }
        debug_assert_eq!(attr.len(), n * attr_dim);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|&i| (self.src[i], self.dst[i]));
        let old_src = self.src.clone();
        let old_dst = self.dst.clone();
        let old_attr = attr.clone();
        for (new_i, &old_i) in order.iter().enumerate() {
            self.src[new_i] = old_src[old_i];
            self.dst[new_i] = old_dst[old_i];
            attr[new_i * attr_dim..(new_i + 1) * attr_dim]
                .copy_from_slice(&old_attr[old_i * attr_dim..(old_i + 1) * attr_dim]);
        }
    }
}

/// Canonical Weapon-Ordered `ActionTree` with linear firing slot groups and exact bijection guard.
#[derive(Debug, Clone)]
pub struct ActionTree {
    pub num_nodes: usize,
    /// Flattened `[num_nodes * 18]` (`11` one-hot type + `7` continuous)
    pub action_x: Vec<f32>,
    pub action_type: Vec<u8>,
    /// Group ID of parent (`-1` = root). Matches `next_parent` of previous step.
    pub parent_idx: Vec<i32>,
    /// Group ID to transition to if selected (`-2` = terminal macro action).
    pub next_parent: Vec<i32>,
    /// 3-slot node bindings (`schema/state_schema.json`)
    pub source_unit_idx: Vec<i32>,
    pub target_node_idx: Vec<i32>,
    /// `0=none, 1=hex, 2=unit`
    pub target_node_kind: Vec<u8>,
    pub target_weapon_idx: Vec<i32>,
    /// Heat added if this sub-action is selected (for dynamic step-heat tracking in actor.py)
    pub weapon_heat_delta: Vec<f32>,
    /// Primary target unit index (`-1` outside firing weapon assignment)
    pub primary_target_unit_idx: Vec<i32>,
    /// True iff this node is in the `last_primary_capable_slot` of its primary-target branch
    pub is_last_primary_slot: Vec<bool>,
    /// True iff picking this node counts as a shot on the primary target `t*`
    pub hits_primary_target: Vec<bool>,
    /// Rust-side decoded payloads for exact macro-action reconstruction
    pub payloads: Vec<ActionPayload>,
}

impl ActionTree {
    pub fn new() -> Self {
        Self {
            num_nodes: 0,
            action_x: Vec::new(),
            action_type: Vec::new(),
            parent_idx: Vec::new(),
            next_parent: Vec::new(),
            source_unit_idx: Vec::new(),
            target_node_idx: Vec::new(),
            target_node_kind: Vec::new(),
            target_weapon_idx: Vec::new(),
            weapon_heat_delta: Vec::new(),
            primary_target_unit_idx: Vec::new(),
            is_last_primary_slot: Vec::new(),
            hits_primary_target: Vec::new(),
            payloads: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_node(
        &mut self,
        atype: SubActionType,
        cont: [f32; ACTION_CONT_DIM],
        parent_idx: i32,
        next_parent: i32,
        source_unit_idx: i32,
        target_node_idx: i32,
        target_node_kind: u8,
        target_weapon_idx: i32,
        weapon_heat_delta: f32,
        primary_target_unit_idx: i32,
        is_last_primary_slot: bool,
        hits_primary_target: bool,
        payload: ActionPayload,
    ) -> i32 {
        let idx = self.num_nodes as i32;
        self.num_nodes += 1;
        let mut feat = [0.0f32; ACTION_FEAT_DIM];
        feat[atype as usize] = 1.0;
        feat[ACTION_CONT_OFFSET..ACTION_FEAT_DIM].copy_from_slice(&cont);
        self.action_x.extend_from_slice(&feat);
        self.action_type.push(atype as u8);
        self.parent_idx.push(parent_idx);
        self.next_parent.push(next_parent);
        self.source_unit_idx.push(source_unit_idx);
        self.target_node_idx.push(target_node_idx);
        self.target_node_kind.push(target_node_kind);
        self.target_weapon_idx.push(target_weapon_idx);
        self.weapon_heat_delta.push(weapon_heat_delta);
        self.primary_target_unit_idx.push(primary_target_unit_idx);
        self.is_last_primary_slot.push(is_last_primary_slot);
        self.hits_primary_target.push(hits_primary_target);
        self.payloads.push(payload);
        idx
    }

    /// Return the valid child node indices given `cur_group` and `shots_on_primary`
    /// (enforcing the `last_primary_capable_slot` bijection guard).
    pub fn valid_children(&self, cur_group: i32, shots_on_primary: u32) -> Vec<usize> {
        let mut out = Vec::new();
        for i in 0..self.num_nodes {
            if self.parent_idx[i] != cur_group {
                continue;
            }
            if shots_on_primary == 0
                && self.is_last_primary_slot[i]
                && !self.hits_primary_target[i]
            {
                continue;
            }
            out.push(i);
        }
        out
    }

    /// Reconstruct the committed `MacroAction` from a sequence of chosen tree node indices.
    pub fn decode_path(&self, path: &[usize]) -> Result<MacroAction, String> {
        if path.is_empty() {
            return Err("Empty action path".to_string());
        }
        let mut unit_id: Option<u32> = None;
        let mut twist: i8 = 0;
        let mut primary_target: Option<u32> = None;
        let mut weapon_targets: Vec<(usize, u32)> = Vec::new();
        let mut is_firing = false;

        for &idx in path {
            if idx >= self.num_nodes {
                return Err(format!("Action node index {idx} out of bounds"));
            }
            match &self.payloads[idx] {
                ActionPayload::SelectUnit { unit_id: uid } => {
                    unit_id = Some(*uid);
                }
                ActionPayload::MoveHex { .. } => {}
                ActionPayload::MovePath {
                    unit_id: uid,
                    dest,
                    final_facing,
                    mp_used,
                    hexes_moved,
                    mode,
                    ends_prone,
                    psr_risk,
                    is_deploy,
                } => {
                    if *is_deploy {
                        return Ok(MacroAction::Deploy {
                            unit_id: *uid,
                            dest: *dest,
                            final_facing: *final_facing,
                        });
                    }
                    return Ok(MacroAction::Move {
                        unit_id: *uid,
                        dest: *dest,
                        final_facing: *final_facing,
                        mp_used: *mp_used,
                        hexes_moved: *hexes_moved,
                        mode: *mode,
                        ends_prone: *ends_prone,
                        psr_risk: *psr_risk,
                    });
                }
                ActionPayload::DeclareFire { unit_id: uid } => {
                    unit_id = Some(*uid);
                    is_firing = true;
                }
                ActionPayload::TorsoTwist { unit_id: uid, twist: tw } => {
                    unit_id = Some(*uid);
                    twist = *tw;
                    is_firing = true;
                }
                ActionPayload::SelectPrimaryTarget {
                    unit_id: uid,
                    twist: tw,
                    target_id,
                } => {
                    unit_id = Some(*uid);
                    twist = *tw;
                    primary_target = Some(*target_id);
                    is_firing = true;
                }
                ActionPayload::WeaponAssignTarget {
                    unit_id: uid,
                    weapon_idx,
                    target_id,
                } => {
                    unit_id = Some(*uid);
                    weapon_targets.push((*weapon_idx, *target_id));
                    is_firing = true;
                }
                ActionPayload::WeaponSkip { unit_id: uid, .. } => {
                    unit_id = Some(*uid);
                    is_firing = true;
                }
                ActionPayload::SelectPhysicalTarget { .. } => {}
                ActionPayload::PhysicalAttack {
                    unit_id: uid,
                    target_id,
                    kind,
                } => {
                    return Ok(MacroAction::Physical {
                        unit_id: *uid,
                        target_id: Some(*target_id),
                        kind: Some(*kind),
                    });
                }
                ActionPayload::EndOrHoldFire { unit_id: uid } => {
                    return Ok(MacroAction::Pass { unit_id: *uid });
                }
            }
        }

        if is_firing {
            let uid = unit_id.ok_or("Missing unit_id in Firing path")?;
            return Ok(MacroAction::Fire {
                unit_id: uid,
                torso_twist: twist,
                flip_arms: false,
                primary_target,
                weapon_targets,
            });
        }

        let uid = unit_id.ok_or("Incomplete action path (no terminal node)")?;
        Ok(MacroAction::Pass { unit_id: uid })
    }
}

impl Default for ActionTree {
    fn default() -> Self {
        Self::new()
    }
}

/// Precomputed static board topology & hex features (computed once per board load for speed).
#[derive(Debug, Clone)]
pub struct CachedBoardGraph {
    pub num_hexes: usize,
    pub hex_x: Vec<f32>,
    pub hex_adj: [EdgeList; 6],
}

impl CachedBoardGraph {
    pub fn from_board(board: &Board) -> Self {
        let w = board.width as usize;
        let h = board.height as usize;
        let num_hexes = w * h;
        let mean_elev = if num_hexes > 0 {
            board.hexes.iter().map(|hx| hx.elev as f32).sum::<f32>() / (num_hexes as f32)
        } else {
            0.0
        };
        let w_denom = (w.saturating_sub(1)).max(1) as f32;
        let h_denom = (h.saturating_sub(1)).max(1) as f32;

        let mut hex_x = Vec::with_capacity(num_hexes * HEX_FEAT_DIM);
        let mut hex_adj: [EdgeList; 6] = std::array::from_fn(|_| EdgeList::default());

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let hx = &board.hexes[idx];
                let min_ex = x.min(w - 1 - x) as f32 / 16.0;
                let min_ey = y.min(h - 1 - y) as f32 / 17.0;
                hex_x.extend_from_slice(&[
                    2.0 * (x as f32 / w_denom) - 1.0,          // 0: x_norm (centered [-1, 1])
                    2.0 * (y as f32 / h_denom) - 1.0,          // 1: y_norm (centered [-1, 1])
                    min_ex,                                    // 2: min_edge_x_phys
                    min_ey,                                    // 3: min_edge_y_phys
                    hx.elev as f32 / 10.0,                     // 4: elevation
                    if hx.woods == 1 { 1.0 } else { 0.0 },     // 5: light_woods
                    if hx.woods >= 2 { 1.0 } else { 0.0 },     // 6: heavy_woods
                    hx.water as f32 / 4.0,                     // 7: water_depth
                    if hx.rough { 1.0 } else { 0.0 },          // 8: rough
                    if hx.pavement { 1.0 } else { 0.0 },       // 9: pavement
                    if hx.road { 1.0 } else { 0.0 },           // 10: road
                    0.0,                                       // 11: fire_smoke (0 in v1)
                    0.0,                                       // 12: building_cf (0 in v1)
                    0.0,                                       // 13: objective_vp
                    0.0,                                       // 14: is_extraction_zone
                    (hx.elev as f32 - mean_elev) / 10.0,       // 15: elev_above_mean
                ]);

                let c = Coords::new(x as i16, y as i16);
                for dir in 0..6u8 {
                    let nb = coords_translate(c, dir, 1);
                    if let Some(nb_idx) = board.index_of(nb) {
                        hex_adj[dir as usize].push(idx, nb_idx.0 as usize);
                    }
                }
            }
        }

        Self {
            num_hexes,
            hex_x,
            hex_adj,
        }
    }
}

/// Build both the frozen v2 `StateGraph` and Canonical Weapon-Ordered `ActionTree` in one pass
/// (sharing `compute_legal_moves` results across graph reachability edges & movement tree!).
pub fn build_graph_and_action_tree(
    state: &GameState,
    cached_board: &CachedBoardGraph,
    perspective_player: u8,
) -> (StateGraph, ActionTree) {
    build_graph_and_action_tree_with_selectable(state, cached_board, perspective_player, None)
}

/// Same as `build_graph_and_action_tree`, with an optional explicit `selectable_override` entity-ID list
/// (used for live MegaMek Layer 4 parity when MegaMek's `GameTurn` restricts Deployment to an `EntityClassTurn`).
pub fn build_graph_and_action_tree_with_selectable(
    state: &GameState,
    cached_board: &CachedBoardGraph,
    perspective_player: u8,
    selectable_override: Option<&[u32]>,
) -> (StateGraph, ActionTree) {
    let w = state.board.width as usize;
    let h = state.board.height as usize;
    let w_denom = (w.saturating_sub(1)).max(1) as f32;
    let h_denom = (h.saturating_sub(1)).max(1) as f32;

    let num_units = state.units.len();
    let mut unit_x = Vec::with_capacity(num_units * UNIT_FEAT_DIM);
    let mut weapon_x = Vec::new();
    let mut weapon_node_offset = Vec::with_capacity(num_units);
    let mut edges: [EdgeList; NUM_EDGE_TYPES] = std::array::from_fn(|_| EdgeList::default());

    // 0..6: hexAdj_0..5 (copied from precomputed board cache)
    for d in 0..6 {
        edges[d] = cached_board.hex_adj[d].clone();
    }

    // Precompute pending declared weapon heat and arm firing flags per unit for exact intra-round sigma-algebra
    let mut pending_heat = vec![0i32; num_units];
    let mut pending_arm_la = vec![false; num_units];
    let mut pending_arm_ra = vec![false; num_units];
    for atk in &state.pending_weapon_attacks {
        if let Some(ai) = state.unit_index(atk.attacker_id) {
            if state.units[ai].unit_class.is_mek() {
                if let Some(wm) = state.units[ai].weapons.get(atk.weapon_idx) {
                    pending_heat[ai] += wm.kind.spec().heat;
                    if wm.location == Location::LeftArm {
                        pending_arm_la[ai] = true;
                    } else if wm.location == Location::RightArm {
                        pending_arm_ra[ai] = true;
                    }
                }
            }
        }
    }

    // Populate unit_x (100 dims) and weapon_x (23 dims) + occupies / equips edges
    let mut total_weapons = 0usize;
    for (ui, u) in state.units.iter().enumerate() {
        weapon_node_offset.push(total_weapons);
        let f_rad = (u.facing.as_u8() as f32) * PI / 3.0;
        let sf_rad = (u.secondary_facing.as_u8() as f32) * PI / 3.0;
        let tmm = if u.is_immobile() || !u.deployed {
            0
        } else {
            target_movement_modifier(u.hexes_moved, u.moved_this_round == MoveMode::Jump)
        };
        let done_phase = match state.phase {
            Phase::Deployment => u.deployed,
            Phase::Movement => u.has_moved_phase,
            Phase::Firing => u.has_fired_phase,
            Phase::Physical => u.has_physical_phase,
            _ => true,
        };
        let la_pen = if u.unit_class == UnitClass::BipedMek {
            arm_actuator_penalty(u, Location::LeftArm)
        } else {
            0
        };
        let ra_pen = if u.unit_class == UnitClass::BipedMek {
            arm_actuator_penalty(u, Location::RightArm)
        } else {
            0
        };
        let leg_hits = leg_actuator_hits(u);

        let mut ufeat = [0.0f32; UNIT_FEAT_DIM];
        ufeat[0] = if u.player == perspective_player { 1.0 } else { 0.0 };
        if u.deployed {
            ufeat[1] = 2.0 * (u.pos.x as f32 / w_denom) - 1.0;
            ufeat[2] = 2.0 * (u.pos.y as f32 / h_denom) - 1.0;
        } else {
            ufeat[1] = 0.0;
            ufeat[2] = 0.0;
        }
        ufeat[3] = f_rad.sin();
        ufeat[4] = f_rad.cos();
        ufeat[5] = sf_rad.sin();
        ufeat[6] = sf_rad.cos();
        ufeat[7] = u.heat as f32 / 30.0;
        ufeat[8] = u.heat_capacity() as f32 / 30.0;
        ufeat[9] = u.total_armor() as f32 / u.max_total_armor().max(1) as f32;
        ufeat[10] = u.total_internal() as f32 / u.max_total_internal().max(1) as f32;
        ufeat[11] = tmm as f32 / 5.0;
        ufeat[12] = (u.moved_this_round as u8) as f32 / 3.0;
        ufeat[13] = u.gunnery as f32 / 8.0;
        ufeat[14] = u.piloting as f32 / 8.0;
        ufeat[15] = u.effective_walk_mp() as f32 / 10.0;
        ufeat[16] = u.effective_run_mp() as f32 / 15.0;
        ufeat[17] = u.effective_jump_mp() as f32 / 10.0;
        ufeat[18] = u.current_weight_tons() / 100.0;
        ufeat[19] = if u.prone { 1.0 } else { 0.0 };
        ufeat[20] = if !u.is_alive() { 1.0 } else { 0.0 };
        ufeat[21] = if u.is_immobile() { 1.0 } else { 0.0 };
        ufeat[22] = if u.shutdown { 1.0 } else { 0.0 };
        ufeat[23] = if u.pilot_unconscious || u.stunned_turns > 0 { 1.0 } else { 0.0 };
        ufeat[24] = u.gyro_hits() as f32 / 2.0;
        ufeat[25] = u.engine_hits() as f32 / 3.0;
        ufeat[26] = u.sensor_hits() as f32 / 2.0;
        ufeat[27] = la_pen as f32 / 4.0;
        ufeat[28] = ra_pen as f32 / 4.0;
        ufeat[29] = leg_hits as f32 / 8.0;
        ufeat[30] = if done_phase { 1.0 } else { 0.0 };
        ufeat[31] = if u.unit_class == UnitClass::BipedMek { 1.0 } else { 0.0 };
        ufeat[32] = if u.unit_class == UnitClass::Vehicle { 1.0 } else { 0.0 };
        ufeat[33] = if u.unit_class == UnitClass::Infantry { 1.0 } else { 0.0 };
        ufeat[34] = if u.unit_class == UnitClass::QuadMek { 1.0 } else { 0.0 };
        ufeat[35] = u.height() as f32 / 3.0;
        for loc in 0..8 {
            ufeat[36 + loc] = u.armor_front[loc].max(0) as f32 / u.max_armor_front[loc].max(1) as f32;
        }
        for r in 0..3 {
            ufeat[44 + r] = u.armor_rear[r].max(0) as f32 / u.max_armor_rear[r].max(1) as f32;
        }
        for loc in 0..8 {
            ufeat[47 + loc] = u.internal[loc].max(0) as f32 / u.max_internal[loc].max(1) as f32;
        }
        ufeat[55] = u.initial_bv as f32 / 3000.0;
        ufeat[56] = (u.pilot_hits.min(6) as f32) / 6.0;
        ufeat[57] = if !u.can_change_secondary_facing() { 1.0 } else { 0.0 };
        let mut expl_dmg = [0.0f32; 8];
        for bin in &u.ammo_bins {
            if bin.destroyed || bin.exploded || bin.shots_left == 0 {
                continue;
            }
            let spec = bin.kind.spec();
            let dmg_per_shot = if spec.is_lrm() {
                spec.rack_size as f32
            } else if spec.is_srm() {
                (spec.rack_size as f32) * 2.0
            } else {
                spec.damage as f32
            };
            expl_dmg[bin.location.idx()] += (bin.shots_left as f32) * dmg_per_shot;
        }
        for loc in 0..8 {
            ufeat[58 + loc] = expl_dmg[loc].min(200.0) / 200.0;
        }
        // Absolute remaining armor/internal HP (66..84; front clamp 100/50 for Assault Tanks)
        for loc in 0..8 {
            ufeat[66 + loc] = (u.armor_front[loc].max(0) as f32).min(100.0) / 50.0;
        }
        for r in 0..3 {
            ufeat[74 + r] = (u.armor_rear[r].max(0) as f32).min(30.0) / 20.0;
        }
        for loc in 0..8 {
            ufeat[77 + loc] = (u.internal[loc].max(0) as f32).min(52.5) / 35.0;
        }
        let committed_h = if u.unit_class.is_mek() {
            let move_h = movement_heat(u.moved_this_round, u.hexes_moved);
            (move_h + u.heat_buildup + pending_heat[ui]).max(0) as f32
        } else {
            0.0
        };
        ufeat[85] = committed_h.min(45.0) / 30.0;
        ufeat[86] = (u.hexes_moved.min(15) as f32) / 15.0;
        let (la_fired, ra_fired) = if u.unit_class == UnitClass::BipedMek {
            (
                u.arm_fired_this_round[0]
                    || pending_arm_la[ui]
                    || u.weapons
                        .iter()
                        .any(|w| w.location == Location::LeftArm && w.fired_this_round),
                u.arm_fired_this_round[1]
                    || pending_arm_ra[ui]
                    || u.weapons
                        .iter()
                        .any(|w| w.location == Location::RightArm && w.fired_this_round),
            )
        } else {
            (false, false)
        };
        ufeat[87] = if la_fired { 1.0 } else { 0.0 };
        ufeat[88] = if ra_fired { 1.0 } else { 0.0 };
        // Combined-Arms Movement Mode one-hot (89..95) + Tank damage observables (96..98) + is_deployed (99)
        ufeat[89 + u.move_mode.feature_slot()] = 1.0;
        ufeat[96] = (u.motive_penalty.min(6) as f32) / 6.0;
        ufeat[97] = u.stabilizer_damage_frac();
        ufeat[98] = ((u.driver_hit as u8 + u.commander_hit as u8) as f32) / 2.0;
        ufeat[99] = if u.deployed { 1.0 } else { 0.0 };
        unit_x.extend_from_slice(&ufeat);

        if u.is_alive() && u.deployed {
            if let Some(hidx) = state.board.index_of(u.pos) {
                edges[6].push(ui, hidx.0 as usize); // unit occupies hex
                edges[7].push(hidx.0 as usize, ui); // hex occupied_by unit
            }
        }

        for (wi, wm) in u.weapons.iter().enumerate() {
            let wnode = total_weapons;
            total_weapons += 1;
            let mut wfeat = [0.0f32; WEAPON_FEAT_DIM];
            if let Some(iw) = wm.infantry_weapon {
                let ispec = iw.spec();
                let (sr, mr, lr) = iw.tensor_ranges();
                let max_dmg = (u.infantry_damage_per_trooper
                    * (u.infantry_shooting_strength() as f64)) as f32;
                wfeat[0] = 0.0;
                wfeat[1] = sr as f32 / 24.0;
                wfeat[2] = mr as f32 / 24.0;
                wfeat[3] = lr as f32 / 24.0;
                wfeat[4] = max_dmg / 20.0;
                wfeat[5] = if u.weapon_ready(wi) { 1.0 } else { 0.0 };
                wfeat[6] = 0.0;
                wfeat[7] = 1.0 / 20.0;
                wfeat[8] = 1.0;
                wfeat[9] = 0.0;
                wfeat[10] = if ispec.is_flamer { 1.0 } else { 0.0 };
                wfeat[11] = 1.0; // Infantry.LOC_INFANTRY = 0
                wfeat[19] = 0.0;
                wfeat[20] = 1.0;
                wfeat[21] = 1.0; // is_anti_infantry_burst
                wfeat[22] = 1.0; // is_infantry_weapon
            } else {
                let spec = wm.kind.spec();
                let ammo_ratio = if !spec.uses_ammo() {
                    1.0
                } else {
                    (u.ammo_shots_for(wm.kind).min(20) as f32) / 20.0
                };
                let max_dmg = if spec.is_lrm() {
                    spec.rack_size as f32
                } else if spec.is_srm() {
                    (spec.rack_size as f32) * 2.0
                } else {
                    spec.damage as f32
                };
                let tracks_sec = if u.weapon_tracks_secondary_facing(wi) {
                    1.0
                } else {
                    0.0
                };
                wfeat[0] = spec.min_range as f32 / 24.0;
                wfeat[1] = spec.short_range as f32 / 24.0;
                wfeat[2] = spec.med_range as f32 / 24.0;
                wfeat[3] = spec.long_range as f32 / 24.0;
                wfeat[4] = max_dmg / 20.0;
                wfeat[5] = if u.weapon_ready(wi) { 1.0 } else { 0.0 };
                wfeat[6] = if spec.is_cluster { 1.0 } else { 0.0 };
                wfeat[7] = spec.rack_size as f32 / 20.0;
                wfeat[8] = ammo_ratio;
                wfeat[9] = spec.heat as f32 / 15.0;
                wfeat[10] = if spec.is_heat_weapon { 1.0 } else { 0.0 };
                let loc_idx = wm.location.idx();
                if loc_idx < 8 {
                    wfeat[11 + loc_idx] = 1.0;
                }
                wfeat[19] = if wm.rear_mounted { 1.0 } else { 0.0 };
                wfeat[20] = tracks_sec;
                wfeat[21] = if wm.kind.is_anti_infantry_burst() {
                    1.0
                } else {
                    0.0
                };
                wfeat[22] = 0.0;
            }
            weapon_x.extend_from_slice(&wfeat);
            edges[8].push(wnode, ui); // weapon equips unit
            edges[9].push(ui, wnode); // unit equipped_with weapon
        }
    }

    // 10: weapon -> targeted -> unit (already-declared attacks this firing phase)
    for atk in &state.pending_weapon_attacks {
        if let (Some(ai), Some(ti)) = (
            state.unit_index(atk.attacker_id),
            state.unit_index(atk.target_id),
        ) {
            let wnode = weapon_node_offset[ai] + atk.weapon_idx;
            edges[10].push(wnode, ti);
        }
    }

    // Precompute legal moves (or deployment hexes) for alive units.
    // Track exact `friendly_candidate_hexes` matching `RLTensorBuilder.java` across all phases
    // (including both undeployed deployment hexes and already-deployed units' reachable hexes).
    let mut unit_moves: Vec<Vec<LegalMove>> = vec![Vec::new(); num_units];
    let mut friendly_candidate_hexes: Vec<u16> = Vec::new();
    for (ui, u) in state.units.iter().enumerate() {
        if !u.is_alive() {
            continue;
        }
        if u.deployed && u.player == perspective_player {
            if let Some(hi) = state.board.index_of(u.pos) {
                friendly_candidate_hexes.push(hi.0);
            }
        }
        if state.phase == Phase::Deployment {
            if !u.deployed && (u.player == state.active_player || u.player == perspective_player) {
                let d_opts = state.legal_moves_for_unit(ui);
                if u.player == perspective_player {
                    for mv in &d_opts {
                        if let Some(hi) = state.board.index_of(mv.dest) {
                            friendly_candidate_hexes.push(hi.0);
                        }
                    }
                }
                if u.player == state.active_player {
                    unit_moves[ui] = d_opts;
                }
            }
            if !u.deployed {
                continue;
            }
        }
        if !u.deployed || u.is_immobile() || u.stunned_turns > 0 {
            continue;
        }
        // During Deployment, compute movement reachability for ALREADY deployed units too!
        let moves = if state.phase == Phase::Deployment {
            let mut enemies: Vec<(Coords, UnitClass)> = Vec::new();
            let mut friendlies: Vec<(Coords, UnitClass)> = Vec::new();
            for other in &state.units {
                if other.id == u.id || !other.is_alive() || !other.deployed {
                    continue;
                }
                if other.team == u.team {
                    friendlies.push((other.pos, other.unit_class));
                } else {
                    enemies.push((other.pos, other.unit_class));
                }
            }
            crate::movement::compute_legal_moves_for_mode(
                &state.board,
                u.unit_class,
                u.move_mode,
                u.pos,
                u.facing,
                u.prone,
                u.effective_walk_mp(),
                u.effective_run_mp(),
                u.effective_jump_mp(),
                u.effective_torso_jump_mp(),
                &enemies,
                &friendlies,
                true,
            )
        } else {
            state.legal_moves_for_unit(ui)
        };
        // Best TMM per destination hex (bucketed 0..=4)
        let mut best_tmm_by_hex: HashMap<u16, u8> = HashMap::new();
        for mv in &moves {
            if let Some(hidx) = state.board.index_of(mv.dest) {
                let bucket = mv.tmm.clamp(0, 4) as u8;
                let entry = best_tmm_by_hex.entry(hidx.0).or_insert(0);
                if bucket > *entry {
                    *entry = bucket;
                }
                if u.player == perspective_player {
                    friendly_candidate_hexes.push(hidx.0);
                }
            }
        }
        let mut sorted_tmm: Vec<(u16, u8)> =
            best_tmm_by_hex.iter().map(|(&k, &v)| (k, v)).collect();
        sorted_tmm.sort_unstable_by_key(|&(hidx, _)| hidx);
        for (hidx, bucket) in sorted_tmm {
            let b = bucket as usize;
            edges[11 + b].push(ui, hidx as usize); // moveTypeTMM_b
            edges[16 + b].push(hidx as usize, ui); // reachableTMM_b
        }
        // 21/22: movementThreat / threatenedByMove (hexes adjacent to reachable positions for enemies)
        if u.player != perspective_player {
            let mut threat_hexes: Vec<u16> = Vec::new();
            for &hidx in best_tmm_by_hex.keys() {
                let c = state.board.coords_of(crate::types::HexIdx(hidx));
                for d in 0..6u8 {
                    let nb = coords_translate(c, d, 1);
                    if let Some(nidx) = state.board.index_of(nb) {
                        threat_hexes.push(nidx.0);
                    }
                }
            }
            threat_hexes.sort_unstable();
            threat_hexes.dedup();
            for hidx in threat_hexes {
                edges[21].push(ui, hidx as usize);
                edges[22].push(hidx as usize, ui);
            }
        }
        if state.phase != Phase::Deployment {
            unit_moves[ui] = moves;
        }
    }

    friendly_candidate_hexes.sort_unstable();
    friendly_candidate_hexes.dedup();

    // 25: LOSTarget (unit -> enemy unit with LOS + 7-dim SE(2)-invariant edge_attr)
    // + 23/24 LOSThreat / threatenedByLOS (+ 4-dim SE(2)-invariant edge_attr) + 26/27 partialCover
    let mut los_target_attr: Vec<f32> = Vec::new();
    let mut los_threat_attr: Vec<f32> = Vec::new();
    let mut threatened_by_los_attr: Vec<f32> = Vec::new();
    // Exact `(enemy_idx, hidx) -> (can_see_h2, can_see_h1, enemy_in_range)` lookup shared
    // zero-cost with `MOVE_HEX` and `MOVE_PATH` pure-physics offensive/arc geometry!
    let mut los_threat_lookup: HashMap<(usize, u16), (bool, bool, bool)> = HashMap::new();
    let pi_over_3 = std::f64::consts::PI / 3.0;
    for (ui, u) in state.units.iter().enumerate() {
        if !u.is_alive() || !u.deployed {
            continue;
        }
        let u_abs_elev = state
            .board
            .get(u.pos)
            .map(|hx| hx.elev as i32)
            .unwrap_or(0)
            + u.elevation;
        for (ti, t) in state.units.iter().enumerate() {
            if !t.is_alive() || !t.deployed || u.team == t.team {
                continue;
            }
            let los = calculate_los(
                &state.board,
                u.pos,
                u.elevation,
                u.height() == 0,
                t.pos,
                t.elevation,
                t.height() == 0,
            );
            if los.can_see {
                edges[25].push(ui, ti);
                let dist = coords_distance(u.pos, t.pos) as f32 / 24.0;
                let t_abs_elev = state
                    .board
                    .get(t.pos)
                    .map(|hx| hx.elev as i32)
                    .unwrap_or(0)
                    + t.elevation;
                let elev_diff = (u_abs_elev - t_abs_elev) as f32 / 10.0;
                let los_mod = (los.los_mod_value.clamp(0, 4) as f32) / 4.0;
                let (sin_atk, cos_atk, sin_def, cos_def) = if u.pos == t.pos {
                    (0.0f32, 1.0f32, 0.0f32, 1.0f32)
                } else {
                    let rel_atk = coords_radian(u.pos, t.pos)
                        - (u.secondary_facing.as_u8() as f64) * pi_over_3;
                    let rel_def = coords_radian(t.pos, u.pos)
                        - (t.facing.as_u8() as f64) * pi_over_3;
                    (
                        rel_atk.sin() as f32,
                        rel_atk.cos() as f32,
                        rel_def.sin() as f32,
                        rel_def.cos() as f32,
                    )
                };
                los_target_attr.extend_from_slice(&[
                    dist, elev_diff, los_mod, sin_atk, cos_atk, sin_def, cos_def,
                ]);
            }
        }
        // Compute pure geometric LOSThreat / partialCover against candidate reachable/deployment
        // hexes of opposing units (no enemy.max_r truncation; disambiguates Height-2 standing Mek
        // vs Height-1 Tank/Infantry/Prone-Mek/Hover-surface LOS via `[can_see_h2, can_see_h1]`,
        // plus exact pure-physics `enemy_in_range = I(d <= max_ready_weapon_range(u))`).
        if u.player != perspective_player {
            let u_max_r = u.max_ready_weapon_range();
            for &hidx in &friendly_candidate_hexes {
                let hc = state.board.coords_of(crate::types::HexIdx(hidx));
                let d = coords_distance(u.pos, hc);
                if d == 0 {
                    continue;
                }
                let hx_opt = state.board.get(hc);
                let h2_elev = hx_opt
                    .map(|hx| if hx.water > 0 { -(hx.water as i32) } else { 0 })
                    .unwrap_or(0);
                let los_h2 = calculate_los(
                    &state.board,
                    u.pos,
                    u.elevation,
                    u.height() == 0,
                    hc,
                    h2_elev,
                    false,
                );
                let los_h1 = calculate_los(
                    &state.board,
                    u.pos,
                    u.elevation,
                    u.height() == 0,
                    hc,
                    0,
                    true,
                );
                if los_h2.can_see || los_h1.can_see {
                    let h_elev_eff = if los_h2.can_see { h2_elev } else { 0 };
                    let h_abs_elev = hx_opt.map(|hx| hx.elev as i32).unwrap_or(0) + h_elev_eff;
                    let elev_diff = (u_abs_elev - h_abs_elev) as f32 / 10.0;
                    let raw_mod = if los_h2.can_see {
                        los_h2.los_mod_value
                    } else {
                        los_h1.los_mod_value
                    };
                    let los_mod = (raw_mod.clamp(0, 4) as f32) / 4.0;
                    let rel_cos = (coords_radian(u.pos, hc)
                        - (u.facing.as_u8() as f64) * pi_over_3)
                        .cos() as f32;
                    let can_see_h2 = if los_h2.can_see { 1.0 } else { 0.0 };
                    let can_see_h1 = if los_h1.can_see { 1.0 } else { 0.0 };
                    let enemy_in_range = if d <= u_max_r { 1.0 } else { 0.0 };
                    let attr7 = [
                        d as f32 / 24.0,
                        elev_diff,
                        los_mod,
                        rel_cos,
                        can_see_h2,
                        can_see_h1,
                        enemy_in_range,
                    ];
                    edges[23].push(ui, hidx as usize); // LOSThreat
                    los_threat_attr.extend_from_slice(&attr7);
                    edges[24].push(hidx as usize, ui); // threatenedByLOS
                    threatened_by_los_attr.extend_from_slice(&attr7);
                    los_threat_lookup.insert((ui, hidx), (los_h2.can_see, los_h1.can_see, d <= u_max_r));
                    if los_h2.can_see && los_h2.target_cover != 0 {
                        edges[26].push(ui, hidx as usize); // partialCover
                        edges[27].push(hidx as usize, ui); // providesCoverAgainst
                    }
                }
            }
        }
    }

    // Global context (12 dims, schema/state_schema.json)
    let cur_bv = state.team_surviving_bv();
    let total_init_bv = (state.initial_team_bv[0] + state.initial_team_bv[1]).max(1.0);
    let my_idx = (perspective_player as usize).min(1);
    let en_idx = 1 - my_idx;
    let phase_id_norm = state.phase.norm_id();
    let my_left = state.eligible_unit_indices(perspective_player).len() as f32;
    let en_left = state.eligible_unit_indices(1 - perspective_player).len() as f32;
    let global_context = [
        (state.turn_counter.min(300) as f32) / 300.0,               // 0: turn_norm (compact [0,1])
        state.round as f32 / 30.0,                                  // 1: round_norm
        phase_id_norm,                                              // 2: phase_id / 3.0 (0=Deploy..3=Phys)
        if state.initiative_winner == perspective_player { 1.0 } else { 0.0 }, // 3: is_init_winner
        my_left / 12.0,                                             // 4: my_activations_left
        en_left / 12.0,                                             // 5: enemy_activations_left
        cur_bv[my_idx] / total_init_bv,                             // 6: bv1_norm
        cur_bv[en_idx] / total_init_bv,                             // 7: bv2_norm
        0.0,                                                        // 8: vp1
        0.0,                                                        // 9: vp2
        w as f32 / 32.0,                                            // 10: board_width_norm
        h as f32 / 34.0,                                            // 11: board_height_norm
    ];

    // Canonically sort all dynamic edge lists `(src, dst)` (along with edge_attr rows) for exact Layer 4 parity
    for ei in 6..NUM_EDGE_TYPES {
        match ei {
            23 => edges[ei].sort_canonical_with_attr(&mut los_threat_attr, LOS_THREAT_ATTR_DIM),
            24 => edges[ei]
                .sort_canonical_with_attr(&mut threatened_by_los_attr, LOS_THREAT_ATTR_DIM),
            25 => edges[ei].sort_canonical_with_attr(&mut los_target_attr, LOS_TARGET_ATTR_DIM),
            _ => edges[ei].sort_canonical(),
        }
    }

    let graph = StateGraph {
        num_hexes: cached_board.num_hexes,
        num_units,
        num_weapons: total_weapons,
        hex_x: cached_board.hex_x.clone(),
        unit_x,
        weapon_x,
        global_context,
        edges,
        los_target_attr,
        los_threat_attr,
        threatened_by_los_attr,
        weapon_node_offset: weapon_node_offset.clone(),
    };

    // -----------------------------------------------------------------------
    // Build Canonical Weapon-Ordered ActionTree for `state.active_player`
    // -----------------------------------------------------------------------
    let tree = build_action_tree_internal(
        state,
        &unit_moves,
        &weapon_node_offset,
        selectable_override,
        &los_threat_lookup,
    );
    (graph, tree)
}

fn build_action_tree_internal(
    state: &GameState,
    unit_moves: &[Vec<LegalMove>],
    weapon_node_offset: &[usize],
    selectable_override: Option<&[u32]>,
    los_threat_lookup: &HashMap<(usize, u16), (bool, bool, bool)>,
) -> ActionTree {
    let mut tree = ActionTree::new();
    if state.done {
        return tree;
    }

    let eligible: Vec<usize> = if let Some(sel_ids) = selectable_override {
        state
            .eligible_unit_indices(state.active_player)
            .into_iter()
            .filter(|&ui| sel_ids.contains(&state.units[ui].id))
            .collect()
    } else {
        state.eligible_unit_indices(state.active_player)
    };
    let phase_norm = state.phase.norm_id();

    // Virtual group IDs start at 1_000_000 so they never collide with node indices `0..num_nodes`
    let mut next_group_id: i32 = 1_000_000;

    // Precompute per-unit max ready weapon range (exact parity with StateParser)
    let unit_max_ranges: Vec<u16> = state
        .units
        .iter()
        .map(|u| u.max_ready_weapon_range())
        .collect();
    let pi_over_3 = std::f64::consts::PI / 3.0;

    for &ui in &eligible {
        let u = &state.units[ui];
        let u_node = tree.push_node(
            SubActionType::SelectUnit,
            [phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            -1,
            -1, // patched to self right below
            ui as i32,
            -1,
            0,
            -1,
            0.0,
            -1,
            false,
            false,
            ActionPayload::SelectUnit { unit_id: u.id },
        );
        tree.next_parent[u_node as usize] = u_node;

        match state.phase {
            Phase::Deployment | Phase::Movement => {
                let is_deploy = state.phase == Phase::Deployment;
                let u_max_r = unit_max_ranges[ui];
                let is_biped = u.unit_class == UnitClass::BipedMek;
                let is_vehicle = u.unit_class == UnitClass::Vehicle;
                let is_infantry = u.unit_class == UnitClass::Infantry;
                let sec_locked = !u.can_change_secondary_facing();
                let alive_enemies: Vec<(usize, Coords, u16)> = state
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.is_alive() && t.deployed && t.team != u.team)
                    .map(|(ei, t)| (ei, t.pos, unit_max_ranges[ei]))
                    .collect();
                let n_en_f = alive_enemies.len().max(1) as f32;

                // Group legal moves / deployment placements by destination hex
                let mut by_hex: HashMap<u16, Vec<&LegalMove>> = HashMap::new();
                for mv in &unit_moves[ui] {
                    if let Some(hidx) = state.board.index_of(mv.dest) {
                        by_hex.entry(hidx.0).or_default().push(mv);
                    }
                }
                if by_hex.is_empty() {
                    tree.push_node(
                        SubActionType::EndOrHoldFire,
                        [phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        u_node,
                        -2,
                        ui as i32,
                        -1,
                        0,
                        -1,
                        0.0,
                        -1,
                        false,
                        false,
                        ActionPayload::EndOrHoldFire { unit_id: u.id },
                    );
                } else {
                    let mut hex_keys: Vec<u16> = by_hex.keys().copied().collect();
                    hex_keys.sort_unstable();
                    for hidx in hex_keys {
                        let dest = state.board.coords_of(crate::types::HexIdx(hidx));
                        let hx = &state.board.hexes[hidx as usize];
                        let mut mvs: Vec<&LegalMove> = by_hex[&hidx].clone();
                        mvs.sort_unstable_by_key(|m| {
                            (m.mode as u8, m.final_facing.as_u8(), m.ends_prone, m.mp_used)
                        });
                        let dist = if is_deploy {
                            0.0
                        } else {
                            coords_distance(u.pos, dest) as f32 / 15.0
                        };
                        let best_tmm = mvs.iter().map(|m| m.tmm).max().unwrap_or(0) as f32 / 5.0;

                        // Pure-physics SE(2)-invariant candidate-hex offensive/defensive geometry
                        let is_h1_hex = is_vehicle || is_infantry || mvs.iter().all(|m| m.ends_prone);
                        let mut min_ed = u16::MAX;
                        let mut nearest_epos: Option<Coords> = None;
                        let mut n_los = 0usize;
                        let mut n_u_in_r = 0usize;
                        let mut n_e_in_r = 0usize;
                        for &(ei, epos, e_max_r) in &alive_enemies {
                            let d = coords_distance(dest, epos);
                            if d < min_ed {
                                min_ed = d;
                                nearest_epos = Some(epos);
                            }
                            let (can_see, e_ir) = if d == 0 {
                                (true, e_max_r > 0)
                            } else if let Some(&(h2, h1, er)) = los_threat_lookup.get(&(ei, hidx)) {
                                (if is_h1_hex { h1 } else { h2 }, er)
                            } else {
                                (false, false)
                            };
                            if can_see {
                                n_los += 1;
                                if u_max_r > 0 && d <= u_max_r {
                                    n_u_in_r += 1;
                                }
                                if e_ir {
                                    n_e_in_r += 1;
                                }
                            }
                        }
                        let min_enemy_dist_norm = if alive_enemies.is_empty() {
                            0.0
                        } else {
                            (min_ed as f32 / 24.0).min(2.0)
                        };
                        let u_los_frac = if alive_enemies.is_empty() { 0.0 } else { n_los as f32 / n_en_f };
                        let u_in_r_frac = if alive_enemies.is_empty() { 0.0 } else { n_u_in_r as f32 / n_en_f };
                        let e_in_r_frac = if alive_enemies.is_empty() { 0.0 } else { n_e_in_r as f32 / n_en_f };

                        let mh_node = tree.push_node(
                            SubActionType::MoveHex,
                            [
                                dist,
                                hx.elev as f32 / 10.0,
                                if hx.woods > 0 { 1.0 } else { 0.0 },
                                if hx.water > 0 { 1.0 } else { 0.0 },
                                if hx.woods > 0 || hx.water == 1 { 1.0 } else { 0.0 },
                                best_tmm,
                                min_enemy_dist_norm,
                                u_los_frac,
                                u_in_r_frac,
                                e_in_r_frac,
                            ],
                            u_node,
                            -1,
                            ui as i32,
                            hidx as i32,
                            1,
                            -1,
                            0.0,
                            -1,
                            false,
                            false,
                            ActionPayload::MoveHex { unit_id: u.id, dest },
                        );
                        tree.next_parent[mh_node as usize] = mh_node;

                        for mv in &mvs {
                            let f_u8 = mv.final_facing.as_u8();
                            let fr = (f_u8 as f32) * PI / 3.0;
                            let is_h1_path = is_vehicle || is_infantry || mv.ends_prone;
                            let mut n_arc_in_r = 0usize;
                            let mut n_rear_exp = 0usize;
                            for &(ei, epos, _) in &alive_enemies {
                                let d = coords_distance(dest, epos);
                                let can_see = if d == 0 {
                                    true
                                } else if let Some(&(h2, h1, _)) = los_threat_lookup.get(&(ei, hidx)) {
                                    if is_h1_path { h1 } else { h2 }
                                } else {
                                    false
                                };
                                if !can_see {
                                    continue;
                                }
                                if d == 0 {
                                    if u_max_r > 0 {
                                        n_arc_in_r += 1;
                                    }
                                    continue;
                                }
                                let fa = (coords_degree(dest, epos) - (f_u8 as i32) * 60).rem_euclid(360);
                                let in_arc = if is_infantry || (is_vehicle && !sec_locked) {
                                    true
                                } else if is_biped && !mv.ends_prone && !sec_locked {
                                    fa <= 120 || fa >= 240
                                } else {
                                    fa <= 60 || fa >= 300
                                };
                                if u_max_r > 0 && d <= u_max_r && in_arc {
                                    n_arc_in_r += 1;
                                }
                                if !is_infantry && fa > 150 && fa < 210 {
                                    n_rear_exp += 1;
                                }
                            }
                            let in_arc_in_r_frac = if alive_enemies.is_empty() { 0.0 } else { n_arc_in_r as f32 / n_en_f };
                            let rear_exp_frac = if alive_enemies.is_empty() { 0.0 } else { n_rear_exp as f32 / n_en_f };
                            let cos_nearest = match nearest_epos {
                                None => 0.0f32,
                                Some(epos) if epos == dest => 1.0f32,
                                Some(epos) => (coords_radian(dest, epos) - (f_u8 as f64) * pi_over_3).cos() as f32,
                            };

                            tree.push_node(
                                SubActionType::MovePath,
                                [
                                    mv.mp_used as f32 / 15.0,
                                    fr.sin(),
                                    fr.cos(),
                                    (mv.mode as u8) as f32 / 3.0,
                                    mv.tmm as f32 / 5.0,
                                    if mv.psr_risk { 1.0 } else { 0.0 },
                                    if mv.ends_prone { 1.0 } else { 0.0 },
                                    in_arc_in_r_frac,
                                    rear_exp_frac,
                                    cos_nearest,
                                ],
                                mh_node,
                                -2,
                                ui as i32,
                                hidx as i32,
                                1,
                                -1,
                                0.0,
                                -1,
                                false,
                                false,
                                ActionPayload::MovePath {
                                    unit_id: u.id,
                                    dest: mv.dest,
                                    final_facing: mv.final_facing,
                                    mp_used: mv.mp_used,
                                    hexes_moved: mv.hexes_moved,
                                    mode: mv.mode,
                                    ends_prone: mv.ends_prone,
                                    psr_risk: mv.psr_risk,
                                    is_deploy,
                                },
                            );
                        }
                    }
                }
            }

            Phase::Firing => {
                // Canonical single Hold Fire node directly under SELECT_UNIT (unique path!)
                tree.push_node(
                    SubActionType::EndOrHoldFire,
                    [phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    u_node,
                    -2,
                    ui as i32,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    false,
                    false,
                    ActionPayload::EndOrHoldFire { unit_id: u.id },
                );

                let twists: &[i8] = u.valid_twists();
                let enemy_indices: Vec<usize> = state
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| t.is_alive() && t.deployed && t.team != u.team)
                    .map(|(i, _)| i)
                    .collect();

                // Precompute valid twists (only twists with >= 1 enemy reachable at to_hit <= 12)
                let mut valid_twists: Vec<(i8, Unit, Vec<(usize, Vec<usize>, f32)>)> = Vec::new();
                for &tw in twists {
                    let mut twisted = u.clone();
                    if u.can_change_secondary_facing() {
                        twisted.secondary_facing = u.facing.rotate(tw);
                    }

                    let mut primary_capable: Vec<(usize, Vec<usize>, f32)> = Vec::new();
                    for &ei in &enemy_indices {
                        let enemy = &state.units[ei];
                        let mut valid_ws = Vec::new();
                        let mut max_edmg = 0.0f32;
                        for wi in 0..u.weapons.len() {
                            if !u.weapon_ready(wi) {
                                continue;
                            }
                            let th =
                                calc_weapon_to_hit(&state.board, &twisted, enemy, wi, false, false);
                            if th.is_valid() && th.value <= 12 {
                                valid_ws.push(wi);
                                max_edmg += expected_unit_weapon_damage(u, wi, th.value);
                            }
                        }
                        if !valid_ws.is_empty() {
                            primary_capable.push((ei, valid_ws, max_edmg));
                        }
                    }

                    if !primary_capable.is_empty() {
                        valid_twists.push((tw, twisted, primary_capable));
                    }
                }

                // Emit single binary DECLARE_FIRE sibling under SELECT_UNIT iff >= 1 valid twist exists
                if valid_twists.is_empty() {
                    continue;
                }
                let declare_node = tree.push_node(
                    SubActionType::DeclareFire,
                    [phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    u_node,
                    -1,
                    ui as i32,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    false,
                    false,
                    ActionPayload::DeclareFire { unit_id: u.id },
                );
                tree.next_parent[declare_node as usize] = declare_node;

                for (tw, twisted, primary_capable) in valid_twists {
                    // C_6 periodic encoding for 6-way Tank turrets & 3-way Biped twists
                    let tw_rad = (tw as f32) * PI / 3.0;
                    let tw_node = tree.push_node(
                        SubActionType::TorsoTwist,
                        [
                            tw_rad.sin(),
                            tw_rad.cos(),
                            (tw as f32) / 3.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        ],
                        declare_node,
                        -1,
                        ui as i32,
                        -1,
                        0,
                        -1,
                        0.0,
                        -1,
                        false,
                        false,
                        ActionPayload::TorsoTwist {
                            unit_id: u.id,
                            twist: tw,
                        },
                    );
                    tree.next_parent[tw_node as usize] = tw_node;

                    // All weapons of `u` that can hit AT LEAST ONE enemy under this twist (canonical ascending order)
                    let mut all_usable_weapons: Vec<usize> = Vec::new();
                    for wi in 0..u.weapons.len() {
                        if !u.weapon_ready(wi) {
                            continue;
                        }
                        let can_hit_any = enemy_indices.iter().any(|&ei| {
                            let th = calc_weapon_to_hit(
                                &state.board,
                                &twisted,
                                &state.units[ei],
                                wi,
                                false,
                                false,
                            );
                            th.is_valid() && th.value <= 12
                        });
                        if can_hit_any {
                            all_usable_weapons.push(wi);
                        }
                    }

                    for (p_ei, _p_ws, max_edmg) in primary_capable {
                        let p_enemy = &state.units[p_ei];
                        let p_in_front = is_in_arc(
                            u.pos,
                            twisted.secondary_facing,
                            p_enemy.pos,
                            FiringArc::Forward,
                        );
                        let mut slot_weapons: Vec<(usize, Vec<(usize, i32, bool)>)> = Vec::new();
                        for &wi in &all_usable_weapons {
                            let mut targets_for_w = Vec::new();
                            for &ei in &enemy_indices {
                                let is_sec = ei != p_ei;
                                if is_sec
                                    && !p_in_front
                                    && is_in_arc(
                                        u.pos,
                                        twisted.secondary_facing,
                                        state.units[ei].pos,
                                        FiringArc::Forward,
                                    )
                                {
                                    continue;
                                }
                                let th = calc_weapon_to_hit(
                                    &state.board,
                                    &twisted,
                                    &state.units[ei],
                                    wi,
                                    is_sec,
                                    false,
                                );
                                if th.is_valid() && th.value <= 12 {
                                    targets_for_w.push((ei, th.value, is_sec));
                                }
                            }
                            if !targets_for_w.is_empty() {
                                slot_weapons.push((wi, targets_for_w));
                            }
                        }

                        let Some(last_primary_slot) = slot_weapons
                            .iter()
                            .enumerate()
                            .rev()
                            .find(|(_, (_, tlist))| tlist.iter().any(|&(ei, _, _)| ei == p_ei))
                            .map(|(s, _)| s)
                        else {
                            continue;
                        };

                        let num_slots = slot_weapons.len();
                        let slot_groups: Vec<i32> = (0..num_slots)
                            .map(|_| {
                                let g = next_group_id;
                                next_group_id += 1;
                                g
                            })
                            .collect();

                        let dist = coords_distance(u.pos, p_enemy.pos) as f32 / 24.0;
                        let p_armor = p_enemy.total_armor() as f32
                            / p_enemy.max_total_armor().max(1) as f32;
                        let n_prim_w = slot_weapons
                            .iter()
                            .filter(|(_, tl)| tl.iter().any(|&(ei, _, _)| ei == p_ei))
                            .count() as f32;

                        tree.push_node(
                            SubActionType::SelectPrimaryTarget,
                            [n_prim_w / 10.0, max_edmg / 40.0, dist, p_armor, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                            tw_node,
                            slot_groups[0],
                            ui as i32,
                            p_ei as i32,
                            2,
                            -1,
                            0.0,
                            p_ei as i32,
                            false,
                            false,
                            ActionPayload::SelectPrimaryTarget {
                                unit_id: u.id,
                                twist: tw,
                                target_id: p_enemy.id,
                            },
                        );

                        for (s, (wi, targets_for_w)) in slot_weapons.into_iter().enumerate() {
                            let cur_g = slot_groups[s];
                            let nxt_g = if s + 1 < num_slots {
                                slot_groups[s + 1]
                            } else {
                                -2
                            };
                            let is_last_p = s == last_primary_slot;
                            let w_global_idx = (weapon_node_offset[ui] + wi) as i32;
                            let wm = &u.weapons[wi];
                            let (w_heat, ammo_ratio) = if wm.infantry_weapon.is_some() {
                                (0.0f32, 1.0f32)
                            } else {
                                let spec = wm.kind.spec();
                                let ar = if !spec.uses_ammo() {
                                    1.0
                                } else {
                                    (u.ammo_shots_for(wm.kind).min(20) as f32) / 20.0
                                };
                                let h = if u.unit_class.is_mek() {
                                    spec.heat as f32
                                } else {
                                    0.0
                                };
                                (h, ar)
                            };

                            for (ei, tn, is_sec) in targets_for_w {
                                let enemy = &state.units[ei];
                                let p_hit = prob_2d6_gte(tn);
                                let edmg = expected_unit_weapon_damage(u, wi, tn);
                                let is_rear_arc = !is_in_arc(
                                    u.pos,
                                    twisted.secondary_facing,
                                    enemy.pos,
                                    FiringArc::Forward,
                                );
                                tree.push_node(
                                    SubActionType::WeaponAssignTarget,
                                    [
                                        p_hit,
                                        if !is_sec { 1.0 } else { 0.0 },
                                        edmg / 20.0,
                                        w_heat / 15.0,
                                        ammo_ratio,
                                        if is_rear_arc { 1.0 } else { 0.0 },
                                        0.0,
                                        0.0,
                                        0.0,
                                        0.0,
                                    ],
                                    cur_g,
                                    nxt_g,
                                    ui as i32,
                                    ei as i32,
                                    2,
                                    w_global_idx,
                                    w_heat,
                                    p_ei as i32,
                                    is_last_p,
                                    !is_sec,
                                    ActionPayload::WeaponAssignTarget {
                                        unit_id: u.id,
                                        weapon_idx: wi,
                                        target_id: enemy.id,
                                    },
                                );
                            }

                            tree.push_node(
                                SubActionType::WeaponSkip,
                                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                                cur_g,
                                nxt_g,
                                ui as i32,
                                -1,
                                0,
                                w_global_idx,
                                0.0,
                                p_ei as i32,
                                is_last_p,
                                false,
                                ActionPayload::WeaponSkip {
                                    unit_id: u.id,
                                    weapon_idx: wi,
                                },
                            );
                        }
                    }
                }
            }

            Phase::Physical => {
                tree.push_node(
                    SubActionType::EndOrHoldFire,
                    [phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    u_node,
                    -2,
                    ui as i32,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    false,
                    false,
                    ActionPayload::EndOrHoldFire { unit_id: u.id },
                );

                for (ei, enemy) in state.units.iter().enumerate() {
                    if !enemy.is_alive() || !enemy.deployed || enemy.team == u.team {
                        continue;
                    }
                    if coords_distance(u.pos, enemy.pos) != 1 {
                        continue;
                    }
                    let mut valid_atks: Vec<(PhysicalKind, i32, f32)> = Vec::new();
                    for kind in [
                        PhysicalKind::PunchLeft,
                        PhysicalKind::PunchRight,
                        PhysicalKind::KickLeft,
                        PhysicalKind::KickRight,
                        PhysicalKind::Push,
                    ] {
                        let th = calc_physical_to_hit(&state.board, u, enemy, kind);
                        if th.is_valid() && th.value <= 12 {
                            let base_dmg = match kind {
                                PhysicalKind::PunchLeft => {
                                    punch_damage(&state.board, u, Location::LeftArm)
                                }
                                PhysicalKind::PunchRight => {
                                    punch_damage(&state.board, u, Location::RightArm)
                                }
                                PhysicalKind::KickLeft => {
                                    let leg = if u.unit_class == UnitClass::QuadMek {
                                        Location::LeftArm
                                    } else {
                                        Location::LeftLeg
                                    };
                                    kick_damage(&state.board, u, leg)
                                }
                                PhysicalKind::KickRight => {
                                    let leg = if u.unit_class == UnitClass::QuadMek {
                                        Location::RightArm
                                    } else {
                                        Location::RightLeg
                                    };
                                    kick_damage(&state.board, u, leg)
                                }
                                PhysicalKind::Push => 0,
                            };
                            let edmg = prob_2d6_gte(th.value) * (base_dmg as f32);
                            valid_atks.push((kind, th.value, edmg));
                        }
                    }
                    if valid_atks.is_empty() {
                        continue;
                    }

                    let armor_r =
                        enemy.total_armor() as f32 / enemy.max_total_armor().max(1) as f32;
                    let pt_node = tree.push_node(
                        SubActionType::SelectPhysicalTarget,
                        [armor_r, if enemy.prone { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                        u_node,
                        -1,
                        ui as i32,
                        ei as i32,
                        2,
                        -1,
                        0.0,
                        -1,
                        false,
                        false,
                        ActionPayload::SelectPhysicalTarget {
                            unit_id: u.id,
                            target_id: enemy.id,
                        },
                    );
                    tree.next_parent[pt_node as usize] = pt_node;

                    for (kind, tn, edmg) in valid_atks {
                        let atk_type_norm = match kind {
                            PhysicalKind::PunchLeft | PhysicalKind::PunchRight => 0.0,
                            PhysicalKind::KickLeft | PhysicalKind::KickRight => 1.0 / 3.0,
                            PhysicalKind::Push => 2.0 / 3.0,
                        };
                        let self_psr = matches!(
                            kind,
                            PhysicalKind::KickLeft | PhysicalKind::KickRight
                        );
                        tree.push_node(
                            SubActionType::PhysicalAttack,
                            [
                                prob_2d6_gte(tn),
                                atk_type_norm,
                                edmg / 20.0,
                                if self_psr { 1.0 } else { 0.0 },
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                                0.0,
                            ],
                            pt_node,
                            -2,
                            ui as i32,
                            ei as i32,
                            2,
                            -1,
                            0.0,
                            -1,
                            false,
                            false,
                            ActionPayload::PhysicalAttack {
                                unit_id: u.id,
                                target_id: enemy.id,
                                kind,
                            },
                        );
                    }
                }
            }

            Phase::Heat | Phase::Victory => {}
        }
    }

    tree
}

fn arm_actuator_penalty(u: &Unit, arm: Location) -> u8 {
    if u.location_destroyed[arm.idx()] {
        return 4;
    }
    if u.bad_system_crits(SystemCrit::Shoulder, arm) > 0 {
        return 4;
    }
    let mut pen = 0u8;
    if u.bad_system_crits(SystemCrit::UpperArm, arm) > 0 {
        pen += 1;
    }
    if u.bad_system_crits(SystemCrit::LowerArm, arm) > 0 {
        pen += 1;
    }
    pen
}

fn leg_actuator_hits(u: &Unit) -> u8 {
    let mut hits = 0u8;
    let legs: &[Location] = match u.unit_class {
        UnitClass::BipedMek => &[Location::LeftLeg, Location::RightLeg],
        UnitClass::QuadMek => &[
            Location::LeftLeg,
            Location::RightLeg,
            Location::LeftArm,
            Location::RightArm,
        ],
        UnitClass::Vehicle | UnitClass::Infantry => &[],
    };
    for &leg in legs {
        for sys in [
            SystemCrit::Hip,
            SystemCrit::UpperLeg,
            SystemCrit::LowerLeg,
            SystemCrit::Foot,
        ] {
            hits += u.bad_system_crits(sys, leg);
        }
    }
    hits.min(8)
}

pub fn expected_unit_weapon_damage(u: &Unit, weapon_idx: usize, to_hit: i32) -> f32 {
    let wm = &u.weapons[weapon_idx];
    if wm.infantry_weapon.is_some() {
        let p = prob_2d6_gte(to_hit);
        let shooters = u.infantry_shooting_strength();
        if shooters == 0 {
            return 0.0;
        }
        let exp_troopers = expected_cluster_hits(shooters);
        p * exp_troopers * (u.infantry_damage_per_trooper as f32)
    } else {
        expected_weapon_damage(wm.kind, to_hit)
    }
}

pub fn expected_weapon_damage(kind: crate::types::WeaponKind, to_hit: i32) -> f32 {
    let p = prob_2d6_gte(to_hit);
    let spec = kind.spec();
    let dmg_on_hit = if spec.is_lrm() {
        // Expected cluster hits on 2d6 (exact weighted mean over 2..=12)
        expected_cluster_hits(spec.rack_size)
    } else if spec.is_srm() {
        expected_cluster_hits(spec.rack_size) * 2.0
    } else {
        spec.damage as f32
    };
    p * dmg_on_hit
}

fn expected_cluster_hits(rack: u8) -> f32 {
    const WEIGHTS: [f32; 11] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
    let mut acc = 0.0f32;
    for (i, &w) in WEIGHTS.iter().enumerate() {
        acc += w * (cluster_hits(rack, (i + 2) as u8) as f32);
    }
    acc / 36.0
}
