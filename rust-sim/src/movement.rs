//! Exact Classic BattleTech / MegaMek Ground Combined-Arms Pathfinder
//! (`Biped`, `Quad`, `Tracked`, `Wheeled`, `Hover`, `InfLeg`, `InfMotorized`, `InfJump`),
//! including Backwards Walk/Cruise, Quad Lateral Shifts, Combined-Arms Friendly Stacking,
//! and Alternating Edge-Zone Deployment (`START_W` / `START_E`).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use serde::{Deserialize, Serialize};

use crate::board::{coords_distance, coords_translate, Board};
use crate::types::{
    target_movement_modifier, Coords, Facing, GroundMoveMode, MoveMode, UnitClass,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalMove {
    pub dest: Coords,
    pub final_facing: Facing,
    pub mp_used: u8,
    pub hexes_moved: u8,
    pub mode: MoveMode,
    pub tmm: i32,
    pub ends_prone: bool,
    pub psr_risk: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct StateKey {
    hex_idx: u16,
    facing: u8,
    prone: bool,
    run_prohibited: bool,
    /// 0 = uncommitted (turns only), 1 = forward path, 2 = backward path (never mixed, matching MegaMek NextStepsAdjacencyMap)
    move_dir: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Node {
    mp_used: u8,
    hexes_moved: u8,
    key: StateKey,
    psr_risk: bool,
    all_pavement: bool,
}

impl Ord for Node {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .mp_used
            .cmp(&self.mp_used)
            .then_with(|| self.hexes_moved.cmp(&other.hexes_moved))
            .then_with(|| other.key.hex_idx.cmp(&self.key.hex_idx))
            .then_with(|| other.key.facing.cmp(&self.key.facing))
    }
}

impl PartialOrd for Node {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Exact `Entity.isHexProhibited` on clean 3025 ground boards for all 8 ground modes.
#[inline]
pub fn is_hex_prohibited(board: &Board, mode: GroundMoveMode, pos: Coords) -> bool {
    let Some(h) = board.get(pos) else {
        return true;
    };
    match mode {
        GroundMoveMode::Biped | GroundMoveMode::Quad => false,
        GroundMoveMode::Tracked => h.woods >= 2 || h.water >= 1,
        GroundMoveMode::Wheeled => h.woods >= 1 || h.rough || h.water >= 1,
        GroundMoveMode::Hover => h.woods >= 1,
        GroundMoveMode::InfLeg | GroundMoveMode::InfMotorized | GroundMoveMode::InfJump => {
            h.water >= 1
        }
    }
}

/// Exact MegaMek `Compute.stackingViolation` (`Compute.java:683-720`) for ending a MovePath
/// on a hex that may contain both friendly and enemy ground units (TW p. 57):
/// - Maximum 1 Mek (`BipedMek | QuadMek`) total in a hex (friendly OR enemy)
/// - Maximum 2 friendly units total in a hex (including `moving_class`)
/// - Maximum 4 units total in a hex (friendly + enemy + self)
#[inline]
pub fn stacking_allowed_with_enemies(
    moving_class: UnitClass,
    dest: Coords,
    friendly_units: &[(Coords, UnitClass)],
    enemy_units: &[(Coords, UnitClass)],
) -> bool {
    let mut friendly_count = 0usize;
    let mut total_count = 1usize; // self
    for &(pos, cls) in friendly_units {
        if pos == dest {
            if moving_class.is_mek() && cls.is_mek() {
                return false;
            }
            friendly_count += 1;
            total_count += 1;
            if friendly_count >= 2 || total_count > 4 {
                return false;
            }
        }
    }
    for &(pos, cls) in enemy_units {
        if pos == dest {
            if moving_class.is_mek() && cls.is_mek() {
                return false;
            }
            total_count += 1;
            if total_count > 4 {
                return false;
            }
        }
    }
    true
}

/// Exact MegaMek `Compute.stackingViolation` for Deployment / pre-deploy spawns (enemy hexes forbidden).
#[inline]
pub fn stacking_allowed(
    moving_class: UnitClass,
    dest: Coords,
    friendly_units: &[(Coords, UnitClass)],
    enemy_positions: &[Coords],
) -> bool {
    if enemy_positions.contains(&dest) {
        return false;
    }
    let mut friendly_count = 0usize;
    for &(pos, cls) in friendly_units {
        if pos == dest {
            friendly_count += 1;
            if moving_class.is_mek() && cls.is_mek() {
                return false;
            }
            if friendly_count >= 2 {
                return false;
            }
        }
    }
    true
}

/// Compute effective elevation of a unit standing in `pos` (Hover stays at surface `h.elev`;
/// Meks sink to `h.floor()` in water; Vehicles/Infantry cannot enter water anyway).
#[inline]
pub fn ground_elevation_at(board: &Board, mode: GroundMoveMode, pos: Coords) -> Option<i32> {
    let h = board.get(pos)?;
    if mode == GroundMoveMode::Hover {
        Some(h.elev as i32)
    } else {
        Some(h.floor())
    }
}

/// Compute ground step MP cost for a standing Biped/Quad Mech moving from `src` to adjacent `dest`.
pub fn ground_step_cost(board: &Board, src: Coords, dest: Coords, dir: u8) -> Option<(u8, bool)> {
    ground_step_cost_for_mode(board, GroundMoveMode::Biped, src, dest, dir)
}

/// Exact `MoveStep.calcMovementCostFor` (`MoveStep.java:2713-3005`) for all 8 ground modes.
/// Returns `Some((mp_cost, psr_risk))` or `None` if illegal.
pub fn ground_step_cost_for_mode(
    board: &Board,
    mode: GroundMoveMode,
    src: Coords,
    dest: Coords,
    dir: u8,
) -> Option<(u8, bool)> {
    let src_hex = board.get(src)?;
    let dest_hex = board.get(dest)?;

    if is_hex_prohibited(board, mode, dest) {
        return None;
    }

    let src_el = ground_elevation_at(board, mode, src)?;
    let dest_el = ground_elevation_at(board, mode, dest)?;
    let delta_el = (dest_el - src_el).abs();

    let max_delta = match mode {
        GroundMoveMode::Biped | GroundMoveMode::Quad => 2,
        GroundMoveMode::Tracked
        | GroundMoveMode::Wheeled
        | GroundMoveMode::Hover
        | GroundMoveMode::InfLeg
        | GroundMoveMode::InfMotorized
        | GroundMoveMode::InfJump => 1,
    };
    if delta_el > max_delta {
        return None;
    }

    // Moving along a connected road ignores underlying woods/rough
    let bit_fwd = 1u8 << (dir % 6);
    let bit_back = 1u8 << ((dir + 3) % 6);
    let along_road = src_hex.road
        && dest_hex.road
        && ((src_hex.road_exits & bit_fwd) != 0 || (dest_hex.road_exits & bit_back) != 0);

    let mut mp: i32 = 1;
    let is_inf = matches!(
        mode,
        GroundMoveMode::InfLeg | GroundMoveMode::InfMotorized | GroundMoveMode::InfJump
    );

    if !along_road {
        if dest_hex.woods == 1 {
            mp += 1;
        } else if dest_hex.woods >= 2 {
            mp += 2;
        }
        if dest_hex.rough {
            mp += 1;
        }
        if mode != GroundMoveMode::Hover {
            if dest_hex.water == 1 {
                mp += 1;
            } else if dest_hex.water >= 2 {
                mp += 3;
            }
        }
    }

    // Non-flying Infantry and Ground Vehicles pay DOUBLE MP for elevation changes (`MoveStep.java:2936`)
    if delta_el > 0 {
        let elev_cost = match mode {
            GroundMoveMode::Biped | GroundMoveMode::Quad => delta_el,
            GroundMoveMode::Tracked
            | GroundMoveMode::Wheeled
            | GroundMoveMode::Hover
            | GroundMoveMode::InfLeg
            | GroundMoveMode::InfMotorized
            | GroundMoveMode::InfJump => delta_el * 2,
        };
        mp += elev_cost;
    }

    // Non-mechanized Infantry pay 1 less MP for entering woods, min 1 (`MoveStep.java:2997`)
    if is_inf && dest_hex.woods > 0 && !along_road {
        mp = (mp - 1).max(1);
    }

    let psr_water = matches!(mode, GroundMoveMode::Biped | GroundMoveMode::Quad) && dest_hex.water >= 1;
    Some((mp as u8, psr_water))
}

/// Backward-compatible wrapper for Biped Mech pathfinding (used by unit tests & Layer 2 Biped Oracle).
#[allow(clippy::too_many_arguments)]
pub fn compute_legal_moves(
    board: &Board,
    start_pos: Coords,
    start_facing: Facing,
    start_prone: bool,
    walk_mp: u8,
    run_mp: u8,
    jump_mp: u8,
    torso_jump_mp: u8,
    enemy_positions: &[Coords],
    friendly_positions: &[Coords],
    include_backwards: bool,
) -> Vec<LegalMove> {
    let friendly_units: Vec<(Coords, UnitClass)> = friendly_positions
        .iter()
        .map(|&c| (c, UnitClass::BipedMek))
        .collect();
    let enemy_units: Vec<(Coords, UnitClass)> = enemy_positions
        .iter()
        .map(|&c| (c, UnitClass::BipedMek))
        .collect();
    compute_legal_moves_for_mode(
        board,
        UnitClass::BipedMek,
        GroundMoveMode::Biped,
        start_pos,
        start_facing,
        start_prone,
        walk_mp,
        run_mp,
        jump_mp,
        torso_jump_mp,
        &enemy_units,
        &friendly_units,
        include_backwards,
    )
}

/// Compute all legal final `(dest, facing, mode)` moves for any TRO 3025 ground unit on `board`.
#[allow(clippy::too_many_arguments)]
pub fn compute_legal_moves_for_mode(
    board: &Board,
    unit_class: UnitClass,
    move_mode: GroundMoveMode,
    start_pos: Coords,
    start_facing: Facing,
    start_prone: bool,
    walk_mp: u8,
    run_mp: u8,
    jump_mp: u8,
    torso_jump_mp: u8,
    enemy_units: &[(Coords, UnitClass)],
    friendly_units: &[(Coords, UnitClass)],
    include_backwards: bool,
) -> Vec<LegalMove> {
    let Some(start_idx) = board.index_of(start_pos) else {
        return Vec::new();
    };
    let is_infantry = unit_class == UnitClass::Infantry;
    let is_quad = unit_class == UnitClass::QuadMek;
    let is_vehicle = unit_class == UnitClass::Vehicle;
    let eff_start_facing = if is_infantry {
        Facing::new(0)
    } else {
        start_facing
    };
    let max_ground_mp = walk_mp.max(run_mp);
    let mut results: Vec<LegalMove> = Vec::new();

    // Exact TW p. 57 / MoveStep.java:3404-3420 enemy movement rules:
    // 1. A Mek cannot enter a hex containing an enemy Mek.
    // 2. A unit cannot leave a hex containing an enemy unit unless it started there
    //    (Meks ignore enemy Infantry when moving through; Vehicles/Infantry stop in ANY enemy hex).
    let entry_blocked_by_enemy = |dest: Coords| -> bool {
        unit_class.is_mek()
            && enemy_units
                .iter()
                .any(|&(pos, cls)| pos == dest && cls.is_mek())
    };
    let exit_blocked_by_enemy = |src: Coords| -> bool {
        if src == start_pos {
            return false;
        }
        if unit_class.is_mek() {
            enemy_units
                .iter()
                .any(|&(pos, cls)| pos == src && cls != UnitClass::Infantry)
        } else {
            enemy_units.iter().any(|&(pos, _)| pos == src)
        }
    };
    let can_end_at = |c: Coords| {
        c == start_pos || stacking_allowed_with_enemies(unit_class, c, friendly_units, enemy_units)
    };

    // -----------------------------------------------------------------------
    // 1. Ground Movement (Walk/Cruise, Run/Flank, Backwards, Quad Lateral Shift)
    // -----------------------------------------------------------------------
    let mut best: HashMap<StateKey, (u8, u8, bool)> = HashMap::new();
    let mut heap = BinaryHeap::new();

    let start_key = StateKey {
        hex_idx: start_idx.0,
        facing: eff_start_facing.as_u8(),
        prone: start_prone && unit_class.is_mek(),
        run_prohibited: false,
        move_dir: 0,
    };
    best.insert(start_key, (0, 0, false));
    heap.push(Node {
        mp_used: 0,
        hexes_moved: 0,
        key: start_key,
        psr_risk: false,
        all_pavement: board
            .get(start_pos)
            .map(|h| h.pavement || h.road)
            .unwrap_or(false),
    });

    // Track 1-hex first-step amnesty moves (Meks/Vehicles/0-MP Infantry, MoveStep.java:2295-2305, 2736)
    let mut amnesty_moves: Vec<LegalMove> = Vec::new();

    while let Some(cur) = heap.pop() {
        if let Some(&(b_mp, _, _)) = best.get(&cur.key) {
            if cur.mp_used > b_mp {
                continue;
            }
        }
        let cur_pos = board.coords_of(crate::types::HexIdx(cur.key.hex_idx));

        // Option A: Stand up if prone (Biped & Quad Meks only; costs 2 MP, free facing change)
        if cur.key.prone {
            let next_rp = cur.key.run_prohibited;
            let limit = if next_rp { walk_mp } else { max_ground_mp };
            let stand_cost = if max_ground_mp == 1 && cur.mp_used == 0 {
                1
            } else {
                2
            };
            let new_mp = cur.mp_used.saturating_add(stand_cost);
            if new_mp <= limit {
                for nf in 0..6u8 {
                    let next_key = StateKey {
                        hex_idx: cur.key.hex_idx,
                        facing: nf,
                        prone: false,
                        run_prohibited: next_rp,
                        move_dir: cur.key.move_dir,
                    };
                    try_relax(
                        &mut best,
                        &mut heap,
                        next_key,
                        new_mp,
                        cur.hexes_moved,
                        true,
                        cur.all_pavement,
                    );
                }
            }
            for delta in [-1i8, 1i8] {
                let new_mp = cur.mp_used.saturating_add(1);
                if new_mp <= limit {
                    let nf = Facing::new(cur.key.facing).rotate(delta).as_u8();
                    let next_key = StateKey {
                        hex_idx: cur.key.hex_idx,
                        facing: nf,
                        prone: true,
                        run_prohibited: next_rp,
                        move_dir: cur.key.move_dir,
                    };
                    try_relax(
                        &mut best,
                        &mut heap,
                        next_key,
                        new_mp,
                        cur.hexes_moved,
                        cur.psr_risk,
                        cur.all_pavement,
                    );
                }
            }
            continue;
        }

        // Infantry: 0-MP facing change (moves freely in all 6 directions, always canonical facing 0)
        if is_infantry {
            if exit_blocked_by_enemy(cur_pos) {
                continue;
            }
            for dir in 0..6u8 {
                let nxt_pos = coords_translate(cur_pos, dir, 1);
                let Some(nxt_idx) = board.index_of(nxt_pos) else {
                    continue;
                };
                if entry_blocked_by_enemy(nxt_pos) {
                    continue;
                }
                if let Some((step_cost, step_psr)) =
                    ground_step_cost_for_mode(board, move_mode, cur_pos, nxt_pos, dir)
                {
                    let new_mp = cur.mp_used.saturating_add(step_cost);
                    if new_mp <= walk_mp {
                        let next_key = StateKey {
                            hex_idx: nxt_idx.0,
                            facing: 0,
                            prone: false,
                            run_prohibited: false,
                            move_dir: 1,
                        };
                        try_relax(
                            &mut best,
                            &mut heap,
                            next_key,
                            new_mp,
                            cur.hexes_moved.saturating_add(1),
                            cur.psr_risk || step_psr,
                            false,
                        );
                    } else if cur.mp_used == 0 && walk_mp == 0 && can_end_at(nxt_pos) {
                        // 0* minimal ground MP infantry (`MoveStep.java:2736`): 1 hex walk at 0 MP
                        amnesty_moves.push(LegalMove {
                            dest: nxt_pos,
                            final_facing: Facing::new(0),
                            mp_used: 0,
                            hexes_moved: 1,
                            mode: MoveMode::Walk,
                            tmm: target_movement_modifier(1, false),
                            ends_prone: false,
                            psr_risk: false,
                        });
                    }
                }
            }
            continue;
        }

        // Option B: Turn Left / Right (1 MP) for Meks & Vehicles
        {
            let next_rp = cur.key.run_prohibited;
            let limit = if next_rp { walk_mp } else { max_ground_mp };
            for delta in [-1i8, 1i8] {
                let new_mp = cur.mp_used.saturating_add(1);
                if new_mp <= limit {
                    let nf = Facing::new(cur.key.facing).rotate(delta).as_u8();
                    let next_key = StateKey {
                        hex_idx: cur.key.hex_idx,
                        facing: nf,
                        prone: false,
                        run_prohibited: next_rp,
                        move_dir: cur.key.move_dir,
                    };
                    try_relax(
                        &mut best,
                        &mut heap,
                        next_key,
                        new_mp,
                        cur.hexes_moved,
                        cur.psr_risk,
                        cur.all_pavement,
                    );
                }
            }
        }

        // Cannot leave an enemy hex entered on this turn (turning in place above IS allowed, TW p. 57)
        if exit_blocked_by_enemy(cur_pos) {
            continue;
        }

        // Option C: Step Forward (never mixed with Backward steps, matching MegaMek NextStepsAdjacencyMap)
        if cur.key.move_dir != 2 {
            let fwd_pos = coords_translate(cur_pos, cur.key.facing, 1);
            if let Some(fwd_idx) = board.index_of(fwd_pos) {
                if !entry_blocked_by_enemy(fwd_pos) {
                    if let Some((step_cost, step_psr)) =
                        ground_step_cost_for_mode(board, move_mode, cur_pos, fwd_pos, cur.key.facing)
                    {
                        let dest_hex = board.get(fwd_pos).unwrap();
                        let water_stops_run =
                            unit_class.is_mek() && dest_hex.water > 0;
                        let next_rp = cur.key.run_prohibited || water_stops_run;
                        let eff_limit = if next_rp { walk_mp } else { max_ground_mp };
                        let new_mp = cur.mp_used.saturating_add(step_cost);
                        let dest_pave = dest_hex.pavement || dest_hex.road;
                        let next_all_pave = cur.all_pavement && dest_pave;

                        if new_mp <= eff_limit {
                            let next_key = StateKey {
                                hex_idx: fwd_idx.0,
                                facing: cur.key.facing,
                                prone: false,
                                run_prohibited: next_rp,
                                move_dir: 1,
                            };
                            try_relax(
                                &mut best,
                                &mut heap,
                                next_key,
                                new_mp,
                                cur.hexes_moved.saturating_add(1),
                                cur.psr_risk || step_psr,
                                next_all_pave,
                            );
                        } else if cur.mp_used == 0
                            && !start_prone
                            && walk_mp >= 1
                            && !is_vehicle
                            && can_end_at(fwd_pos)
                        {
                            // BattleTech 1-hex minimum movement ("amnesty for the first step")
                            amnesty_moves.push(LegalMove {
                                dest: fwd_pos,
                                final_facing: Facing::new(cur.key.facing),
                                mp_used: step_cost,
                                hexes_moved: 1,
                                mode: MoveMode::Run,
                                tmm: target_movement_modifier(1, false),
                                ends_prone: false,
                                psr_risk: step_psr,
                            });
                        }
                    }
                }
            }
        }

        // Option D: Step Backward (Walk/Cruise only, identical elevation, pure backward pass)
        if include_backwards && cur.key.move_dir != 1 && cur.mp_used <= walk_mp {
            let back_dir = (cur.key.facing + 3) % 6;
            let back_pos = coords_translate(cur_pos, back_dir, 1);
            if let Some(back_idx) = board.index_of(back_pos) {
                if !entry_blocked_by_enemy(back_pos) {
                    if let (Some(se), Some(de)) = (
                        ground_elevation_at(board, move_mode, cur_pos),
                        ground_elevation_at(board, move_mode, back_pos),
                    ) {
                        if de == se {
                            if let Some((step_cost, step_psr)) =
                                ground_step_cost_for_mode(board, move_mode, cur_pos, back_pos, back_dir)
                            {
                                let new_mp = cur.mp_used.saturating_add(step_cost);
                                if new_mp <= walk_mp {
                                    let next_key = StateKey {
                                        hex_idx: back_idx.0,
                                        facing: cur.key.facing,
                                        prone: false,
                                        run_prohibited: true,
                                        move_dir: 2,
                                    };
                                    try_relax(
                                        &mut best,
                                        &mut heap,
                                        next_key,
                                        new_mp,
                                        cur.hexes_moved.saturating_add(1),
                                        cur.psr_risk || step_psr,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // Option E: Quad Lateral Shift (`LATERAL_LEFT/RIGHT` on fwd pass, `LATERAL_*_BACKWARDS` on back pass)
        if is_quad {
            if cur.key.move_dir != 2 {
                for delta in [-1i8, 1i8] {
                    let lat_dir = Facing::new(cur.key.facing).rotate(delta).as_u8();
                    let lat_pos = coords_translate(cur_pos, lat_dir, 1);
                    if let Some(lat_idx) = board.index_of(lat_pos) {
                        if !entry_blocked_by_enemy(lat_pos) {
                            if let Some((base_cost, step_psr)) =
                                ground_step_cost_for_mode(board, move_mode, cur_pos, lat_pos, lat_dir)
                            {
                                let step_cost = base_cost.saturating_add(1);
                                let dest_hex = board.get(lat_pos).unwrap();
                                let next_rp = cur.key.run_prohibited || dest_hex.water > 0;
                                let eff_limit = if next_rp { walk_mp } else { max_ground_mp };
                                let new_mp = cur.mp_used.saturating_add(step_cost);
                                if new_mp <= eff_limit {
                                    let next_key = StateKey {
                                        hex_idx: lat_idx.0,
                                        facing: cur.key.facing,
                                        prone: false,
                                        run_prohibited: next_rp,
                                        move_dir: 1,
                                    };
                                    try_relax(
                                        &mut best,
                                        &mut heap,
                                        next_key,
                                        new_mp,
                                        cur.hexes_moved.saturating_add(1),
                                        cur.psr_risk || step_psr,
                                        false,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if include_backwards && cur.key.move_dir != 1 && cur.mp_used <= walk_mp {
                for delta in [-2i8, 2i8] {
                    let lat_dir = Facing::new(cur.key.facing).rotate(delta).as_u8();
                    let lat_pos = coords_translate(cur_pos, lat_dir, 1);
                    if let Some(lat_idx) = board.index_of(lat_pos) {
                        if !entry_blocked_by_enemy(lat_pos) {
                            if let (Some(se), Some(de)) = (
                                ground_elevation_at(board, move_mode, cur_pos),
                                ground_elevation_at(board, move_mode, lat_pos),
                            ) {
                                if de == se {
                                    if let Some((base_cost, step_psr)) =
                                        ground_step_cost_for_mode(board, move_mode, cur_pos, lat_pos, lat_dir)
                                    {
                                        let step_cost = base_cost.saturating_add(1);
                                        let new_mp = cur.mp_used.saturating_add(step_cost);
                                        if new_mp <= walk_mp {
                                            let next_key = StateKey {
                                                hex_idx: lat_idx.0,
                                                facing: cur.key.facing,
                                                prone: false,
                                                run_prohibited: true,
                                                move_dir: 2,
                                            };
                                            try_relax(
                                                &mut best,
                                                &mut heap,
                                                next_key,
                                                new_mp,
                                                cur.hexes_moved.saturating_add(1),
                                                cur.psr_risk || step_psr,
                                                false,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Deduplicate across run_prohibited states, preferring lower mp_used (then higher hexes_moved)
    let mut merged_ground: HashMap<(u16, u8, bool), (u8, u8, bool)> = HashMap::new();
    for (&k, &val) in &best {
        let dest = board.coords_of(crate::types::HexIdx(k.hex_idx));
        if !can_end_at(dest) {
            continue;
        }
        let mk = (k.hex_idx, k.facing, k.prone);
        let replace = match merged_ground.get(&mk) {
            None => true,
            Some(&(old_mp, old_hexes, _)) => {
                val.0 < old_mp || (val.0 == old_mp && val.1 > old_hexes)
            }
        };
        if replace {
            merged_ground.insert(mk, val);
        }
    }

    for (&(hex_idx, facing, prone), &(mp_used, hexes_moved, psr_risk)) in &merged_ground {
        let dest = board.coords_of(crate::types::HexIdx(hex_idx));
        let mode = if mp_used == 0 && hexes_moved == 0 {
            MoveMode::None
        } else if mp_used <= walk_mp {
            MoveMode::Walk
        } else {
            MoveMode::Run
        };
        let tmm = target_movement_modifier(hexes_moved, false);
        results.push(LegalMove {
            dest,
            final_facing: Facing::new(facing),
            mp_used,
            hexes_moved,
            mode,
            tmm,
            ends_prone: prone,
            psr_risk,
        });
    }
    for am in amnesty_moves {
        if let Some(am_idx) = board.index_of(am.dest) {
            let mk = (am_idx.0, am.final_facing.as_u8(), false);
            if !merged_ground.contains_key(&mk) {
                results.push(am);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Jump Movement (Biped/Quad Meks & Jump Infantry)
    // -----------------------------------------------------------------------
    let start_hex = board.get(start_pos).unwrap();
    let start_water = start_hex.water;
    let eff_jump_mp = if is_infantry {
        jump_mp
    } else if start_prone || start_water >= 2 || !unit_class.is_mek() {
        0
    } else if start_water == 1 {
        torso_jump_mp.min(jump_mp)
    } else {
        jump_mp
    };
    if eff_jump_mp > 0 {
        let max_jump_alt = start_hex.floor() + eff_jump_mp as i32;
        let mut jump_dist: HashMap<u16, u8> = HashMap::new();
        let mut queue = std::collections::VecDeque::new();
        jump_dist.insert(start_idx.0, 0);
        queue.push_back((start_idx.0, 0u8));

        while let Some((cur_idx, dist)) = queue.pop_front() {
            if dist >= eff_jump_mp {
                continue;
            }
            let cur_pos = board.coords_of(crate::types::HexIdx(cur_idx));
            for dir in 0..6u8 {
                let nxt = coords_translate(cur_pos, dir, 1);
                let Some(nxt_idx) = board.index_of(nxt) else {
                    continue;
                };
                if jump_dist.contains_key(&nxt_idx.0) {
                    continue;
                }
                let Some(nh) = board.get(nxt) else {
                    continue;
                };
                if nh.floor() > max_jump_alt {
                    continue;
                }
                jump_dist.insert(nxt_idx.0, dist + 1);
                queue.push_back((nxt_idx.0, dist + 1));
            }
        }

        for (&hex_idx, &steps) in &jump_dist {
            if steps == 0 {
                continue;
            }
            let dest = board.coords_of(crate::types::HexIdx(hex_idx));
            if !can_end_at(dest) || is_hex_prohibited(board, move_mode, dest) {
                continue;
            }
            let Some(dh) = board.get(dest) else {
                continue;
            };
            let straight = coords_distance(start_pos, dest) as u8;
            let tmm = target_movement_modifier(straight, true);
            let psr = !is_infantry && (dh.water >= 1 || dh.woods >= 2);
            if is_infantry {
                results.push(LegalMove {
                    dest,
                    final_facing: Facing::new(0),
                    mp_used: steps,
                    hexes_moved: straight,
                    mode: MoveMode::Jump,
                    tmm,
                    ends_prone: false,
                    psr_risk: false,
                });
            } else {
                for f in 0..6u8 {
                    results.push(LegalMove {
                        dest,
                        final_facing: Facing::new(f),
                        mp_used: steps,
                        hexes_moved: straight,
                        mode: MoveMode::Jump,
                        tmm,
                        ends_prone: false,
                        psr_risk: psr,
                    });
                }
            }
        }
    }

    // Deterministic ordering
    results.sort_by_key(|m| {
        (
            m.mode as u8,
            m.dest.y,
            m.dest.x,
            m.final_facing.as_u8(),
            m.ends_prone,
            m.mp_used,
        )
    });
    results
}

/// Enumerate all legal deployment `(dest, facing)` options inside `START_W` (player 0, `x in 0..3`)
/// or `START_E` (player 1, `x in W-3..W`) for `Phase::Deployment`.
pub fn compute_deployment_options(
    board: &Board,
    unit_class: UnitClass,
    move_mode: GroundMoveMode,
    player: u8,
    deployed_friendlies: &[(Coords, UnitClass)],
    deployed_enemies: &[Coords],
) -> Vec<LegalMove> {
    let w = board.width as i16;
    let h = board.height as i16;
    let (x_start, x_end) = if player == 0 {
        (0i16, 3i16.min(w))
    } else {
        ((w - 3).max(0), w)
    };
    let is_infantry = unit_class == UnitClass::Infantry;
    let mut out = Vec::new();
    for y in 0..h {
        for x in x_start..x_end {
            let pos = Coords::new(x, y);
            if is_hex_prohibited(board, move_mode, pos) {
                continue;
            }
            if !stacking_allowed(unit_class, pos, deployed_friendlies, deployed_enemies) {
                continue;
            }
            if is_infantry {
                out.push(LegalMove {
                    dest: pos,
                    final_facing: Facing::new(0),
                    mp_used: 0,
                    hexes_moved: 0,
                    mode: MoveMode::None,
                    tmm: 0,
                    ends_prone: false,
                    psr_risk: false,
                });
            } else {
                for f in 0..6u8 {
                    out.push(LegalMove {
                        dest: pos,
                        final_facing: Facing::new(f),
                        mp_used: 0,
                        hexes_moved: 0,
                        mode: MoveMode::None,
                        tmm: 0,
                        ends_prone: false,
                        psr_risk: false,
                    });
                }
            }
        }
    }
    out
}

fn try_relax(
    best: &mut HashMap<StateKey, (u8, u8, bool)>,
    heap: &mut BinaryHeap<Node>,
    key: StateKey,
    mp_used: u8,
    hexes_moved: u8,
    psr_risk: bool,
    all_pavement: bool,
) {
    let improve = match best.get(&key) {
        None => true,
        Some(&(old_mp, old_hexes, _)) => {
            mp_used < old_mp || (mp_used == old_mp && hexes_moved > old_hexes)
        }
    };
    if improve {
        best.insert(key, (mp_used, hexes_moved, psr_risk));
        heap.push(Node {
            mp_used,
            hexes_moved,
            key,
            psr_risk,
            all_pavement,
        });
    }
}
