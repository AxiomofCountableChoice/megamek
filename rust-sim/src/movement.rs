//! Exact Classic BattleTech / MegaMek Biped Mech Walk, Run & Jump Dijkstra Pathfinder
//! matching MegaMek's `ShortestPathFinder` + `MoveStep` rules on clean v1 boards.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use serde::{Deserialize, Serialize};

use crate::board::{coords_distance, coords_translate, Board};
use crate::types::{target_movement_modifier, Coords, Facing, MoveMode};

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
        // Min-heap by mp_used, tie-break by fewer turns / higher hexes_moved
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

/// Compute ground step MP cost for a standing Biped Mech moving from `src` to adjacent `dest` in `dir`.
/// Returns `None` if illegal (e.g., off-board, >2 elevation change).
pub fn ground_step_cost(board: &Board, src: Coords, dest: Coords, dir: u8) -> Option<(u8, bool)> {
    let src_hex = board.get(src)?;
    let dest_hex = board.get(dest)?;

    let src_el = src_hex.floor();
    let dest_el = dest_hex.floor();
    let delta_el = (dest_el - src_el).abs();
    if delta_el > 2 {
        return None;
    }

    // Moving along a connected road or onto pavement ignores underlying woods/rough
    let bit_fwd = 1u8 << (dir % 6);
    let bit_back = 1u8 << ((dir + 3) % 6);
    let along_road = src_hex.road
        && dest_hex.road
        && ((src_hex.road_exits & bit_fwd) != 0 || (dest_hex.road_exits & bit_back) != 0);
    let is_pavement = along_road || (dest_hex.pavement && !dest_hex.rough && dest_hex.woods == 0 && dest_hex.water == 0);

    let mut mp: i32 = 1;
    if !along_road {
        if dest_hex.woods == 1 {
            mp += 1;
        } else if dest_hex.woods >= 2 {
            mp += 2;
        }
        if dest_hex.rough {
            mp += 1;
        }
        if dest_hex.water == 1 {
            mp += 1;
        } else if dest_hex.water >= 2 {
            mp += 3;
        }
    }
    mp += delta_el;

    let psr_water = dest_hex.water >= 1;
    Some((mp as u8, psr_water || (is_pavement && false)))
}

/// Compute all legal final `(dest, facing, mode)` moves for a Biped Mech on `board`,
/// matching MegaMek's `ShortestPathFinder` (ground forward + optional backward + jump).
///
/// `torso_jump_mp`: number of operable Jump Jets mounted in non-leg locations (CT/RT/LT),
/// used when starting in depth-1 water (`Mek.java:1103`).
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
    let Some(start_idx) = board.index_of(start_pos) else {
        return Vec::new();
    };
    let max_ground_mp = walk_mp.max(run_mp);
    let mut results: Vec<LegalMove> = Vec::new();

    // Helper closures for occupancy checks
    let is_enemy = |c: Coords| enemy_positions.contains(&c);
    let is_occupied = |c: Coords| c != start_pos && (enemy_positions.contains(&c) || friendly_positions.contains(&c));

    // -----------------------------------------------------------------------
    // 1. Ground Movement (Walk / Run) via Dijkstra over (hex_idx, facing, prone, run_prohibited)
    // -----------------------------------------------------------------------
    let mut best: HashMap<StateKey, (u8, u8, bool)> = HashMap::new(); // -> (mp_used, hexes_moved, psr)
    let mut heap = BinaryHeap::new();

    let start_key = StateKey {
        hex_idx: start_idx.0,
        facing: start_facing.as_u8(),
        prone: start_prone,
        run_prohibited: false,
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

    // Also track 1-hex first-step amnesty move (MoveStep.java:2295-2305) which is terminal and MOVE_RUN
    let mut amnesty_move: Option<LegalMove> = None;

    while let Some(cur) = heap.pop() {
        let cur_best = best.get(&cur.key);
        if let Some(&(b_mp, _, _)) = cur_best {
            if cur.mp_used > b_mp {
                continue;
            }
        }
        let cur_pos = board.coords_of(crate::types::HexIdx(cur.key.hex_idx));

        // Option A: Stand up if prone (costs 2 MP, includes FREE facing change to ANY direction per TW p.51 / MoveStep.java:2191)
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
                // Standing up allows choosing ANY facing for 0 additional MP
                for nf in 0..6u8 {
                    let next_key = StateKey {
                        hex_idx: cur.key.hex_idx,
                        facing: nf,
                        prone: false,
                        run_prohibited: next_rp,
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
            // Or stay prone and turn in place (1 MP per hexside)
            for delta in [-1i8, 1i8] {
                let new_mp = cur.mp_used.saturating_add(1);
                if new_mp <= limit {
                    let nf = Facing::new(cur.key.facing).rotate(delta).as_u8();
                    let next_key = StateKey {
                        hex_idx: cur.key.hex_idx,
                        facing: nf,
                        prone: true,
                        run_prohibited: next_rp,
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

        // Option B: Turn Left / Right (1 MP). Note: turning in place in water does NOT prohibit running out onto land.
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
                    };
                    try_relax(&mut best, &mut heap, next_key, new_mp, cur.hexes_moved, cur.psr_risk, cur.all_pavement);
                }
            }
        }

        // Option C: Step Forward
        let fwd_pos = coords_translate(cur_pos, cur.key.facing, 1);
        if let Some(fwd_idx) = board.index_of(fwd_pos) {
            if !is_enemy(fwd_pos) {
                if let Some((step_cost, step_psr)) = ground_step_cost(board, cur_pos, fwd_pos, cur.key.facing) {
                    let dest_hex = board.get(fwd_pos).unwrap();
                    let next_rp = cur.key.run_prohibited || dest_hex.water > 0;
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
                    } else if cur.mp_used == 0 && !start_prone && walk_mp >= 1 {
                        // BattleTech 1-hex minimum movement ("amnesty for the first step", MoveStep.java:2295-2305):
                        // Legal as a single terminal MOVE_RUN step with actual step_cost (cannot be extended further).
                        if !is_occupied(fwd_pos) {
                            amnesty_move = Some(LegalMove {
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

        // Option D: Optional Step Backward (walk only, same floor elevation under standard TW rules, MoveStep.java:3316-3327)
        if include_backwards && cur.mp_used <= walk_mp {
            let back_dir = (cur.key.facing + 3) % 6;
            let back_pos = coords_translate(cur_pos, back_dir, 1);
            if let Some(back_idx) = board.index_of(back_pos) {
                if !is_enemy(back_pos) {
                    if let (Some(sh), Some(dh)) = (board.get(cur_pos), board.get(back_pos)) {
                        if dh.floor() == sh.floor() {
                            if let Some((step_cost, step_psr)) = ground_step_cost(board, cur_pos, back_pos, back_dir) {
                                let new_mp = cur.mp_used.saturating_add(step_cost);
                                if new_mp <= walk_mp {
                                    let next_key = StateKey {
                                        hex_idx: back_idx.0,
                                        facing: cur.key.facing,
                                        prone: false,
                                        run_prohibited: true,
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

    // Deduplicate across run_prohibited states, preferring lower mp_used (then higher hexes_moved)
    let mut merged_ground: HashMap<(u16, u8, bool), (u8, u8, bool)> = HashMap::new();
    for (&k, &val) in &best {
        let dest = board.coords_of(crate::types::HexIdx(k.hex_idx));
        if is_occupied(dest) {
            continue;
        }
        let mk = (k.hex_idx, k.facing, k.prone);
        let replace = match merged_ground.get(&mk) {
            None => true,
            Some(&(old_mp, old_hexes, _)) => val.0 < old_mp || (val.0 == old_mp && val.1 > old_hexes),
        };
        if replace {
            merged_ground.insert(mk, val);
        }
    }

    for (&(hex_idx, facing, prone), &(mp_used, hexes_moved, psr_risk)) in &merged_ground {
        let dest = board.coords_of(crate::types::HexIdx(hex_idx));
        let mode = if mp_used == 0 {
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
    if let Some(am) = amnesty_move {
        if let Some(am_idx) = board.index_of(am.dest) {
            let mk = (am_idx.0, am.final_facing.as_u8(), false);
            if !merged_ground.contains_key(&mk) {
                results.push(am);
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Jump Movement (submerged jump jet rules matching Mek.java:1099-1106,
    //    and elevation clearance BFS matching MoveStep.java:3450-3457)
    // -----------------------------------------------------------------------
    let start_hex = board.get(start_pos).unwrap();
    let start_water = start_hex.water;
    let eff_jump_mp = if start_prone || start_water >= 2 {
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
                // MoveStep.java:3450-3457: cannot jump over/onto terrain higher than start_floor + eff_jump_mp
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
            if is_occupied(dest) {
                continue;
            }
            let Some(dh) = board.get(dest) else {
                continue;
            };
            // In MegaMek ShortestPathFinder, jump mp_used = BFS steps along legal jump path
            // and hexes_moved = straight-line distance? Let's match exact steps (= dist unless detouring around high cliff).
            let straight = coords_distance(start_pos, dest) as u8;
            let tmm = target_movement_modifier(straight, true);
            let psr = dh.water >= 1 || dh.woods >= 2;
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
