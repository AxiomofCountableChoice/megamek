//! Exact Classic BattleTech / MegaMek Line of Sight (`LosEffects.java`) for clean v1 boards.

use serde::{Deserialize, Serialize};

use crate::board::{coords_degree, coords_distance, intervening_hexes, Board};
use crate::types::Coords;

pub const COVER_NONE: u8 = 0;
pub const COVER_HORIZONTAL: u8 = 3; // MegaMek COVER_LOW_LEFT (1) | COVER_LOW_RIGHT (2)
pub const IMPOSSIBLE_MOD: i32 = i32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LosResult {
    pub can_see: bool,
    pub blocked: bool,
    pub light_woods: u8,
    pub heavy_woods: u8,
    pub ultra_woods: u8,
    pub target_cover: u8,
    pub attacker_cover: u8,
    pub los_mod_value: i32,
}

impl LosResult {
    #[inline]
    fn add(&mut self, other: &LosResult) {
        self.blocked |= other.blocked;
        self.light_woods = self.light_woods.saturating_add(other.light_woods);
        self.heavy_woods = self.heavy_woods.saturating_add(other.heavy_woods);
        self.ultra_woods = self.ultra_woods.saturating_add(other.ultra_woods);
        self.target_cover |= other.target_cover;
        self.attacker_cover |= other.attacker_cover;
    }

    #[inline]
    fn compute_mod_value(&self) -> i32 {
        if self.blocked || self.ultra_woods >= 1 {
            return IMPOSSIBLE_MOD;
        }
        let woods_pts = (self.light_woods as i32) + (self.heavy_woods as i32) * 2;
        if woods_pts >= 3 {
            return IMPOSSIBLE_MOD;
        }
        woods_pts + if self.target_cover != COVER_NONE { 1 } else { 0 }
    }

    #[inline]
    fn finalize(&mut self) {
        let woods_pts = (self.light_woods as i32)
            + (self.heavy_woods as i32) * 2
            + (self.ultra_woods as i32) * 3;
        self.can_see = !self.blocked && woods_pts < 3;
        self.los_mod_value = self.compute_mod_value();
    }
}

#[derive(Debug, Clone, Copy)]
struct AttackInfo {
    attack_pos: Coords,
    target_pos: Coords,
    attack_height: i32,
    target_height: i32,
    attack_abs_height: i32,
    target_abs_height: i32,
    under_water_combat: bool,
    min_water_depth: i32,
}

/// Compute exact MegaMek LOS between two Biped Mechs on `board`.
///
/// `attacker_elev` / `target_elev` follow MegaMek's `Entity.getElevation()` convention:
/// `0` on dry ground, `-hex.water` when standing in water.
pub fn calculate_los(
    board: &Board,
    attacker_pos: Coords,
    attacker_elev: i32,
    attacker_prone: bool,
    target_pos: Coords,
    target_elev: i32,
    target_prone: bool,
) -> LosResult {
    let (Some(att_hex), Some(tgt_hex)) = (board.get(attacker_pos), board.get(target_pos)) else {
        let mut r = LosResult {
            blocked: true,
            ..LosResult::default()
        };
        r.finalize();
        return r;
    };

    let attack_height = if attacker_prone { 0 } else { 1 };
    let target_height = if target_prone { 0 } else { 1 };
    let attack_abs_height = attack_height + attacker_elev + (att_hex.elev as i32);
    let target_abs_height = target_height + target_elev + (tgt_hex.elev as i32);

    let att_under_water = att_hex.water > 0 && attack_abs_height < (att_hex.elev as i32);
    let att_in_water = att_hex.water > 0 && attack_abs_height == (att_hex.elev as i32);
    let att_on_land = !(att_under_water || att_in_water);

    let tgt_under_water = tgt_hex.water > 0 && target_abs_height < (tgt_hex.elev as i32);
    let tgt_in_water = tgt_hex.water > 0 && target_abs_height == (tgt_hex.elev as i32);
    let tgt_on_land = !(tgt_under_water || tgt_in_water);

    if (att_on_land && tgt_under_water) || (att_under_water && tgt_on_land) {
        let mut r = LosResult {
            blocked: true,
            ..LosResult::default()
        };
        r.finalize();
        return r;
    }

    let min_water_depth = if att_on_land || tgt_on_land {
        0
    } else if att_in_water || tgt_in_water {
        1
    } else {
        (att_hex.water as i32).min(tgt_hex.water as i32)
    };

    let mut ai = AttackInfo {
        attack_pos: attacker_pos,
        target_pos,
        attack_height,
        target_height,
        attack_abs_height,
        target_abs_height,
        under_water_combat: att_under_water || tgt_under_water,
        min_water_depth,
    };

    let deg = coords_degree(attacker_pos, target_pos);
    let mut final_los = if deg % 60 == 30 {
        los_divided(board, &mut ai)
    } else {
        los_straight(board, &mut ai)
    };

    final_los.finalize();
    final_los
}

fn los_straight(board: &Board, ai: &mut AttackInfo) -> LosResult {
    let line = intervening_hexes(ai.attack_pos, ai.target_pos, false);
    let mut los = LosResult::default();
    for c in line {
        let step = los_for_coords(board, ai, c);
        los.add(&step);
    }
    if ai.min_water_depth < 1 && ai.under_water_combat {
        los.blocked = true;
    }
    los
}

fn los_divided(board: &Board, ai: &mut AttackInfo) -> LosResult {
    let line = intervening_hexes(ai.attack_pos, ai.target_pos, true);
    let mut los = LosResult::default();

    // Non-divided hexes: indices 3, 6, 9, ... < len - 2
    if line.len() > 2 {
        let mut i = 3;
        while i < line.len() - 2 {
            let step = los_for_coords(board, ai, line[i]);
            los.add(&step);
            i += 3;
        }
    }

    if ai.min_water_depth < 1 && ai.under_water_combat {
        los.blocked = true;
    }
    if los.compute_mod_value() == IMPOSSIBLE_MOD || line.len() < 2 {
        return los;
    }

    let mut total_left = LosResult::default();
    let mut total_right = LosResult::default();
    let mut i = 1;
    while i + 1 < line.len() - 1 {
        let left = los_for_coords(board, ai, line[i]);
        let right = los_for_coords(board, ai, line[i + 1]);
        total_left.add(&left);
        total_right.add(&right);
        i += 3;
    }

    let l_val = total_left.compute_mod_value();
    let r_val = total_right.compute_mod_value();
    if l_val > r_val || (l_val == r_val && total_left.attacker_cover != COVER_NONE) {
        los.add(&total_left);
    } else {
        los.add(&total_right);
    }
    los
}

fn los_for_coords(board: &Board, ai: &mut AttackInfo, c: Coords) -> LosResult {
    let mut los = LosResult::default();
    let Some(hex) = board.get(c) else {
        return los;
    };
    if c == ai.attack_pos || c == ai.target_pos {
        return los;
    }

    let hex_el = if ai.under_water_combat {
        hex.floor()
    } else {
        hex.elev as i32
    };

    if hex.water == 0 {
        ai.min_water_depth = 0;
    } else if ai.min_water_depth == -1 || (hex.water as i32) < ai.min_water_depth {
        ai.min_water_depth = hex.water as i32;
    }

    let max_unit_height = ai.attack_abs_height.max(ai.target_abs_height);
    let attacker_adj = coords_distance(ai.attack_pos, c) == 1;
    let target_adj = coords_distance(ai.target_pos, c) == 1;

    // Hill / elevation blocking (Standard TW LOS)
    let affects_hill = (hex_el > max_unit_height)
        || (hex_el > ai.attack_abs_height && attacker_adj)
        || (hex_el > ai.target_abs_height && target_adj);
    if affects_hill {
        los.blocked = true;
    }

    // Dry hex rising above underwater LOS
    if ai.under_water_combat
        && hex.water == 0
        && (hex_el > ai.attack_abs_height || hex_el > ai.target_abs_height)
    {
        los.blocked = true;
    }

    // Intervening woods (only when not underwater)
    if !ai.under_water_combat && hex.woods > 0 {
        let foliage_elev = if hex.foliage_elev == 1 { 1 } else { 2 };
        if foliage_elev == 1 {
            let terrain_el = hex_el + 1;
            let affects = (terrain_el > max_unit_height)
                || (terrain_el > ai.attack_abs_height && attacker_adj)
                || (terrain_el > ai.target_abs_height && target_adj);
            if affects {
                match hex.woods {
                    1 => los.light_woods += 1,
                    2 => los.heavy_woods += 1,
                    _ => los.ultra_woods += 1,
                }
            }
        } else {
            let terrain_el = hex_el + 2;
            let affects = (terrain_el > max_unit_height)
                || (terrain_el > ai.attack_abs_height && attacker_adj)
                || (terrain_el > ai.target_abs_height && target_adj);
            if affects {
                match hex.woods {
                    1 => los.light_woods += 1,
                    2 => los.heavy_woods += 1,
                    _ => {}
                }
            }
            if hex.woods >= 3 {
                let terrain_el_3 = hex_el + 3;
                let affects_3 = (terrain_el_3 > max_unit_height)
                    || (terrain_el_3 > ai.attack_abs_height && attacker_adj)
                    || (terrain_el_3 > ai.target_abs_height && target_adj);
                if affects_3 {
                    los.ultra_woods += 1;
                }
            }
        }
    }

    // Target partial cover (adjacent level-1 ridge / hill)
    if target_adj
        && (hex_el == ai.target_abs_height)
        && (ai.attack_abs_height <= ai.target_abs_height)
        && (ai.target_height > 0)
    {
        los.target_cover |= COVER_HORIZONTAL;
    }

    // Attacker partial cover
    if attacker_adj
        && (hex_el == ai.attack_abs_height)
        && (ai.attack_abs_height >= ai.target_abs_height)
        && (ai.attack_height > 0)
    {
        los.attacker_cover |= COVER_HORIZONTAL;
    }

    los
}
