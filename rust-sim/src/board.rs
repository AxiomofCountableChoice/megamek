//! MegaMek `.board` parser and exact hex geometry (`Coords`, `IdealHex`, `intervening_hexes`,
//! firing arcs, and hit side calculation) matching MegaMek's `Coords.java`, `IdealHex.java`, and
//! `FacingArc.java`.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::types::{Coords, Facing, HexIdx, HitSide};

pub const HEX_SIDE_RAD: f64 = std::f64::consts::PI / 3.0;
const X_CONST: f64 = 0.577_350_269_189_625_7; // tan(pi / 6.0)

/// Clean v1 terrain representation of a single hex.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Hex {
    pub elev: i8,
    pub woods: u8,         // 0=none, 1=light, 2=heavy, 3=ultra
    pub foliage_elev: u8,  // 0 if no woods, else 1 or 2 (default 2)
    pub water: u8,         // 0=none, 1..4=depth
    pub rough: bool,
    pub pavement: bool,
    pub road: bool,
    pub road_exits: u8,    // 6-bit direction exit bitmask from .board file
    pub has_unsupported_terrain: bool,
}

impl Hex {
    #[inline]
    pub const fn floor(&self) -> i32 {
        self.elev as i32 - self.water as i32
    }

    #[inline]
    pub const fn surface(&self) -> i32 {
        self.elev as i32
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Board {
    pub width: u16,
    pub height: u16,
    pub hexes: Vec<Hex>,
    pub is_clean_v1: bool,
    pub mean_elev: f32,
}

impl Board {
    /// Construct a flat clear board of size `width x height`.
    pub fn new_clear(width: u16, height: u16) -> Self {
        let len = (width as usize) * (height as usize);
        Self {
            width,
            height,
            hexes: vec![Hex::default(); len],
            is_clean_v1: true,
            mean_elev: 0.0,
        }
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let content = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed to read board {:?}: {}", path.as_ref(), e))?;
        Self::parse_str(&content)
    }

    /// Parse MegaMek `.board` format.
    pub fn parse_str(content: &str) -> Result<Self, String> {
        let mut width: u16 = 0;
        let mut height: u16 = 0;
        let mut hexes: Vec<Hex> = Vec::new();
        let mut is_clean_v1 = true;

        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("size ") {
                let mut parts = rest.split_whitespace();
                width = parts
                    .next()
                    .ok_or("Missing board width")?
                    .parse::<u16>()
                    .map_err(|e| format!("Invalid board width: {}", e))?;
                height = parts
                    .next()
                    .ok_or("Missing board height")?
                    .parse::<u16>()
                    .map_err(|e| format!("Invalid board height: {}", e))?;
                hexes = vec![Hex::default(); (width as usize) * (height as usize)];
                continue;
            }
            if let Some(rest) = line.strip_prefix("hex ") {
                if hexes.is_empty() {
                    return Err("Found 'hex' line before 'size' header".to_string());
                }
                // Format: hex XXYY elev "terrains" "theme"
                let mut parts = rest.splitn(3, ' ');
                let coord_str = parts.next().ok_or("Missing hex coord")?;
                let elev_str = parts.next().ok_or("Missing hex elev")?;
                let tail = parts.next().unwrap_or("");

                if coord_str.len() < 4 {
                    continue;
                }
                let mid = coord_str.len() / 2;
                let x_1based: u16 = coord_str[..mid]
                    .parse()
                    .map_err(|e| format!("Bad hex x '{}': {}", coord_str, e))?;
                let y_1based: u16 = coord_str[mid..]
                    .parse()
                    .map_err(|e| format!("Bad hex y '{}': {}", coord_str, e))?;
                if x_1based == 0 || y_1based == 0 {
                    continue;
                }
                let x = x_1based - 1;
                let y = y_1based - 1;
                if x >= width || y >= height {
                    continue;
                }

                let elev: i8 = elev_str
                    .parse()
                    .map_err(|e| format!("Bad elev '{}': {}", elev_str, e))?;

                // Extract first quoted string (terrain definitions)
                let terrain_str = extract_first_quoted(tail).unwrap_or("");
                let mut hex = Hex {
                    elev,
                    ..Hex::default()
                };

                for token in terrain_str.split(';') {
                    let tok = token.trim();
                    if tok.is_empty() {
                        continue;
                    }
                    let mut kv = tok.split(':');
                    let name = kv.next().unwrap_or("").trim().to_ascii_lowercase();
                    let lvl_str = kv.next().unwrap_or("1").trim();
                    let lvl: i32 = lvl_str.parse().unwrap_or(1);
                    let exits_str = kv.next().unwrap_or("").trim();

                    match name.as_str() {
                        "woods" => {
                            hex.woods = lvl.clamp(0, 3) as u8;
                            if hex.woods > 0 && hex.foliage_elev == 0 {
                                hex.foliage_elev = 2;
                            }
                        }
                        "foliage_elev" => {
                            hex.foliage_elev = lvl.clamp(1, 3) as u8;
                        }
                        "water" => {
                            hex.water = lvl.clamp(0, 10) as u8;
                        }
                        "rough" => {
                            if lvl > 0 {
                                hex.rough = true;
                            }
                        }
                        "pavement" => {
                            if lvl > 0 {
                                hex.pavement = true;
                            }
                        }
                        "road" => {
                            if lvl > 0 {
                                hex.road = true;
                                if let Ok(ex) = exits_str.parse::<u8>() {
                                    hex.road_exits = ex;
                                }
                            }
                        }
                        // Cosmetic / automatic MegaMek terrains with zero v1 gameplay effect
                        "fluff"
                        | "bldg_fluff"
                        | "road_fluff"
                        | "ground_fluff"
                        | "water_fluff"
                        | "arms"
                        | "legs"
                        | "incline_top"
                        | "incline_bottom"
                        | "incline_high_top"
                        | "incline_high_bottom"
                        | "deployment_zone"
                        | "metal_deposit"
                        | "" => {}
                        _ => {
                            hex.has_unsupported_terrain = true;
                            is_clean_v1 = false;
                        }
                    }
                }

                let idx = (y as usize) * (width as usize) + (x as usize);
                hexes[idx] = hex;
            }
        }

        if width == 0 || height == 0 {
            return Err("Missing 'size W H' header in board file".to_string());
        }

        let elev_sum: f64 = hexes.iter().map(|h| h.elev as f64).sum();
        let mean_elev = (elev_sum / (hexes.len().max(1) as f64)) as f32;

        Ok(Self {
            width,
            height,
            hexes,
            is_clean_v1,
            mean_elev,
        })
    }

    #[inline]
    pub fn contains(&self, c: Coords) -> bool {
        c.x >= 0 && c.y >= 0 && (c.x as u16) < self.width && (c.y as u16) < self.height
    }

    #[inline]
    pub fn index_of(&self, c: Coords) -> Option<HexIdx> {
        if self.contains(c) {
            Some(HexIdx((c.y as u16) * self.width + (c.x as u16)))
        } else {
            None
        }
    }

    #[inline]
    pub fn coords_of(&self, idx: HexIdx) -> Coords {
        let x = (idx.0 % self.width) as i16;
        let y = (idx.0 / self.width) as i16;
        Coords::new(x, y)
    }

    #[inline]
    pub fn get(&self, c: Coords) -> Option<&Hex> {
        self.index_of(c).map(|idx| &self.hexes[idx.0 as usize])
    }

    #[inline]
    pub fn get_mut(&mut self, c: Coords) -> Option<&mut Hex> {
        self.index_of(c).map(|idx| &mut self.hexes[idx.0 as usize])
    }

    /// Exact 180-degree rotation `R_180` (`(x, y) -> (W - 1 - x, H - 1 - y)`).
    /// For any even-width board (`width % 2 == 0`), `x -> W - 1 - x` flips column parity
    /// simultaneously with North/South inversion, forming an exact odd-q hex-lattice automorphism.
    pub fn rotated_180(&self) -> Self {
        assert!(
            self.width % 2 == 0,
            "Board::rotated_180() requires even board width (got {}) to preserve odd-q hex adjacency",
            self.width
        );
        let w = self.width as usize;
        let h = self.height as usize;
        let mut hexes = vec![Hex::default(); w * h];
        for y in 0..h {
            for x in 0..w {
                let mut hx = self.hexes[y * w + x];
                if hx.road_exits != 0 {
                    hx.road_exits = ((hx.road_exits & 0x07) << 3) | ((hx.road_exits & 0x38) >> 3);
                }
                let nx = w - 1 - x;
                let ny = h - 1 - y;
                hexes[ny * w + nx] = hx;
            }
        }
        Self {
            width: self.width,
            height: self.height,
            hexes,
            is_clean_v1: self.is_clean_v1,
            mean_elev: self.mean_elev,
        }
    }

    /// Horizontally stitch two map sheets (`west` on columns `0..west.width`, `east` on columns
    /// `west.width..(west.width + east.width)`), matching MegaMek's `BoardUtilities.combine`.
    /// Requires `west.height == east.height` and even `west.width` so odd-q hex column parity
    /// on the east sheet is preserved bit-for-bit.
    pub fn stitch_horizontal(
        west: &Board,
        east: &Board,
        rot_west: bool,
        rot_east: bool,
    ) -> Result<Self, String> {
        if west.height != east.height {
            return Err(format!(
                "Board::stitch_horizontal requires equal heights (got {} vs {})",
                west.height, east.height
            ));
        }
        if west.width == 0 || east.width == 0 || west.width % 2 != 0 {
            return Err(format!(
                "Board::stitch_horizontal requires positive even west.width (got {}, east={})",
                west.width, east.width
            ));
        }
        let w_src = if rot_west { west.rotated_180() } else { west.clone() };
        let e_src = if rot_east { east.rotated_180() } else { east.clone() };

        let ww = w_src.width as usize;
        let ew = e_src.width as usize;
        let h = w_src.height as usize;
        let tot_w = ww + ew;
        let mut hexes = vec![Hex::default(); tot_w * h];
        let mut elev_sum = 0.0f64;

        for y in 0..h {
            for x in 0..ww {
                let hx = w_src.hexes[y * ww + x];
                elev_sum += hx.elev as f64;
                hexes[y * tot_w + x] = hx;
            }
            for x in 0..ew {
                let hx = e_src.hexes[y * ew + x];
                elev_sum += hx.elev as f64;
                hexes[y * tot_w + ww + x] = hx;
            }
        }

        let mean_elev = (elev_sum / (hexes.len().max(1) as f64)) as f32;
        Ok(Self {
            width: tot_w as u16,
            height: w_src.height,
            hexes,
            is_clean_v1: w_src.is_clean_v1 && e_src.is_clean_v1,
            mean_elev,
        })
    }
}

fn extract_first_quoted(s: &str) -> Option<&str> {
    let start = s.find('"')?;
    let rest = &s[start + 1..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

// ---------------------------------------------------------------------------
// Exact MegaMek Coords & IdealHex Geometry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct IdealHex {
    pub x: [f64; 6],
    pub y: [f64; 6],
    pub cx: f64,
    pub cy: f64,
}

impl IdealHex {
    #[inline]
    pub fn new(c: Coords) -> Self {
        let ox = (c.x as f64) * X_CONST * 3.0;
        let odd = if (c.x & 1) != 0 { 1.0 } else { 0.0 };
        let oy = (c.y as f64) * 2.0 + odd;
        let cx = ox + (X_CONST * 2.0);
        let cy = oy + 1.0;

        let x0 = ox + X_CONST;
        let x1 = ox + (X_CONST * 3.0);
        let x2 = ox + (X_CONST * 4.0);

        Self {
            x: [x0, x1, x2, x1, x0, ox],
            y: [oy, oy, cy, oy + 2.0, oy + 2.0, cy],
            cx,
            cy,
        }
    }

    #[inline]
    pub fn turns(x0: f64, y0: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> i8 {
        let cross = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if cross > 0.000_001 {
            1 // LEFT
        } else if cross < -0.000_001 {
            -1 // RIGHT
        } else {
            0 // STRAIGHT
        }
    }

    #[inline]
    pub fn is_intersected_by(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> bool {
        let side1 = Self::turns(x0, y0, x1, y1, self.x[0], self.y[0]);
        if side1 == 0 {
            return true;
        }
        for i in 1..6 {
            let j = Self::turns(x0, y0, x1, y1, self.x[i], self.y[i]);
            if j == 0 || j != side1 {
                return true;
            }
        }
        false
    }
}

/// Exact MegaMek `Coords.translated(dir, distance)`.
#[inline]
pub const fn coords_translate(c: Coords, dir: u8, distance: i16) -> Coords {
    let d = dir % 6;
    let nx = match d {
        1 | 2 => c.x + distance,
        4 | 5 => c.x - distance,
        _ => c.x,
    };
    let odd = (c.x & 1) as i16;
    let ny = match d {
        0 => c.y - distance,
        1 | 5 => c.y - ((distance + 1 - odd).div_euclid(2)),
        2 | 4 => c.y + ((distance + odd).div_euclid(2)),
        _ => c.y + distance,
    };
    Coords::new(nx, ny)
}

/// Exact MegaMek `Coords.distance(distX, distY)`.
#[inline]
pub const fn coords_distance(a: Coords, b: Coords) -> u16 {
    let xd = (a.x as i32 - b.x as i32).abs();
    let a_odd = (a.x & 1) != 0;
    let b_odd = (b.x & 1) != 0;
    let yo = (xd / 2) + if !a_odd && b_odd { 1 } else { 0 };
    let y_min = (a.y as i32) - yo;
    let y_max = y_min + xd;
    let by = b.y as i32;
    let ym = if by < y_min {
        y_min - by
    } else if by > y_max {
        by - y_max
    } else {
        0
    };
    (xd + ym) as u16
}

/// Exact MegaMek `Coords.radian(d)`.
#[inline]
pub fn coords_radian(src_c: Coords, dst_c: Coords) -> f64 {
    let src = IdealHex::new(src_c);
    let dst = IdealHex::new(dst_c);
    if src.cy == dst.cy {
        return if src.cx < dst.cx {
            std::f64::consts::FRAC_PI_2
        } else {
            std::f64::consts::PI * 1.5
        };
    }
    let mut r = ((dst.cx - src.cx) / (src.cy - dst.cy)).atan();
    if src.cy < dst.cy {
        r = (r + std::f64::consts::PI) % (std::f64::consts::PI * 2.0);
    }
    if r < 0.0 {
        r += std::f64::consts::PI * 2.0;
    }
    r
}

/// Exact MegaMek `Coords.degree(d)` (Java `Math.round(double)` rounds half toward +infinity).
#[inline]
pub fn coords_degree(src: Coords, dst: Coords) -> i32 {
    if src == dst {
        return 0;
    }
    let deg = (180.0 / std::f64::consts::PI) * coords_radian(src, dst);
    (deg + 0.5).floor() as i32
}

/// Exact MegaMek `Coords.direction(d)`.
#[inline]
pub fn coords_direction(src: Coords, dst: Coords) -> u8 {
    if src == dst {
        return 0;
    }
    let raw = ((coords_radian(src, dst) / HEX_SIDE_RAD) + 0.5).floor() as i32;
    raw.rem_euclid(6) as u8
}

/// Exact MegaMek `Coords.intervening(src, dest, split)`.
pub fn intervening_hexes(src: Coords, dest: Coords, split: bool) -> Vec<Coords> {
    if src == dest {
        return vec![src];
    }
    let i_src = IdealHex::new(src);
    let i_dest = IdealHex::new(dest);

    let center_dir = if split {
        // Exact MegaMek Coords.java line 594
        (((coords_radian(src, dest) + 0.0001 / HEX_SIDE_RAD) + 0.5).floor() as i32).rem_euclid(6)
            as u8
    } else {
        coords_direction(src, dest)
    };

    let directions = [
        (center_dir + 1) % 6, // side 1
        (center_dir + 5) % 6, // side 2
        center_dir,           // center last
    ];

    let dist = coords_distance(src, dest) as usize;
    let mut hexes = Vec::with_capacity(dist * 2 + 2);
    let mut current = src;
    hexes.push(current);

    let max_steps = dist * 3 + 8;
    for _ in 0..max_steps {
        if current == dest {
            break;
        }
        let mut next = None;
        for &dir in &directions {
            let testing = coords_translate(current, dir, 1);
            if IdealHex::new(testing).is_intersected_by(i_src.cx, i_src.cy, i_dest.cx, i_dest.cy) {
                next = Some(testing);
                break;
            }
        }
        match next {
            Some(c) if c != current => {
                current = c;
                hexes.push(current);
            }
            _ => {
                // Safety fallback: step directly toward dest
                let fallback = coords_translate(current, coords_direction(current, dest), 1);
                current = fallback;
                hexes.push(current);
            }
        }
    }
    hexes
}

// ---------------------------------------------------------------------------
// Exact MegaMek Firing Arcs & Hit Side Determination
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FiringArc {
    Arc360,
    Forward,
    LeftArm,
    RightArm,
    Rear,
    LeftSide,
    RightSide,
}

/// Relative angle in `[0, 360)` matching MegaMek `UnitPosition.relativeDotProduct` / `ComputeArc`.
#[inline]
pub fn relative_angle(src: Coords, facing: Facing, dst: Coords) -> i32 {
    if src == dst {
        return 0;
    }
    let mut fa = coords_degree(src, dst) - (facing.as_u8() as i32 * 60);
    if fa < 0 {
        fa += 360;
    }
    fa % 360
}

/// Exact MegaMek `FacingArc.isInsideArc`.
#[inline]
pub fn is_angle_in_arc(fa: i32, arc: FiringArc) -> bool {
    match arc {
        FiringArc::Arc360 => true,
        FiringArc::Forward => fa >= 300 || fa <= 60,
        FiringArc::LeftArm => fa >= 240 || fa <= 60,
        FiringArc::RightArm => fa >= 300 || fa <= 120,
        FiringArc::Rear => fa > 120 && fa < 240,
        FiringArc::LeftSide => fa >= 240 && fa < 300,
        FiringArc::RightSide => fa > 60 && fa <= 120,
    }
}

#[inline]
pub fn is_in_arc(src: Coords, facing: Facing, dst: Coords, arc: FiringArc) -> bool {
    if src == dst {
        return true;
    }
    is_angle_in_arc(relative_angle(src, facing, dst), arc)
}

/// Exact MegaMek `Entity.sideTable` angle mapping for Biped Meks (`Entity.java:12376-12390`).
/// Note: `left_better` is used only on exact 30-degree boundary hexes (`fa == 90, 150, 210, 270`).
#[inline]
pub fn hit_side_from_angle(fa: i32, left_better: i32) -> HitSide {
    if fa == 90 && left_better == 1 {
        HitSide::Right
    } else if (fa == 150 && left_better == 1) || (left_better == 0 && fa == 210) {
        HitSide::Rear
    } else if left_better == 0 && fa == 270 {
        HitSide::Left
    } else if fa > 90 && fa <= 150 {
        HitSide::Right
    } else if fa > 150 && fa < 210 {
        HitSide::Rear
    } else if fa >= 210 && fa < 270 {
        HitSide::Left
    } else {
        HitSide::Front
    }
}

#[inline]
pub fn hit_side(target_pos: Coords, target_facing: Facing, attacker_pos: Coords) -> HitSide {
    if attacker_pos == target_pos {
        return HitSide::Front;
    }
    let fa = (coords_degree(target_pos, attacker_pos) + ((6 - target_facing.as_u8() as i32) * 60))
        % 360;
    hit_side_from_angle(fa, 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rotated_180_is_exact_odd_q_automorphism() {
        let mut b = Board::new_clear(16, 17);
        b.get_mut(Coords::new(3, 5)).unwrap().woods = 2;
        b.get_mut(Coords::new(4, 5)).unwrap().elev = 3;
        b.get_mut(Coords::new(10, 12)).unwrap().road = true;
        b.get_mut(Coords::new(10, 12)).unwrap().road_exits = 0b000101;

        let rb = b.rotated_180();
        let rrb = rb.rotated_180();
        assert_eq!(rrb.width, b.width);
        assert_eq!(rrb.height, b.height);
        for y in 0..b.height as i16 {
            for x in 0..b.width as i16 {
                let c = Coords::new(x, y);
                let rc = Coords::new(b.width as i16 - 1 - x, b.height as i16 - 1 - y);
                assert_eq!(rrb.get(c).unwrap().woods, b.get(c).unwrap().woods);
                assert_eq!(rrb.get(c).unwrap().elev, b.get(c).unwrap().elev);
                assert_eq!(rrb.get(c).unwrap().road_exits, b.get(c).unwrap().road_exits);
                for dir in 0..6u8 {
                    let nb = coords_translate(c, dir, 1);
                    let r_nb = coords_translate(rc, (dir + 3) % 6, 1);
                    assert_eq!(b.contains(nb), rb.contains(r_nb));
                    if b.contains(nb) {
                        assert_eq!(r_nb.x, b.width as i16 - 1 - nb.x);
                        assert_eq!(r_nb.y, b.height as i16 - 1 - nb.y);
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "requires even board width")]
    fn test_rotated_180_rejects_odd_width() {
        let b = Board::new_clear(15, 17);
        let _ = b.rotated_180();
    }

    #[test]
    fn test_stitch_horizontal_exact_r180_and_odd_q_parity() {
        let mut west = Board::new_clear(16, 17);
        let mut east = Board::new_clear(16, 17);
        west.get_mut(Coords::new(2, 4)).unwrap().elev = 2;
        west.get_mut(Coords::new(15, 8)).unwrap().woods = 2;
        east.get_mut(Coords::new(0, 8)).unwrap().elev = 3;
        east.get_mut(Coords::new(5, 11)).unwrap().water = 2;
        east.get_mut(Coords::new(5, 11)).unwrap().road = true;
        east.get_mut(Coords::new(5, 11)).unwrap().road_exits = 0b000011;

        let ab = Board::stitch_horizontal(&west, &east, false, false).unwrap();
        assert_eq!((ab.width, ab.height), (32, 17));
        assert!(ab.is_clean_v1);
        assert_eq!(ab.get(Coords::new(2, 4)).unwrap().elev, 2);
        assert_eq!(ab.get(Coords::new(15, 8)).unwrap().woods, 2);
        assert_eq!(ab.get(Coords::new(16, 8)).unwrap().elev, 3);
        assert_eq!(ab.get(Coords::new(21, 11)).unwrap().water, 2);

        // Exact seam adjacency: col 15 (odd) NE neighbor is col 16 (even) at same row!
        assert_eq!(coords_translate(Coords::new(15, 8), 1, 1), Coords::new(16, 8));
        assert_eq!(coords_distance(Coords::new(15, 8), Coords::new(16, 8)), 1);

        // R_180(stitch(A, B, false, false)) == stitch(B, A, true, true) bit-for-bit!
        let ab_rot = ab.rotated_180();
        let ba_flip = Board::stitch_horizontal(&east, &west, true, true).unwrap();
        assert_eq!(ab_rot.hexes, ba_flip.hexes);
        assert!((ab_rot.mean_elev - ba_flip.mean_elev).abs() < 1e-6);
    }
}
