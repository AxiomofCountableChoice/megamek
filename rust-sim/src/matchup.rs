//! Physics-derived Asymmetric Combined-Arms matchup generator (Track B2.2).
//!
//! Classifies any loaded `UnitTemplate` roster purely from physical unit properties
//! (weapon range profile, mobility mode/MP, alpha-to-durability ratio, unit class, base BV)
//! with zero hardcoded chassis lists, and samples 6 BV2-balanced asymmetric battle archetypes
//! (including uneven unit counts `2v4`, `2v5`, `3v5`, `3v6`) within `<= 6%` TechManual p. 315
//! skill-adjusted BV2.

use std::sync::Arc;

use crate::blk::UnitTemplate;
use crate::rng::{FastRng, RngSource};
use crate::types::{bv_skill_multiplier, GroundMoveMode, WeaponKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AsymmetricArchetype {
    SniperBrawler = 0,
    HeavySwarm = 1,
    CavalryAnvil = 2,
    MekCombined = 3,
    GlassZombie = 4,
    VetGreen = 5,
}

impl AsymmetricArchetype {
    pub const ALL: [AsymmetricArchetype; 6] = [
        AsymmetricArchetype::SniperBrawler,
        AsymmetricArchetype::HeavySwarm,
        AsymmetricArchetype::CavalryAnvil,
        AsymmetricArchetype::MekCombined,
        AsymmetricArchetype::GlassZombie,
        AsymmetricArchetype::VetGreen,
    ];

    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sniper_brawler" | "sniper" => Ok(Self::SniperBrawler),
            "heavy_swarm" | "swarm" => Ok(Self::HeavySwarm),
            "cavalry_anvil" | "cavalry" => Ok(Self::CavalryAnvil),
            "mek_combined" | "combined" => Ok(Self::MekCombined),
            "glass_zombie" | "glass" => Ok(Self::GlassZombie),
            "vet_green" | "veteran_green" => Ok(Self::VetGreen),
            other => Err(format!(
                "Unknown asymmetric_archetype '{other}'. Expected one of: \
                 sniper_brawler, heavy_swarm, cavalry_anvil, mek_combined, glass_zombie, vet_green"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SniperBrawler => "sniper_brawler",
            Self::HeavySwarm => "heavy_swarm",
            Self::CavalryAnvil => "cavalry_anvil",
            Self::MekCombined => "mek_combined",
            Self::GlassZombie => "glass_zombie",
            Self::VetGreen => "vet_green",
        }
    }
}

#[inline]
fn expected_weapon_damage(kind: WeaponKind) -> f32 {
    let s = kind.spec();
    if s.is_cluster {
        // Mean fraction of hits on Classic BattleTech 2d6 cluster hits table is ~0.60
        0.60 * (s.rack_size as f32) * (s.damage_per_missile as f32)
    } else {
        s.damage as f32
    }
}

/// Precomputed physics-derived role pools over a loaded roster slice `mechs`.
#[derive(Debug, Clone)]
pub struct UnitArchetypePools {
    pub all: Vec<usize>,
    pub sniper: Vec<usize>,
    pub brawler: Vec<usize>,
    pub cavalry: Vec<usize>,
    pub anvil: Vec<usize>,
    pub glass_cannon: Vec<usize>,
    pub zombie: Vec<usize>,
    pub pure_mek: Vec<usize>,
    pub armor_infantry: Vec<usize>,
    pub vehicles: Vec<usize>,
    pub infantry: Vec<usize>,
    pub heavy_elite: Vec<usize>,
    pub light_swarm: Vec<usize>,
}

impl UnitArchetypePools {
    pub fn from_templates(mechs: &[Arc<(UnitTemplate, String, f32)>]) -> Self {
        let n = mechs.len();
        let all: Vec<usize> = (0..n).collect();
        let mut sniper = Vec::new();
        let mut brawler = Vec::new();
        let mut cavalry = Vec::new();
        let mut anvil = Vec::new();
        let mut pure_mek = Vec::new();
        let mut armor_infantry = Vec::new();
        let mut vehicles = Vec::new();
        let mut infantry = Vec::new();

        let mut lr_fracs: Vec<(usize, f32)> = Vec::with_capacity(n);
        let mut speeds: Vec<(usize, f32)> = Vec::with_capacity(n);
        let mut glass_ratios: Vec<(usize, f32)> = Vec::with_capacity(n);
        let mut bvs: Vec<(usize, f32)> = Vec::with_capacity(n);

        for (idx, entry) in mechs.iter().enumerate() {
            let tpl = &entry.0;
            let base_bv = entry.2;
            bvs.push((idx, base_bv));

            let (tot_dmg, lr_dmg, dur, is_cav, is_anv, eff_speed) = match tpl {
                UnitTemplate::Mek(m) => {
                    pure_mek.push(idx);
                    let mut tot = 0.0f32;
                    let mut lr = 0.0f32;
                    for w in &m.weapons {
                        if w.rear_mounted {
                            continue;
                        }
                        let d = expected_weapon_damage(w.kind);
                        tot += d;
                        if w.kind.spec().long_range >= 15 {
                            lr += d;
                        }
                    }
                    let armor_f: i32 = m.armor_front.iter().map(|&x| x as i32).sum();
                    let armor_r: i32 = m.armor_rear.iter().map(|&x| x as i32).sum();
                    let intern: i32 = m.internal.iter().map(|&x| x as i32).sum();
                    let dur = (armor_f + armor_r + intern).max(1) as f32;
                    let is_cav = m.run_mp >= 8 || m.jump_mp >= 5;
                    let is_anv = m.run_mp <= 6 && m.jump_mp == 0;
                    let spd = m.run_mp as f32 + 0.5 * (m.jump_mp as f32);
                    (tot, lr, dur, is_cav, is_anv, spd)
                }
                UnitTemplate::Vehicle(v) => {
                    armor_infantry.push(idx);
                    vehicles.push(idx);
                    let mut tot = 0.0f32;
                    let mut lr = 0.0f32;
                    for w in &v.weapons {
                        let d = expected_weapon_damage(w.kind);
                        tot += d;
                        if w.kind.spec().long_range >= 15 {
                            lr += d;
                        }
                    }
                    let armor: i32 = v.armor.iter().map(|&x| x as i32).sum();
                    let intern: i32 = v.internal.iter().map(|&x| x as i32).sum();
                    let dur = (armor + intern).max(1) as f32;
                    let is_hover = v.move_mode == GroundMoveMode::Hover;
                    let is_cav = v.flank_mp >= 8 || is_hover;
                    let is_anv = v.flank_mp <= 6 && !is_hover;
                    let spd = v.flank_mp as f32 + if is_hover { 3.0 } else { 0.0 };
                    (tot, lr, dur, is_cav, is_anv, spd)
                }
                UnitTemplate::Infantry(inf) => {
                    armor_infantry.push(idx);
                    infantry.push(idx);
                    let tot = (inf.damage_per_trooper * (inf.total_troopers as f64)) as f32;
                    let spec = inf.active_weapon.spec();
                    let max_r = spec.explicit_long.max(spec.infantry_range.saturating_mul(3));
                    let lr = if max_r >= 15 { tot } else { 0.0 };
                    // Infantry squads absorb non-burst single-shot fire at ~3x per trooper
                    let dur = ((inf.total_troopers as f32) * 3.0).max(1.0);
                    let is_cav = inf.jump_mp > 0;
                    let is_anv = inf.jump_mp == 0;
                    let spd = inf.walk_mp as f32 + 2.0 * (inf.jump_mp as f32);
                    (tot, lr, dur, is_cav, is_anv, spd)
                }
            };

            let lr_frac = if tot_dmg > 1e-4 { lr_dmg / tot_dmg } else { 0.0 };
            lr_fracs.push((idx, lr_frac));
            speeds.push((idx, eff_speed));
            glass_ratios.push((idx, tot_dmg / dur.max(1.0)));

            if lr_frac >= 0.45 {
                sniper.push(idx);
            } else {
                brawler.push(idx);
            }
            if is_cav {
                cavalry.push(idx);
            }
            if is_anv {
                anvil.push(idx);
            }
        }

        // Guaranteed non-empty fallbacks on tiny synthetic unit-test rosters
        if sniper.is_empty() || brawler.is_empty() {
            lr_fracs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let split = (n / 2).max(1).min(n);
            sniper = lr_fracs[..split].iter().map(|&(i, _)| i).collect();
            brawler = if split < n {
                lr_fracs[split..].iter().map(|&(i, _)| i).collect()
            } else {
                all.clone()
            };
        }
        if cavalry.is_empty() || anvil.is_empty() {
            speeds.sort_by(|a, b| b.1.total_cmp(&a.1));
            let split = (n / 2).max(1).min(n);
            cavalry = speeds[..split].iter().map(|&(i, _)| i).collect();
            anvil = if split < n {
                speeds[split..].iter().map(|&(i, _)| i).collect()
            } else {
                all.clone()
            };
        }

        // Top 45% glass_cannon vs bottom 55% zombie
        glass_ratios.sort_by(|a, b| b.1.total_cmp(&a.1));
        let glass_cut = (((n as f32) * 0.45).round() as usize).max(1).min(n);
        let glass_cannon: Vec<usize> = glass_ratios[..glass_cut].iter().map(|&(i, _)| i).collect();
        let zombie: Vec<usize> = if glass_cut < n {
            glass_ratios[glass_cut..].iter().map(|&(i, _)| i).collect()
        } else {
            all.clone()
        };

        // Top 45% heavy_elite vs bottom 55% light_swarm by base BV
        bvs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let heavy_cut = (((n as f32) * 0.45).round() as usize).max(1).min(n);
        let heavy_elite: Vec<usize> = bvs[..heavy_cut].iter().map(|&(i, _)| i).collect();
        let light_swarm: Vec<usize> = if heavy_cut < n {
            bvs[heavy_cut..].iter().map(|&(i, _)| i).collect()
        } else {
            all.clone()
        };

        if pure_mek.is_empty() {
            pure_mek = all.clone();
        }
        if armor_infantry.is_empty() {
            armor_infantry = all.clone();
        }

        Self {
            all,
            sniper,
            brawler,
            cavalry,
            anvil,
            glass_cannon,
            zombie,
            pure_mek,
            armor_infantry,
            vehicles,
            infantry,
            heavy_elite,
            light_swarm,
        }
    }
}

#[inline]
fn adjusted_bv_sum(
    mechs: &[Arc<(UnitTemplate, String, f32)>],
    idxs: &[usize],
    skills: &[(u8, u8)],
) -> f32 {
    idxs.iter()
        .zip(skills.iter())
        .map(|(&mi, &(g, p))| {
            let is_inf = matches!(mechs[mi].0, UnitTemplate::Infantry(_));
            mechs[mi].2 * bv_skill_multiplier(g, p, is_inf)
        })
        .sum()
}

#[inline]
fn draw_unit_skill(rng: &mut FastRng) -> (u8, u8) {
    let r = rng.random_int(100);
    if r < 5 {
        (2, 3)
    } else if r < 35 {
        (3, 4)
    } else if r < 75 {
        (4, 5)
    } else {
        (5, 6)
    }
}

#[inline]
fn draw_team_skill(rng: &mut FastRng) -> (u8, u8) {
    let r = rng.random_int(100);
    if r < 40 {
        (3, 4)
    } else if r < 75 {
        (4, 5)
    } else {
        (5, 6)
    }
}

fn draw_standard_skills(
    n0: usize,
    n1: usize,
    skill_diversity: bool,
    rng: &mut FastRng,
) -> (Vec<(u8, u8)>, Vec<(u8, u8)>) {
    if !skill_diversity || rng.random_int(100) < 35 {
        return (vec![(4, 5); n0], vec![(4, 5); n1]);
    }
    if rng.random_int(2) == 0 {
        let a = (0..n0).map(|_| draw_unit_skill(rng)).collect();
        let b = (0..n1).map(|_| draw_unit_skill(rng)).collect();
        (a, b)
    } else {
        let s0 = draw_team_skill(rng);
        let s1 = draw_team_skill(rng);
        (vec![s0; n0], vec![s1; n1])
    }
}

fn draw_from_pool(pool: &[usize], count: usize, rng: &mut FastRng) -> Vec<usize> {
    let mut out = Vec::with_capacity(count);
    let allow_dups = pool.len() < count || rng.random_int(4) == 0;
    while out.len() < count {
        let pick = pool[rng.random_int(pool.len() as u32) as usize];
        if allow_dups || !out.contains(&pick) {
            out.push(pick);
        }
    }
    out
}

fn draw_armor_infantry_team(pools: &UnitArchetypePools, count: usize, rng: &mut FastRng) -> Vec<usize> {
    if pools.vehicles.is_empty() || pools.infantry.is_empty() || count < 2 {
        return draw_from_pool(&pools.armor_infantry, count, rng);
    }
    let n_inf = if count >= 5 && rng.random_int(2) == 0 {
        2
    } else {
        1
    };
    let n_veh = count.saturating_sub(n_inf).max(1);
    let mut out = draw_from_pool(&pools.vehicles, n_veh, rng);
    let inf_picks = draw_from_pool(&pools.infantry, count.saturating_sub(out.len()), rng);
    out.extend(inf_picks);
    out
}

/// Sample one BV2-balanced (`<= 6%` TechManual p. 315 adjusted BV2) asymmetric matchup
/// across the 6 physics-derived BattleTech Combined-Arms archetypes.
///
/// Includes a 50% random `(team0, sk0) <-> (team1, sk1)` swap inside `rng` so `paired_mirror`
/// env pairs `(2k, 2k+1)` play exact antithetic opposite sides on the identical board & rosters.
pub fn sample_asymmetric_lances_with_skills(
    mechs: &[Arc<(UnitTemplate, String, f32)>],
    pools: &UnitArchetypePools,
    ts_base: usize,
    skill_diversity: bool,
    forced_archetype: Option<AsymmetricArchetype>,
    rng: &mut FastRng,
) -> (Vec<usize>, Vec<usize>, Vec<(u8, u8)>, Vec<(u8, u8)>, AsymmetricArchetype) {
    let arch = forced_archetype.unwrap_or_else(|| {
        AsymmetricArchetype::ALL[rng.random_int(AsymmetricArchetype::ALL.len() as u32) as usize]
    });

    let mut best_t0 = Vec::new();
    let mut best_t1 = Vec::new();
    let mut best_sk0 = Vec::new();
    let mut best_sk1 = Vec::new();
    let mut best_rel = f32::INFINITY;

    match arch {
        AsymmetricArchetype::SniperBrawler => {
            let n = ts_base.clamp(2, 6);
            let (sk0, sk1) = draw_standard_skills(n, n, skill_diversity, rng);
            'outer_sb: for _ in 0..8 {
                let t0 = draw_from_pool(&pools.sniper, n, rng);
                let bv0 = adjusted_bv_sum(mechs, &t0, &sk0).max(1.0);
                for _ in 0..48 {
                    let t1 = draw_from_pool(&pools.brawler, n, rng);
                    let bv1 = adjusted_bv_sum(mechs, &t1, &sk1);
                    let rel = (bv1 - bv0).abs() / bv0;
                    if rel < best_rel {
                        best_rel = rel;
                        best_t0 = t0.clone();
                        best_t1 = t1;
                        best_sk0 = sk0.clone();
                        best_sk1 = sk1.clone();
                        if best_rel <= 0.06 {
                            break 'outer_sb;
                        }
                    }
                }
            }
        }
        AsymmetricArchetype::HeavySwarm => {
            // Uneven unit counts: Few Heavy Elite (2-3) vs Swarm (4-6)
            let pairs: &[(usize, usize)] = if ts_base <= 2 {
                &[(2, 4), (2, 5)]
            } else {
                &[(2, 4), (2, 5), (3, 5), (3, 6)]
            };
            let (n0, n1) = pairs[rng.random_int(pairs.len() as u32) as usize];
            let (sk0, sk1) = draw_standard_skills(n0, n1, skill_diversity, rng);
            'outer_hs: for _ in 0..12 {
                let t0 = draw_from_pool(&pools.heavy_elite, n0, rng);
                let bv0 = adjusted_bv_sum(mechs, &t0, &sk0).max(1.0);
                for _ in 0..64 {
                    let t1 = draw_from_pool(&pools.light_swarm, n1, rng);
                    let bv1 = adjusted_bv_sum(mechs, &t1, &sk1);
                    let rel = (bv1 - bv0).abs() / bv0;
                    if rel < best_rel {
                        best_rel = rel;
                        best_t0 = t0.clone();
                        best_t1 = t1;
                        best_sk0 = sk0.clone();
                        best_sk1 = sk1.clone();
                        if best_rel <= 0.06 {
                            break 'outer_hs;
                        }
                    }
                }
            }
        }
        AsymmetricArchetype::CavalryAnvil => {
            let n_anv = ts_base.clamp(2, 5);
            let n_cav_opts = [n_anv, (n_anv + 1).min(6)];
            'outer_ca: for _ in 0..10 {
                let n_cav = n_cav_opts[rng.random_int(n_cav_opts.len() as u32) as usize];
                let (sk0, sk1) = draw_standard_skills(n_cav, n_anv, skill_diversity, rng);
                let t1 = draw_from_pool(&pools.anvil, n_anv, rng);
                let bv1 = adjusted_bv_sum(mechs, &t1, &sk1).max(1.0);
                for _ in 0..64 {
                    let t0 = draw_from_pool(&pools.cavalry, n_cav, rng);
                    let bv0 = adjusted_bv_sum(mechs, &t0, &sk0);
                    let rel = (bv0 - bv1).abs() / bv1;
                    if rel < best_rel {
                        best_rel = rel;
                        best_t0 = t0;
                        best_t1 = t1.clone();
                        best_sk0 = sk0.clone();
                        best_sk1 = sk1.clone();
                        if best_rel <= 0.06 {
                            break 'outer_ca;
                        }
                    }
                }
            }
        }
        AsymmetricArchetype::MekCombined => {
            let n_mek = ts_base.clamp(2, 4);
            let min_comb = (n_mek + 1).min(6);
            let max_comb = 6usize;
            'outer_mc: for _ in 0..12 {
                let span = (max_comb - min_comb + 1) as u32;
                let n_comb = min_comb + (rng.random_int(span) as usize);
                let (sk0, sk1) = draw_standard_skills(n_mek, n_comb, skill_diversity, rng);
                let t0 = draw_from_pool(&pools.pure_mek, n_mek, rng);
                let bv0 = adjusted_bv_sum(mechs, &t0, &sk0).max(1.0);
                for _ in 0..64 {
                    let t1 = draw_armor_infantry_team(pools, n_comb, rng);
                    let bv1 = adjusted_bv_sum(mechs, &t1, &sk1);
                    let rel = (bv1 - bv0).abs() / bv0;
                    if rel < best_rel {
                        best_rel = rel;
                        best_t0 = t0.clone();
                        best_t1 = t1;
                        best_sk0 = sk0.clone();
                        best_sk1 = sk1.clone();
                        if best_rel <= 0.06 {
                            break 'outer_mc;
                        }
                    }
                }
            }
        }
        AsymmetricArchetype::GlassZombie => {
            let n_zom = ts_base.clamp(2, 5);
            let n_gl_opts = [n_zom, (n_zom + 1).min(6)];
            'outer_gz: for _ in 0..10 {
                let n_gl = n_gl_opts[rng.random_int(n_gl_opts.len() as u32) as usize];
                let (sk0, sk1) = draw_standard_skills(n_gl, n_zom, skill_diversity, rng);
                let t1 = draw_from_pool(&pools.zombie, n_zom, rng);
                let bv1 = adjusted_bv_sum(mechs, &t1, &sk1).max(1.0);
                for _ in 0..64 {
                    let t0 = draw_from_pool(&pools.glass_cannon, n_gl, rng);
                    let bv0 = adjusted_bv_sum(mechs, &t0, &sk0);
                    let rel = (bv0 - bv1).abs() / bv1;
                    if rel < best_rel {
                        best_rel = rel;
                        best_t0 = t0;
                        best_t1 = t1.clone();
                        best_sk0 = sk0.clone();
                        best_sk1 = sk1.clone();
                        if best_rel <= 0.06 {
                            break 'outer_gz;
                        }
                    }
                }
            }
        }
        AsymmetricArchetype::VetGreen => {
            // Compact Veteran/Ace (2-3 units @ 2/3 or 3/4) vs Larger Green Force (4-6 units @ 5/6)
            let n_vet = if ts_base <= 2 || rng.random_int(2) == 0 {
                2usize
            } else {
                3usize
            };
            let n_grn_opts: &[usize] = if n_vet == 2 { &[4, 5] } else { &[5, 6] };
            let n_grn = n_grn_opts[rng.random_int(n_grn_opts.len() as u32) as usize];
            let vet_skill = if rng.random_int(100) < 30 {
                (2u8, 3u8)
            } else {
                (3u8, 4u8)
            };
            let sk0 = vec![vet_skill; n_vet];
            let sk1 = vec![(5u8, 6u8); n_grn];
            // Vet force prefers durable combat chassis (Meks + heavy vehicles); Green draws across all
            let vet_pool = if !pools.pure_mek.is_empty() && rng.random_int(100) < 70 {
                &pools.pure_mek
            } else {
                &pools.all
            };
            'outer_vg: for _ in 0..12 {
                let t0 = draw_from_pool(vet_pool, n_vet, rng);
                let bv0 = adjusted_bv_sum(mechs, &t0, &sk0).max(1.0);
                for _ in 0..64 {
                    let t1 = draw_from_pool(&pools.all, n_grn, rng);
                    let bv1 = adjusted_bv_sum(mechs, &t1, &sk1);
                    let rel = (bv1 - bv0).abs() / bv0;
                    if rel < best_rel {
                        best_rel = rel;
                        best_t0 = t0.clone();
                        best_t1 = t1;
                        best_sk0 = sk0.clone();
                        best_sk1 = sk1.clone();
                        if best_rel <= 0.06 {
                            break 'outer_vg;
                        }
                    }
                }
            }
        }
    }

    // 50% side swap inside `setup_rng` so paired-mirror env pairs `(2k, 2k+1)` play exact opposite sides
    if rng.random_int(2) == 1 {
        (best_t1, best_t0, best_sk1, best_sk0, arch)
    } else {
        (best_t0, best_t1, best_sk0, best_sk1, arch)
    }
}

/// Sample one completely free-form BV2-balanced matchup (`n0, n1 in 1..=6` independently across
/// all unit classes and optional TechManual p. 315 pilot skills) within `<= 5%` skill-adjusted BV2.
///
/// Honors proportional Quad Mek scaling and mixed-class availability (Meks, Tracked/Wheeled/Hover
/// Vehicles, Conventional Infantry) so `1v3`, `2v5`, `3v4`, `4v6`, `5v5`, `6v6`, pure-Mek,
/// pure-armor, and arbitrary combined-arms battles all emerge naturally without scripted templates.
/// Includes a 50% random `(team0, sk0) <-> (team1, sk1)` swap inside `rng` for exact antithetic
/// paired-mirror symmetry.
pub fn sample_freeform_bv2_lances(
    mechs: &[Arc<(UnitTemplate, String, f32)>],
    is_2sheet: bool,
    skill_diversity: bool,
    rng: &mut FastRng,
) -> (Vec<usize>, Vec<usize>, Vec<(u8, u8)>, Vec<(u8, u8)>) {
    let n_total = mechs.len();
    if n_total == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }

    let mut min_bv = f32::INFINITY;
    let mut max_bv = 0.0f32;
    let mut biped_pool = Vec::new();
    let mut quad_pool = Vec::new();
    let mut veh_pool = Vec::new();
    let mut inf_pool = Vec::new();
    let mut all_sorted: Vec<(usize, f32)> = Vec::with_capacity(n_total);

    for (idx, entry) in mechs.iter().enumerate() {
        let bv = entry.2.max(1.0);
        min_bv = min_bv.min(bv);
        max_bv = max_bv.max(bv);
        all_sorted.push((idx, bv));
        match &entry.0 {
            UnitTemplate::Mek(m) => {
                if m.is_quad {
                    quad_pool.push(idx);
                } else {
                    biped_pool.push(idx);
                }
            }
            UnitTemplate::Vehicle(_) => veh_pool.push(idx),
            UnitTemplate::Infantry(_) => inf_pool.push(idx),
        }
    }
    all_sorted.sort_by(|a, b| a.1.total_cmp(&b.1));

    let min_mult = if skill_diversity { 0.86f32 } else { 1.0f32 };
    let max_mult = if skill_diversity { 1.68f32 } else { 1.0f32 };

    // Target BV budget: 1500..5500 on 1-sheet (16x17), 2500..7000 on 2-sheet (32x17)
    let raw_budget = if is_2sheet {
        2500.0 + (rng.random_int(4501) as f32)
    } else {
        1500.0 + (rng.random_int(4001) as f32)
    };
    let lo_feas = (min_bv * 1.05).max(100.0);
    let hi_feas = (max_bv * 5.2 * max_mult).max(lo_feas + 100.0);
    let target_budget = raw_budget.clamp(lo_feas, hi_feas);

    // Feasible unit counts in 1..=6 that can realistically hit `budget`
    let feasible_counts = |budget: f32| -> Vec<usize> {
        let mut counts = Vec::with_capacity(6);
        for k in 1..=6usize {
            let k_f = k as f32;
            let lo = k_f * min_bv * min_mult * 0.90;
            let hi = k_f * max_bv * max_mult * 1.05;
            if budget >= lo && budget <= hi {
                counts.push(k);
            }
        }
        if counts.is_empty() {
            // Fallback to closest feasible count
            let est = (budget / ((min_bv + max_bv) * 0.5).max(1.0)).round() as usize;
            counts.push(est.clamp(1, 6));
        }
        counts
    };

    let draw_side_skills = |k: usize, rng: &mut FastRng| -> Vec<(u8, u8)> {
        if !skill_diversity || rng.random_int(100) < 30 {
            return vec![(4, 5); k];
        }
        if rng.random_int(2) == 0 {
            (0..k).map(|_| draw_unit_skill(rng)).collect()
        } else {
            let s = draw_unit_skill(rng);
            vec![s; k]
        }
    };

    // Proportional Quad scaling inside Mek pool
    let n_meks = biped_pool.len() + quad_pool.len();
    let quad_pct: u32 = if n_meks <= 30 {
        20
    } else {
        ((quad_pool.len() * 250) / n_meks.max(1)).clamp(3, 20) as u32
    };

    // Budget-guided randomized force builder so arbitrary `n in 1..=6` matches `goal_bv` cleanly
    // while preserving high chassis, class, and skill entropy across the entire roster.
    let draw_force_for_budget = |k: usize, goal_bv: f32, rng: &mut FastRng| -> (Vec<usize>, Vec<(u8, u8)>, f32) {
        let sk = draw_side_skills(k, rng);
        let mut idxs = Vec::with_capacity(k);
        let mut used_bv = 0.0f32;
        let allow_dups = n_total < k || rng.random_int(5) == 0;
        // 50% pure roster-wide budget-guided, 50% class-tilted (mild floor on Vehicles/Infantry)
        let class_tilt = rng.random_int(2) == 0 && (!veh_pool.is_empty() || !inf_pool.is_empty());

        for slot in 0..k {
            let rem_slots = (k - slot) as f32;
            let (g, p) = sk[slot];
            let rem_bv = (goal_bv - used_bv).max(min_bv * 0.5);
            let want_adj = rem_bv / rem_slots;
            let approx_mult = bv_skill_multiplier(g, p, false).max(0.5);
            let want_base = want_adj / approx_mult;

            // Final slot narrows window to close the BV2 gap cleanly; earlier slots stay wide for entropy
            let jitter_lo = if slot + 1 == k { 0.80 } else { 0.45 };
            let jitter_hi = if slot + 1 == k { 1.22 } else { 1.65 };
            let lo_b = want_base * jitter_lo;
            let hi_b = want_base * jitter_hi;

            // Optionally bias one draw toward a class sub-pool (honoring Quad scaling & Infantry floor)
            let chosen_idx = if class_tilt && slot + 1 < k {
                let roll = rng.random_int(100);
                let pool_opt: Option<&[usize]> = if roll < 10 && !inf_pool.is_empty() {
                    Some(&inf_pool)
                } else if roll < 38 && !veh_pool.is_empty() {
                    Some(&veh_pool)
                } else if !quad_pool.is_empty() && !biped_pool.is_empty() && rng.random_int(100) < quad_pct {
                    Some(&quad_pool)
                } else {
                    None
                };
                if let Some(pool) = pool_opt {
                    // Pick random member from pool whose BV sits in [lo_b, hi_b], else random from pool
                    let mut cands_in = Vec::new();
                    for &mi in pool {
                        if (allow_dups || !idxs.contains(&mi)) && mechs[mi].2 >= lo_b && mechs[mi].2 <= hi_b {
                            cands_in.push(mi);
                        }
                    }
                    if !cands_in.is_empty() {
                        Some(cands_in[rng.random_int(cands_in.len() as u32) as usize])
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let pick = if let Some(ci) = chosen_idx {
                ci
            } else {
                // Binary search `all_sorted` for `[lo_b, hi_b]`
                let lo_pos = all_sorted.partition_point(|&(_, b)| b < lo_b);
                let hi_pos = all_sorted.partition_point(|&(_, b)| b <= hi_b);
                if hi_pos > lo_pos {
                    let span = hi_pos - lo_pos;
                    let mut m = all_sorted[lo_pos + (rng.random_int(span as u32) as usize)].0;
                    if !allow_dups {
                        for _ in 0..8 {
                            if !idxs.contains(&m) {
                                break;
                            }
                            m = all_sorted[lo_pos + (rng.random_int(span as u32) as usize)].0;
                        }
                    }
                    m
                } else {
                    // Closest unit in `all_sorted` to `want_base`
                    let pos = all_sorted
                        .partition_point(|&(_, b)| b < want_base)
                        .min(n_total - 1);
                    let win_lo = pos.saturating_sub(4);
                    let win_hi = (pos + 5).min(n_total);
                    all_sorted[win_lo + (rng.random_int((win_hi - win_lo) as u32) as usize)].0
                }
            };

            let is_inf = matches!(mechs[pick].0, UnitTemplate::Infantry(_));
            used_bv += mechs[pick].2 * bv_skill_multiplier(g, p, is_inf);
            idxs.push(pick);
        }

        (idxs, sk, used_bv)
    };

    // 1. Sample Side 0 independently
    let counts0 = feasible_counts(target_budget);
    let n0 = counts0[rng.random_int(counts0.len() as u32) as usize];
    let mut best_t0 = Vec::new();
    let mut best_sk0 = Vec::new();
    let mut best_bv0 = 0.0f32;
    let mut best_err0 = f32::INFINITY;
    for _ in 0..32 {
        let (t, sk, bv) = draw_force_for_budget(n0, target_budget, rng);
        let err = (bv - target_budget).abs() / target_budget.max(1.0);
        if err < best_err0 {
            best_err0 = err;
            best_t0 = t;
            best_sk0 = sk;
            best_bv0 = bv;
            if best_err0 <= 0.06 {
                break;
            }
        }
    }
    let bv0 = best_bv0.max(1.0);

    // 2. Sample Side 1 independently (n1 in feasible_counts(bv0)), matching bv0 within <= 5%
    let counts1 = feasible_counts(bv0);
    let mut best_t1 = best_t0.clone();
    let mut best_sk1 = best_sk0.clone();
    let mut best_rel = f32::INFINITY;

    'outer_ff: for attempt in 0..4 {
        let n1 = if attempt == 0 {
            counts1[rng.random_int(counts1.len() as u32) as usize]
        } else {
            counts1[(attempt + rng.random_int(counts1.len() as u32) as usize) % counts1.len()]
        };
        for _ in 0..64 {
            let (t, sk, bv1) = draw_force_for_budget(n1, bv0, rng);
            let rel = (bv1 - bv0).abs() / bv0;
            if rel < best_rel {
                best_rel = rel;
                best_t1 = t;
                best_sk1 = sk;
                if best_rel <= 0.05 {
                    break 'outer_ff;
                }
            }
        }
    }

    // 50% side swap inside `setup_rng` so paired-mirror pairs `(2k, 2k+1)` play antithetic opposite sides
    if rng.random_int(2) == 1 {
        (best_t1, best_t0, best_sk1, best_sk0)
    } else {
        (best_t0, best_t1, best_sk0, best_sk1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blk::load_unit_template;

    #[test]
    fn test_b25_freeform_bv2_balance_and_diversity() {
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/"
        );
        let paths = [
            "meks/3039u/Awesome AWS-8Q.mtf",
            "meks/3039u/Catapult CPLT-C1.mtf",
            "meks/3039u/Hunchback HBK-4G.mtf",
            "meks/3039u/Wolverine WVR-6R.mtf",
            "meks/3039u/Locust LCT-1V.mtf",
            "meks/3039u/Commando COM-2D.mtf",
            "meks/3039u/Scorpion SCP-1N.mtf",
            "vehicles/3039u/Demolisher Heavy Tank (Standard MK. II).blk",
            "vehicles/3039u/Manticore Heavy Tank.blk",
            "vehicles/3039u/Pegasus Scout Hover Tank.blk",
            "vehicles/3039u/Scorpion Light Tank.blk",
            "infantry/TW/IS Platoons/Foot Platoon (Rifle).blk",
        ];
        let mut mechs = Vec::new();
        for rel in paths {
            let full = format!("{base}{rel}");
            if std::path::Path::new(&full).exists() {
                if let Ok(tpl) = load_unit_template(&full) {
                    let bv = tpl.initial_bv().max(1) as f32;
                    mechs.push(Arc::new((tpl, full, bv)));
                }
            }
        }
        if mechs.len() < 8 {
            return;
        }
        let mut rng = FastRng::from_seed(252525);
        let mut uneven_cnt = 0usize;
        let mut within_5pct = 0usize;
        let mut n_set = std::collections::HashSet::new();
        for i in 0..100 {
            let is_2sheet = i % 2 == 0;
            let (t0, t1, sk0, sk1) = sample_freeform_bv2_lances(&mechs, is_2sheet, true, &mut rng);
            assert!((1..=6).contains(&t0.len()) && (1..=6).contains(&t1.len()));
            assert_eq!(t0.len(), sk0.len());
            assert_eq!(t1.len(), sk1.len());
            n_set.insert(t0.len());
            n_set.insert(t1.len());
            if t0.len() != t1.len() {
                uneven_cnt += 1;
            }
            let bv0 = adjusted_bv_sum(&mechs, &t0, &sk0);
            let bv1 = adjusted_bv_sum(&mechs, &t1, &sk1);
            let rel = (bv1 - bv0).abs() / bv0.max(1.0);
            if rel <= 0.055 {
                within_5pct += 1;
            }
        }
        assert!(
            within_5pct >= 95,
            "Expected >= 95/100 free-form draws within 5.5% skill-adjusted BV2, got {within_5pct}/100"
        );
        assert!(
            uneven_cnt >= 40,
            "Expected >= 40/100 uneven unit-count battles, got {uneven_cnt}/100"
        );
        assert!(
            n_set.len() >= 4,
            "Expected >= 4 distinct team sizes in 1..=6, got {:?}",
            n_set
        );
    }
}
