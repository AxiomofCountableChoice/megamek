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
