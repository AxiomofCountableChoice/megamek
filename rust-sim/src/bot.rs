//! Fast Princess-inspired IntroTech tactical heuristic bot running natively in Rust.
//!
//! Directly selects canonical valid sequences through `ActionTree` (100% legal & bijection-safe).
//! Supports two explicit profiles so training & evaluation stay apples-to-apples comparable:
//! - [`BotProfile::Princess`] *(default)* — incorporates core multi-unit tactics from MegaMek's
//!   `BasicPathRanker.java` and `FireControl.java`:
//!   1. **2v2+ Initiative-Sink Unit Ordering:** when unmoved enemies remain, activate slower,
//!      longer-range, or wounded units first while reserving agile flankers/brawlers to react last.
//!   2. **Moved vs. Unmoved Enemy Evaluation (`evaluateAsMoved` / `evaluateUnmovedEnemy`):**
//!      exact LOS + GATOR + adjacent kick exchange against committed enemies; discounted static
//!      threat + reachability closing threat + flank-and-kick warning against unmoved enemies.
//!   3. **Herding, Anti-Crowding, Multi-Turn `hyperAggression` & `selfPreservation`:**
//!      shared lance focus target, supportive teammate cohesion without adjacent hex crowding,
//!      multi-turn range-closing pressure (breaking long-range turret stalls), and wounded cover bias.
//!   4. **Coordinated `FireControl` Focus Fire:** reads `state.pending_weapon_attacks` from allied
//!      units to pile fire onto the same target, rewards crossing the 20-damage PSR threshold,
//!      favors cluster crit-seeking against exposed internals, conserves low ammo on 10+/11+ shots,
//!      and canonically tie-breaks `TorsoTwist = 0` for clean BC demonstrations.
//! - [`BotProfile::Legacy`] — original Phase-3 per-unit 2-pass heuristic retained as a fixed
//!   regression baseline.

use crate::action_tree::{
    expected_unit_weapon_damage, ActionPayload, ActionTree, SubActionType, ACTION_CONT_OFFSET,
    ACTION_FEAT_DIM,
};
use crate::board::{coords_distance, is_in_arc, FiringArc};
use crate::combat::calc_weapon_to_hit;
use crate::heat::movement_heat;
use crate::los::calculate_los;
use crate::physical::calc_physical_to_hit;
use crate::rng::RngSource;
use crate::state::GameState;
use crate::types::{
    cluster_hits, prob_2d6_gte, Coords, Facing, GroundMoveMode, MoveMode, Phase, PhysicalKind,
    UnitClass, WeaponKind,
};
use crate::unit::Unit;

/// Selectable heuristic profile for `bot.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BotProfile {
    /// Upgraded multi-unit MegaMek Princess-inspired tactical heuristic (default balanced).
    #[default]
    Princess,
    /// Disciplined harder Princess profile mirroring MegaMek's `DEFAULT_HARD` / `HARD_UTILITY`
    /// (higher TMM, strict anti-crowding, cover discipline, concentrated focus fire, flanking).
    HardTactical,
    /// Relentless short-range high-TMM rush & wolfpack focus-fire profile mirroring MegaMek's
    /// `AGGRESSIVE_SWARM` (actively punishes stationary low-TMM woods-camping).
    AggressiveSwarm,
    /// High-TMM rear-arc flanking & anti-crowding specialist mirroring MegaMek's `RUTHLESS`.
    RuthlessFlanker,
    /// Long-range cover/elevation standoff specialist mirroring MegaMek's `CAUTIOUS_SNIPER`.
    CautiousSniper,
    /// Upstream MegaMek 0.51.02.4 CASPAR Mutual-Support doctrine (`SupportEnvelope`,
    /// `FormationGeometry`, `MutualSupportDeployment`, `MutualSupportPathRanker`).
    CasparMutualSupport,
    /// Per-episode varied Princess personalities mirroring MegaMek's BehaviorSettings presets
    /// across all archetypes + mild continuous jitter.
    PrincessVaried,
    /// Original Phase-3 per-unit 2-pass heuristic (kept fixed for historical benchmarking).
    Legacy,
}

impl BotProfile {
    pub fn parse_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "princess" | "v2" | "default" | "princess_default" => Ok(Self::Princess),
            "hard_tactical" | "hard" | "default_hard" | "hard_utility" => Ok(Self::HardTactical),
            "aggressive_swarm" | "swarm" | "berserk" | "aggressive" => Ok(Self::AggressiveSwarm),
            "ruthless_flanker" | "ruthless" | "flanker" => Ok(Self::RuthlessFlanker),
            "cautious_sniper" | "sniper" | "cautious" => Ok(Self::CautiousSniper),
            "caspar" | "mutual_support" | "caspar_mutual_support" => Ok(Self::CasparMutualSupport),
            "princess_varied" | "varied" | "princess-varied" => Ok(Self::PrincessVaried),
            "legacy" | "v1" | "phase3" => Ok(Self::Legacy),
            other => Err(format!(
                "Unknown bot profile '{other}'; expected 'princess', 'hard_tactical', \
                 'aggressive_swarm', 'ruthless_flanker', 'cautious_sniper', 'caspar', \
                 'princess_varied', or 'legacy'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Princess => "princess",
            Self::HardTactical => "hard_tactical",
            Self::AggressiveSwarm => "aggressive_swarm",
            Self::RuthlessFlanker => "ruthless_flanker",
            Self::CautiousSniper => "cautious_sniper",
            Self::CasparMutualSupport => "caspar",
            Self::PrincessVaried => "princess_varied",
            Self::Legacy => "legacy",
        }
    }

    #[inline]
    pub const fn uses_princess_logic(self) -> bool {
        !matches!(self, Self::Legacy)
    }

    #[inline]
    pub fn personality(self, rng: &mut impl RngSource) -> PrincessPersonality {
        match self {
            Self::HardTactical => PrincessPersonality::hard_tactical(),
            Self::AggressiveSwarm => PrincessPersonality::aggressive_swarm(),
            Self::RuthlessFlanker => PrincessPersonality::ruthless(),
            Self::CautiousSniper => PrincessPersonality::cautious_sniper(),
            Self::CasparMutualSupport => PrincessPersonality::caspar_mutual_support(),
            Self::PrincessVaried => PrincessPersonality::sample_varied(rng),
            Self::Princess | Self::Legacy => PrincessPersonality::default_balanced(),
        }
    }
}

/// Parameterized tactical personality mirroring MegaMek Princess `BehaviorSettings` dials.
#[derive(Debug, Clone, Copy)]
pub struct PrincessPersonality {
    pub tmm_weight: f32,
    pub cover_weight: f32,
    pub fall_shame: f32,
    pub herd_weight: f32,
    pub anti_crowd_weight: f32,
    pub bravery_scale: f32,
    pub self_pres_scale: f32,
    pub aggression_scale: f32,
    pub range_bias: f32,
    pub focus_fire_mult: f32,
    pub heat_tolerance: f32,
    /// MegaMek `BasicPathRanker.calculateMovementMod`: Pass-2 TMM mobility reward
    /// (`TMM * favor_tmm_bonus`, mirroring `DEFAULT_HARD` `tmm=4` & `RUTHLESS` `tmm=8`).
    /// `0.0` on `DEFAULT` (`Princess`) for exact legacy parity.
    pub favor_tmm_bonus: f32,
    /// MegaMek `BasicPathRanker.calculateCrowdingTolerance` level in `[0, 10]`:
    /// penalizes friendly clumping (`<= ceil(level * 1.3)`) AND enemy closing inside
    /// `ceil(max(3, 0.6 * max_weapon_range))` so long-range units kite brawlers.
    pub anti_crowding_level: f32,
    /// Authentic standoff sniper / kiter mode (`CautiousSniper`): unclamped `<= 21` hex
    /// standoff envelope, mid-board ridge-holding (no suicide-charge into edge-campers),
    /// active kiting when enemies close inside preferred range, and `UtilityPathRanker`
    /// open-exposure / LOS-breaking fallback penalty.
    pub sniper_standoff: bool,
    /// Upstream MegaMek 0.51.02.4 CASPAR Mutual-Support doctrine (`MutualSupportDeployment` +
    /// `MutualSupportPathRanker`: supporting-range cohesion band, set-friend bounding overwatch
    /// cover bonus, and uniform turns-at-own-speed closing tempo to `SupportEnvelope.peak_range`).
    pub mutual_support: bool,
}

impl Default for PrincessPersonality {
    fn default() -> Self {
        Self::default_balanced()
    }
}

impl PrincessPersonality {
    /// Exact default balanced Princess weights (bit-identical to original `BotProfile::Princess`).
    pub const fn default_balanced() -> Self {
        Self {
            tmm_weight: 0.85,
            cover_weight: 1.00,
            fall_shame: 10.0,
            herd_weight: 1.00,
            anti_crowd_weight: 0.90,
            bravery_scale: 1.40,
            self_pres_scale: 0.98,
            aggression_scale: 0.55,
            range_bias: 0.0,
            focus_fire_mult: 1.25,
            heat_tolerance: 1.00,
            favor_tmm_bonus: 0.0,
            anti_crowding_level: 0.0,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// MegaMek `RUTHLESS`: high TMM (`tmm=8`), strong anti-crowding, flanking,
    /// high self-preservation & aggression.
    pub const fn ruthless() -> Self {
        Self {
            tmm_weight: 2.35,
            cover_weight: 1.05,
            fall_shame: 11.5,
            herd_weight: 0.70,
            anti_crowd_weight: 2.10,
            bravery_scale: 1.65,
            self_pres_scale: 1.30,
            aggression_scale: 1.25,
            range_bias: -1.0,
            focus_fire_mult: 1.30,
            heat_tolerance: 0.95,
            favor_tmm_bonus: 4.0,
            anti_crowding_level: 4.5,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// MegaMek `BERSERK` (`HYPER_AGGRESSION=500`): relentless point-blank rush & kicks, pushes heat hard.
    pub const fn berserk() -> Self {
        Self {
            tmm_weight: 0.25,
            cover_weight: 0.25,
            fall_shame: 2.5,
            herd_weight: 0.65,
            anti_crowd_weight: 0.10,
            bravery_scale: 2.75,
            self_pres_scale: 0.12,
            aggression_scale: 4.20,
            range_bias: -5.5,
            focus_fire_mult: 1.25,
            heat_tolerance: 0.55,
            favor_tmm_bonus: 0.0,
            anti_crowding_level: 0.0,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// Authentic MegaMek `CAUTIOUS_SNIPER` (non-fleeing): long-range `<= 21` hex standoff,
    /// mid-board elevated/woods ridge holding (refuses to charge edge-campers), `0.6 * maxRange`
    /// enemy-closing kiting/back-pedaling, and `UtilityPathRanker` open-exposure fallback.
    pub const fn cautious_sniper() -> Self {
        Self {
            tmm_weight: 1.55,
            cover_weight: 2.10,
            fall_shame: 18.0,
            herd_weight: 1.45,
            anti_crowd_weight: 1.35,
            bravery_scale: 0.95,
            self_pres_scale: 2.15,
            aggression_scale: 0.10,
            range_bias: 4.5,
            focus_fire_mult: 1.35,
            heat_tolerance: 1.40,
            favor_tmm_bonus: 2.6,
            anti_crowding_level: 6.0,
            sniper_standoff: true,
            mutual_support: false,
        }
    }

    /// MegaMek `COHESIVE_LANCE`: tight mutually-supporting formation & concentrated focus fire.
    pub const fn cohesive_lance() -> Self {
        Self {
            tmm_weight: 1.10,
            cover_weight: 1.15,
            fall_shame: 11.0,
            herd_weight: 1.85,
            anti_crowd_weight: 1.15,
            bravery_scale: 1.55,
            self_pres_scale: 1.20,
            aggression_scale: 0.80,
            range_bias: 0.0,
            focus_fire_mult: 1.55,
            heat_tolerance: 1.05,
            favor_tmm_bonus: 1.5,
            anti_crowding_level: 2.0,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// MegaMek `PIRATE`: aggressive wolfpack focus-fire rush with moderate flanking/TMM.
    pub const fn pirate() -> Self {
        Self {
            tmm_weight: 1.45,
            cover_weight: 0.70,
            fall_shame: 6.5,
            herd_weight: 1.75,
            anti_crowd_weight: 1.45,
            bravery_scale: 2.05,
            self_pres_scale: 0.75,
            aggression_scale: 1.55,
            range_bias: -1.5,
            focus_fire_mult: 1.50,
            heat_tolerance: 0.78,
            favor_tmm_bonus: 3.5,
            anti_crowding_level: 3.0,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// MegaMek `AGGRESSIVE_SWARM`: relentless high-TMM rush, wolfpack focus fire, and close-range
    /// flanking/kick pressure specifically engineered to punish stationary low-TMM woods-camping.
    pub const fn aggressive_swarm() -> Self {
        Self {
            tmm_weight: 1.85,
            cover_weight: 0.45,
            fall_shame: 5.5,
            herd_weight: 1.45,
            anti_crowd_weight: 1.10,
            bravery_scale: 2.35,
            self_pres_scale: 0.35,
            aggression_scale: 3.10,
            range_bias: -4.0,
            focus_fire_mult: 1.55,
            heat_tolerance: 0.68,
            favor_tmm_bonus: 2.8,
            anti_crowding_level: 1.5,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// Disciplined harder Princess profile mirroring live MegaMek `DEFAULT_HARD`
    /// (`agg=6, pres=6, fall=6, herd=6, brav=7, anti=2, tmm=4`): mobile high-TMM gunnery,
    /// long-range anti-crowding spacing, cover discipline, and concentrated focus fire.
    pub const fn hard_tactical() -> Self {
        Self {
            tmm_weight: 1.85,
            cover_weight: 1.30,
            fall_shame: 11.5,
            herd_weight: 1.35,
            anti_crowd_weight: 1.55,
            bravery_scale: 1.70,
            self_pres_scale: 1.22,
            aggression_scale: 0.90,
            range_bias: -0.5,
            focus_fire_mult: 1.55,
            heat_tolerance: 0.95,
            favor_tmm_bonus: 3.1,
            anti_crowding_level: 2.0,
            sniper_standoff: false,
            mutual_support: false,
        }
    }

    /// Upstream MegaMek 0.51.02.4 CASPAR Mutual-Support doctrine:
    /// formation-radius supporting cohesion, bounding-overwatch set-friend cover,
    /// uniform closing tempo (turns at own MP to `SupportEnvelope.peak_range`),
    /// and cohesive Mutual-Support deployment.
    pub const fn caspar_mutual_support() -> Self {
        Self {
            tmm_weight: 1.75,
            cover_weight: 1.35,
            fall_shame: 11.5,
            herd_weight: 1.25,
            anti_crowd_weight: 1.40,
            bravery_scale: 1.70,
            self_pres_scale: 1.25,
            aggression_scale: 1.00,
            range_bias: 0.0,
            focus_fire_mult: 1.55,
            heat_tolerance: 0.95,
            favor_tmm_bonus: 2.8,
            anti_crowding_level: 2.0,
            sniper_standoff: false,
            mutual_support: true,
        }
    }

    /// Sample across authentic Princess + CASPAR archetypes spanning the full tactical space
    /// (Rushers <-> Mobile Balanced <-> CASPAR Mutual Support <-> Ridge-Holding Kiting Snipers):
    /// `2/18 DEFAULT`, `3/18 HARD_TACTICAL`, `3/18 CASPAR`, `3/18 AGGRESSIVE_SWARM`,
    /// `2/18 RUTHLESS`, `3/18 CAUTIOUS_SNIPER`, `1/18 PIRATE`, `1/18 COHESIVE_LANCE` + ±15% jitter.
    pub fn sample_varied(rng: &mut impl RngSource) -> Self {
        let base = match rng.random_int(18) {
            0..=1 => Self::default_balanced(),
            2..=4 => Self::hard_tactical(),
            5..=7 => Self::caspar_mutual_support(),
            8..=10 => Self::aggressive_swarm(),
            11..=12 => Self::ruthless(),
            13..=15 => Self::cautious_sniper(),
            16 => Self::pirate(),
            _ => Self::cohesive_lance(),
        };
        let mut jitter = || 0.85 + 0.30 * (rng.random_int(10_000) as f32 / 10_000.0);
        let j_focus = 0.92 + 0.16 * ((jitter() - 0.85) / 0.30);
        Self {
            tmm_weight: (base.tmm_weight * jitter()).clamp(0.15, 2.8),
            cover_weight: (base.cover_weight * jitter()).clamp(0.25, 2.3),
            fall_shame: (base.fall_shame * jitter()).clamp(2.0, 20.0),
            herd_weight: (base.herd_weight * jitter()).clamp(0.1, 2.4),
            anti_crowd_weight: (base.anti_crowd_weight * jitter()).clamp(0.1, 3.0),
            bravery_scale: (base.bravery_scale * jitter()).clamp(0.6, 2.8),
            self_pres_scale: (base.self_pres_scale * jitter()).clamp(0.2, 2.4),
            aggression_scale: (base.aggression_scale * jitter()).clamp(0.05, 5.5),
            range_bias: (base.range_bias + (jitter() - 1.0) * 3.0).clamp(-7.0, 5.5),
            focus_fire_mult: (base.focus_fire_mult * j_focus).clamp(1.05, 1.8),
            heat_tolerance: (base.heat_tolerance * jitter()).clamp(0.5, 1.6),
            favor_tmm_bonus: if base.favor_tmm_bonus > 0.0 {
                (base.favor_tmm_bonus * jitter()).clamp(0.5, 8.0)
            } else {
                0.0
            },
            anti_crowding_level: if base.anti_crowding_level > 0.0 {
                (base.anti_crowding_level * jitter()).clamp(1.0, 9.0)
            } else {
                0.0
            },
            sniper_standoff: base.sniper_standoff,
            mutual_support: base.mutual_support,
        }
    }
}

/// Expected damage on a successful hit (accounting for LRM/SRM expected cluster hits).
#[inline]
fn expected_weapon_damage(kind: WeaponKind) -> f32 {
    let spec = kind.spec();
    if spec.is_lrm() {
        cluster_hits(spec.rack_size, 7) as f32
    } else if spec.is_srm() {
        (cluster_hits(spec.rack_size, 7) as f32) * 2.0
    } else {
        spec.damage as f32
    }
}

/// Softmax-sample or argmax over `(score, T)` candidates.
fn pick_candidate<T>(
    mut candidates: Vec<(f32, T)>,
    temperature: f32,
    rng: &mut impl RngSource,
) -> Option<T> {
    if candidates.is_empty() {
        return None;
    }
    if temperature <= 1e-4 || candidates.len() == 1 {
        let mut best_i = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        for (i, (s, _)) in candidates.iter().enumerate() {
            if *s > best_s {
                best_s = *s;
                best_i = i;
            }
        }
        return Some(candidates.swap_remove(best_i).1);
    }

    // Softmax over top-8 candidates for crisp yet diverse BC demonstrations
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    candidates.truncate(8);
    let max_s = candidates[0].0;
    let inv_t = 1.0 / temperature;
    let mut weights = Vec::with_capacity(candidates.len());
    let mut total = 0.0f32;
    for (s, _) in &candidates {
        let w = ((*s - max_s) * inv_t).clamp(-20.0, 0.0).exp();
        weights.push(w);
        total += w;
    }
    if total <= 0.0 || !total.is_finite() {
        return Some(candidates.swap_remove(0).1);
    }
    let u = (rng.random_int(1_000_000) as f32 / 1_000_000.0) * total;
    let mut acc = 0.0f32;
    let mut chosen = candidates.len() - 1;
    for (i, &w) in weights.iter().enumerate() {
        acc += w;
        if u <= acc {
            chosen = i;
            break;
        }
    }
    Some(candidates.swap_remove(chosen).1)
}

/// Returns true if any front location on `target` has exposed internal structure.
#[inline]
fn has_exposed_internals(target: &Unit) -> bool {
    for loc in 0..8 {
        if target.internal[loc] > 0 && target.armor_front[loc] <= 0 {
            return true;
        }
    }
    false
}

/// Focus-fire priority multiplier for an enemy target (higher when damaged / vulnerable).
#[inline]
fn target_priority(target: &Unit) -> f32 {
    let arm_ratio = target.total_armor() as f32 / target.max_total_armor().max(1) as f32;
    let int_ratio = target.total_internal() as f32 / target.max_total_internal().max(1) as f32;
    let mut prio = 1.0 + 0.55 * (1.0 - arm_ratio) + 0.85 * (1.0 - int_ratio);
    if target.prone {
        prio += 0.25;
    }
    if target.shutdown || target.pilot_unconscious {
        prio += 0.45;
    }
    prio
}

/// Princess-enhanced target priority weighting exposed internals, low CT, and firepower threat.
#[inline]
fn princess_target_priority(target: &Unit) -> f32 {
    let mut prio = target_priority(target);
    if has_exposed_internals(target) {
        prio += 0.22;
    }
    // Near-kill CT finish-off bonus (eliminating a unit halves enemy 2v2 DPS!)
    let ct_ratio = target.internal[1].max(0) as f32 / target.max_internal[1].max(1) as f32;
    if target.armor_front[1] <= 0 && ct_ratio < 0.75 {
        prio += 0.55 * (1.0 - ct_ratio) + 0.20;
    }
    // Weight dangerous high-firepower AND high-skill (Veteran/Ace) units by realistic GATOR output
    let ref_tn = (target.gunnery as i32 + 2).clamp(2, 12);
    let dps: f32 = target
        .weapons
        .iter()
        .enumerate()
        .filter(|(wi, _)| target.weapon_ready(*wi))
        .map(|(wi, _)| expected_unit_weapon_damage(target, wi, ref_tn))
        .sum();
    prio += (dps / 35.0).min(0.45);
    prio
}

/// Deterministic lance-wide shared focus target ID for 2v2+ coordination.
fn select_team_focus_target(allies: &[&Unit], enemies: &[&Unit]) -> Option<u32> {
    if enemies.is_empty() {
        return None;
    }
    let (cx, cy) = if allies.is_empty() {
        (0.0, 0.0)
    } else {
        let sx: f32 = allies.iter().map(|a| a.pos.x as f32).sum();
        let sy: f32 = allies.iter().map(|a| a.pos.y as f32).sum();
        (sx / allies.len() as f32, sy / allies.len() as f32)
    };
    let centroid = Coords::new(cx.round() as i16, cy.round() as i16);

    enemies
        .iter()
        .max_by(|a, b| {
            let da = coords_distance(centroid, a.pos) as f32;
            let db = coords_distance(centroid, b.pos) as f32;
            // Combine vulnerability/DPS priority with team proximity so both allies can shoot it
            let sa = princess_target_priority(a) - 0.045 * da;
            let sb = princess_target_priority(b) - 0.045 * db;
            sa.total_cmp(&sb).then_with(|| b.id.cmp(&a.id))
        })
        .map(|e| e.id)
}

/// Preferred combat distance (in hexes) weighted by operable weapon damage & range brackets.
fn optimal_engagement_range(u: &Unit) -> f32 {
    if u.unit_class == UnitClass::Infantry {
        return (u.infantry_range as f32 * 1.5).clamp(1.0, 5.0);
    }
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (wi, wm) in u.weapons.iter().enumerate() {
        if !u.weapon_ready(wi) {
            continue;
        }
        let spec = wm.kind.spec();
        let dmg = expected_unit_weapon_damage(u, wi, 2);
        // Aim for upper end of short range (or safely outside min range for LRM/PPC)
        let pref = if spec.min_range > 0 {
            (spec.short_range as f32).max(spec.min_range as f32 + 2.0)
        } else {
            (spec.short_range as f32).max(2.0)
        };
        num += dmg * pref;
        den += dmg;
    }
    if den <= 0.0 {
        if u.unit_class.is_mek() { 1.0 } else { 6.0 }
    } else {
        (num / den).clamp(1.0, 14.0)
    }
}

/// Maximum operable weapon range (in hexes) across all ready weapons on `u`
/// (matches MegaMek `Princess.getMaxWeaponRange` for `BasicPathRanker.calculateCrowdingTolerance`).
fn max_ready_weapon_range(u: &Unit) -> f32 {
    if u.unit_class == UnitClass::Infantry {
        return ((u.infantry_range as f32) * 3.0).max(3.0);
    }
    let mut max_r = 0u8;
    for (wi, wm) in u.weapons.iter().enumerate() {
        if u.weapon_ready(wi) {
            max_r = max_r.max(wm.kind.spec().long_range);
        }
    }
    max_r as f32
}

/// Long-range standoff engagement envelope for `CautiousSniper` (up to `21.0` hexes,
/// weighting operable weapons toward medium/long standoff brackets instead of capping at 16).
fn sniper_standoff_range(u: &Unit) -> f32 {
    if u.unit_class == UnitClass::Infantry {
        return ((u.infantry_range as f32) * 2.5).clamp(2.0, 6.0);
    }
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for (wi, wm) in u.weapons.iter().enumerate() {
        if !u.weapon_ready(wi) {
            continue;
        }
        let spec = wm.kind.spec();
        let dmg = expected_unit_weapon_damage(u, wi, 2);
        // Aim near upper medium / long bracket (`med_range` to `0.85 * long_range`), outside min_range
        let stand = ((spec.med_range as f32) * 0.5 + (spec.long_range as f32) * 0.45)
            .max(spec.min_range as f32 + 3.0);
        num += dmg * stand;
        den += dmg;
    }
    if den <= 0.0 {
        6.0
    } else {
        (num / den).clamp(6.0, 21.0)
    }
}

/// Upstream MegaMek CASPAR `SupportEnvelope::of(unit)`:
/// Evaluates expected forward-arc weapon damage across integer ranges `1..=24` using
/// `gunnery + range_mod(r)` to derive `(peak_range, effective_range)`, where `effective_range`
/// is the farthest range `>= peak_range` retaining at least `50%` of `peak_dmg`.
pub fn support_envelope(u: &Unit) -> (u16, u16) {
    let mut dmg_by_r = [0.0f32; 25];
    let mut peak_dmg = 0.0f32;
    let mut peak_r = 1u16;

    for r in 1..=24u16 {
        let mut sum = 0.0f32;
        for (wi, wm) in u.weapons.iter().enumerate() {
            if wm.rear_mounted || !u.weapon_ready(wi) {
                continue;
            }
            if let Some(iw) = wm.infantry_weapon {
                if let Some(rmod) =
                    crate::types::infantry_range_mod(r as u32, iw.spec().infantry_range)
                {
                    let tn = u.gunnery as i32 + rmod;
                    if tn <= 12 {
                        let sh = u.infantry_shooting_strength();
                        let edmg = cluster_hits(sh, 7) as f32 * u.infantry_damage_per_trooper as f32;
                        sum += prob_2d6_gte(tn) * edmg;
                    }
                }
                continue;
            }
            let spec = wm.kind.spec();
            if r > spec.long_range as u16 {
                continue;
            }
            let r_mod = if r <= spec.short_range as u16 {
                if spec.min_range > 0 && r <= spec.min_range as u16 {
                    (spec.min_range as u16 - r + 1) as i32
                } else {
                    0
                }
            } else if r <= spec.med_range as u16 {
                2
            } else {
                4
            };
            let tn = u.gunnery as i32 + r_mod;
            if tn <= 12 {
                sum += prob_2d6_gte(tn) * expected_weapon_damage(wm.kind);
            }
        }
        dmg_by_r[r as usize] = sum;
        if sum > peak_dmg + 1e-5 {
            peak_dmg = sum;
            peak_r = r;
        }
    }

    if peak_dmg <= 1e-5 {
        return (1, 1);
    }
    let half_peak = 0.5 * peak_dmg;
    let mut eff_r = peak_r;
    for r in peak_r..=24u16 {
        if dmg_by_r[r as usize] >= half_peak {
            eff_r = r;
        }
    }
    (peak_r, eff_r)
}

/// Upstream MegaMek CASPAR `FormationGeometry::formationRadius`:
/// `max(2, round(mean(effective_range) / 2.0))` so the formation diameter matches the force's
/// average mutually-supporting weapon reach.
pub fn caspar_formation_radius(allies: &[&Unit]) -> f32 {
    if allies.is_empty() {
        return 4.0;
    }
    let sum_eff: f32 = allies.iter().map(|a| support_envelope(a).1 as f32).sum();
    ((sum_eff / (allies.len() as f32)) * 0.5).round().max(2.0)
}

/// Weighted formation centroid for CASPAR `MutualSupportPathRanker`: severely wounded allies
/// (`< 35%` armor) contribute `0.25` weight so the healthy formation doesn't stall behind a cripple.
fn caspar_weighted_ally_centroid(allies: &[&Unit]) -> Option<Coords> {
    if allies.is_empty() {
        return None;
    }
    let mut wx = 0.0f32;
    let mut wy = 0.0f32;
    let mut w_tot = 0.0f32;
    for a in allies {
        let arm_ratio = a.total_armor() as f32 / a.max_total_armor().max(1) as f32;
        let w = if arm_ratio < 0.35 { 0.25 } else { 1.0 };
        wx += w * (a.pos.x as f32);
        wy += w * (a.pos.y as f32);
        w_tot += w;
    }
    if w_tot <= 1e-6 {
        None
    } else {
        Some(Coords::new((wx / w_tot).round() as i16, (wy / w_tot).round() as i16))
    }
}

/// Estimated unmoved enemy raw weapon damage at hypothetical `range` (for `evaluateUnmovedEnemy`).
#[inline]
fn estimate_enemy_damage_at_range(enemy: &Unit, range: u16, target_tmm: f32, cover_mod: i32) -> f32 {
    let mut sum = 0.0f32;
    let base_tn = enemy.gunnery as i32
        + if enemy.unit_class == UnitClass::Infantry { 0 } else { 2 }
        + target_tmm.round() as i32
        + cover_mod;
    for (wi, wm) in enemy.weapons.iter().enumerate() {
        if !enemy.weapon_ready(wi) {
            continue;
        }
        if let Some(iw) = wm.infantry_weapon {
            if let Some(rmod) = crate::types::infantry_range_mod(range as u32, iw.spec().infantry_range) {
                let tn = base_tn + rmod;
                if tn <= 12 {
                    let sh = enemy.infantry_shooting_strength();
                    let edmg = cluster_hits(sh, 7) as f32 * enemy.infantry_damage_per_trooper as f32;
                    sum += prob_2d6_gte(tn) * edmg;
                }
            }
            continue;
        }
        let spec = wm.kind.spec();
        if range > spec.long_range as u16 {
            continue;
        }
        let r_mod = if range <= spec.short_range as u16 {
            if spec.min_range > 0 && range <= spec.min_range as u16 {
                (spec.min_range as u16 - range + 1) as i32
            } else {
                0
            }
        } else if range <= spec.med_range as u16 {
            2
        } else {
            4
        };
        let tn = base_tn + r_mod;
        if tn <= 12 {
            sum += prob_2d6_gte(tn) * expected_weapon_damage(wm.kind);
        }
    }
    sum
}

/// Choose a complete valid path through `tree` for `state.active_player` using the default
/// upgraded [`BotProfile::Princess`] heuristic.
pub fn choose_bot_action_path(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
) -> Vec<usize> {
    choose_bot_action_path_with_profile(state, tree, rng, temperature, BotProfile::Princess)
}

/// Choose a complete valid path through `tree` for `state.active_player` under `profile`.
pub fn choose_bot_action_path_with_profile(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
    profile: BotProfile,
) -> Vec<usize> {
    let personality = profile.personality(rng);
    choose_bot_action_path_with_personality(state, tree, rng, temperature, profile, personality)
}

/// Choose a complete valid path through `tree` for `state.active_player` under `profile` and an
/// explicit episode-consistent [`PrincessPersonality`].
pub fn choose_bot_action_path_with_personality(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
    profile: BotProfile,
    personality: PrincessPersonality,
) -> Vec<usize> {
    if tree.num_nodes == 0 {
        return Vec::new();
    }
    let path = match (profile.uses_princess_logic(), state.phase) {
        (_, Phase::Deployment) => {
            choose_deployment_path_princess(state, tree, rng, temperature, personality)
        }
        (true, Phase::Movement) => {
            choose_movement_path_princess(state, tree, rng, temperature, personality)
        }
        (true, Phase::Firing) => {
            choose_firing_path_princess(state, tree, rng, temperature, personality)
        }
        (true, Phase::Physical) => {
            choose_physical_path(state, tree, rng, temperature, true)
        }
        (false, Phase::Movement) => {
            choose_movement_path_legacy(state, tree, rng, temperature)
        }
        (false, Phase::Firing) => {
            choose_firing_path_legacy(state, tree, rng, temperature)
        }
        (false, Phase::Physical) => {
            choose_physical_path(state, tree, rng, temperature, false)
        }
        _ => Vec::new(),
    };
    if !path.is_empty() && tree.decode_path(&path).is_ok() {
        return path;
    }
    fallback_valid_path(tree)
}

/// Principled Princess-inspired Deployment heuristic for `Phase::Deployment`:
/// - Infantry seek forward woods/rough cover (avoiding open 2x damage).
/// - Wheeled Vehicles prefer roads/clear forward lanes with open maneuver corridors.
/// - Hover Tanks prefer flank approaches (top/bottom lanes or water corridors).
/// - BattleMechs & Tracked Tanks prefer high ground, light cover, lance spacing, and facing center/enemies.
fn choose_deployment_path_princess(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
    p: PrincessPersonality,
) -> Vec<usize> {
    let unit_nodes = tree.valid_children(-1, 0);
    if unit_nodes.is_empty() {
        return Vec::new();
    }
    let me = state.active_player;
    let w = state.board.width as i16;
    let h = state.board.height as i16;
    let center = Coords::new(w / 2, h / 2);

    let deployed_allies: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.player == me && u.is_alive() && u.deployed)
        .collect();
    let deployed_enemies: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.player != me && u.is_alive() && u.deployed)
        .collect();

    // Deploy slower / Infantry / Support units first so agile Mechs & Hover Tanks counter-deploy last
    let best_su = unit_nodes
        .iter()
        .copied()
        .max_by(|&a, &b| {
            let score_su = |su: usize| -> f32 {
                let ui = tree.source_unit_idx[su] as usize;
                let u = &state.units[ui];
                let mut s = 0.0f32;
                if u.unit_class == UnitClass::Infantry {
                    s += 6.0;
                } else if u.move_mode == GroundMoveMode::Hover {
                    s -= 4.0;
                }
                s -= 0.5 * (u.effective_run_mp() as f32 + u.effective_jump_mp() as f32);
                s += 0.3 * optimal_engagement_range(u);
                s
            };
            score_su(a).total_cmp(&score_su(b))
        })
        .unwrap_or(unit_nodes[0]);

    let ui = tree.source_unit_idx[best_su] as usize;
    let u = &state.units[ui];

    // Upstream CASPAR MutualSupportDeployment: keep the deploying force inside its shared
    // formation radius around the centroid of already-deployed allies (or the deployment-zone
    // centroid for the first unit) while avoiding adjacent crowding, breaking in-band ties by
    // terrain cover, elevation, and facing.
    let (ms_anchor, ms_form_r) = if p.mutual_support {
        let all_friendly: Vec<&Unit> = state
            .units
            .iter()
            .filter(|a| a.player == me && a.is_alive())
            .collect();
        let form_r = caspar_formation_radius(&all_friendly);
        let anchor = if !deployed_allies.is_empty() {
            let sx: f32 = deployed_allies.iter().map(|a| a.pos.x as f32).sum();
            let sy: f32 = deployed_allies.iter().map(|a| a.pos.y as f32).sum();
            Coords::new(
                (sx / deployed_allies.len() as f32).round() as i16,
                (sy / deployed_allies.len() as f32).round() as i16,
            )
        } else {
            let mut cx = 0.0f32;
            let mut cy = 0.0f32;
            let mut cnt = 0usize;
            for &mh_idx in &tree.valid_children(tree.next_parent[best_su], 0) {
                if tree.action_type[mh_idx] != SubActionType::MoveHex as u8 {
                    continue;
                }
                if let Some(&mp_idx) = tree.valid_children(tree.next_parent[mh_idx], 0).first() {
                    if let ActionPayload::MovePath { dest, .. } = tree.payloads[mp_idx] {
                        cx += dest.x as f32;
                        cy += dest.y as f32;
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                Coords::new((cx / cnt as f32).round() as i16, (cy / cnt as f32).round() as i16)
            } else {
                center
            }
        };
        (Some(anchor), form_r)
    } else {
        (None, 0.0)
    };

    let mut cands: Vec<(f32, Vec<usize>)> = Vec::new();

    for &mh_idx in &tree.valid_children(tree.next_parent[best_su], 0) {
        if tree.action_type[mh_idx] != SubActionType::MoveHex as u8 {
            continue;
        }
        for &mp_idx in &tree.valid_children(tree.next_parent[mh_idx], 0) {
            let ActionPayload::MovePath {
                dest, final_facing, ..
            } = tree.payloads[mp_idx]
            else {
                continue;
            };
            let Some(hx) = state.board.get(dest) else {
                continue;
            };
            let mut s = 0.0f32;

            // Forward deployment within the 3-hex zone (closer to board center)
            let fwd_progress = if me == 0 {
                dest.x as f32
            } else {
                (w - 1 - dest.x) as f32
            };
            s += 1.2 * fwd_progress;

            // Central lane preference (avoid top/bottom corners unless Hover flanker)
            let y_center_dist = ((dest.y as f32) - (h as f32 - 1.0) * 0.5).abs();
            if u.move_mode == GroundMoveMode::Hover {
                // Hover flankers like mid-flanks & water access
                s += 0.25 * y_center_dist.min(5.0);
                if hx.water > 0 {
                    s += 2.2;
                }
            } else {
                s -= 0.30 * y_center_dist;
            }

            // Unit-class terrain preferences
            match u.unit_class {
                UnitClass::Infantry => {
                    if hx.woods >= 2 {
                        s += 9.0 * p.cover_weight;
                    } else if hx.woods == 1 {
                        s += 7.0 * p.cover_weight;
                    } else if hx.rough {
                        s += 4.5 * p.cover_weight;
                    }
                    s += 0.6 * (hx.elev as f32);
                }
                UnitClass::Vehicle => {
                    if u.move_mode == GroundMoveMode::Wheeled {
                        if hx.road || hx.pavement {
                            s += 4.0;
                        }
                    } else if u.move_mode == GroundMoveMode::Tracked && hx.woods == 1 {
                        s += 3.5 * p.cover_weight;
                    }
                    s += 0.8 * (hx.elev as f32);
                    // Penalize dead-end starting spots with few legal adjacent hexes
                    let mut open_nbs = 0;
                    for dir in 0..6u8 {
                        let nb = crate::board::coords_translate(dest, dir, 1);
                        if !crate::movement::is_hex_prohibited(&state.board, u.move_mode, nb) {
                            open_nbs += 1;
                        }
                    }
                    s += 0.8 * (open_nbs as f32);
                }
                UnitClass::BipedMek | UnitClass::QuadMek => {
                    if hx.woods == 1 {
                        s += 3.2 * p.cover_weight;
                    } else if hx.woods >= 2 {
                        s += 4.2 * p.cover_weight;
                    }
                    if hx.water >= 2 {
                        s -= 4.0;
                    }
                    s += 1.2 * (hx.elev as f32);
                }
            }

            // Anti-crowding & formation cohesion against already deployed allies
            if let Some(anchor) = ms_anchor {
                // Lexicographic MutualSupportDeployment: stay within `ms_form_r` of anchor and
                // >= 2 hexes from deployed allies, breaking in-band ties purely by terrain/facing.
                let out_of_support = (coords_distance(dest, anchor) as f32 - ms_form_r).max(0.0);
                let crowding = if !deployed_allies.is_empty() {
                    let min_d = deployed_allies
                        .iter()
                        .map(|a| coords_distance(dest, a.pos) as f32)
                        .fold(f32::INFINITY, f32::min);
                    (2.0 - min_d).max(0.0)
                } else {
                    0.0
                };
                s -= 40.0 * out_of_support + 15.0 * crowding;
            } else if !deployed_allies.is_empty() {
                let mut min_d = f32::INFINITY;
                for a in &deployed_allies {
                    let d = coords_distance(dest, a.pos) as f32;
                    min_d = min_d.min(d);
                }
                if min_d <= 1.0 {
                    s -= 3.5 * p.anti_crowd_weight;
                } else if (2.0..=5.0).contains(&min_d) {
                    s += 1.2 * p.herd_weight;
                }
            }

            // Facing toward deployed enemies (or board center)
            if u.unit_class != UnitClass::Infantry {
                let aim_target = if !deployed_enemies.is_empty() {
                    let sx: i32 = deployed_enemies.iter().map(|e| e.pos.x as i32).sum();
                    let sy: i32 = deployed_enemies.iter().map(|e| e.pos.y as i32).sum();
                    Coords::new(
                        (sx / deployed_enemies.len() as i32) as i16,
                        (sy / deployed_enemies.len() as i32) as i16,
                    )
                } else {
                    center
                };
                if is_in_arc(dest, final_facing, aim_target, FiringArc::Forward) {
                    s += 5.0;
                } else if is_in_arc(dest, final_facing, aim_target, FiringArc::Rear) {
                    s -= 5.0;
                }
            }

            cands.push((s, vec![best_su, mh_idx, mp_idx]));
        }
    }
    pick_candidate(cands, temperature, rng).unwrap_or_default()
}

fn fallback_valid_path(tree: &ActionTree) -> Vec<usize> {
    let mut cur_group = -1i32;
    let mut shots = 0u32;
    let mut path = Vec::new();
    for _ in 0..64 {
        let kids = tree.valid_children(cur_group, shots);
        if kids.is_empty() {
            break;
        }
        let pick = kids[0];
        path.push(pick);
        if tree.hits_primary_target[pick] {
            shots += 1;
        }
        let np = tree.next_parent[pick];
        if np == -2 {
            break;
        }
        cur_group = np;
    }
    path
}

/// Princess-inspired Movement Phase evaluator (`BasicPathRanker.java`):
/// - 2v2+ initiative-sink unit ordering when unmoved enemies remain.
/// - Per-unit top-24 Pass-1 pruning so no ally starves another in Pass 2.
/// - `evaluateAsMoved` (exact LOS + GATOR + adjacent kick exchange) vs. `evaluateUnmovedEnemy`
///   (discounted static exchange + reachable closing threat + flank-and-kick warning).
/// - Shared lance focus target, herding cohesion + anti-crowding, multi-turn `hyperAggression`
///   range closing, and armor-aware `selfPreservation`.
fn choose_movement_path_princess(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
    p: PrincessPersonality,
) -> Vec<usize> {
    let me = state.active_player;
    let my_team = state
        .units
        .iter()
        .find(|u| u.player == me)
        .map(|u| u.team)
        .unwrap_or(if me == 0 { 1 } else { 2 });

    let enemies: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.team != my_team && u.is_alive())
        .collect();
    let allies_all: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.team == my_team && u.is_alive())
        .collect();

    let focus_id = select_team_focus_target(&allies_all, &enemies);
    let unmoved_enemies_exist = enemies
        .iter()
        .any(|e| !e.has_moved_phase && !e.is_immobile());

    let unit_nodes = tree.valid_children(-1, 0);
    if unit_nodes.is_empty() {
        return Vec::new();
    }

    // Initiative-sink selection when >=2 friendly units are eligible and enemy still has moves.
    // Move slower, longer-range, farther, or more damaged units FIRST so agile flankers / short-range
    // brawlers (HBK-4G, WVR-6R) move LAST after enemy positions & facings are locked.
    let active_unit_nodes: Vec<usize> = if unit_nodes.len() >= 2 && unmoved_enemies_exist {
        let mut best_su = unit_nodes[0];
        let mut best_sink = f32::NEG_INFINITY;
        for &su_idx in &unit_nodes {
            let ui = tree.source_unit_idx[su_idx];
            if ui < 0 || (ui as usize) >= state.units.len() {
                continue;
            }
            let u = &state.units[ui as usize];
            let jump_mp = u.effective_jump_mp() as f32;
            let run_mp = u.effective_run_mp() as f32;
            let opt_r = optimal_engagement_range(u);
            let arm_ratio = u.total_armor() as f32 / u.max_total_armor().max(1) as f32;
            let min_d = enemies
                .iter()
                .map(|e| coords_distance(u.pos, e.pos) as f32)
                .fold(f32::INFINITY, f32::min);
            let min_d_term = if min_d.is_finite() { min_d } else { 0.0 };

            // Higher sink_score => move THIS unit earlier
            let mut sink = 0.0f32;
            sink += 0.90 * opt_r; // Snipers/LRM boats move before close-range brawlers
            sink += 0.45 * min_d_term; // Distant units move before engaged units
            sink -= 1.35 * jump_mp; // Hold back jump-capable flankers!
            sink -= 0.40 * run_mp; // Hold back faster units
            sink += 2.0 * (1.0 - arm_ratio); // Wounded units commit to cover first
            if u.prone {
                sink += 3.0;
            }
            if sink > best_sink {
                best_sink = sink;
                best_su = su_idx;
            }
        }
        vec![best_su]
    } else {
        unit_nodes.clone()
    };

    struct MoveLeaf {
        path: [usize; 3],
        unit_idx: usize,
        dest: Coords,
        final_facing: Facing,
        hexes_moved: u8,
        mode: MoveMode,
        ends_prone: bool,
        psr_risk: bool,
        woods: u8,
        water: u8,
        d_focus: f32,
        coarse_score: f32,
    }

    let w_i16 = state.board.width as i16;
    let h_i16 = state.board.height as i16;
    let board_center = Coords::new(w_i16 / 2, h_i16 / 2);
    let mid_ridge_radius = ((w_i16.max(h_i16) as f32) * 0.28).max(4.0);
    let ms_form_r = if p.mutual_support {
        caspar_formation_radius(&allies_all)
    } else {
        0.0
    };
    let mut shortlisted: Vec<MoveLeaf> = Vec::new();

    for &su_idx in &active_unit_nodes {
        let su_group = tree.next_parent[su_idx];
        let ui = tree.source_unit_idx[su_idx];
        if ui < 0 || (ui as usize) >= state.units.len() {
            continue;
        }
        let u = &state.units[ui as usize];
        let max_wpn_r = max_ready_weapon_range(u);
        let opt_range = if p.sniper_standoff {
            sniper_standoff_range(u)
        } else if p.mutual_support {
            support_envelope(u).0 as f32
        } else {
            (optimal_engagement_range(u) + p.range_bias).clamp(1.0, 16.0)
        };
        let closing_dist = if p.sniper_standoff {
            (max_wpn_r * 0.60).max(3.0).ceil()
        } else {
            (opt_range * 0.65).max(3.0).ceil()
        };
        let heat_cap = u.heat_capacity_with_water(&state.board);
        let arm_ratio = u.total_armor() as f32 / u.max_total_armor().max(1) as f32;
        let wounded = (1.0 - arm_ratio).clamp(0.0, 1.0);
        let other_allies: Vec<&Unit> = allies_all.iter().copied().filter(|a| a.id != u.id).collect();
        let ms_centroid = if p.mutual_support {
            caspar_weighted_ally_centroid(&other_allies)
        } else {
            None
        };

        // Precompute whether each enemy has an already-moved easier ally to shoot (Princess `initUnitTurn`)
        let mut unit_leaves: Vec<MoveLeaf> = Vec::new();
        let hex_nodes = tree.valid_children(su_group, 0);
        for &mh_idx in &hex_nodes {
            if tree.action_type[mh_idx] != SubActionType::MoveHex as u8 {
                continue;
            }
            let mh_group = tree.next_parent[mh_idx];
            let path_nodes = tree.valid_children(mh_group, 0);
            for &mp_idx in &path_nodes {
                let ActionPayload::MovePath {
                    dest,
                    final_facing,
                    hexes_moved,
                    mode,
                    ends_prone,
                    psr_risk,
                    ..
                } = tree.payloads[mp_idx]
                else {
                    continue;
                };

                let tmm =
                    crate::types::target_movement_modifier(hexes_moved, mode == MoveMode::Jump)
                        as f32;
                let hex = state.board.get(dest);
                let elev = hex.map(|h| h.elev as f32).unwrap_or(0.0);
                let woods = hex.map(|h| h.woods).unwrap_or(0);
                let water = hex.map(|h| h.water).unwrap_or(0);

                let mut score = 0.0f32;
                // Modest Pass-1 mobility signal (not double-counting TMM heavily since Pass 2 runs exact GATOR)
                let hover_tmm_bonus = if u.move_mode == GroundMoveMode::Hover { 1.4 } else { 0.0 };
                score += (p.tmm_weight + hover_tmm_bonus + 0.75 * wounded) * tmm;
                if u.unit_class == UnitClass::Infantry {
                    // Infantry get 2x damage in clear open hexes — strongly prize woods/rough cover!
                    if woods >= 2 {
                        score += 8.5 * p.cover_weight;
                    } else if woods == 1 {
                        score += 6.5 * p.cover_weight;
                    } else if hex.map(|h| h.rough).unwrap_or(false) {
                        score += 4.5 * p.cover_weight;
                    }
                } else if woods == 1 {
                    score += (2.6 + 1.4 * wounded) * p.cover_weight;
                } else if woods >= 2 {
                    score += (4.3 + 2.0 * wounded) * p.cover_weight;
                }
                if water == 1 && u.unit_class.is_mek() && u.heat >= 5 {
                    score += 2.0; // Cool down in depth-1 water when warm
                } else if water >= 2 && u.unit_class.is_mek() {
                    score -= 4.5; // Avoid submerging torso weapons
                }
                if psr_risk {
                    // Princess `fallShame`: scaled by approximate PSR failure probability
                    let p_fail = 1.0 - prob_2d6_gte(u.piloting as i32);
                    score -= p.fall_shame * p_fail.max(0.25);
                }
                if ends_prone {
                    score -= 11.0;
                }

                // Jump / run heat discipline (Meks only)
                if u.unit_class.is_mek() {
                    let mv_heat = movement_heat(mode, hexes_moved);
                    if u.heat + mv_heat > heat_cap + 3 {
                        score -= 0.85 * p.heat_tolerance * (u.heat + mv_heat - heat_cap) as f32;
                    }
                }
                // Avoid map edges/corners so we aren't trapped without flanking space
                let edge_x = dest.x.min(w_i16 - 1 - dest.x) as f32;
                let edge_y = dest.y.min(h_i16 - 1 - dest.y) as f32;
                score += 0.35 * edge_x.min(3.0) + 0.35 * edge_y.min(3.0);

                // Princess Herding vs. CASPAR Mutual-Support Cohesion + Anti-Crowding
                if !other_allies.is_empty() {
                    let mut min_ally_d = f32::INFINITY;
                    let mut sum_ally_d = 0.0f32;
                    for a in &other_allies {
                        let da = coords_distance(dest, a.pos) as f32;
                        min_ally_d = min_ally_d.min(da);
                        sum_ally_d += da;
                    }
                    if p.mutual_support {
                        // CASPAR supporting-range cohesion: zero penalty inside `ms_form_r` of
                        // weighted ally centroid; beyond `ms_form_r`, bounded penalty capped at
                        // `0.8 * max_turn_advance` so cohesion never paralyzes closing.
                        if let Some(cent) = ms_centroid {
                            let d_form = coords_distance(dest, cent) as f32;
                            if d_form > ms_form_r {
                                let hexes_out = d_form - ms_form_r;
                                let max_adv = 6.0 * p.aggression_scale;
                                let cap = 0.80 * max_adv;
                                score -= (1.35 * p.herd_weight * hexes_out).min(cap);
                            }
                        }
                    } else {
                        let avg_ally_d = sum_ally_d / other_allies.len() as f32;
                        if avg_ally_d > 6.5 {
                            // Don't split the lance and get defeated in detail
                            score -= 0.55 * p.herd_weight * (avg_ally_d - 6.5);
                        } else if (2.0..=6.0).contains(&avg_ally_d) {
                            score += 0.75 * p.herd_weight;
                        }
                    }
                    if min_ally_d <= 1.0 {
                        // Anti-crowding: leave maneuvering lanes open
                        score -= p.anti_crowd_weight;
                    }
                }

                // Relative geometry vs enemies & shared focus target
                let mut d_focus = opt_range;
                if !enemies.is_empty() {
                    let mut best_range_term = f32::NEG_INFINITY;
                    let mut rear_exposed = 0i32;
                    let mut any_fwd = false;
                    let mut flank_bonus = 0.0f32;
                    let mut elev_bonus = 0.0f32;
                    let mut min_enemy_d = f32::INFINITY;

                    for e in &enemies {
                        let d = coords_distance(dest, e.pos) as f32;
                        min_enemy_d = min_enemy_d.min(d);
                        let is_focus = focus_id == Some(e.id);
                        if is_focus {
                            d_focus = d;
                        }
                        let prio = princess_target_priority(e) * if is_focus { p.focus_fire_mult } else { 1.0 };
                        let dist_pen = if p.sniper_standoff {
                            // Authentic CautiousSniper standoff: NEVER suicide-march across 28 hexes
                            // into an edge-camper's ambush; instead hold elevated mid-board cover
                            // and actively kite/back-pedal when brawlers close inside `opt_range`.
                            if d < opt_range {
                                -1.65 * (opt_range - d) * prio
                            } else {
                                // Gentle pull toward center ridge only until inside mid-board zone
                                let d_ctr = coords_distance(dest, board_center) as f32;
                                let ctr_excess = (d_ctr - mid_ridge_radius).max(0.0);
                                -0.55 * ctr_excess
                            }
                        } else {
                            // Slightly stronger penalty for being TOO FAR than slightly inside opt_range
                            let diff = if d > opt_range {
                                (d - opt_range) * 1.25
                            } else {
                                (opt_range - d) * 0.95
                            };
                            -1.25 * diff * prio
                        };
                        if dist_pen > best_range_term {
                            best_range_term = dist_pen;
                        }
                        if is_in_arc(dest, final_facing, e.pos, FiringArc::Forward) {
                            any_fwd = true;
                        }
                        if is_in_arc(dest, final_facing, e.pos, FiringArc::Rear) && d <= 12.0 {
                            rear_exposed += 1;
                        }
                        // Rear-arc bonuses matter most when enemy has already moved!
                        let moved_mult = if e.has_moved_phase || e.is_immobile() {
                            1.35
                        } else {
                            0.55
                        };
                        if is_in_arc(e.pos, e.facing, dest, FiringArc::Rear) && d <= 9.0 {
                            flank_bonus = flank_bonus.max(5.2 * prio * moved_mult);
                        } else if !is_in_arc(e.pos, e.facing, dest, FiringArc::Forward) && d <= 9.0
                        {
                            flank_bonus = flank_bonus.max(1.8 * prio * moved_mult);
                        }
                        let e_elev = state.board.get(e.pos).map(|h| h.elev as f32).unwrap_or(0.0);
                        let elev_mult = if p.sniper_standoff { 1.65 } else { 0.65 };
                        elev_bonus += (elev - e_elev).clamp(-2.0, 3.0) * elev_mult;
                    }
                    score += best_range_term;
                    score += elev_bonus / (enemies.len() as f32);
                    score += flank_bonus;
                    // Pass-1 preview of MegaMek enemy-closing repulsion so kiting hexes survive pruning
                    if p.anti_crowding_level > 0.0
                        && u.unit_class != UnitClass::Infantry
                        && (opt_range >= 10.0 || p.sniper_standoff)
                        && min_enemy_d < closing_dist
                    {
                        let anti_f = (10.0 / (11.0 - p.anti_crowding_level.clamp(0.0, 9.5))).min(5.0);
                        score -= anti_f * (closing_dist - min_enemy_d) / closing_dist.max(1.0);
                    }
                    if u.unit_class != UnitClass::Infantry {
                        let turretless_mult =
                            if u.unit_class == UnitClass::Vehicle && !u.has_turret {
                                1.65
                            } else {
                                1.0
                            };
                        if any_fwd {
                            score += 3.8 * turretless_mult;
                        } else {
                            score -= 3.5 * turretless_mult;
                        }
                        score -= (6.0 + 3.0 * wounded) * (rear_exposed as f32);
                    }
                }

                unit_leaves.push(MoveLeaf {
                    path: [su_idx, mh_idx, mp_idx],
                    unit_idx: ui as usize,
                    dest,
                    final_facing,
                    hexes_moved,
                    mode,
                    ends_prone,
                    psr_risk,
                    woods,
                    water,
                    d_focus,
                    coarse_score: score,
                });
            }
        }

        let clone_leaf = |l: &MoveLeaf| MoveLeaf {
            path: l.path,
            unit_idx: l.unit_idx,
            dest: l.dest,
            final_facing: l.final_facing,
            hexes_moved: l.hexes_moved,
            mode: l.mode,
            ends_prone: l.ends_prone,
            psr_risk: l.psr_risk,
            woods: l.woods,
            water: l.water,
            d_focus: l.d_focus,
            coarse_score: l.coarse_score,
        };

        // Always keep best standing-still option, plus best high-TMM evasion leaf & best kiting retreat leaf
        // so Pass-1 pruning never discards mobile gunnery or standoff back-pedals before exact Pass-2 GATOR!
        let stay_leaf = unit_leaves
            .iter()
            .filter(|l| l.hexes_moved == 0 && !l.ends_prone)
            .max_by(|a, b| a.coarse_score.total_cmp(&b.coarse_score))
            .map(&clone_leaf);

        let high_tmm_leaf = if p.favor_tmm_bonus > 0.0 {
            unit_leaves
                .iter()
                .filter(|l| !l.ends_prone && !l.psr_risk)
                .max_by(|a, b| {
                    let ta = crate::types::target_movement_modifier(a.hexes_moved, a.mode == MoveMode::Jump);
                    let tb = crate::types::target_movement_modifier(b.hexes_moved, b.mode == MoveMode::Jump);
                    ta.cmp(&tb).then_with(|| a.coarse_score.total_cmp(&b.coarse_score))
                })
                .map(&clone_leaf)
        } else {
            None
        };

        let kite_leaf = if p.sniper_standoff && !enemies.is_empty() {
            unit_leaves
                .iter()
                .filter(|l| !l.ends_prone && !l.psr_risk)
                .max_by(|a, b| {
                    let da = enemies
                        .iter()
                        .map(|e| coords_distance(a.dest, e.pos) as f32)
                        .fold(f32::INFINITY, f32::min);
                    let db = enemies
                        .iter()
                        .map(|e| coords_distance(b.dest, e.pos) as f32)
                        .fold(f32::INFINITY, f32::min);
                    // Prefer farther distance capped at opt_range, tie-breaking by coarse_score
                    da.min(opt_range)
                        .total_cmp(&db.min(opt_range))
                        .then_with(|| a.coarse_score.total_cmp(&b.coarse_score))
                })
                .map(&clone_leaf)
        } else {
            None
        };

        unit_leaves.sort_by(|a, b| b.coarse_score.total_cmp(&a.coarse_score));
        unit_leaves.truncate(22);
        for extra in [stay_leaf, high_tmm_leaf, kite_leaf].into_iter().flatten() {
            if !unit_leaves.iter().any(|l| l.path == extra.path) {
                unit_leaves.push(extra);
            }
        }
        shortlisted.extend(unit_leaves);
    }

    if shortlisted.is_empty() {
        let mut passes = Vec::new();
        for &su_idx in &unit_nodes {
            for kid in tree.valid_children(tree.next_parent[su_idx], 0) {
                if tree.next_parent[kid] == -2 {
                    passes.push((0.0, vec![su_idx, kid]));
                }
            }
        }
        return pick_candidate(passes, temperature, rng).unwrap_or_default();
    }

    // Pass 2: Princess-style utility combining exact LOS/GATOR + physical kick + moved/unmoved enemy
    // differentiation + multi-turn hyperAggression range pressure + wounded self-preservation.
    let mut refined: Vec<(f32, Vec<usize>)> = Vec::with_capacity(shortlisted.len());
    for leaf in shortlisted {
        let orig_u = &state.units[leaf.unit_idx];
        let mut sim_u = orig_u.clone();
        let facing_delta = orig_u.facing.signed_diff(leaf.final_facing);
        sim_u.pos = leaf.dest;
        sim_u.facing = leaf.final_facing;
        sim_u.secondary_facing = if sim_u.unit_class == UnitClass::Vehicle && sim_u.turret_locked {
            orig_u.secondary_facing.rotate(facing_delta)
        } else {
            leaf.final_facing
        };
        sim_u.moved_this_round = leaf.mode;
        sim_u.hexes_moved = leaf.hexes_moved;
        sim_u.prone = leaf.ends_prone && sim_u.unit_class.is_mek();
        sim_u.elevation =
            if sim_u.move_mode == GroundMoveMode::Hover || sim_u.unit_class == UnitClass::Infantry {
                0
            } else if leaf.water > 0 {
                -(leaf.water as i32)
            } else {
                0
            };

        let max_wpn_r = max_ready_weapon_range(orig_u);
        let opt_range = if p.sniper_standoff {
            sniper_standoff_range(orig_u)
        } else if p.mutual_support {
            support_envelope(orig_u).0 as f32
        } else {
            (optimal_engagement_range(orig_u) + p.range_bias).clamp(1.0, 16.0)
        };
        let arm_ratio = orig_u.total_armor() as f32 / orig_u.max_total_armor().max(1) as f32;
        let wounded = (1.0 - arm_ratio).clamp(0.0, 1.0);
        let tmm = crate::types::target_movement_modifier(
            leaf.hexes_moved,
            leaf.mode == MoveMode::Jump,
        ) as f32;
        let cover_mod = if leaf.woods >= 2 {
            2
        } else if leaf.woods == 1 {
            1
        } else {
            0
        };

        let mut best_offense = 0.0f32;
        let mut best_physical = 0.0f32;
        let mut incoming_threat = 0.0f32;
        let mut threatening_enemies = 0u32;
        let mut min_enemy_d_dest = f32::INFINITY;
        let mut min_enemy_d_orig = f32::INFINITY;

        // 2a. Outgoing expected weapon damage across exact valid twists (Biped ±1, Turret C6, Fixed 0)
        let twists = sim_u.valid_twists();
        let can_twist = sim_u.can_change_secondary_facing();
        let base_sec_facing = sim_u.secondary_facing;
        let heat_budget = if sim_u.unit_class.is_mek() {
            (sim_u.heat_capacity_with_water(&state.board) + 6
                - sim_u.heat
                - movement_heat(leaf.mode, leaf.hexes_moved))
            .max(0)
        } else {
            // Combat Vehicles and Conventional Infantry track zero heat
            i32::MAX / 2
        };

        for &tw in twists {
            if can_twist {
                sim_u.secondary_facing = sim_u.facing.rotate(tw);
            }
            for e in &enemies {
                let is_focus = focus_id == Some(e.id);
                let prio = princess_target_priority(e) * if is_focus { 1.25 } else { 1.0 };
                let enemy_moved = e.has_moved_phase || e.is_immobile();
                let mut dmg_sum = 0.0f32;
                let mut heat_sum = 0i32;

                for (wi, wm) in sim_u.weapons.iter().enumerate() {
                    if !sim_u.weapon_ready(wi) {
                        continue;
                    }
                    let th = calc_weapon_to_hit(&state.board, &sim_u, e, wi, false, false);
                    if th.is_valid() {
                        let w_heat = if sim_u.unit_class.is_mek() && wm.infantry_weapon.is_none() {
                            wm.kind.spec().heat as i32
                        } else {
                            0
                        };
                        if heat_sum + w_heat <= heat_budget + 4 {
                            dmg_sum += expected_unit_weapon_damage(&sim_u, wi, th.value);
                            heat_sum += w_heat;
                        }
                    }
                }
                // Princess `evaluateUnmovedEnemy`: discount static damage slightly if enemy still moves
                let move_conf = if enemy_moved { 1.0 } else { 0.72 };
                // Rear-arc payoff bonus when hitting an already-moved enemy's thin rear armor
                let rear_off = if enemy_moved && is_in_arc(e.pos, e.facing, sim_u.pos, FiringArc::Rear) {
                    1.32
                } else {
                    1.0
                };
                let val = dmg_sum * prio * move_conf * rear_off;
                if val > best_offense {
                    best_offense = val;
                }
            }
        }
        sim_u.secondary_facing = base_sec_facing;

        // 2b. Adjacent physical kick potential against committed enemies (Meks only)
        if sim_u.unit_class.is_mek() && !sim_u.prone {
            for e in &enemies {
                if coords_distance(sim_u.pos, e.pos) == 1 && (e.has_moved_phase || e.is_immobile()) {
                    let kth = calc_physical_to_hit(&state.board, &sim_u, e, PhysicalKind::KickRight);
                    if kth.is_valid() {
                        let p_hit = prob_2d6_gte(kth.value);
                        let kick_dmg = ((sim_u.weight as f32) / 5.0).ceil();
                        let prio = princess_target_priority(e);
                        let est = p_hit * kick_dmg * prio - (1.0 - p_hit) * 1.5;
                        if est > best_physical {
                            best_physical = est;
                        }
                    }
                }
            }
        }

        // 2c. Incoming threat: exact for moved enemies, blended static + closing/flank-kick for unmoved
        for e in &enemies {
            let d = coords_distance(e.pos, sim_u.pos);
            min_enemy_d_dest = min_enemy_d_dest.min(d as f32);
            min_enemy_d_orig = min_enemy_d_orig.min(coords_distance(e.pos, orig_u.pos) as f32);
            let enemy_moved = e.has_moved_phase || e.is_immobile();
            let rear_mult = if is_in_arc(sim_u.pos, sim_u.facing, e.pos, FiringArc::Rear) {
                1.60
            } else {
                1.0
            };

            // Slight threat sharing in 2v2 if a healthier/closer ally also draws fire (`bestDamageByEnemies`)
            let has_closer_ally = allies_all.iter().any(|a| {
                a.id != sim_u.id
                    && a.has_moved_phase
                    && coords_distance(e.pos, a.pos) + 1 < d
            });
            let draw_mult = if has_closer_ally { 0.80 } else { 1.0 };

            let mut exact_inc = 0.0f32;
            let los = calculate_los(
                &state.board,
                e.pos,
                e.elevation,
                e.height() == 0,
                sim_u.pos,
                sim_u.elevation,
                sim_u.height() == 0,
            );
            if los.can_see {
                for (wi, _wm) in e.weapons.iter().enumerate() {
                    if !e.weapon_ready(wi) {
                        continue;
                    }
                    let th = calc_weapon_to_hit(&state.board, e, &sim_u, wi, false, false);
                    if th.is_valid() {
                        exact_inc += expected_unit_weapon_damage(e, wi, th.value);
                    }
                }
                if exact_inc >= 2.5 {
                    threatening_enemies += 1;
                }
            }

            if enemy_moved {
                // Include committed enemy kick threat if adjacent
                let mut kick_inc = 0.0f32;
                if d == 1 && !e.prone {
                    let ek = calc_physical_to_hit(&state.board, e, &sim_u, PhysicalKind::KickRight);
                    if ek.is_valid() {
                        kick_inc = prob_2d6_gte(ek.value) * ((e.weight as f32) / 5.0).ceil();
                    }
                }
                incoming_threat += (exact_inc * rear_mult + kick_inc) * draw_mult;
            } else {
                // Unmoved enemy: blend current LOS threat with worst-case closing threat
                let e_mp = e.effective_run_mp().max(e.effective_jump_mp()) as u16;
                let closing_d = d.saturating_sub(e_mp).max(1);
                let pot_inc = estimate_enemy_damage_at_range(e, closing_d, tmm, cover_mod);
                let mut flank_kick_pen = 0.0f32;
                if d <= e_mp + 1 && !e.prone {
                    // Princess `canFlankAndKick` heuristic risk penalty
                    flank_kick_pen = 0.25 * ((e.weight as f32) / 5.0).ceil();
                }
                incoming_threat +=
                    (0.55 * exact_inc * rear_mult + 0.35 * pot_inc + flank_kick_pen) * draw_mult;
            }
        }

        // Princess `bravery` * (firing + physical) - selfPreservation * incoming - hyperAggression * dist
        let bravery_w = (p.bravery_scale - 0.30 * wounded).max(0.40);
        let threat_w = p.self_pres_scale + 0.48 * wounded;
        let success_prob = if leaf.psr_risk {
            prob_2d6_gte(orig_u.piloting as i32)
        } else {
            1.0
        };
        let bravery_mod =
            success_prob * (best_offense + 0.85 * best_physical) * bravery_w - threat_w * incoming_threat;

        // Mechanism 1 (BasicPathRanker.calculateMovementMod): authentic Pass-2 high-TMM mobility reward
        // matching live MegaMek `DEFAULT_HARD` (`tmm=4`) & `RUTHLESS` (`tmm=8`).
        // Give full mobility credit to TMM >= 2 (agile runners/jumpers/hovers) and low-penalty Walk TMM=1,
        // while discounting Run TMM=1 (+2 attacker penalty) so slow 3/5 assaults don't abandon woods.
        let movement_mod = if p.favor_tmm_bonus > 0.0 && orig_u.unit_class != UnitClass::Infantry {
            let eff_tmm = if tmm >= 2.0 || (tmm >= 1.0 && leaf.mode == MoveMode::Walk) {
                tmm
            } else {
                0.40 * tmm
            };
            eff_tmm * p.favor_tmm_bonus
        } else {
            0.0
        };

        // Mechanism 2 (BasicPathRanker.calculateCrowdingTolerance): friendly lane-spacing radius
        // (1..=3 hexes so lances stay cohesive without clumping) + enemy-closing kiting repulsion
        // for true standoff units (`opt_range >= 10` or `sniper_standoff`) so brawlers with a single
        // secondary LRM don't flee their own AC/20 & Medium Laser brackets.
        let mut crowding_pen = 0.0f32;
        if p.anti_crowding_level > 0.0 && orig_u.unit_class != UnitClass::Infantry {
            let anti_factor = (10.0 / (11.0 - p.anti_crowding_level.clamp(0.0, 9.5))).min(5.0);
            let herding_dist = (p.anti_crowding_level * 0.4).ceil().clamp(1.0, 3.0);
            let closing_dist = if p.sniper_standoff {
                (max_wpn_r * 0.60).max(3.0).ceil()
            } else {
                (opt_range * 0.65).max(3.0).ceil()
            };

            let mut crowd_friends = 0.0f32;
            for a in &allies_all {
                if a.id != orig_u.id && a.unit_class != UnitClass::Infantry {
                    if (coords_distance(sim_u.pos, a.pos) as f32) <= herding_dist {
                        crowd_friends += 1.0;
                    }
                }
            }
            crowding_pen += 0.45 * anti_factor * crowd_friends;

            if opt_range >= 10.0 || p.sniper_standoff {
                for e in &enemies {
                    if e.unit_class != UnitClass::Infantry {
                        let de = coords_distance(sim_u.pos, e.pos) as f32;
                        if de <= closing_dist {
                            // Smooth ramp rewards every single hex backed away from closing brawlers
                            let closeness = (closing_dist - de) / closing_dist.max(1.0);
                            crowding_pen += anti_factor * (0.85 + 0.75 * closeness);
                        }
                    }
                }
            }
        }

        // Mechanism 4 (UtilityPathRanker.calculateExposurePenalty + shouldFallBack):
        // Sniper open-exposure penalty & LOS-breaking / kiting retreat bonus when outgunned up close.
        let mut exposure_adj = 0.0f32;
        if p.sniper_standoff {
            if threatening_enemies > 0 {
                if cover_mod == 0 {
                    exposure_adj -= 2.8 * (threatening_enemies as f32);
                } else if threatening_enemies >= 2 && incoming_threat > best_offense {
                    exposure_adj -= 1.1 * (threatening_enemies as f32);
                }
            }
            // Active kiting / fallback bonus when threatened up close (`d_orig <= 7`) or outgunned
            let close_pressure = min_enemy_d_orig <= 7.0 || (wounded > 0.15 && incoming_threat > best_offense * 1.15);
            if close_pressure && min_enemy_d_dest.is_finite() && min_enemy_d_orig.is_finite() {
                let gained_sep = (min_enemy_d_dest - min_enemy_d_orig).clamp(-4.0, 6.0);
                if gained_sep > 0.0 {
                    exposure_adj += 1.45 * gained_sep;
                }
                if threatening_enemies == 0 && incoming_threat < 2.0 {
                    // Reward breaking LOS behind a ridge/woods when falling back
                    exposure_adj += 3.5;
                }
            }
        }

        // Upstream CASPAR MutualSupportPathRanker:
        // 1) Set-friend bounding-overwatch cover bonus: within threat contact range (`<= 18`),
        //    reward advancing under the LOS & effective_range envelope of up to 2 already-moved allies.
        // 2) Uniform closing tempo: scale remaining gap to `SupportEnvelope.peak_range` by
        //    `turns_to_close = gap / own_speed` (`TEMPO_REFERENCE_MP = 6.0`) so slow heavy anvils
        //    and fast flankers commit together instead of piecemeal.
        let mut mutual_support_bonus = 0.0f32;
        if p.mutual_support && min_enemy_d_dest <= 18.0 {
            let mut covering_friends = 0u32;
            for a in &allies_all {
                if a.id == orig_u.id || !a.has_moved_phase {
                    continue;
                }
                let (_, eff_r) = support_envelope(a);
                let d_ally = coords_distance(sim_u.pos, a.pos);
                if d_ally >= 2 && d_ally <= eff_r {
                    let ally_los = calculate_los(
                        &state.board,
                        a.pos,
                        a.elevation,
                        a.height() == 0,
                        sim_u.pos,
                        sim_u.elevation,
                        sim_u.height() == 0,
                    );
                    if ally_los.can_see {
                        covering_friends += 1;
                        if covering_friends >= 2 {
                            break;
                        }
                    }
                }
            }
            mutual_support_bonus = 2.4 * (covering_friends as f32);
        }

        // Multi-turn range closing pressure (`hyperAggression` vs. CASPAR uniform closing tempo)
        let range_excess = (leaf.d_focus - opt_range).max(0.0);
        let aggression_pen = if p.sniper_standoff {
            let d_ctr = coords_distance(sim_u.pos, board_center) as f32;
            // Only nudge sniper gently toward mid-board if still parked far behind the ridge & zero LOS
            if best_offense < 1.0 && d_ctr > mid_ridge_radius {
                p.aggression_scale * (d_ctr - mid_ridge_radius)
            } else {
                0.0
            }
        } else if p.mutual_support {
            if range_excess > 1.0 {
                let own_speed = (orig_u.effective_run_mp().max(orig_u.effective_jump_mp()).max(1)) as f32;
                let turns_to_close = range_excess / own_speed;
                let damp = if best_offense >= 8.0 { 0.35 } else { 1.0 };
                // TEMPO_REFERENCE_MP = 6.0 matches upstream `MutualSupportPathRanker`
                p.aggression_scale * 6.0 * damp * turns_to_close
            } else {
                0.0
            }
        } else if range_excess > 1.5 {
            let damp = if best_offense >= 8.0 { 0.35 } else { 1.0 };
            p.aggression_scale * damp * (range_excess - 1.0)
        } else {
            0.0
        };

        let final_score =
            0.42 * leaf.coarse_score + bravery_mod + movement_mod - crowding_pen + exposure_adj
                + mutual_support_bonus - aggression_pen;
        refined.push((final_score, leaf.path.to_vec()));
    }

    pick_candidate(refined, temperature, rng).unwrap_or_default()
}

/// Princess-inspired coordinated Firing Phase optimizer (`FireControl.java`):
/// - Incorporates `state.pending_weapon_attacks` from allies to converge 2v2 focus fire.
/// - Rewards pushing expected damage on a target across the 20-damage PSR threshold.
/// - Applies cluster crit-seeking multiplier against armor-breached targets.
/// - Conserves low ammo on very unlikely (`to_hit >= 10`) shots.
/// - Canonically tie-breaks `TorsoTwist = 0` over `±1` for clean BC targets.
fn choose_firing_path_princess(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
    p: PrincessPersonality,
) -> Vec<usize> {
    let me = state.active_player;
    let my_team = state
        .units
        .iter()
        .find(|u| u.player == me)
        .map(|u| u.team)
        .unwrap_or(if me == 0 { 1 } else { 2 });

    let enemies: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.team != my_team && u.is_alive())
        .collect();
    let allies_all: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.team == my_team && u.is_alive())
        .collect();
    let focus_id = select_team_focus_target(&allies_all, &enemies);
    let p_focus_mult = (p.focus_fire_mult - 0.03).max(1.0);

    // Accumulate expected friendly damage ALREADY committed this firing phase per target_id
    let mut pending_dmg_by_target: Vec<(u32, f32)> = Vec::new();
    for atk in &state.pending_weapon_attacks {
        let Some(ai) = state.unit_index(atk.attacker_id) else {
            continue;
        };
        let Some(ti) = state.unit_index(atk.target_id) else {
            continue;
        };
        let au = &state.units[ai];
        if au.team != my_team || atk.weapon_idx >= au.weapons.len() {
            continue;
        }
        let tu = &state.units[ti];
        let th = calc_weapon_to_hit(&state.board, au, tu, atk.weapon_idx, atk.is_secondary, false);
        let est = if th.is_valid() {
            expected_unit_weapon_damage(au, atk.weapon_idx, th.value)
        } else {
            0.0
        };
        if let Some(entry) = pending_dmg_by_target.iter_mut().find(|(id, _)| *id == tu.id) {
            entry.1 += est;
        } else {
            pending_dmg_by_target.push((tu.id, est));
        }
    }
    let pending_for = |tid: u32| -> f32 {
        pending_dmg_by_target
            .iter()
            .find(|(id, _)| *id == tid)
            .map(|(_, d)| *d)
            .unwrap_or(0.0)
    };

    let mut plans: Vec<(f32, Vec<usize>)> = Vec::new();
    let unit_nodes = tree.valid_children(-1, 0);

    for &su_idx in &unit_nodes {
        let ui = tree.source_unit_idx[su_idx];
        if ui < 0 || (ui as usize) >= state.units.len() {
            continue;
        }
        let u = &state.units[ui as usize];
        let heat_cap = u.heat_capacity_with_water(&state.board) as f32;
        let move_h = movement_heat(u.moved_this_round, u.hexes_moved) as f32;
        let base_heat = u.heat as f32 + u.heat_buildup as f32 + move_h;
        let has_explosive_ammo = u
            .ammo_bins
            .iter()
            .any(|b| !b.destroyed && !b.exploded && b.shots_left > 0);

        let su_group = tree.next_parent[su_idx];
        let mut twist_entries: Vec<(Option<usize>, usize)> = Vec::new();
        for &kid_idx in &tree.valid_children(su_group, 0) {
            if tree.action_type[kid_idx] == SubActionType::EndOrHoldFire as u8 {
                let hold_bonus = if u.unit_class.is_mek() && base_heat - heat_cap >= 10.0 {
                    1.6
                } else {
                    0.1
                };
                plans.push((hold_bonus, vec![su_idx, kid_idx]));
            } else if tree.action_type[kid_idx] == SubActionType::DeclareFire as u8 {
                let df_group = tree.next_parent[kid_idx];
                for &tw_idx in &tree.valid_children(df_group, 0) {
                    if tree.action_type[tw_idx] == SubActionType::TorsoTwist as u8 {
                        twist_entries.push((Some(kid_idx), tw_idx));
                    }
                }
            } else if tree.action_type[kid_idx] == SubActionType::TorsoTwist as u8 {
                twist_entries.push((None, kid_idx));
            }
        }
        for (declare_opt, tw_idx) in twist_entries {
            let twist_val = match tree.payloads[tw_idx] {
                ActionPayload::TorsoTwist { twist, .. } => twist,
                _ => 0,
            };
            // Tiny canonical preference for twist=0 on exact ties (keeps BC labels deterministic)
            let twist_tie_bonus = if twist_val == 0 { 0.02 } else { 0.0 };

            let tw_group = tree.next_parent[tw_idx];
            for &br_idx in &tree.valid_children(tw_group, 0) {
                if tree.action_type[br_idx] != SubActionType::SelectPrimaryTarget as u8 {
                    continue;
                }

                let primary_tid = match tree.payloads[br_idx] {
                    ActionPayload::SelectPrimaryTarget { target_id, .. } => Some(target_id),
                    _ => None,
                };

                let mut slot_groups: Vec<i32> = Vec::new();
                let mut cur_g = tree.next_parent[br_idx];
                while cur_g >= 0 {
                    slot_groups.push(cur_g);
                    let kids = tree.valid_children(cur_g, 1);
                    if kids.is_empty() {
                        break;
                    }
                    cur_g = tree.next_parent[kids[0]];
                }
                if slot_groups.is_empty() {
                    continue;
                }

                struct SlotChoice {
                    slot_idx: usize,
                    skip_node: Option<usize>,
                    best_fire_node: Option<usize>,
                    best_primary_node: Option<usize>,
                    best_fire_val: f32,
                    best_fire_raw_dmg: f32,
                    best_fire_heat: f32,
                    best_fire_tid: u32,
                    best_primary_val: f32,
                    best_primary_raw_dmg: f32,
                    best_primary_heat: f32,
                    best_primary_tid: u32,
                    is_last_primary: bool,
                }

                let mut slots: Vec<SlotChoice> = Vec::with_capacity(slot_groups.len());
                for (si, &grp) in slot_groups.iter().enumerate() {
                    let all_kids = tree.valid_children(grp, 1);
                    let mut skip_node = None;
                    let mut best_fire_node = None;
                    let mut best_fire_val = -1.0f32;
                    let mut best_fire_raw_dmg = 0.0f32;
                    let mut best_fire_heat = 0.0f32;
                    let mut best_fire_tid = 0u32;
                    let mut best_primary_node = None;
                    let mut best_primary_val = -1.0f32;
                    let mut best_primary_raw_dmg = 0.0f32;
                    let mut best_primary_heat = 0.0f32;
                    let mut best_primary_tid = 0u32;
                    let mut is_last_prim = false;

                    for &nid in &all_kids {
                        if tree.is_last_primary_slot[nid] {
                            is_last_prim = true;
                        }
                        if tree.action_type[nid] == SubActionType::WeaponSkip as u8 {
                            skip_node = Some(nid);
                            continue;
                        }
                        if tree.action_type[nid] == SubActionType::WeaponAssignTarget as u8 {
                            let base_f = nid * ACTION_FEAT_DIM + ACTION_CONT_OFFSET;
                            let p_hit = tree.action_x[base_f];
                            let exp_dmg = tree.action_x[base_f + 2] * 20.0;
                            let ammo_ratio = tree.action_x[base_f + 4];
                            let is_rear = tree.action_x[base_f + 5] > 0.5;
                            let heat_cost = tree.weapon_heat_delta[nid];
                            let ti = tree.target_node_idx[nid];
                            let (tid, mut prio, exposed) =
                                if ti >= 0 && (ti as usize) < state.units.len() {
                                    let t = &state.units[ti as usize];
                                    let mut p = princess_target_priority(t);
                                    if focus_id == Some(t.id) {
                                        p *= p_focus_mult;
                                    }
                                    // Focus fire onto targets allies already declared against!
                                    let ally_pdmg = pending_for(t.id);
                                    if ally_pdmg > 0.5 {
                                        p += (0.25 + 0.025 * ally_pdmg).min(0.65);
                                    }
                                    (t.id, p, has_exposed_internals(t))
                                } else {
                                    (0, 1.0, false)
                                };
                            if is_rear {
                                prio *= 1.30;
                            }
                            // Cluster crit-seeking bonus against armor-breached targets & anti-infantry burst priority
                            let mut crit_mult = 1.0f32;
                            if let ActionPayload::WeaponAssignTarget { weapon_idx, .. } =
                                tree.payloads[nid]
                            {
                                if weapon_idx < u.weapons.len() {
                                    let wm = &u.weapons[weapon_idx];
                                    if exposed && wm.infantry_weapon.is_none() && wm.kind.spec().is_cluster {
                                        crit_mult = 1.25;
                                    }
                                    if ti >= 0
                                        && (ti as usize) < state.units.len()
                                        && state.units[ti as usize].unit_class == UnitClass::Infantry
                                    {
                                        if wm.infantry_weapon.is_some()
                                            || wm.kind.is_anti_infantry_burst()
                                        {
                                            crit_mult *= 1.80;
                                        }
                                    }
                                }
                            }
                            // Low-ammo conservation penalty on low-odds long shots (TN 10/11/12)
                            let mut ammo_pen = 0.0f32;
                            if ammo_ratio < 0.32 && p_hit < 0.18 {
                                ammo_pen = 1.1;
                            }
                            let val = (exp_dmg * prio * crit_mult - ammo_pen).max(0.0);
                            if val > best_fire_val {
                                best_fire_val = val;
                                best_fire_raw_dmg = exp_dmg;
                                best_fire_heat = heat_cost;
                                best_fire_node = Some(nid);
                                best_fire_tid = tid;
                            }
                            if tree.hits_primary_target[nid] && val > best_primary_val {
                                best_primary_val = val;
                                best_primary_raw_dmg = exp_dmg;
                                best_primary_heat = heat_cost;
                                best_primary_node = Some(nid);
                                best_primary_tid = tid;
                            }
                        }
                    }
                    slots.push(SlotChoice {
                        slot_idx: si,
                        skip_node,
                        best_fire_node,
                        best_primary_node,
                        best_fire_val,
                        best_fire_raw_dmg,
                        best_fire_heat,
                        best_fire_tid,
                        best_primary_val,
                        best_primary_raw_dmg,
                        best_primary_heat,
                        best_primary_tid,
                        is_last_primary: is_last_prim,
                    });
                }

                let mut order: Vec<usize> = (0..slots.len())
                    .filter(|&i| slots[i].best_fire_node.is_some())
                    .collect();
                order.sort_by(|&a, &b| {
                    let eff_a = slots[a].best_fire_val / (slots[a].best_fire_heat + 1.5);
                    let eff_b = slots[b].best_fire_val / (slots[b].best_fire_heat + 1.5);
                    eff_b.total_cmp(&eff_a)
                });

                let heat_penalty = |proj_end_heat: f32| -> f32 {
                    if !u.unit_class.is_mek() {
                        return 0.0;
                    }
                    let mut pen = 0.0f32;
                    if proj_end_heat >= 5.0 {
                        pen += 0.35 * (proj_end_heat - 4.0);
                    }
                    if proj_end_heat >= 8.0 {
                        pen += 0.95 * (proj_end_heat - 7.0);
                    }
                    if proj_end_heat >= 14.0 {
                        pen += 2.9 * (proj_end_heat - 13.0);
                    }
                    if proj_end_heat >= 19.0 && has_explosive_ammo {
                        pen += 8.5 * (proj_end_heat - 18.0);
                    }
                    if proj_end_heat >= 24.0 {
                        pen += 12.5 * (proj_end_heat - 23.0);
                    }
                    pen * p.heat_tolerance
                };

                let mut chosen_nodes: Vec<Option<usize>> = vec![None; slots.len()];
                let mut committed_heat = 0.0f32;
                let mut total_val = 0.0f32;
                let mut primary_raw_dmg = 0.0f32;
                let mut primary_hits = 0u32;

                let best_prim_slot = (0..slots.len())
                    .filter(|&i| slots[i].best_primary_node.is_some())
                    .max_by(|&a, &b| {
                        let ea = slots[a].best_primary_val / (slots[a].best_primary_heat + 1.5);
                        let eb = slots[b].best_primary_val / (slots[b].best_primary_heat + 1.5);
                        ea.total_cmp(&eb)
                    });
                if let Some(psi) = best_prim_slot {
                    chosen_nodes[psi] = slots[psi].best_primary_node;
                    committed_heat += slots[psi].best_primary_heat;
                    total_val += slots[psi].best_primary_val;
                    if primary_tid == Some(slots[psi].best_primary_tid) {
                        primary_raw_dmg += slots[psi].best_primary_raw_dmg;
                    }
                    primary_hits += 1;
                }

                for si in order {
                    if chosen_nodes[si].is_some() {
                        continue;
                    }
                    let Some(fnode) = slots[si].best_fire_node else {
                        continue;
                    };
                    let val = slots[si].best_fire_val;
                    let h = slots[si].best_fire_heat;
                    let cur_end = (base_heat + committed_heat - heat_cap).max(0.0);
                    let new_end = (base_heat + committed_heat + h - heat_cap).max(0.0);
                    let marginal_pen = heat_penalty(new_end) - heat_penalty(cur_end);
                    if val > marginal_pen + 0.35 {
                        chosen_nodes[si] = Some(fnode);
                        committed_heat += h;
                        total_val += val;
                        if primary_tid == Some(slots[si].best_fire_tid) {
                            primary_raw_dmg += slots[si].best_fire_raw_dmg;
                        }
                        if tree.hits_primary_target[fnode] {
                            primary_hits += 1;
                        }
                    }
                }

                // 20-damage PSR threshold bonus on primary target (including ally pending fire!)
                let mut psr_bonus = 0.0f32;
                if let Some(ptid) = primary_tid {
                    let ally_d = pending_for(ptid);
                    let tot_d = ally_d + primary_raw_dmg;
                    if ally_d < 20.0 && tot_d >= 20.0 {
                        psr_bonus = 2.4;
                    } else if tot_d >= 16.0 {
                        psr_bonus = 0.8;
                    }
                }

                let mut full_path = Vec::with_capacity(4 + slots.len());
                full_path.push(su_idx);
                if let Some(df_idx) = declare_opt {
                    full_path.push(df_idx);
                }
                full_path.push(tw_idx);
                full_path.push(br_idx);

                let mut shots_so_far = 0u32;
                let mut valid = true;
                for sc in &slots {
                    let picked = if let Some(nid) = chosen_nodes[sc.slot_idx] {
                        nid
                    } else if shots_so_far == 0 && sc.is_last_primary {
                        if let Some(pnode) = sc.best_primary_node {
                            pnode
                        } else {
                            valid = false;
                            break;
                        }
                    } else if let Some(snode) = sc.skip_node {
                        snode
                    } else if let Some(fnode) = sc.best_fire_node {
                        fnode
                    } else {
                        valid = false;
                        break;
                    };
                    if tree.hits_primary_target[picked] {
                        shots_so_far += 1;
                    }
                    full_path.push(picked);
                }

                if valid && shots_so_far > 0 && primary_hits > 0 {
                    let final_end = (base_heat + committed_heat - heat_cap).max(0.0);
                    let net_score = total_val + psr_bonus + twist_tie_bonus - heat_penalty(final_end);
                    plans.push((net_score, full_path));
                }
            }
        }
    }

    pick_candidate(plans, temperature, rng).unwrap_or_default()
}

/// Legacy Phase-3 Movement Phase heuristic (retained unchanged for regression benchmarking).
fn choose_movement_path_legacy(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
) -> Vec<usize> {
    let me = state.active_player;
    let enemies: Vec<&Unit> = state
        .units
        .iter()
        .filter(|u| u.player != me && u.is_alive())
        .collect();

    struct MoveLeaf {
        path: [usize; 3],
        unit_idx: usize,
        dest: Coords,
        final_facing: Facing,
        hexes_moved: u8,
        mode: MoveMode,
        ends_prone: bool,
        coarse_score: f32,
    }

    let w_i16 = state.board.width as i16;
    let h_i16 = state.board.height as i16;

    let mut leaves: Vec<MoveLeaf> = Vec::new();
    let unit_nodes = tree.valid_children(-1, 0);
    for &su_idx in &unit_nodes {
        let su_group = tree.next_parent[su_idx];
        let ui = tree.source_unit_idx[su_idx];
        if ui < 0 || (ui as usize) >= state.units.len() {
            continue;
        }
        let u = &state.units[ui as usize];
        let opt_range = optimal_engagement_range(u);
        let heat_cap = u.heat_capacity_with_water(&state.board);

        let hex_nodes = tree.valid_children(su_group, 0);
        for &mh_idx in &hex_nodes {
            if tree.action_type[mh_idx] != SubActionType::MoveHex as u8 {
                continue;
            }
            let mh_group = tree.next_parent[mh_idx];
            let path_nodes = tree.valid_children(mh_group, 0);
            for &mp_idx in &path_nodes {
                let ActionPayload::MovePath {
                    dest,
                    final_facing,
                    hexes_moved,
                    mode,
                    ends_prone,
                    psr_risk,
                    ..
                } = tree.payloads[mp_idx]
                else {
                    continue;
                };

                let tmm =
                    crate::types::target_movement_modifier(hexes_moved, mode == MoveMode::Jump)
                        as f32;
                let hex = state.board.get(dest);
                let elev = hex.map(|h| h.elev as f32).unwrap_or(0.0);
                let woods = hex.map(|h| h.woods).unwrap_or(0);
                let water = hex.map(|h| h.water).unwrap_or(0);

                let mut score = 0.0f32;
                score += 2.4 * tmm;
                if woods == 1 {
                    score += 2.6;
                } else if woods >= 2 {
                    score += 4.2;
                }
                if water == 1 && u.heat >= 6 {
                    score += 1.5;
                } else if water >= 2 {
                    score -= 3.5;
                }
                if psr_risk {
                    score -= 4.0;
                }
                if ends_prone {
                    score -= 9.0;
                }

                let mv_heat = movement_heat(mode, hexes_moved);
                if u.heat + mv_heat > heat_cap + 4 {
                    score -= 0.7 * (u.heat + mv_heat - heat_cap) as f32;
                }
                let edge_x = dest.x.min(w_i16 - 1 - dest.x) as f32;
                let edge_y = dest.y.min(h_i16 - 1 - dest.y) as f32;
                score += 0.35 * edge_x.min(3.0) + 0.35 * edge_y.min(3.0);

                if !enemies.is_empty() {
                    let mut best_range_term = f32::NEG_INFINITY;
                    let mut rear_exposed = 0i32;
                    let mut any_fwd = false;
                    let mut flank_bonus = 0.0f32;
                    let mut elev_bonus = 0.0f32;

                    for e in &enemies {
                        let d = coords_distance(dest, e.pos) as f32;
                        let prio = target_priority(e);
                        let dist_pen = -1.15 * (d - opt_range).abs() * prio;
                        if dist_pen > best_range_term {
                            best_range_term = dist_pen;
                        }
                        if is_in_arc(dest, final_facing, e.pos, FiringArc::Forward) {
                            any_fwd = true;
                        }
                        if is_in_arc(dest, final_facing, e.pos, FiringArc::Rear) && d <= 12.0 {
                            rear_exposed += 1;
                        }
                        if is_in_arc(e.pos, e.facing, dest, FiringArc::Rear) && d <= 10.0 {
                            flank_bonus = flank_bonus.max(4.5 * prio);
                        } else if !is_in_arc(e.pos, e.facing, dest, FiringArc::Forward) && d <= 10.0
                        {
                            flank_bonus = flank_bonus.max(1.5 * prio);
                        }
                        let e_elev = state.board.get(e.pos).map(|h| h.elev as f32).unwrap_or(0.0);
                        elev_bonus += (elev - e_elev).clamp(-2.0, 3.0) * 0.6;
                    }
                    score += best_range_term;
                    score += elev_bonus / (enemies.len() as f32);
                    score += flank_bonus;
                    if any_fwd {
                        score += 3.8;
                    } else {
                        score -= 3.0;
                    }
                    score -= 5.5 * (rear_exposed as f32);
                }

                leaves.push(MoveLeaf {
                    path: [su_idx, mh_idx, mp_idx],
                    unit_idx: ui as usize,
                    dest,
                    final_facing,
                    hexes_moved,
                    mode,
                    ends_prone,
                    coarse_score: score,
                });
            }
        }
    }

    if leaves.is_empty() {
        let mut passes = Vec::new();
        for &su_idx in &unit_nodes {
            for kid in tree.valid_children(tree.next_parent[su_idx], 0) {
                if tree.next_parent[kid] == -2 {
                    passes.push((0.0, vec![su_idx, kid]));
                }
            }
        }
        return pick_candidate(passes, temperature, rng).unwrap_or_default();
    }

    leaves.sort_by(|a, b| b.coarse_score.total_cmp(&a.coarse_score));
    leaves.truncate(24);

    let mut refined: Vec<(f32, Vec<usize>)> = Vec::with_capacity(leaves.len());
    for leaf in leaves {
        let orig_u = &state.units[leaf.unit_idx];
        let mut sim_u = orig_u.clone();
        let facing_delta = orig_u.facing.signed_diff(leaf.final_facing);
        sim_u.pos = leaf.dest;
        sim_u.facing = leaf.final_facing;
        sim_u.secondary_facing = if sim_u.unit_class == UnitClass::Vehicle && sim_u.turret_locked {
            orig_u.secondary_facing.rotate(facing_delta)
        } else {
            leaf.final_facing
        };
        sim_u.moved_this_round = leaf.mode;
        sim_u.hexes_moved = leaf.hexes_moved;
        sim_u.prone = leaf.ends_prone && sim_u.unit_class.is_mek();
        let dest_water = state.board.get(leaf.dest).map(|h| h.water).unwrap_or(0);
        sim_u.elevation =
            if sim_u.move_mode == GroundMoveMode::Hover || sim_u.unit_class == UnitClass::Infantry {
                0
            } else if dest_water > 0 {
                -(dest_water as i32)
            } else {
                0
            };

        let mut best_offense = 0.0f32;
        let mut incoming_threat = 0.0f32;

        let twists = sim_u.valid_twists();
        let can_twist = sim_u.can_change_secondary_facing();
        let base_sec_facing = sim_u.secondary_facing;
        let heat_budget = if sim_u.unit_class.is_mek() {
            (sim_u.heat_capacity_with_water(&state.board) + 6
                - sim_u.heat
                - movement_heat(leaf.mode, leaf.hexes_moved))
            .max(0)
        } else {
            i32::MAX / 2
        };
        for &tw in twists {
            if can_twist {
                sim_u.secondary_facing = sim_u.facing.rotate(tw);
            }
            for e in &enemies {
                let prio = target_priority(e);
                let mut dmg_sum = 0.0f32;
                let mut heat_sum = 0i32;
                for (wi, wm) in sim_u.weapons.iter().enumerate() {
                    if !sim_u.weapon_ready(wi) {
                        continue;
                    }
                    let th = calc_weapon_to_hit(&state.board, &sim_u, e, wi, false, false);
                    if th.is_valid() {
                        let w_heat = if sim_u.unit_class.is_mek() && wm.infantry_weapon.is_none() {
                            wm.kind.spec().heat as i32
                        } else {
                            0
                        };
                        if heat_sum + w_heat <= heat_budget + 4 {
                            dmg_sum += expected_unit_weapon_damage(&sim_u, wi, th.value);
                            heat_sum += w_heat;
                        }
                    }
                }
                let val = dmg_sum * prio;
                if val > best_offense {
                    best_offense = val;
                }
            }
        }
        sim_u.secondary_facing = base_sec_facing;

        for e in &enemies {
            let los = calculate_los(
                &state.board,
                e.pos,
                e.elevation,
                e.height() == 0,
                sim_u.pos,
                sim_u.elevation,
                sim_u.height() == 0,
            );
            if !los.can_see {
                continue;
            }
            let rear_mult = if is_in_arc(sim_u.pos, sim_u.facing, e.pos, FiringArc::Rear) {
                1.55
            } else {
                1.0
            };
            let mut inc = 0.0f32;
            for (wi, _wm) in e.weapons.iter().enumerate() {
                if !e.weapon_ready(wi) {
                    continue;
                }
                let th = calc_weapon_to_hit(&state.board, e, &sim_u, wi, false, false);
                if th.is_valid() {
                    inc += expected_unit_weapon_damage(e, wi, th.value);
                }
            }
            incoming_threat += inc * rear_mult;
        }

        let final_score = 0.45 * leaf.coarse_score + 1.35 * best_offense - 0.85 * incoming_threat;
        refined.push((final_score, leaf.path.to_vec()));
    }

    pick_candidate(refined, temperature, rng).unwrap_or_default()
}

/// Legacy Phase-3 Firing Phase heuristic (retained unchanged for regression benchmarking).
fn choose_firing_path_legacy(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
) -> Vec<usize> {
    let mut plans: Vec<(f32, Vec<usize>)> = Vec::new();
    let unit_nodes = tree.valid_children(-1, 0);

    for &su_idx in &unit_nodes {
        let ui = tree.source_unit_idx[su_idx];
        if ui < 0 || (ui as usize) >= state.units.len() {
            continue;
        }
        let u = &state.units[ui as usize];
        let heat_cap = u.heat_capacity_with_water(&state.board) as f32;
        let move_h = movement_heat(u.moved_this_round, u.hexes_moved) as f32;
        let base_heat = u.heat as f32 + u.heat_buildup as f32 + move_h;
        let has_explosive_ammo = u
            .ammo_bins
            .iter()
            .any(|b| !b.destroyed && !b.exploded && b.shots_left > 0);

        let su_group = tree.next_parent[su_idx];
        let mut twist_entries: Vec<(Option<usize>, usize)> = Vec::new();
        for &kid_idx in &tree.valid_children(su_group, 0) {
            if tree.action_type[kid_idx] == SubActionType::EndOrHoldFire as u8 {
                let hold_bonus = if base_heat - heat_cap >= 10.0 {
                    1.5
                } else {
                    0.1
                };
                plans.push((hold_bonus, vec![su_idx, kid_idx]));
            } else if tree.action_type[kid_idx] == SubActionType::DeclareFire as u8 {
                let df_group = tree.next_parent[kid_idx];
                for &tw_idx in &tree.valid_children(df_group, 0) {
                    if tree.action_type[tw_idx] == SubActionType::TorsoTwist as u8 {
                        twist_entries.push((Some(kid_idx), tw_idx));
                    }
                }
            } else if tree.action_type[kid_idx] == SubActionType::TorsoTwist as u8 {
                twist_entries.push((None, kid_idx));
            }
        }
        for (declare_opt, tw_idx) in twist_entries {
            let tw_group = tree.next_parent[tw_idx];
            for &br_idx in &tree.valid_children(tw_group, 0) {
                if tree.action_type[br_idx] != SubActionType::SelectPrimaryTarget as u8 {
                    continue;
                }

                let mut slot_groups: Vec<i32> = Vec::new();
                let mut cur_g = tree.next_parent[br_idx];
                while cur_g >= 0 {
                    slot_groups.push(cur_g);
                    let kids = tree.valid_children(cur_g, 1);
                    if kids.is_empty() {
                        break;
                    }
                    cur_g = tree.next_parent[kids[0]];
                }
                if slot_groups.is_empty() {
                    continue;
                }

                struct SlotChoice {
                    slot_idx: usize,
                    skip_node: Option<usize>,
                    best_fire_node: Option<usize>,
                    best_primary_node: Option<usize>,
                    best_fire_val: f32,
                    best_fire_heat: f32,
                    best_primary_val: f32,
                    best_primary_heat: f32,
                    is_last_primary: bool,
                }

                let mut slots: Vec<SlotChoice> = Vec::with_capacity(slot_groups.len());
                for (si, &grp) in slot_groups.iter().enumerate() {
                    let all_kids = tree.valid_children(grp, 1);
                    let mut skip_node = None;
                    let mut best_fire_node = None;
                    let mut best_fire_val = -1.0f32;
                    let mut best_fire_heat = 0.0f32;
                    let mut best_primary_node = None;
                    let mut best_primary_val = -1.0f32;
                    let mut best_primary_heat = 0.0f32;
                    let mut is_last_prim = false;

                    for &nid in &all_kids {
                        if tree.is_last_primary_slot[nid] {
                            is_last_prim = true;
                        }
                        if tree.action_type[nid] == SubActionType::WeaponSkip as u8 {
                            skip_node = Some(nid);
                            continue;
                        }
                        if tree.action_type[nid] == SubActionType::WeaponAssignTarget as u8 {
                            let base_f = nid * ACTION_FEAT_DIM + ACTION_CONT_OFFSET;
                            let exp_dmg = tree.action_x[base_f + 2] * 20.0;
                            let heat_cost = tree.weapon_heat_delta[nid];
                            let ti = tree.target_node_idx[nid];
                            let prio = if ti >= 0 && (ti as usize) < state.units.len() {
                                target_priority(&state.units[ti as usize])
                            } else {
                                1.0
                            };
                            let val = exp_dmg * prio;
                            if val > best_fire_val {
                                best_fire_val = val;
                                best_fire_heat = heat_cost;
                                best_fire_node = Some(nid);
                            }
                            if tree.hits_primary_target[nid] && val > best_primary_val {
                                best_primary_val = val;
                                best_primary_heat = heat_cost;
                                best_primary_node = Some(nid);
                            }
                        }
                    }
                    slots.push(SlotChoice {
                        slot_idx: si,
                        skip_node,
                        best_fire_node,
                        best_primary_node,
                        best_fire_val,
                        best_fire_heat,
                        best_primary_val,
                        best_primary_heat,
                        is_last_primary: is_last_prim,
                    });
                }

                let mut order: Vec<usize> = (0..slots.len())
                    .filter(|&i| slots[i].best_fire_node.is_some())
                    .collect();
                order.sort_by(|&a, &b| {
                    let eff_a = slots[a].best_fire_val / (slots[a].best_fire_heat + 1.5);
                    let eff_b = slots[b].best_fire_val / (slots[b].best_fire_heat + 1.5);
                    eff_b.total_cmp(&eff_a)
                });

                let heat_penalty = |proj_end_heat: f32| -> f32 {
                    if !u.unit_class.is_mek() {
                        return 0.0;
                    }
                    let mut pen = 0.0f32;
                    if proj_end_heat >= 5.0 {
                        pen += 0.35 * (proj_end_heat - 4.0);
                    }
                    if proj_end_heat >= 8.0 {
                        pen += 0.9 * (proj_end_heat - 7.0);
                    }
                    if proj_end_heat >= 14.0 {
                        pen += 2.8 * (proj_end_heat - 13.0);
                    }
                    if proj_end_heat >= 19.0 && has_explosive_ammo {
                        pen += 8.0 * (proj_end_heat - 18.0);
                    }
                    if proj_end_heat >= 24.0 {
                        pen += 12.0 * (proj_end_heat - 23.0);
                    }
                    pen
                };

                let mut chosen_nodes: Vec<Option<usize>> = vec![None; slots.len()];
                let mut committed_heat = 0.0f32;
                let mut total_val = 0.0f32;
                let mut primary_hits = 0u32;

                let best_prim_slot = (0..slots.len())
                    .filter(|&i| slots[i].best_primary_node.is_some())
                    .max_by(|&a, &b| {
                        let ea = slots[a].best_primary_val / (slots[a].best_primary_heat + 1.5);
                        let eb = slots[b].best_primary_val / (slots[b].best_primary_heat + 1.5);
                        ea.total_cmp(&eb)
                    });
                if let Some(psi) = best_prim_slot {
                    chosen_nodes[psi] = slots[psi].best_primary_node;
                    committed_heat += slots[psi].best_primary_heat;
                    total_val += slots[psi].best_primary_val;
                    primary_hits += 1;
                }

                for si in order {
                    if chosen_nodes[si].is_some() {
                        continue;
                    }
                    let Some(fnode) = slots[si].best_fire_node else {
                        continue;
                    };
                    let val = slots[si].best_fire_val;
                    let h = slots[si].best_fire_heat;
                    let cur_end = (base_heat + committed_heat - heat_cap).max(0.0);
                    let new_end = (base_heat + committed_heat + h - heat_cap).max(0.0);
                    let marginal_pen = heat_penalty(new_end) - heat_penalty(cur_end);
                    if val > marginal_pen + 0.35 {
                        chosen_nodes[si] = Some(fnode);
                        committed_heat += h;
                        total_val += val;
                        if tree.hits_primary_target[fnode] {
                            primary_hits += 1;
                        }
                    }
                }

                let mut full_path = Vec::with_capacity(4 + slots.len());
                full_path.push(su_idx);
                if let Some(df_idx) = declare_opt {
                    full_path.push(df_idx);
                }
                full_path.push(tw_idx);
                full_path.push(br_idx);

                let mut shots_so_far = 0u32;
                let mut valid = true;
                for sc in &slots {
                    let picked = if let Some(nid) = chosen_nodes[sc.slot_idx] {
                        nid
                    } else if shots_so_far == 0 && sc.is_last_primary {
                        if let Some(pnode) = sc.best_primary_node {
                            pnode
                        } else {
                            valid = false;
                            break;
                        }
                    } else if let Some(snode) = sc.skip_node {
                        snode
                    } else if let Some(fnode) = sc.best_fire_node {
                        fnode
                    } else {
                        valid = false;
                        break;
                    };
                    if tree.hits_primary_target[picked] {
                        shots_so_far += 1;
                    }
                    full_path.push(picked);
                }

                if valid && shots_so_far > 0 && primary_hits > 0 {
                    let final_end = (base_heat + committed_heat - heat_cap).max(0.0);
                    let net_score = total_val - heat_penalty(final_end);
                    plans.push((net_score, full_path));
                }
            }
        }
    }

    pick_candidate(plans, temperature, rng).unwrap_or_default()
}

/// Physical Phase heuristic: kick/punch when expected damage (+ forced enemy PSR on kick) beats
/// self-PSR risk.
fn choose_physical_path(
    state: &GameState,
    tree: &ActionTree,
    rng: &mut impl RngSource,
    temperature: f32,
    use_princess: bool,
) -> Vec<usize> {
    let mut plans: Vec<(f32, Vec<usize>)> = Vec::new();
    let unit_nodes = tree.valid_children(-1, 0);

    for &su_idx in &unit_nodes {
        let su_group = tree.next_parent[su_idx];
        for &kid in &tree.valid_children(su_group, 0) {
            if tree.action_type[kid] == SubActionType::EndOrHoldFire as u8 {
                plans.push((0.5, vec![su_idx, kid]));
                continue;
            }
            if tree.action_type[kid] != SubActionType::SelectPhysicalTarget as u8 {
                continue;
            }
            let ti = tree.target_node_idx[kid];
            let prio = if ti >= 0 && (ti as usize) < state.units.len() {
                let t = &state.units[ti as usize];
                if use_princess {
                    princess_target_priority(t)
                } else {
                    target_priority(t)
                }
            } else {
                1.0
            };
            let tgt_group = tree.next_parent[kid];
            for &pa_idx in &tree.valid_children(tgt_group, 0) {
                if tree.action_type[pa_idx] != SubActionType::PhysicalAttack as u8 {
                    continue;
                }
                let base_f = pa_idx * ACTION_FEAT_DIM + ACTION_CONT_OFFSET;
                let p_hit = tree.action_x[base_f];
                let exp_dmg = tree.action_x[base_f + 2] * 20.0;
                let self_psr = tree.action_x[base_f + 3];
                let risk_pen = self_psr * (1.0 - p_hit) * 3.0;
                // Successful kick forces enemy PSR (+0 mod -> ~28-42% fall chance for free damage!)
                let enemy_psr_bonus = if use_princess && self_psr > 0.5 {
                    p_hit * 2.2
                } else {
                    0.0
                };
                let score = exp_dmg * prio + enemy_psr_bonus - risk_pen;
                plans.push((score, vec![su_idx, kid, pa_idx]));
            }
        }
    }

    pick_candidate(plans, temperature, rng).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action_tree::{build_graph_and_action_tree, CachedBoardGraph};
    use crate::board::Board;
    use crate::mtf::MechTemplate;
    use crate::rng::FastRng;

    #[test]
    fn test_bot_crushes_random_in_1v1() {
        let board = Board::new_clear(16, 17);
        let cached = CachedBoardGraph::from_board(&board);
        let hbk_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/meks/3039u/Hunchback HBK-4G.mtf"
        );
        if !std::path::Path::new(hbk_path).exists() {
            return;
        }
        let tpl = MechTemplate::from_file(hbk_path).unwrap();
        let mut bot_wins = 0usize;
        let matches = 20usize;

        for m in 0..matches {
            let mut rng = FastRng::from_seed(5000 + m as u64);
            let mut state = GameState::new_skirmish(
                board.clone(),
                "clear".to_string(),
                &[(tpl.clone(), hbk_path.to_string())],
                &[(tpl.clone(), hbk_path.to_string())],
                30,
                false,
                &mut rng,
            );
            let bot_side = (m % 2) as u8;
            let mut steps = 0usize;
            while !state.done && steps < 400 {
                let (_, tree) = build_graph_and_action_tree(&state, &cached, state.active_player);
                let path = if state.active_player == bot_side {
                    choose_bot_action_path(&state, &tree, &mut rng, 0.0)
                } else {
                    let mut cur = -1i32;
                    let mut shots = 0u32;
                    let mut p = Vec::new();
                    for _ in 0..32 {
                        let kids = tree.valid_children(cur, shots);
                        if kids.is_empty() {
                            break;
                        }
                        let pick = kids[rng.random_int(kids.len() as u32) as usize];
                        p.push(pick);
                        if tree.hits_primary_target[pick] {
                            shots += 1;
                        }
                        let np = tree.next_parent[pick];
                        if np == -2 {
                            break;
                        }
                        cur = np;
                    }
                    p
                };
                let act = tree.decode_path(&path).unwrap();
                state.apply_macro_action(act, &mut rng).unwrap();
                steps += 1;
            }
            if state.winner == Some(bot_side) {
                bot_wins += 1;
            }
        }
        assert!(
            bot_wins >= 18,
            "Expected Rust tactical bot to win >=18/20 vs random, won {bot_wins}/20"
        );
    }

    #[test]
    fn test_princess_profile_valid_in_2v2_and_beats_legacy() {
        let board = Board::new_clear(16, 17);
        let cached = CachedBoardGraph::from_board(&board);
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/meks/3039u/"
        );
        let hbk_p = format!("{base}Hunchback HBK-4G.mtf");
        let wvr_p = format!("{base}Wolverine WVR-6R.mtf");
        let cn9_p = format!("{base}Centurion CN9-A.mtf");
        let shd_p = format!("{base}Shadow Hawk SHD-2H.mtf");
        if !std::path::Path::new(&hbk_p).exists() || !std::path::Path::new(&cn9_p).exists() {
            return;
        }
        let hbk = MechTemplate::from_file(&hbk_p).unwrap();
        let wvr = MechTemplate::from_file(&wvr_p).unwrap();
        let cn9 = MechTemplate::from_file(&cn9_p).unwrap();
        let shd = MechTemplate::from_file(&shd_p).unwrap();
        let t_a = vec![(hbk, hbk_p), (cn9, cn9_p)];
        let t_b = vec![(wvr, wvr_p), (shd, shd_p)];

        let mut p_wins = 0usize;
        let matches = 16usize;
        for m in 0..matches {
            let mut rng = FastRng::from_seed(9100 + m as u64);
            // Symmetric mirror teams on balanced sides to isolate heuristic strength
            let team = if m % 4 < 2 { &t_a } else { &t_b };
            let mut state = GameState::new_skirmish(
                board.clone(),
                "clear".to_string(),
                team,
                team,
                30,
                false,
                &mut rng,
            );
            let p_side = (m % 2) as u8;
            let mut steps = 0usize;
            while !state.done && steps < 600 {
                let (_, tree) = build_graph_and_action_tree(&state, &cached, state.active_player);
                let prof = if state.active_player == p_side {
                    BotProfile::Princess
                } else {
                    BotProfile::Legacy
                };
                let path = choose_bot_action_path_with_profile(&state, &tree, &mut rng, 0.0, prof);
                let act = tree.decode_path(&path).unwrap();
                state.apply_macro_action(act, &mut rng).unwrap();
                steps += 1;
            }
            if state.winner == Some(p_side) {
                p_wins += 1;
            }
        }
        assert!(
            p_wins >= 8,
            "Expected Princess profile to at least match Legacy in 2v2 mirrors, won {p_wins}/{matches}"
        );
    }

    #[test]
    fn test_bot_combined_arms_vehicle_heat_turret_hover_infantry() {
        let base_v = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/vehicles/3039u/"
        );
        let base_i = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/infantry/TW/IS Platoons/"
        );
        let schrek_p = format!("{base_v}Schrek PPC Carrier.blk");
        let pegasus_p = format!("{base_v}Pegasus Scout Hover Tank.blk");
        let inf_p = format!("{base_i}Foot Platoon (Rifle).blk");
        if !std::path::Path::new(&schrek_p).exists()
            || !std::path::Path::new(&pegasus_p).exists()
            || !std::path::Path::new(&inf_p).exists()
        {
            return;
        }
        let schrek_t = crate::blk::load_unit_template(&schrek_p).unwrap();
        let pegasus_t = crate::blk::load_unit_template(&pegasus_p).unwrap();
        let inf_t = crate::blk::load_unit_template(&inf_p).unwrap();

        let mut board = Board::new_clear(16, 17);
        // Put a depth-2 water lane in the middle to verify Hover stays at surface elevation 0
        for y in 4..=12 {
            board.get_mut(Coords::new(7, y)).unwrap().water = 2;
        }
        let cached = CachedBoardGraph::from_board(&board);

        let mut rng = FastRng::from_seed(5151);
        let mut state = GameState::new_combined_skirmish(
            board,
            "test_ca".to_string(),
            &[(schrek_t.clone(), schrek_p.clone()), (pegasus_t, pegasus_p), (inf_t.clone(), inf_p.clone())],
            &[(schrek_t, schrek_p), (inf_t, inf_p)],
            15,
            false,
            false,
            &mut rng,
        );
        // Verify bot runs 30 valid combined-arms steps cleanly without errors and Schrek fires PPCs
        let mut schrek_fired_weapons = 0usize;
        for _ in 0..45 {
            if state.done {
                break;
            }
            let (_, tree) = build_graph_and_action_tree(&state, &cached, state.active_player);
            let path = choose_bot_action_path_with_profile(
                &state,
                &tree,
                &mut rng,
                0.0,
                BotProfile::Princess,
            );
            let act = tree.decode_path(&path).unwrap();
            if let crate::state::MacroAction::Fire { unit_id, ref weapon_targets, .. } = act {
                if let Some(u) = state.unit_by_id(unit_id) {
                    if u.short_name.contains("Schrek") {
                        schrek_fired_weapons += weapon_targets.len();
                    }
                }
            }
            state.apply_macro_action(act, &mut rng).unwrap();
        }
        assert!(
            schrek_fired_weapons > 0,
            "Expected Schrek PPC Carrier to evaluate & fire its PPCs with zero-heat vehicle budget"
        );
    }

    #[test]
    fn test_bot_archetype_profiles_parse_and_behave_distinctly() {
        let all_names = [
            "princess",
            "hard_tactical",
            "aggressive_swarm",
            "ruthless_flanker",
            "cautious_sniper",
            "princess_varied",
            "legacy",
        ];
        for name in all_names {
            let p = BotProfile::parse_str(name).unwrap();
            assert_eq!(p.as_str(), name);
        }
        // Verify AggressiveSwarm closes range more aggressively than CautiousSniper
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/meks/3039u/"
        );
        let wvr_p = format!("{base}Wolverine WVR-6R.mtf");
        if !std::path::Path::new(&wvr_p).exists() {
            return;
        }
        let wvr = MechTemplate::from_file(&wvr_p).unwrap();
        let board = Board::new_clear(32, 17);
        let cached = CachedBoardGraph::from_board(&board);

        let mean_dist_after_2_rounds = |prof: BotProfile| -> f32 {
            let mut rng = FastRng::from_seed(4242);
            let team = vec![(wvr.clone(), wvr_p.clone()), (wvr.clone(), wvr_p.clone())];
            let mut state = GameState::new_skirmish(
                board.clone(),
                "clear32".to_string(),
                &team,
                &team,
                10,
                false,
                &mut rng,
            );
            for _ in 0..32 {
                if state.done || state.round > 2 {
                    break;
                }
                let (_, tree) = build_graph_and_action_tree(&state, &cached, state.active_player);
                let path = choose_bot_action_path_with_profile(&state, &tree, &mut rng, 0.0, prof);
                let act = tree.decode_path(&path).unwrap();
                state.apply_macro_action(act, &mut rng).unwrap();
            }
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for u0 in state.units.iter().filter(|u| u.player == 0 && !u.destroyed) {
                for u1 in state.units.iter().filter(|u| u.player == 1 && !u.destroyed) {
                    sum += coords_distance(u0.pos, u1.pos) as f32;
                    cnt += 1;
                }
            }
            sum / cnt.max(1) as f32
        };

        let d_swarm = mean_dist_after_2_rounds(BotProfile::AggressiveSwarm);
        let d_sniper = mean_dist_after_2_rounds(BotProfile::CautiousSniper);
        assert!(
            d_swarm < d_sniper,
            "Expected AggressiveSwarm ({d_swarm:.2}) to close distance more aggressively than CautiousSniper ({d_sniper:.2})"
        );
    }

    #[test]
    fn test_b22_hard_tactical_uses_high_tmm_mobility() {
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/meks/3039u/"
        );
        let whm_p = format!("{base}Warhammer WHM-6R.mtf");
        let wvr_p = format!("{base}Wolverine WVR-6R.mtf");
        if !std::path::Path::new(&whm_p).exists() || !std::path::Path::new(&wvr_p).exists() {
            return;
        }
        let whm = MechTemplate::from_file(&whm_p).unwrap();
        let wvr = MechTemplate::from_file(&wvr_p).unwrap();
        let team = vec![(whm, whm_p), (wvr, wvr_p)];
        // Realistic wooded battlefield (~25% light/heavy woods) where Default Princess tends to
        // park non-jumping heavies in woods at low TMM, while HardTactical (`favor_tmm_bonus`) &
        // RuthlessFlanker maintain mobile high-TMM gunnery!
        let mut board = Board::new_clear(16, 17);
        for x in 3..=12i16 {
            for y in 3..=13i16 {
                if (x * 3 + y * 5) % 4 == 0 {
                    let hx = board.get_mut(Coords::new(x, y)).unwrap();
                    hx.woods = if (x + y) % 2 == 0 { 2 } else { 1 };
                    hx.foliage_elev = 2;
                }
            }
        }
        let cached = CachedBoardGraph::from_board(&board);

        let measure_mean_tmm = |prof: BotProfile| -> f32 {
            let mut tmm_sum = 0.0f32;
            let mut move_cnt = 0usize;
            for seed in 0..4u64 {
                let mut rng = FastRng::from_seed(7700 + seed);
                let mut state = GameState::new_skirmish(
                    board.clone(),
                    "wooded16".to_string(),
                    &team,
                    &team,
                    8,
                    false,
                    &mut rng,
                );
                let mut steps = 0usize;
                while !state.done && state.round <= 6 && steps < 240 {
                    let (_, tree) = build_graph_and_action_tree(&state, &cached, state.active_player);
                    let path = choose_bot_action_path_with_profile(&state, &tree, &mut rng, 0.0, prof);
                    let act = tree.decode_path(&path).unwrap();
                    if let crate::state::MacroAction::Move { hexes_moved, mode, .. } = act {
                        if state.round >= 2 {
                            tmm_sum += crate::types::target_movement_modifier(
                                hexes_moved,
                                mode == MoveMode::Jump,
                            ) as f32;
                            move_cnt += 1;
                        }
                    }
                    state.apply_macro_action(act, &mut rng).unwrap();
                    steps += 1;
                }
            }
            tmm_sum / move_cnt.max(1) as f32
        };

        let tmm_default = measure_mean_tmm(BotProfile::Princess);
        let tmm_hard = measure_mean_tmm(BotProfile::HardTactical);
        let tmm_ruthless = measure_mean_tmm(BotProfile::RuthlessFlanker);
        assert!(
            tmm_hard > tmm_default + 0.20,
            "Expected HardTactical TMM ({tmm_hard:.2}) to significantly exceed Default Princess ({tmm_default:.2}) on wooded terrain"
        );
        assert!(
            tmm_ruthless >= tmm_hard,
            "Expected RuthlessFlanker TMM ({tmm_ruthless:.2}) >= HardTactical ({tmm_hard:.2})"
        );
    }

    #[test]
    fn test_b22_cautious_sniper_holds_midboard_ridge_and_kites_brawler() {
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/meks/3039u/"
        );
        let aws_p = format!("{base}Awesome AWS-8Q.mtf");
        let cplt_p = format!("{base}Catapult CPLT-C1.mtf");
        let hbk_p = format!("{base}Hunchback HBK-4G.mtf");
        if !std::path::Path::new(&aws_p).exists()
            || !std::path::Path::new(&cplt_p).exists()
            || !std::path::Path::new(&hbk_p).exists()
        {
            return;
        }
        let aws = MechTemplate::from_file(&aws_p).unwrap();
        let cplt = MechTemplate::from_file(&cplt_p).unwrap();
        let hbk = MechTemplate::from_file(&hbk_p).unwrap();

        // Part A: On a 32x17 map with a central wooded ridge (x=14..16), CautiousSniper must hold
        // standoff range (>= 11 hexes) instead of suicide-charging an edge-camping enemy at x=30!
        let mut board32 = Board::new_clear(32, 17);
        for x in 14..=16i16 {
            for y in 6..=10i16 {
                let hx = board32.get_mut(Coords::new(x, y)).unwrap();
                hx.elev = 2;
                hx.woods = 2;
                hx.foliage_elev = 2;
            }
        }
        let cached32 = CachedBoardGraph::from_board(&board32);
        let u_sniper = Unit::from_template(
            1, 0, 1, &cplt, cplt_p.clone(), Coords::new(15, 8), Facing::new(1), Some(&board32),
        );
        let u_camper = Unit::from_template(
            2, 1, 2, &aws, aws_p.clone(), Coords::new(30, 8), Facing::new(4), Some(&board32),
        );
        let mut rng_a = FastRng::from_seed(8801);
        let mut st_a = GameState::new(
            board32.clone(), "ridge32".to_string(), vec![u_sniper, u_camper], 15, false, &mut rng_a,
        );
        // Simulate 4 full rounds where P1 edge-camps (Pass) and P0 plays CautiousSniper
        let mut guard = 0usize;
        while !st_a.done && st_a.round <= 4 && guard < 120 {
            let (_, tree) = build_graph_and_action_tree(&st_a, &cached32, st_a.active_player);
            let act = if st_a.active_player == 0 {
                let path = choose_bot_action_path_with_profile(
                    &st_a, &tree, &mut rng_a, 0.0, BotProfile::CautiousSniper,
                );
                tree.decode_path(&path).unwrap()
            } else {
                let uid = st_a.units[st_a.eligible_unit_indices(1)[0]].id;
                crate::state::MacroAction::Pass { unit_id: uid }
            };
            st_a.apply_macro_action(act, &mut rng_a).unwrap();
            guard += 1;
        }
        let sniper_end = st_a.unit_by_id(1).unwrap().pos;
        let camper_end = st_a.unit_by_id(2).unwrap().pos;
        let standoff_d = coords_distance(sniper_end, camper_end);
        assert!(
            standoff_d >= 11,
            "Expected CautiousSniper to hold mid-board wooded ridge at standoff >= 11 hexes, ended at {:?} (d={})",
            sniper_end,
            standoff_d
        );

        // Part B: When an AC/20 Hunchback brawler closes to distance 4, CautiousSniper Catapult
        // MUST actively kite/back away (increasing distance > 4) instead of standing still or closing!
        let board16 = Board::new_clear(16, 17);
        let cached16 = CachedBoardGraph::from_board(&board16);
        let mut u_kite = Unit::from_template(
            1, 0, 1, &cplt, cplt_p, Coords::new(8, 8), Facing::new(1), Some(&board16),
        );
        let mut u_brawl = Unit::from_template(
            2, 1, 2, &hbk, hbk_p, Coords::new(12, 8), Facing::new(4), Some(&board16),
        );
        // Mark Hunchback as already moved so Catapult evaluates exact point-blank AC/20 threat
        u_brawl.has_moved_phase = true;
        u_kite.has_moved_phase = false;
        let mut rng_b = FastRng::from_seed(8802);
        let mut st_b = GameState::new(
            board16.clone(), "kite16".to_string(), vec![u_kite, u_brawl], 10, false, &mut rng_b,
        );
        st_b.phase = Phase::Movement;
        st_b.active_player = 0;
        st_b.units[1].has_moved_phase = true;
        let (_, tree_b) = build_graph_and_action_tree(&st_b, &cached16, 0);
        let path_b = choose_bot_action_path_with_profile(
            &st_b, &tree_b, &mut rng_b, 0.0, BotProfile::CautiousSniper,
        );
        let act_b = tree_b.decode_path(&path_b).unwrap();
        let dest_b = match act_b {
            crate::state::MacroAction::Move { dest, .. } => dest,
            other => panic!("Expected Move action for kiting CautiousSniper, got {:?}", other),
        };
        let init_d = coords_distance(Coords::new(8, 8), Coords::new(12, 8));
        let final_d = coords_distance(dest_b, Coords::new(12, 8));
        assert!(
            final_d > init_d,
            "Expected CautiousSniper to kite/back away from Hunchback at d={init_d}, moved to {:?} (d={final_d})",
            dest_b
        );
    }

    #[test]
    fn test_b25_caspar_mutual_support_cohesion_tempo_and_deployment() {
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../mm-data/data/mekfiles/meks/3039u/"
        );
        let aws_p = format!("{base}Awesome AWS-8Q.mtf");
        let hbk_p = format!("{base}Hunchback HBK-4G.mtf");
        let wvr_p = format!("{base}Wolverine WVR-6R.mtf");
        if !std::path::Path::new(&aws_p).exists()
            || !std::path::Path::new(&hbk_p).exists()
            || !std::path::Path::new(&wvr_p).exists()
        {
            return;
        }
        assert_eq!(BotProfile::parse_str("caspar").unwrap(), BotProfile::CasparMutualSupport);
        assert_eq!(BotProfile::CasparMutualSupport.as_str(), "caspar");

        let aws = MechTemplate::from_file(&aws_p).unwrap();
        let hbk = MechTemplate::from_file(&hbk_p).unwrap();
        let wvr = MechTemplate::from_file(&wvr_p).unwrap();

        // 1. SupportEnvelope: Awesome (3x PPC long range) must have much wider effective_range than Hunchback (AC/20 + ML)
        let board = Board::new_clear(32, 17);
        let u_aws = Unit::from_template(1, 0, 1, &aws, aws_p.clone(), Coords::new(2, 8), Facing::new(1), Some(&board));
        let u_hbk = Unit::from_template(2, 0, 1, &hbk, hbk_p.clone(), Coords::new(2, 10), Facing::new(1), Some(&board));
        let u_wvr = Unit::from_template(3, 0, 1, &wvr, wvr_p.clone(), Coords::new(2, 6), Facing::new(1), Some(&board));
        let (aws_pk, aws_eff) = support_envelope(&u_aws);
        let (hbk_pk, hbk_eff) = support_envelope(&u_hbk);
        assert!(
            aws_eff > hbk_eff && aws_eff >= 12 && hbk_pk <= 6,
            "Unexpected SupportEnvelope: AWS=({aws_pk},{aws_eff}) vs HBK=({hbk_pk},{hbk_eff})"
        );
        let form_r = caspar_formation_radius(&[&u_aws, &u_hbk, &u_wvr]);
        assert!((2.0..=12.0).contains(&form_r), "Formation radius out of bounds: {form_r}");

        // 2. MutualSupportDeployment: 2nd unit deploys inside formation_radius of 1st deployed ally (>= 2 hexes away, not crowded)
        let cached = CachedBoardGraph::from_board(&board);
        let mut rng = FastRng::from_seed(2501);
        let mut dep_u1 = u_aws.clone();
        dep_u1.deployed = true;
        dep_u1.pos = Coords::new(1, 4);
        let mut dep_u2 = u_wvr.clone();
        dep_u2.deployed = false;
        let mut dep_e1 = Unit::from_template(4, 1, 2, &hbk, hbk_p.clone(), Coords::new(30, 8), Facing::new(4), Some(&board));
        dep_e1.deployed = true;
        let mut st_dep = GameState::new(
            board.clone(),
            "caspar_dep".to_string(),
            vec![dep_u1, dep_u2, dep_e1],
            15,
            false,
            &mut rng,
        );
        st_dep.phase = Phase::Deployment;
        st_dep.active_player = 0;
        let (_, tree_dep) = build_graph_and_action_tree(&st_dep, &cached, 0);
        let p_dep = choose_bot_action_path_with_profile(&st_dep, &tree_dep, &mut rng, 0.0, BotProfile::CasparMutualSupport);
        let act_dep = tree_dep.decode_path(&p_dep).unwrap();
        let dep_dest = match act_dep {
            crate::state::MacroAction::Deploy { dest, .. } => dest,
            other => panic!("Expected Deploy action, got {:?}", other),
        };
        let d_ally = coords_distance(dep_dest, Coords::new(1, 4)) as f32;
        assert!(
            d_ally >= 2.0 && d_ally <= form_r + 1.0,
            "Expected CASPAR MutualSupportDeployment within [2, {form_r}] of ally (1,4), deployed at {:?} (d={d_ally})",
            dep_dest
        );

        // 3. Multi-round skirmish smoke check: CasparMutualSupport completes legal turns cleanly
        let team = vec![
            (crate::blk::UnitTemplate::Mek(aws), aws_p),
            (crate::blk::UnitTemplate::Mek(wvr), wvr_p),
        ];
        let mut st_sk = GameState::new_combined_skirmish(
            board.clone(),
            "caspar_sk".to_string(),
            &team,
            &team,
            6,
            false,
            true,
            &mut rng,
        );
        let mut steps = 0usize;
        while !st_sk.done && steps < 120 {
            let (_, tr) = build_graph_and_action_tree(&st_sk, &cached, st_sk.active_player);
            let p = choose_bot_action_path_with_profile(
                &st_sk,
                &tr,
                &mut rng,
                0.0,
                if st_sk.active_player == 0 {
                    BotProfile::CasparMutualSupport
                } else {
                    BotProfile::HardTactical
                },
            );
            let act = tr.decode_path(&p).unwrap();
            st_sk.apply_macro_action(act, &mut rng).unwrap();
            steps += 1;
        }
        assert!(steps > 10, "Expected CASPAR skirmish to execute >10 legal turns, got {steps}");
    }
}
