//! Complete 3025 IntroTech Classic BattleTech `GameState` state machine:
//! Initiative -> Movement -> Simultaneous Firing -> Simultaneous Physical -> Heat -> End/Victory,
//! with zero-sum BV/VP rewards, structured combat log, and HTML replay frame recording.

use serde::{Deserialize, Serialize};

use crate::blk::UnitTemplate;
use crate::board::{coords_distance, Board, IdealHex};
use crate::combat::{calc_weapon_to_hit, resolve_firing_batch, roll_psr, WeaponAttackRequest};
use crate::heat::resolve_heat_phase;
use crate::movement::{
    compute_deployment_options, compute_legal_moves_for_mode, is_hex_prohibited, stacking_allowed,
    LegalMove,
};
use crate::mtf::MechTemplate;
use crate::physical::{calc_physical_to_hit, resolve_physical_batch, PhysicalAttackRequest};
use crate::rng::RngSource;
use crate::types::{
    Coords, Facing, GroundMoveMode, Location, MoveMode, Phase, PhysicalKind, UnitClass,
};
use crate::unit::Unit;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingWeaponAttack {
    pub attacker_id: u32,
    pub target_id: u32,
    pub weapon_idx: usize,
    pub is_secondary: bool,
    pub other_arm_fired_while_prone: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingPhysicalAttack {
    pub attacker_id: u32,
    pub target_id: u32,
    pub kind: PhysicalKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MacroAction {
    Deploy {
        unit_id: u32,
        dest: Coords,
        final_facing: Facing,
    },
    Move {
        unit_id: u32,
        dest: Coords,
        final_facing: Facing,
        mp_used: u8,
        hexes_moved: u8,
        mode: MoveMode,
        ends_prone: bool,
        psr_risk: bool,
    },
    Fire {
        unit_id: u32,
        torso_twist: i8,
        flip_arms: bool,
        primary_target: Option<u32>,
        /// `(weapon_idx, target_id)` in ascending weapon_idx order
        weapon_targets: Vec<(usize, u32)>,
    },
    Physical {
        unit_id: u32,
        target_id: Option<u32>,
        kind: Option<PhysicalKind>,
    },
    Pass {
        unit_id: u32,
    },
}

/// Compact per-step snapshot for the interactive HTML replay viewer (`render_game_state.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayUnitSnapshot {
    pub id: u32,
    pub player: u8,
    pub team: u8,
    pub name: String,
    pub x: i16,
    pub y: i16,
    pub facing: u8,
    pub secondary_facing: u8,
    pub prone: bool,
    pub shutdown: bool,
    pub destroyed: bool,
    pub heat: i32,
    pub heat_capacity: i32,
    pub moved: String,
    pub hexes_moved: u8,
    pub armor_front: [i32; 8],
    pub max_armor_front: [i32; 8],
    pub armor_rear: [i32; 3],
    pub max_armor_rear: [i32; 3],
    pub internal: [i32; 8],
    pub max_internal: [i32; 8],
    pub bv: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayAttackArc {
    pub attacker_id: u32,
    pub target_id: u32,
    pub label: String,
    pub hit: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayFrame {
    pub step: u32,
    pub round: u16,
    pub phase: String,
    pub active_player: u8,
    pub action_summary: String,
    pub units: Vec<ReplayUnitSnapshot>,
    pub attacks: Vec<ReplayAttackArc>,
    pub reports: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepOutcome {
    /// Zero-sum rewards `[player0_reward, player1_reward]` (`r0 + r1 == 0.0`).
    pub rewards: [f32; 2],
    pub done: bool,
    pub winner: Option<u8>,
    pub reports: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameState {
    pub board: Board,
    pub board_path: String,
    pub units: Vec<Unit>,
    pub round: u16,
    pub max_rounds: u16,
    pub turn_counter: u32,
    pub phase: Phase,
    pub initiative_winner: u8,
    pub initiative_rolls: [u8; 2],
    pub turn_queue: Vec<u8>,
    pub turn_cursor: usize,
    pub active_player: u8,
    pub pending_weapon_attacks: Vec<PendingWeaponAttack>,
    pub pending_physical_attacks: Vec<PendingPhysicalAttack>,
    pub initial_team_bv: [f32; 2],
    pub initial_adj_team_bv: [f32; 2],
    pub prev_team_bv: [f32; 2],
    pub prev_alive_bv: [f32; 2],
    /// Annealable surviving-BV shaping weight (`\beta_BV` in ARCHITECTURE.md §1.4; default 0.25)
    pub bv_weight: f32,
    /// Annealable Lanchester unit-destruction BV weight (`\beta_kill` in ARCHITECTURE.md §1.4; default 0.0)
    pub kill_weight: f32,
    /// Discount factor `gamma` for exact Ng–Harada–Russell Potential-Based Reward Shaping (default 0.996)
    pub shaping_gamma: f32,
    /// Previous step's zero-sum potential `Phi(s)` for exact PBRS telescoping (`gamma * Phi(s') - Phi(s)`)
    pub prev_potential: f32,
    /// Track B2.2 strictly-terminal zero-sum Center-Control tiebreaker weight `alpha_cc in [0.0, 1.0]`.
    /// When `0.0` (default), reproduces exact MegaMek BV-only timeout adjudication (`|r0 - r1| < 1e-4 -> Draw`).
    /// When `> 0.0`, breaks max-round BV ties (`|r0 - r1| < 0.02`) by cumulative round-averaged
    /// BV-weighted odd-q Euclidean distance to board center (zero intermediate rewards, exact R_180 invariant).
    pub center_control_weight: f32,
    /// Cumulative sum of per-round BV-weighted Euclidean center distances (in hex-pitch units) for `[P0, P1]`.
    pub center_dist_accum: [f64; 2],
    /// Number of completed combat rounds accumulated in `center_dist_accum`.
    pub center_dist_rounds: u32,
    /// Optional terminal payoff override for P0 (`±center_control_weight`) when a center-control tiebreak decides timeout.
    pub terminal_payoff_override_p0: Option<f32>,
    pub winner: Option<u8>,
    pub done: bool,
    pub record_replay: bool,
    pub replay_frames: Vec<ReplayFrame>,
    pub last_step_attacks: Vec<ReplayAttackArc>,
}

impl GameState {
    /// Create a new match from a `Board` and explicit unit roster.
    /// If any unit has `deployed == false`, starts in authentic TW `Phase::Deployment` (`round = 0`);
    /// otherwise starts immediately in Round 1 Initiative -> `Phase::Movement`.
    pub fn new(
        board: Board,
        board_path: String,
        mut units: Vec<Unit>,
        max_rounds: u16,
        record_replay: bool,
        rng: &mut impl RngSource,
    ) -> Self {
        units.sort_by_key(|u| u.id);
        let mut init_bv = [0.0f32; 2];
        let mut init_adj_bv = [0.0f32; 2];
        let mut needs_deploy = false;
        for u in &units {
            if u.player < 2 {
                init_bv[u.player as usize] += u.initial_bv as f32;
                init_adj_bv[u.player as usize] += u.adjusted_initial_bv();
            }
            if !u.deployed {
                needs_deploy = true;
            }
        }
        let mut gs = Self {
            board,
            board_path,
            units,
            round: if needs_deploy { 0 } else { 1 },
            max_rounds: max_rounds.max(1),
            turn_counter: 0,
            phase: if needs_deploy {
                Phase::Deployment
            } else {
                Phase::Movement
            },
            initiative_winner: 0,
            initiative_rolls: [0, 0],
            turn_queue: Vec::new(),
            turn_cursor: 0,
            active_player: 0,
            pending_weapon_attacks: Vec::new(),
            pending_physical_attacks: Vec::new(),
            initial_team_bv: init_bv,
            initial_adj_team_bv: init_adj_bv,
            prev_team_bv: init_bv,
            prev_alive_bv: init_bv,
            bv_weight: 0.25,
            kill_weight: 0.0,
            shaping_gamma: 0.996,
            prev_potential: 0.0,
            center_control_weight: 0.0,
            center_dist_accum: [0.0, 0.0],
            center_dist_rounds: 0,
            terminal_payoff_override_p0: None,
            winner: None,
            done: false,
            record_replay,
            replay_frames: Vec::new(),
            last_step_attacks: Vec::new(),
        };
        let mut boot_reports = Vec::new();
        if needs_deploy {
            gs.start_deployment(rng, &mut boot_reports);
        } else {
            gs.start_round(rng, &mut boot_reports);
        }
        if gs.record_replay {
            gs.push_replay_frame("Game Start".to_string(), boot_reports);
        }
        gs.prev_potential = gs.shaping_potential();
        gs
    }

    /// Build a Combined-Arms skirmish from generic `UnitTemplate` rosters.
    /// When `use_deployment_phase == true`, units start undeployed in authentic TW `Phase::Deployment`
    /// (`START_W` vs `START_E`, 3-hex depth); otherwise pre-places units on legal edge hexes.
    #[allow(clippy::too_many_arguments)]
    pub fn new_combined_skirmish(
        board: Board,
        board_path: String,
        team0: &[(UnitTemplate, String)],
        team1: &[(UnitTemplate, String)],
        max_rounds: u16,
        record_replay: bool,
        use_deployment_phase: bool,
        rng: &mut impl RngSource,
    ) -> Self {
        let mut units = Vec::with_capacity(team0.len() + team1.len());
        let w = board.width as i16;
        let h = board.height as i16;
        let mut next_id = 1u32;

        for (i, (tpl, path)) in team0.iter().enumerate() {
            let y = ((h as usize * (i + 1)) / (team0.len() + 1)).min((h - 1) as usize) as i16;
            let mut u = Unit::from_unit_template(
                next_id,
                0,
                1,
                tpl,
                path.clone(),
                Coords::new(0, y),
                Facing::new(1),
                Some(&board),
            );
            u.gunnery = 4;
            u.piloting = 5;
            if use_deployment_phase {
                u.deployed = false;
                u.pos = Coords::new(0, 0);
                u.elevation = 0;
            } else {
                let pos = find_deploy_hex_for_unit(&board, Coords::new(1.min(w - 1), y), &u, &units);
                u.pos = pos;
                u.elevation = deploy_elevation(&board, &u, pos);
                if u.unit_class == UnitClass::Infantry {
                    u.facing = Facing::new(0);
                    u.secondary_facing = Facing::new(0);
                }
            }
            units.push(u);
            next_id += 1;
        }
        for (i, (tpl, path)) in team1.iter().enumerate() {
            let y = ((h as usize * (i + 1)) / (team1.len() + 1)).min((h - 1) as usize) as i16;
            let mut u = Unit::from_unit_template(
                next_id,
                1,
                2,
                tpl,
                path.clone(),
                Coords::new((w - 1).max(0), y),
                Facing::new(4),
                Some(&board),
            );
            u.gunnery = 4;
            u.piloting = 5;
            if use_deployment_phase {
                u.deployed = false;
                u.pos = Coords::new(0, 0);
                u.elevation = 0;
            } else {
                let pos =
                    find_deploy_hex_for_unit(&board, Coords::new((w - 2).max(0), y), &u, &units);
                u.pos = pos;
                u.elevation = deploy_elevation(&board, &u, pos);
                if u.unit_class == UnitClass::Infantry {
                    u.facing = Facing::new(0);
                    u.secondary_facing = Facing::new(0);
                }
            }
            units.push(u);
            next_id += 1;
        }

        Self::new(board, board_path, units, max_rounds, record_replay, rng)
    }

    /// Convenience builder deploying two lists of `(MechTemplate, mtf_path)` on opposite edges
    /// (West edge for Player 0 facing East/NE, East edge for Player 1 facing West/SW).
    pub fn new_skirmish(
        board: Board,
        board_path: String,
        team0: &[(MechTemplate, String)],
        team1: &[(MechTemplate, String)],
        max_rounds: u16,
        record_replay: bool,
        rng: &mut impl RngSource,
    ) -> Self {
        let mut units = Vec::with_capacity(team0.len() + team1.len());
        let w = board.width as i16;
        let h = board.height as i16;
        let mut next_id = 1u32;

        for (i, (tpl, path)) in team0.iter().enumerate() {
            let y = ((h as usize * (i + 1)) / (team0.len() + 1)).min((h - 1) as usize) as i16;
            let pos = find_deploy_hex(&board, Coords::new(1.min(w - 1), y), &units);
            let mut u = Unit::from_template(
                next_id,
                0,
                1,
                tpl,
                path.clone(),
                pos,
                Facing::new(1),
                Some(&board),
            );
            u.gunnery = 4;
            u.piloting = 5;
            units.push(u);
            next_id += 1;
        }
        for (i, (tpl, path)) in team1.iter().enumerate() {
            let y = ((h as usize * (i + 1)) / (team1.len() + 1)).min((h - 1) as usize) as i16;
            let pos = find_deploy_hex(&board, Coords::new((w - 2).max(0), y), &units);
            let mut u = Unit::from_template(
                next_id,
                1,
                2,
                tpl,
                path.clone(),
                pos,
                Facing::new(4),
                Some(&board),
            );
            u.gunnery = 4;
            u.piloting = 5;
            units.push(u);
            next_id += 1;
        }

        Self::new(board, board_path, units, max_rounds, record_replay, rng)
    }

    pub fn unit_index(&self, unit_id: u32) -> Option<usize> {
        self.units.iter().position(|u| u.id == unit_id)
    }

    pub fn unit_by_id(&self, unit_id: u32) -> Option<&Unit> {
        self.units.iter().find(|u| u.id == unit_id)
    }

    pub fn team_surviving_bv(&self) -> [f32; 2] {
        let mut bv = [0.0f32; 2];
        for u in &self.units {
            if u.player < 2 {
                bv[u.player as usize] += u.surviving_bv();
            }
        }
        bv
    }

    pub fn team_adj_surviving_bv(&self) -> [f32; 2] {
        let mut bv = [0.0f32; 2];
        for u in &self.units {
            if u.player < 2 {
                bv[u.player as usize] += u.adjusted_surviving_bv();
            }
        }
        bv
    }

    pub fn team_alive_bv(&self) -> [f32; 2] {
        let mut bv = [0.0f32; 2];
        for u in &self.units {
            if u.player < 2 && u.is_alive() {
                bv[u.player as usize] += u.initial_bv as f32;
            }
        }
        bv
    }

    pub fn team_adj_alive_bv(&self) -> [f32; 2] {
        let mut bv = [0.0f32; 2];
        for u in &self.units {
            if u.player < 2 && u.is_alive() {
                bv[u.player as usize] += u.adjusted_initial_bv();
            }
        }
        bv
    }

    /// Recompute cached initial skill-adjusted BV2 totals after modifying unit pilot skills.
    pub fn refresh_team_bv_totals(&mut self) {
        let mut init_bv = [0.0f32; 2];
        let mut init_adj_bv = [0.0f32; 2];
        for u in &self.units {
            if u.player < 2 {
                init_bv[u.player as usize] += u.initial_bv as f32;
                init_adj_bv[u.player as usize] += u.adjusted_initial_bv();
            }
        }
        self.initial_team_bv = init_bv;
        self.initial_adj_team_bv = init_adj_bv;
        self.prev_team_bv = self.team_surviving_bv();
        self.prev_alive_bv = self.team_alive_bv();
        self.prev_potential = self.shaping_potential();
    }

    /// Zero-sum BattleTech shaping potential `Phi(s)` for Player 0 (negated for Player 1),
    /// strictly `0.0` at terminal states per Ng, Harada & Russell (1999) / Devlin & Kudenko (2012).
    /// Uses TechManual p. 315 pilot-skill-adjusted BV2 so BV2-balanced mixed-skill matches start
    /// at exact `Phi(s_0) ≈ 0.0` and value Veteran/Ace kills accurately.
    pub fn shaping_potential(&self) -> f32 {
        if self.done {
            return 0.0;
        }
        let total_init_bv = (self.initial_adj_team_bv[0] + self.initial_adj_team_bv[1]).max(1.0);
        let mut phi = 0.0f32;
        if self.bv_weight > 0.0 {
            let cur_bv = self.team_adj_surviving_bv();
            phi += self.bv_weight * (2.0 * (cur_bv[0] - cur_bv[1]) / total_init_bv);
        }
        if self.kill_weight > 0.0 {
            let cur_alive = self.team_adj_alive_bv();
            phi += self.kill_weight * (2.0 * (cur_alive[0] - cur_alive[1]) / total_init_bv);
        }
        phi
    }

    /// Exact continuous center of the board in `IdealHex` physical coordinates.
    /// For any even-width board (`W % 2 == 0`), `(x, y)` and its `R_180` image `(W-1-x, H-1-y)`
    /// are equidistant from this center to IEEE-754 precision (`< 1e-12`).
    #[inline]
    pub fn board_center_ideal(&self) -> (f64, f64) {
        let c0 = IdealHex::new(Coords::new(0, 0));
        let c1 = IdealHex::new(Coords::new(
            self.board.width.saturating_sub(1) as i16,
            self.board.height.saturating_sub(1) as i16,
        ));
        (0.5 * (c0.cx + c1.cx), 0.5 * (c0.cy + c1.cy))
    }

    /// Current BV-weighted Euclidean distance to board center (in exact hex-pitch units, where
    /// adjacent hex centers have distance `1.0`) for `[Player 0, Player 1]`.
    pub fn team_center_distances(&self) -> [f64; 2] {
        let (ccx, ccy) = self.board_center_ideal();
        let mut w_sum = [0.0f64; 2];
        let mut d_sum = [0.0f64; 2];
        for u in &self.units {
            if u.player < 2 && u.is_alive() && u.deployed {
                let p = u.player as usize;
                let w = (u.adjusted_surviving_bv().max(1.0)) as f64;
                let ih = IdealHex::new(u.pos);
                // Vertical hex pitch in IdealHex is 2.0, so 0.5 * L2 gives exact hex-pitch distance
                let dist_hex = 0.5 * ((ih.cx - ccx).powi(2) + (ih.cy - ccy).powi(2)).sqrt();
                w_sum[p] += w;
                d_sum[p] += w * dist_hex;
            }
        }
        [
            if w_sum[0] > 0.0 { d_sum[0] / w_sum[0] } else { 1e9 },
            if w_sum[1] > 0.0 { d_sum[1] / w_sum[1] } else { 1e9 },
        ]
    }

    /// Cumulative round-averaged BV-weighted center distance across completed combat rounds
    /// (falling back to instantaneous distance if no full round has resolved yet).
    pub fn cumulative_center_distances(&self) -> [f64; 2] {
        if self.center_dist_rounds > 0 {
            let denom = self.center_dist_rounds as f64;
            [
                self.center_dist_accum[0] / denom,
                self.center_dist_accum[1] / denom,
            ]
        } else {
            self.team_center_distances()
        }
    }

    /// Pure sparse zero-sum terminal win/loss reward for Player 0 (`+1.0` / `-1.0` / `0.0`,
    /// or `±center_control_weight` when a max-round BV tie is broken by center control).
    #[inline]
    pub fn terminal_reward_p0(&self) -> f32 {
        if !self.done {
            return 0.0;
        }
        if let Some(payoff) = self.terminal_payoff_override_p0 {
            return payoff;
        }
        match self.winner {
            Some(0) => 1.0,
            Some(1) => -1.0,
            _ => 0.0,
        }
    }

    pub fn alive_count(&self, player: u8) -> usize {
        self.units
            .iter()
            .filter(|u| u.player == player && u.is_alive())
            .count()
    }

    /// Units belonging to `player` that still need to act in the current phase.
    pub fn eligible_unit_indices(&self, player: u8) -> Vec<usize> {
        let mut out = Vec::new();
        for (idx, u) in self.units.iter().enumerate() {
            if u.player != player || !u.is_alive() {
                continue;
            }
            match self.phase {
                Phase::Deployment => {
                    if !u.deployed {
                        out.push(idx);
                    }
                }
                Phase::Movement => {
                    if u.deployed && !u.has_moved_phase && !u.is_immobile() && u.stunned_turns == 0
                    {
                        out.push(idx);
                    }
                }
                Phase::Firing => {
                    let can_fire = match u.unit_class {
                        UnitClass::Vehicle => u.stunned_turns == 0 && u.sensor_hits() < 4,
                        UnitClass::Infantry => u.infantry_shooting_strength() > 0,
                        UnitClass::BipedMek | UnitClass::QuadMek => !u.is_immobile(),
                    };
                    if u.deployed && !u.has_fired_phase && can_fire {
                        out.push(idx);
                    }
                }
                Phase::Physical => {
                    if u.deployed
                        && u.unit_class.is_mek()
                        && !u.has_physical_phase
                        && !u.is_immobile()
                        && self.unit_has_any_physical(idx)
                    {
                        out.push(idx);
                    }
                }
                Phase::Heat | Phase::Victory => {}
            }
        }
        out
    }

    pub fn unit_has_any_physical(&self, attacker_idx: usize) -> bool {
        let a = &self.units[attacker_idx];
        if !a.is_alive() || !a.deployed || !a.unit_class.is_mek() || a.is_immobile() || a.prone {
            return false;
        }
        for t in &self.units {
            if !t.is_alive() || !t.deployed || t.team == a.team {
                continue;
            }
            if coords_distance(a.pos, t.pos) != 1 {
                continue;
            }
            for kind in [
                PhysicalKind::PunchLeft,
                PhysicalKind::PunchRight,
                PhysicalKind::KickLeft,
                PhysicalKind::KickRight,
                PhysicalKind::Push,
            ] {
                if calc_physical_to_hit(&self.board, a, t, kind).is_valid() {
                    return true;
                }
            }
        }
        false
    }

    /// Legal moves (or deployment placements during `Phase::Deployment`) for `units[unit_idx]`.
    pub fn legal_moves_for_unit(&self, unit_idx: usize) -> Vec<LegalMove> {
        let u = &self.units[unit_idx];
        if !u.is_alive() {
            return Vec::new();
        }
        let mut enemies_deploy = Vec::new();
        let mut enemies_move: Vec<(Coords, UnitClass)> = Vec::new();
        let mut friendlies: Vec<(Coords, UnitClass)> = Vec::new();
        for other in &self.units {
            if other.id == u.id || !other.is_alive() || !other.deployed {
                continue;
            }
            if other.team == u.team {
                friendlies.push((other.pos, other.unit_class));
            } else {
                enemies_deploy.push(other.pos);
                enemies_move.push((other.pos, other.unit_class));
            }
        }
        if self.phase == Phase::Deployment {
            if u.deployed {
                return Vec::new();
            }
            return compute_deployment_options(
                &self.board,
                u.unit_class,
                u.move_mode,
                u.player,
                &friendlies,
                &enemies_deploy,
            );
        }
        if !u.deployed || u.is_immobile() || u.stunned_turns > 0 {
            return Vec::new();
        }
        compute_legal_moves_for_mode(
            &self.board,
            u.unit_class,
            u.move_mode,
            u.pos,
            u.facing,
            u.prone,
            u.effective_walk_mp(),
            u.effective_run_mp(),
            u.effective_jump_mp(),
            u.effective_torso_jump_mp(),
            &enemies_move,
            &friendlies,
            true,
        )
    }

    /// Build exact Classic BattleTech alternating turn queue (TW p. 16 ratio interleaving).
    /// Initiative loser goes first.
    fn build_turn_queue(&self, counts: [usize; 2]) -> Vec<u8> {
        let mut rem = counts;
        let loser = 1 - self.initiative_winner;
        let winner = self.initiative_winner;
        let mut queue = Vec::with_capacity(rem[0] + rem[1]);
        let mut cur = loser;

        while rem[0] > 0 || rem[1] > 0 {
            if rem[cur as usize] == 0 {
                cur = 1 - cur;
                continue;
            }
            let other = 1 - cur;
            let my_r = rem[cur as usize];
            let ot_r = rem[other as usize];
            let chunk = if ot_r == 0 {
                my_r
            } else if my_r >= ot_r {
                (my_r / ot_r).max(1)
            } else {
                1
            };
            // On the very first turn of the phase, loser moves 1 if equal or floor(n_loser/n_winner)
            let take = if cur == winner && rem[loser as usize] > 0 && my_r == ot_r {
                1
            } else {
                chunk.min(my_r)
            };
            for _ in 0..take {
                queue.push(cur);
                rem[cur as usize] -= 1;
            }
            cur = other;
        }
        queue
    }

    fn start_deployment(&mut self, rng: &mut impl RngSource, reports: &mut Vec<String>) {
        if self.check_victory(reports) {
            return;
        }
        loop {
            let r0 = rng.d6_2();
            let r1 = rng.d6_2();
            if r0 != r1 {
                self.initiative_rolls = [r0, r1];
                self.initiative_winner = if r0 > r1 { 0 } else { 1 };
                break;
            }
        }
        reports.push(format!(
            "=== Deployment Phase === Initiative: P0 rolled {}, P1 rolled {} -> Player {} deploys second.",
            self.initiative_rolls[0], self.initiative_rolls[1], self.initiative_winner
        ));
        self.enter_phase(Phase::Deployment, rng, reports);
    }

    fn start_round(&mut self, rng: &mut impl RngSource, reports: &mut Vec<String>) {
        // Check if victory already triggered before rolling initiative
        if self.check_victory(reports) {
            return;
        }
        // Roll 2d6 initiative (reroll ties)
        loop {
            let r0 = rng.d6_2();
            let r1 = rng.d6_2();
            if r0 != r1 {
                self.initiative_rolls = [r0, r1];
                self.initiative_winner = if r0 > r1 { 0 } else { 1 };
                break;
            }
        }
        reports.push(format!(
            "=== Round {} === Initiative: P0 rolled {}, P1 rolled {} -> Player {} wins initiative.",
            self.round, self.initiative_rolls[0], self.initiative_rolls[1], self.initiative_winner
        ));

        self.pending_weapon_attacks.clear();
        self.pending_physical_attacks.clear();
        self.enter_phase(Phase::Movement, rng, reports);
    }

    fn enter_phase(&mut self, phase: Phase, rng: &mut impl RngSource, reports: &mut Vec<String>) {
        self.phase = phase;
        if self.check_victory(reports) {
            return;
        }

        match phase {
            Phase::Deployment | Phase::Movement | Phase::Firing | Phase::Physical => {
                let c0 = self.eligible_unit_indices(0).len();
                let c1 = self.eligible_unit_indices(1).len();
                self.turn_queue = self.build_turn_queue([c0, c1]);
                self.turn_cursor = 0;
                if self.turn_queue.is_empty() {
                    // Nobody eligible in this phase -> advance automatically!
                    self.finish_current_phase(rng, reports);
                } else {
                    self.active_player = self.turn_queue[0];
                }
            }
            Phase::Heat => {
                reports.push("--- Heat Phase ---".to_string());
                resolve_heat_phase(&self.board, &mut self.units, rng, reports);
                if self.check_victory(reports) {
                    return;
                }
                if self.round >= 1 {
                    let d = self.team_center_distances();
                    self.center_dist_accum[0] += d[0];
                    self.center_dist_accum[1] += d[1];
                    self.center_dist_rounds = self.center_dist_rounds.saturating_add(1);
                }
                if self.round >= self.max_rounds {
                    self.adjudicate_max_rounds(reports);
                    return;
                }
                self.round += 1;
                for u in &mut self.units {
                    if u.is_alive() {
                        u.reset_round_flags();
                    }
                }
                self.start_round(rng, reports);
            }
            Phase::Victory => {
                self.done = true;
            }
        }
    }

    fn finish_current_phase(&mut self, rng: &mut impl RngSource, reports: &mut Vec<String>) {
        match self.phase {
            Phase::Deployment => {
                self.round = 1;
                self.start_round(rng, reports);
            }
            Phase::Movement => {
                self.enter_phase(Phase::Firing, rng, reports);
            }
            Phase::Firing => {
                // Resolve all queued weapon attacks simultaneously (exact 2-pass MegaMek semantics)!
                let attacks = std::mem::take(&mut self.pending_weapon_attacks);
                if !attacks.is_empty() {
                    reports.push("--- Resolving Weapon Fire ---".to_string());
                }
                let reqs: Vec<WeaponAttackRequest> = attacks
                    .iter()
                    .map(|atk| WeaponAttackRequest {
                        attacker_id: atk.attacker_id,
                        target_id: atk.target_id,
                        weapon_idx: atk.weapon_idx,
                        is_secondary: atk.is_secondary,
                        other_arm_fired_while_prone: atk.other_arm_fired_while_prone,
                        torso_twist: None,
                        aimed_location: None,
                    })
                    .collect();
                let outcomes =
                    resolve_firing_batch(&self.board, &mut self.units, &reqs, rng, reports);
                if self.record_replay {
                    for (aid, tid, widx, hit) in outcomes {
                        let w_name = self
                            .unit_index(aid)
                            .and_then(|ai| self.units[ai].weapons.get(widx))
                            .map(|w| w.kind.spec().name.to_string())
                            .unwrap_or_default();
                        self.last_step_attacks.push(ReplayAttackArc {
                            attacker_id: aid,
                            target_id: tid,
                            label: w_name,
                            hit,
                        });
                    }
                }
                self.enter_phase(Phase::Physical, rng, reports);
            }
            Phase::Physical => {
                let attacks = std::mem::take(&mut self.pending_physical_attacks);
                if !attacks.is_empty() {
                    reports.push("--- Resolving Physical Attacks ---".to_string());
                }
                let reqs: Vec<PhysicalAttackRequest> = attacks
                    .iter()
                    .map(|atk| PhysicalAttackRequest {
                        attacker_id: atk.attacker_id,
                        target_id: atk.target_id,
                        kind: atk.kind,
                    })
                    .collect();
                let outcomes =
                    resolve_physical_batch(&self.board, &mut self.units, &reqs, rng, reports);
                if self.record_replay {
                    for (aid, tid, kind, hit) in outcomes {
                        self.last_step_attacks.push(ReplayAttackArc {
                            attacker_id: aid,
                            target_id: tid,
                            label: format!("{:?}", kind),
                            hit,
                        });
                    }
                }
                self.enter_phase(Phase::Heat, rng, reports);
            }
            Phase::Heat | Phase::Victory => {}
        }
    }

    fn check_victory(&mut self, reports: &mut Vec<String>) -> bool {
        let a0 = self.alive_count(0);
        let a1 = self.alive_count(1);
        if a0 == 0 && a1 == 0 {
            self.winner = Some(2);
            self.done = true;
            self.phase = Phase::Victory;
            reports.push("MATCH DRAW: All units on both teams destroyed!".to_string());
            return true;
        } else if a1 == 0 {
            self.winner = Some(0);
            self.done = true;
            self.phase = Phase::Victory;
            reports.push("VICTORY: Player 0 eliminates Player 1!".to_string());
            return true;
        } else if a0 == 0 {
            self.winner = Some(1);
            self.done = true;
            self.phase = Phase::Victory;
            reports.push("VICTORY: Player 1 eliminates Player 0!".to_string());
            return true;
        }
        false
    }

    fn adjudicate_max_rounds(&mut self, reports: &mut Vec<String>) {
        let bv = self.team_adj_surviving_bv();
        let r0 = bv[0] / self.initial_adj_team_bv[0].max(1.0);
        let r1 = bv[1] / self.initial_adj_team_bv[1].max(1.0);
        let alpha_cc = self.center_control_weight.clamp(0.0, 1.0);
        let bv_tol = if alpha_cc > 0.0 { 0.02 } else { 1e-4 };
        self.terminal_payoff_override_p0 = None;
        self.winner = if (r0 - r1).abs() < bv_tol {
            if alpha_cc > 0.0 {
                let [d0, d1] = self.cumulative_center_distances();
                if (d0 - d1).abs() >= 0.5 {
                    if d0 < d1 {
                        self.terminal_payoff_override_p0 = Some(alpha_cc);
                        Some(0)
                    } else {
                        self.terminal_payoff_override_p0 = Some(-alpha_cc);
                        Some(1)
                    }
                } else {
                    Some(2)
                }
            } else {
                Some(2)
            }
        } else if r0 > r1 {
            Some(0)
        } else {
            Some(1)
        };
        self.done = true;
        self.phase = Phase::Victory;
        reports.push(format!(
            "MAX ROUNDS ({}) REACHED: BV ratio P0={:.3} vs P1={:.3} (alpha_cc={:.2}) -> winner={:?}.",
            self.max_rounds, r0, r1, alpha_cc, self.winner
        ));
    }

    /// Execute one committed `MacroAction` for `self.active_player`, advance turn/phase,
    /// and return strict zero-sum rewards `[r0, r1]`.
    pub fn apply_macro_action(
        &mut self,
        action: MacroAction,
        rng: &mut impl RngSource,
    ) -> Result<StepOutcome, String> {
        if self.done {
            return Err("Game is already finished".to_string());
        }

        let mut reports = Vec::new();
        self.last_step_attacks.clear();
        let action_summary: String;

        match action {
            MacroAction::Deploy {
                unit_id,
                dest,
                final_facing,
            } => {
                if self.phase != Phase::Deployment {
                    return Err("Deploy action outside Deployment phase".to_string());
                }
                let ui = self
                    .unit_index(unit_id)
                    .ok_or_else(|| format!("Unknown unit_id {unit_id}"))?;
                if self.units[ui].player != self.active_player {
                    return Err("Unit does not belong to active player".to_string());
                }
                if self.units[ui].deployed {
                    return Err("Unit already deployed".to_string());
                }
                if self.board.get(dest).is_none() {
                    return Err(format!("Deploy hex ({},{}) off board", dest.x, dest.y));
                }
                let elev = deploy_elevation(&self.board, &self.units[ui], dest);
                let unit = &mut self.units[ui];
                let eff_facing = if unit.unit_class == UnitClass::Infantry {
                    Facing::new(0)
                } else {
                    final_facing
                };
                unit.pos = dest;
                unit.facing = eff_facing;
                unit.secondary_facing = eff_facing;
                unit.elevation = elev;
                unit.deployed = true;

                action_summary = format!(
                    "{} DEPLOY -> ({},{}) f={}",
                    unit.short_name,
                    dest.x,
                    dest.y,
                    eff_facing.as_u8()
                );
                reports.push(action_summary.clone());
            }

            MacroAction::Move {
                unit_id,
                dest,
                final_facing,
                mp_used,
                hexes_moved,
                mode,
                ends_prone,
                psr_risk,
            } => {
                if self.phase != Phase::Movement {
                    return Err("Move action outside Movement phase".to_string());
                }
                let ui = self
                    .unit_index(unit_id)
                    .ok_or_else(|| format!("Unknown unit_id {unit_id}"))?;
                if self.units[ui].player != self.active_player {
                    return Err("Unit does not belong to active player".to_string());
                }
                if self.units[ui].has_moved_phase {
                    return Err("Unit already moved this phase".to_string());
                }

                let was_prone = self.units[ui].prone;
                let dest_hex = self
                    .board
                    .get(dest)
                    .ok_or_else(|| format!("Destination hex ({},{}) off board", dest.x, dest.y))?;
                let dest_water = dest_hex.water;
                let dest_woods = dest_hex.woods;
                let dest_elev = deploy_elevation(&self.board, &self.units[ui], dest);

                let unit = &mut self.units[ui];
                unit.has_moved_phase = true;
                unit.moved_this_round = mode;
                unit.mp_used = mp_used;

                // If standing up from prone, roll stand-up PSR (Quad with all 4 legs stands free!)
                let mut fell_standing = false;
                if was_prone && !ends_prone && unit.unit_class.is_mek() {
                    unit.prone = false;
                    let needs_roll = unit.unit_class != UnitClass::QuadMek
                        || unit.destroyed_leg_count() > 0;
                    if needs_roll {
                        let stood =
                            roll_psr(&self.board, unit, 0, "standing up", rng, &mut reports);
                        if !stood {
                            fell_standing = true;
                            unit.hexes_moved = 0;
                        }
                    }
                }

                if !fell_standing {
                    let eff_facing = if unit.unit_class == UnitClass::Infantry {
                        Facing::new(0)
                    } else {
                        final_facing
                    };
                    let facing_delta = unit.facing.signed_diff(eff_facing);
                    unit.pos = dest;
                    unit.facing = eff_facing;
                    if unit.unit_class == UnitClass::Vehicle && unit.turret_locked {
                        // Locked turret rotates rigidly with the hull!
                        unit.secondary_facing = unit.secondary_facing.rotate(facing_delta);
                    } else {
                        unit.secondary_facing = eff_facing;
                    }
                    unit.elevation = dest_elev;
                    unit.prone = ends_prone && unit.unit_class.is_mek();
                    unit.hexes_moved = hexes_moved;

                    // Terrain PSR checks (Meks entering water or jumping into heavy woods)
                    if psr_risk && !unit.prone && unit.is_alive() && unit.unit_class.is_mek() {
                        if dest_water == 1 {
                            roll_psr(
                                &self.board,
                                unit,
                                -1,
                                "entering depth-1 water",
                                rng,
                                &mut reports,
                            );
                        } else if dest_water >= 2 {
                            roll_psr(
                                &self.board,
                                unit,
                                0,
                                "entering depth-2 water",
                                rng,
                                &mut reports,
                            );
                        } else if mode == MoveMode::Jump && dest_woods >= 2 {
                            roll_psr(
                                &self.board,
                                unit,
                                0,
                                "jumping into heavy woods",
                                rng,
                                &mut reports,
                            );
                        }
                    }
                }

                action_summary = format!(
                    "{} {:?} -> ({},{}) f={} (hexes={})",
                    self.units[ui].short_name,
                    mode,
                    self.units[ui].pos.x,
                    self.units[ui].pos.y,
                    self.units[ui].facing.as_u8(),
                    self.units[ui].hexes_moved
                );
                reports.push(action_summary.clone());
            }

            MacroAction::Fire {
                unit_id,
                torso_twist,
                flip_arms,
                primary_target,
                weapon_targets,
            } => {
                if self.phase != Phase::Firing {
                    return Err("Fire action outside Firing phase".to_string());
                }
                let ui = self
                    .unit_index(unit_id)
                    .ok_or_else(|| format!("Unknown unit_id {unit_id}"))?;
                if self.units[ui].player != self.active_player {
                    return Err("Unit does not belong to active player".to_string());
                }
                if self.units[ui].has_fired_phase {
                    return Err("Unit already declared firing this phase".to_string());
                }

                let clamped_twist = match self.units[ui].unit_class {
                    UnitClass::BipedMek => {
                        if self.units[ui].prone {
                            0
                        } else {
                            torso_twist.clamp(-1, 1)
                        }
                    }
                    UnitClass::Vehicle => {
                        if self.units[ui].can_change_secondary_facing() {
                            torso_twist.clamp(-2, 3)
                        } else {
                            0
                        }
                    }
                    UnitClass::QuadMek | UnitClass::Infantry => 0,
                };
                if self.units[ui].can_change_secondary_facing() {
                    self.units[ui].secondary_facing =
                        self.units[ui].facing.rotate(clamped_twist);
                }
                if flip_arms && self.units[ui].can_flip_arms() {
                    self.units[ui].arms_flipped = true;
                }
                self.units[ui].has_fired_phase = true;

                // Track prone arm-propping constraint across weapons declared by this unit
                let mut fired_la_prone = false;
                let mut fired_ra_prone = false;
                let mut declared = 0usize;

                for (w_idx, tid) in &weapon_targets {
                    if *w_idx >= self.units[ui].weapons.len() {
                        continue;
                    }
                    let Some(ti) = self.unit_index(*tid) else {
                        continue;
                    };
                    let is_sec = primary_target.map(|pt| pt != *tid).unwrap_or(false);
                    let w_loc = self.units[ui].weapons[*w_idx].location;
                    let w_sec = self.units[ui].weapons[*w_idx].second_location;
                    let uses_la = w_loc == Location::LeftArm || w_sec == Some(Location::LeftArm);
                    let uses_ra = w_loc == Location::RightArm || w_sec == Some(Location::RightArm);
                    let other_arm_prone = self.units[ui].prone
                        && ((uses_la && fired_ra_prone) || (uses_ra && fired_la_prone));

                    let th = calc_weapon_to_hit(
                        &self.board,
                        &self.units[ui],
                        &self.units[ti],
                        *w_idx,
                        is_sec,
                        other_arm_prone,
                    );
                    if !th.impossible {
                        if self.units[ui].prone {
                            if uses_la {
                                fired_la_prone = true;
                            }
                            if uses_ra {
                                fired_ra_prone = true;
                            }
                        }
                        self.pending_weapon_attacks.push(PendingWeaponAttack {
                            attacker_id: unit_id,
                            target_id: *tid,
                            weapon_idx: *w_idx,
                            is_secondary: is_sec,
                            other_arm_fired_while_prone: other_arm_prone,
                        });
                        declared += 1;
                    }
                }

                action_summary = format!(
                    "{} declares {} weapon(s) (twist={})",
                    self.units[ui].short_name, declared, clamped_twist
                );
                reports.push(action_summary.clone());
            }

            MacroAction::Physical {
                unit_id,
                target_id,
                kind,
            } => {
                if self.phase != Phase::Physical {
                    return Err("Physical action outside Physical phase".to_string());
                }
                let ui = self
                    .unit_index(unit_id)
                    .ok_or_else(|| format!("Unknown unit_id {unit_id}"))?;
                if self.units[ui].player != self.active_player {
                    return Err("Unit does not belong to active player".to_string());
                }
                if self.units[ui].has_physical_phase {
                    return Err("Unit already declared physical this phase".to_string());
                }
                self.units[ui].has_physical_phase = true;

                if let (Some(tid), Some(k)) = (target_id, kind) {
                    self.pending_physical_attacks.push(PendingPhysicalAttack {
                        attacker_id: unit_id,
                        target_id: tid,
                        kind: k,
                    });
                    action_summary = format!(
                        "{} declares {:?} against unit #{}",
                        self.units[ui].short_name, k, tid
                    );
                } else {
                    action_summary = format!("{} skips physical attack", self.units[ui].short_name);
                }
                reports.push(action_summary.clone());
            }

            MacroAction::Pass { unit_id } => {
                let ui = self
                    .unit_index(unit_id)
                    .ok_or_else(|| format!("Unknown unit_id {unit_id}"))?;
                if self.units[ui].player != self.active_player {
                    return Err("Unit does not belong to active player".to_string());
                }
                match self.phase {
                    Phase::Deployment => {
                        let fallback = self.legal_moves_for_unit(ui).into_iter().next();
                        if let Some(m) = fallback {
                            self.units[ui].pos = m.dest;
                            self.units[ui].facing = m.final_facing;
                            self.units[ui].secondary_facing = m.final_facing;
                            self.units[ui].elevation = deploy_elevation(&self.board, &self.units[ui], m.dest);
                        }
                        self.units[ui].deployed = true;
                    }
                    Phase::Movement => self.units[ui].has_moved_phase = true,
                    Phase::Firing => self.units[ui].has_fired_phase = true,
                    Phase::Physical => self.units[ui].has_physical_phase = true,
                    _ => {}
                }
                action_summary = format!("{} passes {:?}", self.units[ui].short_name, self.phase);
                reports.push(action_summary.clone());
            }
        }

        self.turn_counter += 1;
        self.turn_cursor += 1;

        // Advance turn cursor, skipping stale turns (e.g. if a Mech fell/died mid-phase)
        while self.turn_cursor < self.turn_queue.len() {
            let p = self.turn_queue[self.turn_cursor];
            if !self.eligible_unit_indices(p).is_empty() {
                self.active_player = p;
                break;
            }
            self.turn_cursor += 1;
        }

        if self.turn_cursor >= self.turn_queue.len() {
            self.finish_current_phase(rng, &mut reports);
        }

        // Compute strict zero-sum reward matching ARCHITECTURE.md §1.4 with exact Ng–Harada–Russell PBRS:
        // R^(0)_t = r_term + (gamma * Phi(s') - Phi(s)), where Phi(s_terminal) == 0.0.
        let cur_bv = self.team_surviving_bv();
        let cur_alive_bv = self.team_alive_bv();
        let cur_phi = self.shaping_potential();
        let r0 = (self.shaping_gamma * cur_phi - self.prev_potential) + self.terminal_reward_p0();
        self.prev_potential = cur_phi;
        self.prev_team_bv = cur_bv;
        self.prev_alive_bv = cur_alive_bv;
        let rewards = [r0, -r0];

        if self.record_replay {
            self.push_replay_frame(action_summary, reports.clone());
        }

        Ok(StepOutcome {
            rewards,
            done: self.done,
            winner: self.winner,
            reports,
        })
    }

    fn push_replay_frame(&mut self, action_summary: String, reports: Vec<String>) {
        let units = self
            .units
            .iter()
            .map(|u| ReplayUnitSnapshot {
                id: u.id,
                player: u.player,
                team: u.team,
                name: u.short_name.clone(),
                x: u.pos.x,
                y: u.pos.y,
                facing: u.facing.as_u8(),
                secondary_facing: u.secondary_facing.as_u8(),
                prone: u.prone,
                shutdown: u.shutdown,
                destroyed: !u.is_alive(),
                heat: u.heat,
                heat_capacity: u.heat_capacity(),
                moved: u.moved_this_round.as_megamek_str().to_string(),
                hexes_moved: u.hexes_moved,
                armor_front: u.armor_front,
                max_armor_front: u.max_armor_front,
                armor_rear: u.armor_rear,
                max_armor_rear: u.max_armor_rear,
                internal: u.internal,
                max_internal: u.max_internal,
                bv: u.surviving_bv(),
            })
            .collect();
        self.replay_frames.push(ReplayFrame {
            step: self.turn_counter,
            round: self.round,
            phase: format!("{:?}", self.phase),
            active_player: self.active_player,
            action_summary,
            units,
            attacks: std::mem::take(&mut self.last_step_attacks),
            reports,
        });
    }
}

fn deploy_elevation(board: &Board, unit: &Unit, pos: Coords) -> i32 {
    if unit.move_mode == GroundMoveMode::Hover || unit.unit_class == UnitClass::Infantry {
        return 0;
    }
    board
        .get(pos)
        .map(|h| if h.water > 0 { -(h.water as i32) } else { 0 })
        .unwrap_or(0)
}

fn find_deploy_hex_for_unit(board: &Board, desired: Coords, unit: &Unit, existing: &[Unit]) -> Coords {
    let friendlies: Vec<(Coords, UnitClass)> = existing
        .iter()
        .filter(|u| u.team == unit.team && u.deployed)
        .map(|u| (u.pos, u.unit_class))
        .collect();
    let enemies: Vec<Coords> = existing
        .iter()
        .filter(|u| u.team != unit.team && u.deployed)
        .map(|u| u.pos)
        .collect();
    let is_ok = |c: Coords| {
        board.get(c).is_some()
            && !is_hex_prohibited(board, unit.move_mode, c)
            && stacking_allowed(unit.unit_class, c, &friendlies, &enemies)
            && (unit.move_mode == GroundMoveMode::Hover
                || board.get(c).map(|h| h.water < 2).unwrap_or(false))
    };
    if is_ok(desired) {
        return desired;
    }
    let w = board.width as i16;
    let h = board.height as i16;
    for r in 1..=8i16 {
        for dy in -r..=r {
            for dx in -r..=r {
                let c = Coords::new(
                    (desired.x + dx).clamp(0, w - 1),
                    (desired.y + dy).clamp(0, h - 1),
                );
                if is_ok(c) {
                    return c;
                }
            }
        }
    }
    desired
}

fn find_deploy_hex(board: &Board, desired: Coords, existing: &[Unit]) -> Coords {
    let is_ok = |c: Coords| {
        board.get(c).is_some()
            && !existing.iter().any(|u| u.pos == c)
            && board.get(c).map(|h| h.water < 2).unwrap_or(false)
    };
    if is_ok(desired) {
        return desired;
    }
    let w = board.width as i16;
    let h = board.height as i16;
    for r in 1..=6i16 {
        for dy in -r..=r {
            for dx in -r..=r {
                let c = Coords::new((desired.x + dx).clamp(0, w - 1), (desired.y + dy).clamp(0, h - 1));
                if is_ok(c) {
                    return c;
                }
            }
        }
    }
    desired
}
