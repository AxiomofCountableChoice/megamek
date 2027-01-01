//! PyO3 bindings for `rust_sim`:
//! - `BattleTechEnv` (single-env with optional HTML replay frame recording)
//! - `VecBattleTechEnv` (rayon multi-threaded parallel stepping + contiguous NumPy packing)
//! - Layer 2/3 Oracle & Golden Trace verification helpers (`parse_*`, `calc_*`, `resolve_*`, `run_monte_carlo_*`).

use std::collections::HashMap;
use std::sync::Arc;

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;

use crate::action_tree::{
    build_graph_and_action_tree, build_graph_and_action_tree_with_selectable, ActionTree,
    CachedBoardGraph, StateGraph, ACTION_FEAT_DIM, EDGE_TYPE_NAMES, HEX_FEAT_DIM,
    LOS_TARGET_ATTR_DIM, LOS_THREAT_ATTR_DIM, UNIT_FEAT_DIM, WEAPON_FEAT_DIM,
};
use crate::blk::{load_unit_template, UnitTemplate};
use crate::board::{Board, Hex};
use crate::bot::{
    choose_bot_action_path_with_personality, choose_bot_action_path_with_profile, BotProfile,
    PrincessPersonality,
};
use crate::combat::{
    calc_weapon_to_hit, resolve_firing_batch, resolve_weapon_attack, WeaponAttackRequest,
};
use crate::heat::resolve_heat_phase;
use crate::los::calculate_los;
use crate::matchup::{
    sample_asymmetric_lances_with_skills, sample_freeform_bv2_lances, AsymmetricArchetype,
    UnitArchetypePools,
};
use crate::movement::{
    compute_deployment_options, compute_legal_moves, compute_legal_moves_for_mode,
};
use crate::mtf::MechTemplate;
use crate::physical::{
    calc_physical_to_hit, resolve_physical_batch, PhysicalAttackRequest,
};
use crate::rng::{FastRng, RngSource, TapeRng};
use crate::state::{GameState, MacroAction, PendingWeaponAttack};
use crate::types::{
    bv_skill_multiplier, Coords, Facing, GroundMoveMode, Location, MoveMode, Phase, PhysicalKind,
    UnitClass,
};
use crate::unit::Unit;

/// Sample a valid terminal path through `tree` uniformly at random (enforcing bijection guard).
fn sample_valid_path_rust(tree: &ActionTree, rng: &mut FastRng) -> Vec<usize> {
    let mut cur_group = -1i32;
    let mut shots_on_primary = 0u32;
    let mut path = Vec::with_capacity(8);
    for _ in 0..64 {
        let kids = tree.valid_children(cur_group, shots_on_primary);
        if kids.is_empty() {
            break;
        }
        let pick = kids[rng.random_int(kids.len() as u32) as usize];
        path.push(pick);
        if tree.hits_primary_target[pick] {
            shots_on_primary += 1;
        }
        let np = tree.next_parent[pick];
        if np == -2 {
            break;
        }
        cur_group = np;
    }
    path
}

/// Pack `(GameState, StateGraph, ActionTree)` into a Python dict of contiguous NumPy arrays
/// matching `schema/state_schema.json` (zero-copy handoff to `torch.from_numpy()`).
fn pack_observation<'py>(
    py: Python<'py>,
    state: &GameState,
    graph: &StateGraph,
    tree: &ActionTree,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);

    // Node features (2D contiguous float32 NumPy arrays)
    let hex_arr = PyArray1::from_slice(py, &graph.hex_x).reshape([graph.num_hexes, HEX_FEAT_DIM])?;
    let unit_arr =
        PyArray1::from_slice(py, &graph.unit_x).reshape([graph.num_units, UNIT_FEAT_DIM])?;
    let weap_arr =
        PyArray1::from_slice(py, &graph.weapon_x).reshape([graph.num_weapons, WEAPON_FEAT_DIM])?;
    let gctx_arr = PyArray1::from_slice(py, &graph.global_context);

    d.set_item("hex_x", hex_arr)?;
    d.set_item("unit_x", unit_arr)?;
    d.set_item("weapon_x", weap_arr)?;
    d.set_item("global_context", gctx_arr)?;

    // 28 bidirectional HGT edge_index arrays `[2, E]` int64
    let edges_dict = PyDict::new(py);
    for (ei, name) in EDGE_TYPE_NAMES.iter().enumerate() {
        let el = &graph.edges[ei];
        let n = el.src.len();
        let mut flat = Vec::with_capacity(2 * n);
        flat.extend_from_slice(&el.src);
        flat.extend_from_slice(&el.dst);
        let arr: Bound<'py, PyArray2<i64>> = flat.into_pyarray(py).reshape([2, n])?;
        edges_dict.set_item(*name, arr)?;
    }
    d.set_item("edges", edges_dict)?;

    // SE(2)-invariant relative geometric edge attributes (`[E, d_e]` float32)
    let edge_attr_dict = PyDict::new(py);
    let n_lt = graph.edges[25].src.len();
    let lt_arr = PyArray1::from_slice(py, &graph.los_target_attr)
        .reshape([n_lt, LOS_TARGET_ATTR_DIM])?;
    edge_attr_dict.set_item(EDGE_TYPE_NAMES[25], lt_arr)?;
    let n_lth = graph.edges[23].src.len();
    let lth_arr = PyArray1::from_slice(py, &graph.los_threat_attr)
        .reshape([n_lth, LOS_THREAT_ATTR_DIM])?;
    edge_attr_dict.set_item(EDGE_TYPE_NAMES[23], lth_arr)?;
    let n_tbl = graph.edges[24].src.len();
    let tbl_arr = PyArray1::from_slice(py, &graph.threatened_by_los_attr)
        .reshape([n_tbl, LOS_THREAT_ATTR_DIM])?;
    edge_attr_dict.set_item(EDGE_TYPE_NAMES[24], tbl_arr)?;
    d.set_item("edge_attr", edge_attr_dict)?;

    // ActionTree flat contiguous arrays
    let act_x =
        PyArray1::from_slice(py, &tree.action_x).reshape([tree.num_nodes, ACTION_FEAT_DIM])?;
    d.set_item("action_x", act_x)?;
    d.set_item("action_type", PyArray1::from_slice(py, &tree.action_type))?;
    d.set_item("parent_idx", PyArray1::from_slice(py, &tree.parent_idx))?;
    d.set_item("next_parent", PyArray1::from_slice(py, &tree.next_parent))?;
    d.set_item(
        "source_unit_idx",
        PyArray1::from_slice(py, &tree.source_unit_idx),
    )?;
    d.set_item(
        "target_node_idx",
        PyArray1::from_slice(py, &tree.target_node_idx),
    )?;
    d.set_item(
        "target_node_kind",
        PyArray1::from_slice(py, &tree.target_node_kind),
    )?;
    d.set_item(
        "target_weapon_idx",
        PyArray1::from_slice(py, &tree.target_weapon_idx),
    )?;
    d.set_item(
        "weapon_heat_delta",
        PyArray1::from_slice(py, &tree.weapon_heat_delta),
    )?;
    d.set_item(
        "primary_target_unit_idx",
        PyArray1::from_slice(py, &tree.primary_target_unit_idx),
    )?;
    d.set_item(
        "is_last_primary_slot",
        PyArray1::from_slice(py, &tree.is_last_primary_slot),
    )?;
    d.set_item(
        "hits_primary_target",
        PyArray1::from_slice(py, &tree.hits_primary_target),
    )?;

    // Scalar metadata
    d.set_item("active_player", state.active_player)?;
    d.set_item("round", state.round)?;
    d.set_item("turn", state.turn_counter)?;
    d.set_item("phase", state.phase as u8)?;
    d.set_item("done", state.done)?;
    d.set_item("winner", state.winner)?;

    Ok(d)
}

/// Single BattleTech RL environment with optional HTML replay recording & Deployment phase.
#[pyclass]
pub struct BattleTechEnv {
    board: Board,
    board_path: String,
    cached_board: CachedBoardGraph,
    team0: Vec<(UnitTemplate, String)>,
    team1: Vec<(UnitTemplate, String)>,
    max_rounds: u16,
    record_replay: bool,
    use_deployment: bool,
    rng: FastRng,
    state: GameState,
    cur_graph: StateGraph,
    cur_tree: ActionTree,
}

#[pymethods]
impl BattleTechEnv {
    #[new]
    #[pyo3(signature = (board_path, team0_mtfs, team1_mtfs, seed=42, max_rounds=30, record_replay=false, use_deployment=false))]
    fn new(
        board_path: String,
        team0_mtfs: Vec<String>,
        team1_mtfs: Vec<String>,
        seed: u64,
        max_rounds: u16,
        record_replay: bool,
        use_deployment: bool,
    ) -> PyResult<Self> {
        let board = if board_path.is_empty() {
            Board::new_clear(16, 17)
        } else {
            Board::from_file(&board_path).map_err(PyValueError::new_err)?
        };
        let cached_board = CachedBoardGraph::from_board(&board);

        let mut team0 = Vec::with_capacity(team0_mtfs.len());
        for p in team0_mtfs {
            let tpl = load_unit_template(&p).map_err(PyValueError::new_err)?;
            team0.push((tpl, p));
        }
        let mut team1 = Vec::with_capacity(team1_mtfs.len());
        for p in team1_mtfs {
            let tpl = load_unit_template(&p).map_err(PyValueError::new_err)?;
            team1.push((tpl, p));
        }

        let mut rng = FastRng::from_seed(seed);
        let state = GameState::new_combined_skirmish(
            board.clone(),
            board_path.clone(),
            &team0,
            &team1,
            max_rounds,
            record_replay,
            use_deployment,
            &mut rng,
        );
        let (cur_graph, cur_tree) =
            build_graph_and_action_tree(&state, &cached_board, state.active_player);

        Ok(Self {
            board,
            board_path,
            cached_board,
            team0,
            team1,
            max_rounds,
            record_replay,
            use_deployment,
            rng,
            state,
            cur_graph,
            cur_tree,
        })
    }

    #[pyo3(signature = (seed=None))]
    fn reset<'py>(&mut self, py: Python<'py>, seed: Option<u64>) -> PyResult<Bound<'py, PyDict>> {
        if let Some(s) = seed {
            self.rng = FastRng::from_seed(s);
        }
        self.state = GameState::new_combined_skirmish(
            self.board.clone(),
            self.board_path.clone(),
            &self.team0,
            &self.team1,
            self.max_rounds,
            self.record_replay,
            self.use_deployment,
            &mut self.rng,
        );
        let (g, t) =
            build_graph_and_action_tree(&self.state, &self.cached_board, self.state.active_player);
        self.cur_graph = g;
        self.cur_tree = t;
        pack_observation(py, &self.state, &self.cur_graph, &self.cur_tree)
    }

    fn obs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pack_observation(py, &self.state, &self.cur_graph, &self.cur_tree)
    }

    fn sample_random_path(&mut self) -> Vec<usize> {
        sample_valid_path_rust(&self.cur_tree, &mut self.rng)
    }

    #[pyo3(signature = (temperature=0.0, profile="princess"))]
    fn bot_action_path(&mut self, temperature: f32, profile: &str) -> PyResult<Vec<usize>> {
        let prof = BotProfile::parse_str(profile).map_err(PyValueError::new_err)?;
        Ok(choose_bot_action_path_with_profile(
            &self.state,
            &self.cur_tree,
            &mut self.rng,
            temperature,
            prof,
        ))
    }

    #[pyo3(signature = (bv_weight, kill_weight=0.0, gamma=0.996))]
    fn set_shaping_weights(&mut self, bv_weight: f32, kill_weight: f32, gamma: f32) {
        self.state.bv_weight = bv_weight;
        self.state.kill_weight = kill_weight;
        self.state.shaping_gamma = gamma;
        // Initialize prev_potential at episode start (turn 0); preserve mid-episode for exact
        // Devlin–Kudenko dynamic PBRS telescoping.
        if self.state.turn_counter == 0 {
            self.state.prev_potential = self.state.shaping_potential();
        }
    }

    fn step_action_path<'py>(
        &mut self,
        py: Python<'py>,
        path: Vec<usize>,
    ) -> PyResult<(Bound<'py, PyDict>, [f32; 2], bool, Bound<'py, PyDict>)> {
        let action = self
            .cur_tree
            .decode_path(&path)
            .map_err(PyValueError::new_err)?;
        let out = self
            .state
            .apply_macro_action(action, &mut self.rng)
            .map_err(PyValueError::new_err)?;
        let (g, t) =
            build_graph_and_action_tree(&self.state, &self.cached_board, self.state.active_player);
        self.cur_graph = g;
        self.cur_tree = t;

        let obs = pack_observation(py, &self.state, &self.cur_graph, &self.cur_tree)?;
        let info = PyDict::new(py);
        info.set_item("winner", out.winner)?;
        info.set_item("round", self.state.round)?;
        info.set_item("reports", out.reports)?;
        Ok((obs, out.rewards, out.done, info))
    }

    /// Export full board + recorded `replay_frames` JSON for `render_game_state.py`.
    fn export_replay_json(&self) -> PyResult<String> {
        let payload = serde_json::json!({
            "schema_version": crate::SCHEMA_VERSION,
            "board_path": self.board_path,
            "width": self.board.width,
            "height": self.board.height,
            "hexes": self.board.hexes,
            "frames": self.state.replay_frames,
            "winner": self.state.winner,
            "rounds": self.state.round,
        });
        serde_json::to_string(&payload).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

struct EnvWorker {
    worker_idx: usize,
    cur_board: Arc<(Board, String, CachedBoardGraph)>,
    team0_indices: Vec<usize>,
    team1_indices: Vec<usize>,
    rng: FastRng,
    state: GameState,
    cur_graph: StateGraph,
    cur_tree: ActionTree,
    episodes_completed: usize,
    bot_personality: PrincessPersonality,
    /// Policy-side potential `Phi_t(s_t)` at the previous policy-turn boundary for exact RL-step PBRS
    last_policy_phi: f32,
    /// Whether the currently active episode in this worker was initialized from `psi_pool`
    cur_from_psi: bool,
    /// Whether the most recently completed episode on the last step originated from `psi_pool`
    last_done_from_psi: bool,
    /// Deterministic level-setup seed for the currently active episode (`0` if PSI snapshot)
    cur_pair_seed: u64,
    /// Deterministic level-setup seed of the most recently completed episode (`0` if none/PSI)
    last_done_pair_seed: u64,
    /// Optional PLR-scheduled level-setup seed consumed on the next episode reset
    next_reset_pair_seed: Option<u64>,
    /// In-memory mid-game PSI snapshot ring buffer `(cur_board, GameState)`
    psi_pool: Vec<(Arc<(Board, String, CachedBoardGraph)>, GameState)>,
    psi_cursor: usize,
}

/// Multi-threaded vectorized BattleTech environment powered by `rayon`.
#[pyclass]
pub struct VecBattleTechEnv {
    boards: Vec<Arc<(Board, String, CachedBoardGraph)>>,
    mechs: Vec<Arc<(UnitTemplate, String, f32)>>,
    archetype_pools: UnitArchetypePools,
    team_size: usize,
    team_sizes: Vec<usize>,
    max_rounds: u16,
    max_rounds_2sheet: Option<u16>,
    bv_weight: f32,
    kill_weight: f32,
    shaping_gamma: f32,
    center_control_weight: f32,
    psi_prob: f32,
    psi_max_pool: usize,
    bot_profile: BotProfile,
    use_deployment: bool,
    force_mix: String,
    skill_diversity: bool,
    paired_mirror: bool,
    stitch_prob: f32,
    asymmetric_prob: f32,
    asymmetric_archetype: Option<AsymmetricArchetype>,
    freeform_bv_prob: f32,
    base_seed: u64,
    workers: Vec<EnvWorker>,
}

struct ResetCfg<'a> {
    boards: &'a [Arc<(Board, String, CachedBoardGraph)>],
    mechs: &'a [Arc<(UnitTemplate, String, f32)>],
    archetype_pools: &'a UnitArchetypePools,
    team_sizes: &'a [usize],
    max_rounds: u16,
    max_rounds_2sheet: Option<u16>,
    bv_weight: f32,
    kill_weight: f32,
    shaping_gamma: f32,
    center_control_weight: f32,
    psi_prob: f32,
    bot_profile: BotProfile,
    use_deployment: bool,
    force_mix: &'a str,
    skill_diversity: bool,
    paired_mirror: bool,
    stitch_prob: f32,
    asymmetric_prob: f32,
    asymmetric_archetype: Option<AsymmetricArchetype>,
    freeform_bv_prob: f32,
    base_seed: u64,
}

impl VecBattleTechEnv {
    /// Scale-aware board selector with optional on-the-fly tabletop 2-sheet horizontal stitching
    /// (`Board::stitch_horizontal`, mirroring MegaMek's `BoardUtilities.combine`).
    /// Pairs `1v1..2v2` onto 1-sheet (`16x17`), `3v3` 50/50 across 1-sheet & 2-sheet (`32x17`),
    /// and `4v4+` `65%` onto 2-sheet + `35%` onto 1-sheet.
    fn pick_or_stitch_board(
        boards: &[Arc<(Board, String, CachedBoardGraph)>],
        ts: usize,
        stitch_prob: f32,
        rng: &mut FastRng,
    ) -> Arc<(Board, String, CachedBoardGraph)> {
        if boards.len() <= 1 {
            return Arc::clone(&boards[0]);
        }
        let mut small_idxs = Vec::new();
        let mut sheet16_idxs = Vec::new();
        let mut large_idxs = Vec::new();
        for (i, b) in boards.iter().enumerate() {
            if b.0.width > 20 || b.0.height > 20 {
                large_idxs.push(i);
            } else {
                small_idxs.push(i);
                // Only use canonical un-rotated 16x17 sheets as stitch sources (rotations applied explicitly)
                if b.0.width == 16 && b.0.height == 17 && !b.1.ends_with("#r180") {
                    sheet16_idxs.push(i);
                }
            }
        }
        let can_stitch = stitch_prob > 0.0 && sheet16_idxs.len() >= 2;
        let has_large = !large_idxs.is_empty() || can_stitch;
        let want_large = if small_idxs.is_empty() {
            true
        } else if !has_large {
            false
        } else {
            let large_pct: u32 = if ts <= 2 {
                0
            } else if ts == 3 {
                50
            } else {
                65
            };
            rng.random_int(100) < large_pct
        };

        if want_large {
            let do_stitch = can_stitch
                && (large_idxs.is_empty()
                    || (rng.random_int(10_000) as f32 / 10_000.0) < stitch_prob);
            if do_stitch {
                let ia = sheet16_idxs[rng.random_int(sheet16_idxs.len() as u32) as usize];
                let ib = sheet16_idxs[rng.random_int(sheet16_idxs.len() as u32) as usize];
                let rot_w = rng.random_int(2) == 1;
                let rot_e = rng.random_int(2) == 1;
                if let Ok(stitched) =
                    Board::stitch_horizontal(&boards[ia].0, &boards[ib].0, rot_w, rot_e)
                {
                    let cg = CachedBoardGraph::from_board(&stitched);
                    let name = format!(
                        "stitched:{}{}||{}",
                        boards[ia].1,
                        if rot_w { "#r180" } else { "" },
                        if rot_e {
                            format!("{}#r180", boards[ib].1)
                        } else {
                            boards[ib].1.clone()
                        }
                    );
                    return Arc::new((stitched, name, cg));
                }
            }
            let pick = large_idxs[rng.random_int(large_idxs.len() as u32) as usize];
            return Arc::clone(&boards[pick]);
        }

        let pick = small_idxs[rng.random_int(small_idxs.len() as u32) as usize];
        Arc::clone(&boards[pick])
    }

    /// Sample a pair of fair, BV-balanced forces of size `ts`.
    /// When `force_mix == "combined_arms"` and vehicles/infantry exist in the roster:
    /// - Tier mix: 25% Pure Mech (Biped + Quad), 40% Mech + Vehicle, 35% Mech + Vehicle + Infantry.
    /// - Rare-class exposure: Mek slots draw 25% Quad (when present); Vehicle slots draw
    ///   `(Tracked 45%, Wheeled 27.5%, Hover 27.5%)` so Hover/Wheeled/Quad receive rich training signal.
    /// - Fair matchup safeguards: **50% exact mirror** (`team1 == team0`, exact `V(s_0) = 0`) and
    ///   **50% movement-archetype-matched asymmetric** (`(n_mek, n_tracked, n_wheeled, n_hover, n_inf)`
    ///   matched identically between teams, minimizing relative BV gap `<= 6%` over 64 draws).
    fn sample_balanced_lances(
        mechs: &[Arc<(UnitTemplate, String, f32)>],
        ts: usize,
        force_mix: &str,
        rng: &mut FastRng,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut mek_pool = Vec::new();
        let mut biped_pool = Vec::new();
        let mut quad_pool = Vec::new();
        let mut veh_pool = Vec::new();
        let mut tracked_pool = Vec::new();
        let mut wheeled_pool = Vec::new();
        let mut hover_pool = Vec::new();
        let mut inf_pool = Vec::new();
        for (idx, u) in mechs.iter().enumerate() {
            match &u.0 {
                UnitTemplate::Mek(m) => {
                    mek_pool.push(idx);
                    if m.is_quad {
                        quad_pool.push(idx);
                    } else {
                        biped_pool.push(idx);
                    }
                }
                UnitTemplate::Vehicle(v) => {
                    veh_pool.push(idx);
                    match v.move_mode {
                        GroundMoveMode::Tracked => tracked_pool.push(idx),
                        GroundMoveMode::Wheeled => wheeled_pool.push(idx),
                        GroundMoveMode::Hover => hover_pool.push(idx),
                        _ => tracked_pool.push(idx),
                    }
                }
                UnitTemplate::Infantry(_) => inf_pool.push(idx),
            }
        }

        let use_ca_mix = force_mix == "combined_arms" && !mek_pool.is_empty() && !veh_pool.is_empty();
        // Pick scenario archetype per episode (25% Pure-Mech, 40% Mech+Tank, 35% Mech+Tank+Inf)
        let mix_tier = if use_ca_mix {
            let r = rng.random_int(100);
            if r < 25 || ts == 1 {
                0 // Pure Mech
            } else if r < 65 || inf_pool.is_empty() || ts < 3 {
                1 // Mech + Vehicle
            } else {
                2 // Mech + Vehicle + Infantry
            }
        } else {
            99 // Uniform over full roster
        };

        let draw_from = |pool: &[usize], rng: &mut FastRng| -> usize {
            pool[rng.random_int(pool.len() as u32) as usize]
        };

        let quad_pct: u32 = if mek_pool.len() <= 30 {
            25
        } else {
            ((quad_pool.len() * 300) / mek_pool.len().max(1)).clamp(4, 25) as u32
        };
        let draw_mek_balanced = |rng: &mut FastRng| -> usize {
            if !quad_pool.is_empty() && !biped_pool.is_empty() {
                if rng.random_int(100) < quad_pct {
                    draw_from(&quad_pool, rng)
                } else {
                    draw_from(&biped_pool, rng)
                }
            } else {
                draw_from(&mek_pool, rng)
            }
        };

        // Combined-Arms path: explicit movement-archetype slot vector + 50% exact mirror
        if use_ca_mix {
            let (n_mek, n_tracked, n_wheeled, n_hover, n_inf) = match mix_tier {
                0 => (ts, 0usize, 0usize, 0usize, 0usize),
                1 | 2 => {
                    let n_inf = if mix_tier == 2 {
                        if ts >= 5 && rng.random_int(2) == 0 {
                            2
                        } else {
                            1
                        }
                    } else {
                        0
                    };
                    let rem = ts.saturating_sub(n_inf);
                    let n_veh = (1 + rng.random_int(rem.saturating_sub(1).max(1) as u32) as usize)
                        .min(rem.saturating_sub(1).max(1));
                    let n_mek = rem.saturating_sub(n_veh).max(1);
                    let mut n_tr = 0usize;
                    let mut n_wh = 0usize;
                    let mut n_hv = 0usize;
                    for _ in 0..n_veh {
                        // Balanced vehicle archetype weights: Tracked 45%, Wheeled 27.5%, Hover 27.5%
                        let roll = rng.random_int(1000);
                        if roll < 450 && !tracked_pool.is_empty() {
                            n_tr += 1;
                        } else if roll < 725 && !wheeled_pool.is_empty() {
                            n_wh += 1;
                        } else if !hover_pool.is_empty() {
                            n_hv += 1;
                        } else if !tracked_pool.is_empty() {
                            n_tr += 1;
                        } else if !wheeled_pool.is_empty() {
                            n_wh += 1;
                        } else {
                            n_tr += 1;
                        }
                    }
                    (n_mek, n_tr, n_wh, n_hv, n_inf)
                }
                _ => (ts, 0, 0, 0, 0),
            };

            let draw_with_slots = |rng: &mut FastRng| -> (Vec<usize>, f32) {
                let mut idxs = Vec::with_capacity(ts);
                let mut bv = 0.0f32;
                let allow_mek_dups = mek_pool.len() < n_mek || rng.random_int(4) == 0;
                for _ in 0..n_mek {
                    let mut m = draw_mek_balanced(rng);
                    if !allow_mek_dups {
                        for _ in 0..8 {
                            if !idxs.contains(&m) {
                                break;
                            }
                            m = draw_mek_balanced(rng);
                        }
                    }
                    idxs.push(m);
                    bv += mechs[m].2;
                }
                for _ in 0..n_tracked {
                    let m = if !tracked_pool.is_empty() {
                        draw_from(&tracked_pool, rng)
                    } else {
                        draw_from(&veh_pool, rng)
                    };
                    idxs.push(m);
                    bv += mechs[m].2;
                }
                for _ in 0..n_wheeled {
                    let m = if !wheeled_pool.is_empty() {
                        draw_from(&wheeled_pool, rng)
                    } else {
                        draw_from(&veh_pool, rng)
                    };
                    idxs.push(m);
                    bv += mechs[m].2;
                }
                for _ in 0..n_hover {
                    let m = if !hover_pool.is_empty() {
                        draw_from(&hover_pool, rng)
                    } else {
                        draw_from(&veh_pool, rng)
                    };
                    idxs.push(m);
                    bv += mechs[m].2;
                }
                for _ in 0..n_inf {
                    if idxs.len() < ts && !inf_pool.is_empty() {
                        let m = draw_from(&inf_pool, rng);
                        idxs.push(m);
                        bv += mechs[m].2;
                    }
                }
                while idxs.len() < ts {
                    let m = draw_mek_balanced(rng);
                    idxs.push(m);
                    bv += mechs[m].2;
                }
                (idxs, bv)
            };

            let (t0, bv0) = draw_with_slots(rng);
            // 50% pure mirrored force matchups for exact V(s_0)=0 Combined-Arms credit assignment
            if rng.random_int(100) < 50 {
                return (t0.clone(), t0);
            }

            // 50% movement-archetype-matched asymmetric matchups within <= 6% BV
            let mut best_t1 = Vec::new();
            let mut best_rel = f32::INFINITY;
            let denom = bv0.max(1.0);
            for _ in 0..64 {
                let (cand, bv1) = draw_with_slots(rng);
                let rel = (bv1 - bv0).abs() / denom;
                if rel < best_rel {
                    best_rel = rel;
                    best_t1 = cand;
                    if best_rel <= 0.06 {
                        break;
                    }
                }
            }
            return (t0, best_t1);
        }

        // Uniform / pure-Mech path (unchanged)
        let draw_one = |rng: &mut FastRng| -> (Vec<usize>, f32) {
            let mut idxs = Vec::with_capacity(ts);
            let mut bv = 0.0f32;
            let n = mechs.len();
            let allow_dups = n < ts || rng.random_int(4) == 0;
            while idxs.len() < ts {
                let m = rng.random_int(n as u32) as usize;
                if allow_dups || !idxs.contains(&m) {
                    idxs.push(m);
                    bv += mechs[m].2;
                }
            }
            (idxs, bv)
        };

        let (t0, bv0) = draw_one(rng);
        // 15% pure mirrored force matchups for zero-BV-noise tactical duels
        if rng.random_int(100) < 15 {
            return (t0.clone(), t0);
        }

        let mut best_t1 = Vec::new();
        let mut best_rel = f32::INFINITY;
        let denom = bv0.max(1.0);
        for _ in 0..48 {
            let (cand, bv1) = draw_one(rng);
            let rel = (bv1 - bv0).abs() / denom;
            if rel < best_rel {
                best_rel = rel;
                best_t1 = cand;
                if best_rel <= 0.08 {
                    break;
                }
            }
        }
        (t0, best_t1)
    }

    #[inline]
    fn draw_unit_skill(rng: &mut FastRng) -> (u8, u8) {
        let r = rng.random_int(100);
        if r < 5 {
            (2, 3) // Ace commander (1.68x)
        } else if r < 35 {
            (3, 4) // Veteran (1.32x)
        } else if r < 75 {
            (4, 5) // Regular (1.00x)
        } else {
            (5, 6) // Green (0.86x)
        }
    }

    #[inline]
    fn draw_team_skill(rng: &mut FastRng) -> (u8, u8) {
        let r = rng.random_int(100);
        if r < 40 {
            (3, 4) // Veteran (1.32x)
        } else if r < 75 {
            (4, 5) // Regular (1.00x)
        } else {
            (5, 6) // Green (0.86x)
        }
    }

    #[inline]
    fn adjusted_lance_bv(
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

    /// Sample balanced forces and optional per-unit / uniform TechManual p. 315 pilot skills.
    /// When `skill_diversity == false`, returns exact `4/5` Regular on all units (bit-exact legacy behavior).
    /// When `skill_diversity == true`:
    /// - 15% mirrored-roster asymmetric-skill matchups (`4/5 vs 3/4`, `3/4 vs 4/5`, `4/5 vs 5/6`, `5/6 vs 4/5`)
    ///   for direct underdog/favorite Critic calibration (e.g. `watch_live_match.py --princess-skill 3/4`).
    /// - 85% BV2-balanced matchups (within `<= 6%` total skill-adjusted BV2):
    ///   - 35% standard `4/5` Regular on all units
    ///   - 65% skill-randomized (50% per-unit heterogeneous crews within each lance for within-match
    ///     focus-fire / threat discrimination, 50% uniform-tier team skills).
    fn sample_balanced_lances_with_skills(
        mechs: &[Arc<(UnitTemplate, String, f32)>],
        ts: usize,
        force_mix: &str,
        skill_diversity: bool,
        rng: &mut FastRng,
    ) -> (Vec<usize>, Vec<usize>, Vec<(u8, u8)>, Vec<(u8, u8)>) {
        if !skill_diversity {
            let (t0, t1) = Self::sample_balanced_lances(mechs, ts, force_mix, rng);
            return (t0, t1, vec![(4, 5); ts], vec![(4, 5); ts]);
        }

        // 15% Mirrored-roster asymmetric-skill (uncompensated Veteran/Green calibration)
        if rng.random_int(100) < 15 {
            let (t0, _) = Self::sample_balanced_lances(mechs, ts, force_mix, rng);
            let pairs = [((4, 5), (3, 4)), ((3, 4), (4, 5)), ((4, 5), (5, 6)), ((5, 6), (4, 5))];
            let (s0, s1) = pairs[rng.random_int(pairs.len() as u32) as usize];
            return (t0.clone(), t0, vec![s0; ts], vec![s1; ts]);
        }

        // 85% BV2-balanced: 35% pure 4/5 Regular, 65% skill-randomized
        if rng.random_int(100) < 35 {
            let (t0, t1) = Self::sample_balanced_lances(mechs, ts, force_mix, rng);
            return (t0, t1, vec![(4, 5); ts], vec![(4, 5); ts]);
        }

        let (sk0, sk1): (Vec<(u8, u8)>, Vec<(u8, u8)>) = if rng.random_int(2) == 0 {
            // Per-unit heterogeneous crews within each lance
            let a = (0..ts).map(|_| Self::draw_unit_skill(rng)).collect();
            let b = (0..ts).map(|_| Self::draw_unit_skill(rng)).collect();
            (a, b)
        } else {
            // Uniform-tier team skills (matched or asymmetric, compensated via BV2)
            let s0 = Self::draw_team_skill(rng);
            let s1 = Self::draw_team_skill(rng);
            (vec![s0; ts], vec![s1; ts])
        };

        let (t0, _) = Self::sample_balanced_lances(mechs, ts, force_mix, rng);
        if sk0 == sk1 && rng.random_int(2) == 0 {
            return (t0.clone(), t0, sk0, sk1);
        }

        // Preserve exact movement-archetype slot counts `(n_mek, n_tracked, n_wheeled, n_hover, n_inf)`
        // from `t0` when searching for a skill-adjusted BV2-balanced opposing force `t1`!
        let mut biped_pool = Vec::new();
        let mut quad_pool = Vec::new();
        let mut mek_pool = Vec::new();
        let mut tracked_pool = Vec::new();
        let mut wheeled_pool = Vec::new();
        let mut hover_pool = Vec::new();
        let mut veh_pool = Vec::new();
        let mut inf_pool = Vec::new();
        for (idx, u) in mechs.iter().enumerate() {
            match &u.0 {
                UnitTemplate::Mek(m) => {
                    mek_pool.push(idx);
                    if m.is_quad {
                        quad_pool.push(idx);
                    } else {
                        biped_pool.push(idx);
                    }
                }
                UnitTemplate::Vehicle(v) => {
                    veh_pool.push(idx);
                    match v.move_mode {
                        GroundMoveMode::Tracked => tracked_pool.push(idx),
                        GroundMoveMode::Wheeled => wheeled_pool.push(idx),
                        GroundMoveMode::Hover => hover_pool.push(idx),
                        _ => tracked_pool.push(idx),
                    }
                }
                UnitTemplate::Infantry(_) => inf_pool.push(idx),
            }
        }
        let use_ca_slots = force_mix == "combined_arms" && !mek_pool.is_empty() && !veh_pool.is_empty();
        let mut n_mek = 0usize;
        let mut n_tracked = 0usize;
        let mut n_wheeled = 0usize;
        let mut n_hover = 0usize;
        let mut n_inf = 0usize;
        if use_ca_slots {
            for &mi in &t0 {
                match &mechs[mi].0 {
                    UnitTemplate::Mek(_) => n_mek += 1,
                    UnitTemplate::Vehicle(v) => match v.move_mode {
                        GroundMoveMode::Tracked => n_tracked += 1,
                        GroundMoveMode::Wheeled => n_wheeled += 1,
                        GroundMoveMode::Hover => n_hover += 1,
                        _ => n_tracked += 1,
                    },
                    UnitTemplate::Infantry(_) => n_inf += 1,
                }
            }
        }

        let draw_from = |pool: &[usize], rng: &mut FastRng| -> usize {
            pool[rng.random_int(pool.len() as u32) as usize]
        };
        let quad_pct_bal: u32 = if mek_pool.len() <= 30 {
            25
        } else {
            ((quad_pool.len() * 300) / mek_pool.len().max(1)).clamp(4, 25) as u32
        };
        let draw_mek_bal = |rng: &mut FastRng| -> usize {
            if !quad_pool.is_empty() && !biped_pool.is_empty() {
                if rng.random_int(100) < quad_pct_bal {
                    draw_from(&quad_pool, rng)
                } else {
                    draw_from(&biped_pool, rng)
                }
            } else {
                draw_from(&mek_pool, rng)
            }
        };
        let draw_matching_cand = |rng: &mut FastRng| -> Vec<usize> {
            if !use_ca_slots {
                let mut idxs = Vec::with_capacity(ts);
                let n = mechs.len();
                let allow_dups = n < ts || rng.random_int(4) == 0;
                while idxs.len() < ts {
                    let m = rng.random_int(n as u32) as usize;
                    if allow_dups || !idxs.contains(&m) {
                        idxs.push(m);
                    }
                }
                return idxs;
            }
            let mut idxs = Vec::with_capacity(ts);
            let allow_mek_dups = mek_pool.len() < n_mek || rng.random_int(4) == 0;
            for _ in 0..n_mek {
                let mut m = draw_mek_bal(rng);
                if !allow_mek_dups {
                    for _ in 0..8 {
                        if !idxs.contains(&m) {
                            break;
                        }
                        m = draw_mek_bal(rng);
                    }
                }
                idxs.push(m);
            }
            for _ in 0..n_tracked {
                idxs.push(if !tracked_pool.is_empty() { draw_from(&tracked_pool, rng) } else { draw_from(&veh_pool, rng) });
            }
            for _ in 0..n_wheeled {
                idxs.push(if !wheeled_pool.is_empty() { draw_from(&wheeled_pool, rng) } else { draw_from(&veh_pool, rng) });
            }
            for _ in 0..n_hover {
                idxs.push(if !hover_pool.is_empty() { draw_from(&hover_pool, rng) } else { draw_from(&veh_pool, rng) });
            }
            for _ in 0..n_inf {
                if idxs.len() < ts && !inf_pool.is_empty() {
                    idxs.push(draw_from(&inf_pool, rng));
                }
            }
            while idxs.len() < ts {
                idxs.push(draw_mek_bal(rng));
            }
            idxs
        };

        let adj0 = Self::adjusted_lance_bv(mechs, &t0, &sk0).max(1.0);
        let mut best_t1 = t0.clone();
        let mut best_rel = (Self::adjusted_lance_bv(mechs, &t0, &sk1) - adj0).abs() / adj0;
        for _ in 0..96 {
            let cand = draw_matching_cand(rng);
            let adj1 = Self::adjusted_lance_bv(mechs, &cand, &sk1);
            let rel = (adj1 - adj0).abs() / adj0;
            if rel < best_rel {
                best_rel = rel;
                best_t1 = cand;
                if best_rel <= 0.06 {
                    break;
                }
            }
        }
        (t0, best_t1, sk0, sk1)
    }

    fn apply_team_skills(state: &mut GameState, sk0: &[(u8, u8)], sk1: &[(u8, u8)]) {
        let mut i0 = 0usize;
        let mut i1 = 0usize;
        for u in &mut state.units {
            if u.player == 0 {
                if let Some(&(g, p)) = sk0.get(i0) {
                    u.gunnery = g;
                    u.piloting = p;
                }
                i0 += 1;
            } else {
                if let Some(&(g, p)) = sk1.get(i1) {
                    u.gunnery = g;
                    u.piloting = p;
                }
                i1 += 1;
            }
        }
        state.refresh_team_bv_totals();
    }

    #[inline]
    fn derive_pair_seed(base_seed: u64, worker_idx: usize, ep_gen: usize, paired_mirror: bool) -> u64 {
        let slot_id = if paired_mirror {
            (worker_idx / 2) as u64
        } else {
            worker_idx as u64
        };
        let s = base_seed
            .wrapping_add(slot_id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add((ep_gen as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ 0x94D0_49BB_1331_11EB;
        if s == 0 { 1 } else { s }
    }

    /// Deterministically generate `(board, team0, team1, sk0, sk1, bot_personality)` strictly
    /// from `pair_seed` so any PLR replay of `pair_seed` on any worker recreates the exact level.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn sample_level_from_seed(
        pair_seed: u64,
        boards: &[Arc<(Board, String, CachedBoardGraph)>],
        mechs: &[Arc<(UnitTemplate, String, f32)>],
        archetype_pools: &UnitArchetypePools,
        team_sizes: &[usize],
        bot_profile: BotProfile,
        force_mix: &str,
        skill_diversity: bool,
        stitch_prob: f32,
        asymmetric_prob: f32,
        asymmetric_archetype: Option<AsymmetricArchetype>,
        freeform_bv_prob: f32,
    ) -> (
        Arc<(Board, String, CachedBoardGraph)>,
        Vec<usize>,
        Vec<usize>,
        Vec<(u8, u8)>,
        Vec<(u8, u8)>,
        PrincessPersonality,
    ) {
        let mut setup_rng = FastRng::from_seed(pair_seed);
        let bot_pers = bot_profile.personality(&mut setup_rng);
        let ts = team_sizes[setup_rng.random_int(team_sizes.len() as u32) as usize];

        if asymmetric_archetype.is_none() && freeform_bv_prob > 0.0 {
            let u_ff = setup_rng.random_int(10_000) as f32 / 10_000.0;
            if u_ff < freeform_bv_prob {
                // Free-Form BV2 mode: pick 1-sheet vs 2-sheet/stitched cleanly, then independently draw n0, n1 in 1..=6
                let board_ts_hint = 3 + (setup_rng.random_int(2) as usize);
                let b = Self::pick_or_stitch_board(boards, board_ts_hint, stitch_prob, &mut setup_rng);
                let is_2sheet = b.0.width > 20 || b.0.height > 20;
                let (t0_i, t1_i, s0, s1) =
                    sample_freeform_bv2_lances(mechs, is_2sheet, skill_diversity, &mut setup_rng);
                return (b, t0_i, t1_i, s0, s1, bot_pers);
            }
            // Complementary (1 - freeform_bv_prob) exact-mirror Combined-Arms duels for crisp pure-skill credit assignment
            let b = Self::pick_or_stitch_board(boards, ts, stitch_prob, &mut setup_rng);
            let (t0_i, _t1_i, s0, _s1) = Self::sample_balanced_lances_with_skills(
                mechs,
                ts,
                force_mix,
                skill_diversity,
                &mut setup_rng,
            );
            return (b, t0_i.clone(), t0_i, s0.clone(), s0, bot_pers);
        }

        let use_asym = asymmetric_archetype.is_some()
            || (asymmetric_prob > 0.0
                && (setup_rng.random_int(10_000) as f32 / 10_000.0) < asymmetric_prob);

        let (b_arc, t0_idx, t1_idx, sk0, sk1) = if use_asym {
            let (t0_i, t1_i, s0, s1, _arch) = sample_asymmetric_lances_with_skills(
                mechs,
                archetype_pools,
                ts,
                skill_diversity,
                asymmetric_archetype,
                &mut setup_rng,
            );
            let max_ts = t0_i.len().max(t1_i.len());
            let b = Self::pick_or_stitch_board(boards, max_ts, stitch_prob, &mut setup_rng);
            (b, t0_i, t1_i, s0, s1)
        } else {
            let b = Self::pick_or_stitch_board(boards, ts, stitch_prob, &mut setup_rng);
            let (t0_i, t1_i, s0, s1) = Self::sample_balanced_lances_with_skills(
                mechs,
                ts,
                force_mix,
                skill_diversity,
                &mut setup_rng,
            );
            (b, t0_i, t1_i, s0, s1)
        };
        (b_arc, t0_idx, t1_idx, sk0, sk1, bot_pers)
    }

    fn reset_worker(worker: &mut EnvWorker, cfg: &ResetCfg<'_>) {
        let scheduled_seed = worker.next_reset_pair_seed.take();
        let use_psi = scheduled_seed.is_none()
            && !cfg.paired_mirror
            && cfg.psi_prob > 0.0
            && !worker.psi_pool.is_empty()
            && (worker.rng.random_int(10_000) as f32 / 10_000.0) < cfg.psi_prob;

        if use_psi {
            worker.bot_personality = cfg.bot_profile.personality(&mut worker.rng);
            let pick = worker.rng.random_int(worker.psi_pool.len() as u32) as usize;
            let (b_arc, snap) = &worker.psi_pool[pick];
            worker.cur_board = Arc::clone(b_arc);
            worker.state = snap.clone();
            worker.cur_from_psi = true;
            worker.cur_pair_seed = 0;
            worker.state.bv_weight = cfg.bv_weight;
            worker.state.kill_weight = cfg.kill_weight;
            worker.state.shaping_gamma = cfg.shaping_gamma;
            worker.state.center_control_weight = cfg.center_control_weight;
            worker.state.prev_potential = worker.state.shaping_potential();
            let (g, t) = build_graph_and_action_tree(
                &worker.state,
                &worker.cur_board.2,
                worker.state.active_player,
            );
            worker.cur_graph = g;
            worker.cur_tree = t;
            return;
        }

        let pair_seed = match scheduled_seed {
            Some(s) => s.max(1),
            None => Self::derive_pair_seed(
                cfg.base_seed,
                worker.worker_idx,
                worker.episodes_completed,
                cfg.paired_mirror,
            ),
        };
        worker.cur_pair_seed = pair_seed;
        worker.cur_from_psi = false;

        let (b_arc, t0_idx, t1_idx, sk0, sk1, bot_pers) = Self::sample_level_from_seed(
            pair_seed,
            cfg.boards,
            cfg.mechs,
            cfg.archetype_pools,
            cfg.team_sizes,
            cfg.bot_profile,
            cfg.force_mix,
            cfg.skill_diversity,
            cfg.stitch_prob,
            cfg.asymmetric_prob,
            cfg.asymmetric_archetype,
            cfg.freeform_bv_prob,
        );
        worker.bot_personality = bot_pers;

        worker.cur_board = b_arc;
        worker.team0_indices = t0_idx.clone();
        worker.team1_indices = t1_idx.clone();
        let t0: Vec<(UnitTemplate, String)> = t0_idx
            .iter()
            .map(|&m| (cfg.mechs[m].0.clone(), cfg.mechs[m].1.clone()))
            .collect();
        let t1: Vec<(UnitTemplate, String)> = t1_idx
            .iter()
            .map(|&m| (cfg.mechs[m].0.clone(), cfg.mechs[m].1.clone()))
            .collect();
        let ep_max_rounds = if worker.cur_board.0.width > 20 || worker.cur_board.0.height > 20 {
            cfg.max_rounds_2sheet.unwrap_or_else(|| cfg.max_rounds.max(45))
        } else {
            cfg.max_rounds
        };
        worker.state = GameState::new_combined_skirmish(
            worker.cur_board.0.clone(),
            worker.cur_board.1.clone(),
            &t0,
            &t1,
            ep_max_rounds,
            false,
            cfg.use_deployment,
            &mut worker.rng,
        );
        if cfg.skill_diversity
            || sk0.iter().any(|&s| s != (4, 5))
            || sk1.iter().any(|&s| s != (4, 5))
        {
            Self::apply_team_skills(&mut worker.state, &sk0, &sk1);
        }
        worker.state.bv_weight = cfg.bv_weight;
        worker.state.kill_weight = cfg.kill_weight;
        worker.state.shaping_gamma = cfg.shaping_gamma;
        worker.state.center_control_weight = cfg.center_control_weight;
        worker.state.prev_potential = worker.state.shaping_potential();
        let (g, t) = build_graph_and_action_tree(
            &worker.state,
            &worker.cur_board.2,
            worker.state.active_player,
        );
        worker.cur_graph = g;
        worker.cur_tree = t;
    }

    fn maybe_store_psi(worker: &mut EnvWorker, psi_max_pool: usize) {
        if psi_max_pool == 0 || worker.state.done || worker.state.round < 2 {
            return;
        }
        // Only store competitive mid-game states (both sides still in contention)
        if worker.state.round + 2 < worker.state.max_rounds && worker.rng.random_int(12) == 0 {
            let cur = worker.state.team_surviving_bv();
            let r0 = cur[0] / worker.state.initial_team_bv[0].max(1.0);
            let r1 = cur[1] / worker.state.initial_team_bv[1].max(1.0);
            if (r0 - r1).abs() > 0.30 || r0 < 0.25 || r1 < 0.25 {
                return;
            }
            let entry = (Arc::clone(&worker.cur_board), worker.state.clone());
            if worker.psi_pool.len() < psi_max_pool {
                worker.psi_pool.push(entry);
            } else {
                let idx = worker.psi_cursor % psi_max_pool;
                worker.psi_pool[idx] = entry;
                worker.psi_cursor = worker.psi_cursor.wrapping_add(1);
            }
        }
    }

    /// Advance intervening opponent turns using the native Rust tactical heuristic bot until it
    /// is `policy_side`'s turn again (or the game ends). Returns accumulated policy-side reward.
    fn advance_bot_turns(
        worker: &mut EnvWorker,
        policy_side: u8,
        bot_temperature: f32,
        bot_profile: BotProfile,
    ) -> Result<f32, String> {
        let mut accum_r = 0.0f32;
        let mut guard = 0usize;
        while !worker.state.done && worker.state.active_player != policy_side && guard < 128 {
            let bot_path = choose_bot_action_path_with_personality(
                &worker.state,
                &worker.cur_tree,
                &mut worker.rng,
                bot_temperature,
                bot_profile,
                worker.bot_personality,
            );
            let act = worker.cur_tree.decode_path(&bot_path)?;
            let out = worker.state.apply_macro_action(act, &mut worker.rng)?;
            accum_r += out.rewards[policy_side as usize];
            if !worker.state.done {
                let (g, t) = build_graph_and_action_tree(
                    &worker.state,
                    &worker.cur_board.2,
                    worker.state.active_player,
                );
                worker.cur_graph = g;
                worker.cur_tree = t;
            }
            guard += 1;
        }
        Ok(accum_r)
    }
}

#[pymethods]
impl VecBattleTechEnv {
    #[new]
    #[pyo3(signature = (num_envs, board_paths, mech_paths, team_size=2, seed=42, max_rounds=30, team_sizes=None, use_deployment=false, force_mix="uniform", skill_diversity=false, paired_mirror=false, stitch_prob=0.0, asymmetric_prob=0.0, asymmetric_archetype=None, center_control_weight=0.0, max_rounds_2sheet=None, freeform_bv_prob=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        board_paths: Vec<String>,
        mech_paths: Vec<String>,
        team_size: usize,
        seed: u64,
        max_rounds: u16,
        team_sizes: Option<Vec<usize>>,
        use_deployment: bool,
        force_mix: &str,
        skill_diversity: bool,
        paired_mirror: bool,
        stitch_prob: f32,
        asymmetric_prob: f32,
        asymmetric_archetype: Option<&str>,
        center_control_weight: f32,
        max_rounds_2sheet: Option<u16>,
        freeform_bv_prob: f32,
    ) -> PyResult<Self> {
        if num_envs == 0 || mech_paths.is_empty() {
            return Err(PyValueError::new_err(
                "num_envs and mech_paths must be non-empty",
            ));
        }
        let resolved_sizes: Vec<usize> = match team_sizes {
            Some(v) if !v.is_empty() => {
                if v.iter().any(|&s| s == 0) {
                    return Err(PyValueError::new_err("team_sizes entries must be >= 1"));
                }
                v
            }
            _ => vec![team_size.max(1)],
        };
        let parsed_arch = match asymmetric_archetype {
            Some(s) if !s.trim().is_empty() => {
                Some(AsymmetricArchetype::parse_str(s).map_err(PyValueError::new_err)?)
            }
            _ => None,
        };
        let asym_p = asymmetric_prob.clamp(0.0, 1.0);
        let ff_p = freeform_bv_prob.clamp(0.0, 1.0);
        let cc_w = center_control_weight.clamp(0.0, 1.0);

        let mut boards = Vec::new();
        if board_paths.is_empty() {
            let b = Board::new_clear(16, 17);
            let c = CachedBoardGraph::from_board(&b);
            boards.push(Arc::new((b, String::new(), c)));
        } else {
            for bp in board_paths {
                let b = Board::from_file(&bp).map_err(PyValueError::new_err)?;
                let c = CachedBoardGraph::from_board(&b);
                // Exact R_180 automorphism augmentation for even-width boards (e.g. 16x17, 32x34)
                let rot_opt = if b.width % 2 == 0 {
                    let rb = b.rotated_180();
                    let rc = CachedBoardGraph::from_board(&rb);
                    Some(Arc::new((rb, format!("{}#r180", bp), rc)))
                } else {
                    None
                };
                boards.push(Arc::new((b, bp, c)));
                if let Some(rot_arc) = rot_opt {
                    boards.push(rot_arc);
                }
            }
        }

        let mut mechs = Vec::with_capacity(mech_paths.len());
        for mp in mech_paths {
            let tpl = load_unit_template(&mp).map_err(PyValueError::new_err)?;
            let bv = (tpl.initial_bv().max(1)) as f32;
            mechs.push(Arc::new((tpl, mp, bv)));
        }
        let archetype_pools = UnitArchetypePools::from_templates(&mechs);

        let stitch_p = stitch_prob.clamp(0.0, 1.0);
        let fm_owned = force_mix.to_string();
        let workers: Vec<EnvWorker> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let mut rng = FastRng::from_seed(
                    seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let pair_seed = Self::derive_pair_seed(seed, i, 0, paired_mirror);
                let (b_arc, t0_idx, t1_idx, sk0, sk1, bot_pers) = Self::sample_level_from_seed(
                    pair_seed,
                    &boards,
                    &mechs,
                    &archetype_pools,
                    &resolved_sizes,
                    BotProfile::Princess,
                    &fm_owned,
                    skill_diversity,
                    stitch_p,
                    asym_p,
                    parsed_arch,
                    ff_p,
                );
                let t0: Vec<(UnitTemplate, String)> = t0_idx
                    .iter()
                    .map(|&m| (mechs[m].0.clone(), mechs[m].1.clone()))
                    .collect();
                let t1: Vec<(UnitTemplate, String)> = t1_idx
                    .iter()
                    .map(|&m| (mechs[m].0.clone(), mechs[m].1.clone()))
                    .collect();
                let ep_max_rounds = if b_arc.0.width > 20 || b_arc.0.height > 20 {
                    max_rounds_2sheet.unwrap_or_else(|| max_rounds.max(45))
                } else {
                    max_rounds
                };
                let mut state = GameState::new_combined_skirmish(
                    b_arc.0.clone(),
                    b_arc.1.clone(),
                    &t0,
                    &t1,
                    ep_max_rounds,
                    false,
                    use_deployment,
                    &mut rng,
                );
                if skill_diversity
                    || sk0.iter().any(|&s| s != (4, 5))
                    || sk1.iter().any(|&s| s != (4, 5))
                {
                    Self::apply_team_skills(&mut state, &sk0, &sk1);
                }
                state.center_control_weight = cc_w;
                let (cur_graph, cur_tree) =
                    build_graph_and_action_tree(&state, &b_arc.2, state.active_player);
                EnvWorker {
                    worker_idx: i,
                    cur_board: b_arc,
                    team0_indices: t0_idx,
                    team1_indices: t1_idx,
                    rng,
                    state,
                    cur_graph,
                    cur_tree,
                    episodes_completed: 0,
                    bot_personality: bot_pers,
                    last_policy_phi: 0.0,
                    cur_from_psi: false,
                    last_done_from_psi: false,
                    cur_pair_seed: pair_seed,
                    last_done_pair_seed: 0,
                    next_reset_pair_seed: None,
                    psi_pool: Vec::new(),
                    psi_cursor: 0,
                }
            })
            .collect();

        Ok(Self {
            boards,
            mechs,
            archetype_pools,
            team_size: resolved_sizes[0],
            team_sizes: resolved_sizes,
            max_rounds,
            max_rounds_2sheet,
            bv_weight: 0.25,
            kill_weight: 0.0,
            shaping_gamma: 0.996,
            center_control_weight: cc_w,
            psi_prob: 0.0,
            psi_max_pool: 0,
            bot_profile: BotProfile::Princess,
            use_deployment,
            force_mix: fm_owned,
            skill_diversity,
            paired_mirror,
            stitch_prob: stitch_p,
            asymmetric_prob: asym_p,
            asymmetric_archetype: parsed_arch,
            freeform_bv_prob: ff_p,
            base_seed: seed,
            workers,
        })
    }

    fn set_center_control_weight(&mut self, weight: f32) {
        let w = weight.clamp(0.0, 1.0);
        self.center_control_weight = w;
        for worker in &mut self.workers {
            worker.state.center_control_weight = w;
        }
    }

    fn set_asymmetric_prob(&mut self, prob: f32) {
        self.asymmetric_prob = prob.clamp(0.0, 1.0);
    }

    fn set_freeform_bv_prob(&mut self, prob: f32) {
        self.freeform_bv_prob = prob.clamp(0.0, 1.0);
    }

    fn current_pair_seeds(&self) -> Vec<u64> {
        self.workers.iter().map(|w| w.cur_pair_seed).collect()
    }

    fn last_done_pair_seeds(&self) -> Vec<u64> {
        self.workers.iter().map(|w| w.last_done_pair_seed).collect()
    }

    fn set_next_reset_pair_seeds(&mut self, seeds: Vec<Option<u64>>) -> PyResult<()> {
        if seeds.len() != self.workers.len() {
            return Err(PyValueError::new_err(format!(
                "Expected {} next_reset_pair_seeds, got {}",
                self.workers.len(),
                seeds.len()
            )));
        }
        for (w, s) in self.workers.iter_mut().zip(seeds.into_iter()) {
            w.next_reset_pair_seed = s.filter(|&v| v != 0);
        }
        Ok(())
    }

    fn worker_team_counts(&self) -> Vec<(usize, usize)> {
        self.workers
            .iter()
            .map(|w| (w.team0_indices.len(), w.team1_indices.len()))
            .collect()
    }

    fn worker_rosters(&self) -> Vec<(Vec<usize>, Vec<usize>)> {
        self.workers
            .iter()
            .map(|w| (w.team0_indices.clone(), w.team1_indices.clone()))
            .collect()
    }

    fn worker_max_rounds(&self) -> Vec<u16> {
        self.workers.iter().map(|w| w.state.max_rounds).collect()
    }

    fn set_team_sizes(&mut self, sizes: Vec<usize>) -> PyResult<()> {
        if sizes.is_empty() || sizes.iter().any(|&s| s == 0) {
            return Err(PyValueError::new_err("team_sizes must be non-empty with values >= 1"));
        }
        self.team_size = sizes[0];
        self.team_sizes = sizes;
        Ok(())
    }

    fn num_envs(&self) -> usize {
        self.workers.len()
    }

    fn active_players(&self) -> Vec<u8> {
        self.workers.iter().map(|w| w.state.active_player).collect()
    }

    #[pyo3(signature = (bv_weight, kill_weight=0.0, gamma=0.996))]
    fn set_shaping_weights(&mut self, bv_weight: f32, kill_weight: f32, gamma: f32) {
        self.bv_weight = bv_weight;
        self.kill_weight = kill_weight;
        self.shaping_gamma = gamma;
        for w in &mut self.workers {
            w.state.bv_weight = bv_weight;
            w.state.kill_weight = kill_weight;
            w.state.shaping_gamma = gamma;
            // Preserve `last_policy_phi` & `prev_potential` mid-episode for exact Devlin–Kudenko dynamic PBRS!
            if w.state.turn_counter == 0 {
                w.state.prev_potential = w.state.shaping_potential();
            }
        }
    }

    fn worker_potentials(&self, policy_sides: Vec<u8>) -> Vec<f32> {
        self.workers
            .iter()
            .zip(policy_sides.iter())
            .map(|(w, &pside)| {
                let sign = if pside == 0 { 1.0 } else { -1.0 };
                sign * w.state.shaping_potential()
            })
            .collect()
    }

    #[pyo3(signature = (psi_prob, max_pool=64))]
    fn set_psi(&mut self, psi_prob: f32, max_pool: usize) {
        self.psi_prob = psi_prob.clamp(0.0, 1.0);
        self.psi_max_pool = max_pool;
    }

    fn psi_pool_sizes(&self) -> Vec<usize> {
        self.workers.iter().map(|w| w.psi_pool.len()).collect()
    }

    fn clear_psi_pool(&mut self) {
        for w in &mut self.workers {
            w.psi_pool.clear();
            w.psi_cursor = 0;
        }
    }

    fn cur_from_psi(&self) -> Vec<bool> {
        self.workers.iter().map(|w| w.cur_from_psi).collect()
    }

    fn last_done_from_psi(&self) -> Vec<bool> {
        self.workers.iter().map(|w| w.last_done_from_psi).collect()
    }

    fn set_bot_profile(&mut self, profile: &str) -> PyResult<()> {
        self.bot_profile = BotProfile::parse_str(profile).map_err(PyValueError::new_err)?;
        for w in &mut self.workers {
            w.bot_personality = self.bot_profile.personality(&mut w.rng);
        }
        Ok(())
    }

    fn bot_profile(&self) -> &'static str {
        self.bot_profile.as_str()
    }

    fn reset_all<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let cfg = ResetCfg {
            boards: &self.boards,
            mechs: &self.mechs,
            archetype_pools: &self.archetype_pools,
            team_sizes: &self.team_sizes,
            max_rounds: self.max_rounds,
            max_rounds_2sheet: self.max_rounds_2sheet,
            bv_weight: self.bv_weight,
            kill_weight: self.kill_weight,
            shaping_gamma: self.shaping_gamma,
            center_control_weight: self.center_control_weight,
            psi_prob: self.psi_prob,
            bot_profile: self.bot_profile,
            use_deployment: self.use_deployment,
            force_mix: self.force_mix.as_str(),
            skill_diversity: self.skill_diversity,
            paired_mirror: self.paired_mirror,
            stitch_prob: self.stitch_prob,
            asymmetric_prob: self.asymmetric_prob,
            asymmetric_archetype: self.asymmetric_archetype,
            freeform_bv_prob: self.freeform_bv_prob,
            base_seed: self.base_seed,
        };
        py.allow_threads(|| {
            self.workers.par_iter_mut().for_each(|w| {
                w.last_done_from_psi = false;
                w.last_done_pair_seed = 0;
                Self::reset_worker(w, &cfg);
                w.last_policy_phi = w.state.shaping_potential();
            });
        });
        let out = PyList::empty(py);
        for w in &self.workers {
            out.append(pack_observation(py, &w.state, &w.cur_graph, &w.cur_tree)?)?;
        }
        Ok(out)
    }

    fn sample_random_paths(&mut self, py: Python<'_>) -> Vec<Vec<usize>> {
        py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .map(|w| sample_valid_path_rust(&w.cur_tree, &mut w.rng))
                .collect()
        })
    }

    #[pyo3(signature = (temperature=0.0, profile=None))]
    fn bot_action_paths(
        &mut self,
        py: Python<'_>,
        temperature: f32,
        profile: Option<&str>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let prof = match profile {
            Some(p) => BotProfile::parse_str(p).map_err(PyValueError::new_err)?,
            None => self.bot_profile,
        };
        Ok(py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .map(|w| {
                    let pers = if prof == BotProfile::PrincessVaried {
                        w.bot_personality
                    } else {
                        prof.personality(&mut w.rng)
                    };
                    choose_bot_action_path_with_personality(
                        &w.state,
                        &w.cur_tree,
                        &mut w.rng,
                        temperature,
                        prof,
                        pers,
                    )
                })
                .collect()
        }))
    }

    /// Reset all `N` envs and immediately advance any leading bot turns so every returned
    /// observation is guaranteed to have `active_player == policy_sides[i]`.
    #[pyo3(signature = (policy_sides, bot_temperature=0.0))]
    fn reset_vs_bot<'py>(
        &mut self,
        py: Python<'py>,
        policy_sides: Vec<u8>,
        bot_temperature: f32,
    ) -> PyResult<Bound<'py, PyList>> {
        if policy_sides.len() != self.workers.len() {
            return Err(PyValueError::new_err(format!(
                "Expected {} policy_sides, got {}",
                self.workers.len(),
                policy_sides.len()
            )));
        }
        let cfg = ResetCfg {
            boards: &self.boards,
            mechs: &self.mechs,
            archetype_pools: &self.archetype_pools,
            team_sizes: &self.team_sizes,
            max_rounds: self.max_rounds,
            max_rounds_2sheet: self.max_rounds_2sheet,
            bv_weight: self.bv_weight,
            kill_weight: self.kill_weight,
            shaping_gamma: self.shaping_gamma,
            center_control_weight: self.center_control_weight,
            psi_prob: self.psi_prob,
            bot_profile: self.bot_profile,
            use_deployment: self.use_deployment,
            force_mix: self.force_mix.as_str(),
            skill_diversity: self.skill_diversity,
            paired_mirror: self.paired_mirror,
            stitch_prob: self.stitch_prob,
            asymmetric_prob: self.asymmetric_prob,
            asymmetric_archetype: self.asymmetric_archetype,
            freeform_bv_prob: self.freeform_bv_prob,
            base_seed: self.base_seed,
        };
        let bot_profile = self.bot_profile;

        let res: Vec<Result<(), String>> = py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .zip(policy_sides.par_iter())
                .map(|(w, &pside)| {
                    let sign = if pside == 0 { 1.0f32 } else { -1.0f32 };
                    w.last_done_from_psi = false;
                    w.last_done_pair_seed = 0;
                    loop {
                        Self::reset_worker(w, &cfg);
                        Self::advance_bot_turns(w, pside, bot_temperature, bot_profile)?;
                        if !w.state.done {
                            w.last_policy_phi = sign * w.state.shaping_potential();
                            break;
                        }
                    }
                    Ok(())
                })
                .collect()
        });
        for r in res {
            r.map_err(PyValueError::new_err)?;
        }
        let out = PyList::empty(py);
        for w in &self.workers {
            out.append(pack_observation(py, &w.state, &w.cur_graph, &w.cur_tree)?)?;
        }
        Ok(out)
    }

    /// Stationary-MDP vectorized step against the native Rust tactical heuristic bot:
    /// applies each env's policy path, advances all intervening Rust-bot opponent turns inside
    /// `rayon` (accumulating exact policy-side reward), auto-resets finished matches (with PSI
    /// when enabled), and returns `(obs_list, policy_rewards[N], dones[N], winners[N])`.
    #[allow(clippy::type_complexity)]
    #[pyo3(signature = (policy_paths, policy_sides, bot_temperature=0.0))]
    fn step_batch_vs_bot<'py>(
        &mut self,
        py: Python<'py>,
        policy_paths: Vec<Vec<usize>>,
        policy_sides: Vec<u8>,
        bot_temperature: f32,
    ) -> PyResult<(
        Bound<'py, PyList>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<bool>>,
        Vec<Option<u8>>,
    )> {
        let n = self.workers.len();
        if policy_paths.len() != n || policy_sides.len() != n {
            return Err(PyValueError::new_err(format!(
                "Expected {n} paths & policy_sides, got {} / {}",
                policy_paths.len(),
                policy_sides.len()
            )));
        }

        let cfg = ResetCfg {
            boards: &self.boards,
            mechs: &self.mechs,
            archetype_pools: &self.archetype_pools,
            team_sizes: &self.team_sizes,
            max_rounds: self.max_rounds,
            max_rounds_2sheet: self.max_rounds_2sheet,
            bv_weight: self.bv_weight,
            kill_weight: self.kill_weight,
            shaping_gamma: self.shaping_gamma,
            center_control_weight: self.center_control_weight,
            psi_prob: self.psi_prob,
            bot_profile: self.bot_profile,
            use_deployment: self.use_deployment,
            force_mix: self.force_mix.as_str(),
            skill_diversity: self.skill_diversity,
            paired_mirror: self.paired_mirror,
            stitch_prob: self.stitch_prob,
            asymmetric_prob: self.asymmetric_prob,
            asymmetric_archetype: self.asymmetric_archetype,
            freeform_bv_prob: self.freeform_bv_prob,
            base_seed: self.base_seed,
        };
        let shaping_gamma = self.shaping_gamma;
        let psi_max_pool = self.psi_max_pool;
        let bot_profile = self.bot_profile;

        let step_results: Vec<Result<(f32, bool, Option<u8>), String>> = py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .zip(policy_paths.par_iter())
                .zip(policy_sides.par_iter())
                .map(|((w, path), &pside)| {
                    let sign = if pside == 0 { 1.0f32 } else { -1.0f32 };
                    let phi_prev = w.last_policy_phi;
                    let action = w.cur_tree.decode_path(path)?;
                    let out = w.state.apply_macro_action(action, &mut w.rng)?;
                    let mut done = out.done;
                    let mut winner = out.winner;

                    if !done {
                        Self::maybe_store_psi(w, psi_max_pool);
                        let (g, t) = build_graph_and_action_tree(
                            &w.state,
                            &w.cur_board.2,
                            w.state.active_player,
                        );
                        w.cur_graph = g;
                        w.cur_tree = t;

                        // Advance all intervening bot opponent turns inside rayon
                        let _ = Self::advance_bot_turns(
                            w,
                            pside,
                            bot_temperature,
                            bot_profile,
                        )?;
                        done = w.state.done;
                        winner = w.state.winner;
                    }

                    // Exact RL-step-boundary Ng–Harada–Russell / Devlin–Kudenko PBRS:
                    // `r_t = r_term + (gamma * Phi_{t+1}(s_{t+1}) - Phi_t(s_t))` with `Phi(s_term) == 0.0`,
                    // telescoping identically across variable intervening bot turns and dynamic weight annealing!
                    let r_term = sign * w.state.terminal_reward_p0();
                    let phi_next = sign * w.state.shaping_potential();
                    let total_r = r_term + (shaping_gamma * phi_next - phi_prev);

                    if done {
                        w.last_done_from_psi = w.cur_from_psi;
                        w.last_done_pair_seed = w.cur_pair_seed;
                        w.episodes_completed += 1;
                        loop {
                            Self::reset_worker(w, &cfg);
                            Self::advance_bot_turns(
                                w,
                                pside,
                                bot_temperature,
                                bot_profile,
                            )?;
                            if !w.state.done {
                                w.last_policy_phi = sign * w.state.shaping_potential();
                                break;
                            }
                        }
                    } else {
                        w.last_done_from_psi = false;
                        w.last_done_pair_seed = 0;
                        w.last_policy_phi = phi_next;
                    }
                    Ok((total_r, done, winner))
                })
                .collect()
        });

        let mut rewards = Vec::with_capacity(n);
        let mut dones = Vec::with_capacity(n);
        let mut winners = Vec::with_capacity(n);
        for res in step_results {
            let (r, d, win) = res.map_err(PyValueError::new_err)?;
            rewards.push(r);
            dones.push(d);
            winners.push(win);
        }

        let obs_list = PyList::empty(py);
        for w in &self.workers {
            obs_list.append(pack_observation(py, &w.state, &w.cur_graph, &w.cur_tree)?)?;
        }
        Ok((obs_list, rewards.into_pyarray(py), dones.into_pyarray(py), winners))
    }

    /// Step all `N` environments in parallel via `rayon` (releasing the GIL), auto-resetting
    /// finished environments, and return `(obs_list, rewards[N,2], dones[N], winners[N])`.
    #[allow(clippy::type_complexity)]
    fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        paths: Vec<Vec<usize>>,
    ) -> PyResult<(
        Bound<'py, PyList>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<bool>>,
        Vec<Option<u8>>,
    )> {
        if paths.len() != self.workers.len() {
            return Err(PyValueError::new_err(format!(
                "Expected {} paths, got {}",
                self.workers.len(),
                paths.len()
            )));
        }

        let cfg = ResetCfg {
            boards: &self.boards,
            mechs: &self.mechs,
            archetype_pools: &self.archetype_pools,
            team_sizes: &self.team_sizes,
            max_rounds: self.max_rounds,
            max_rounds_2sheet: self.max_rounds_2sheet,
            bv_weight: self.bv_weight,
            kill_weight: self.kill_weight,
            shaping_gamma: self.shaping_gamma,
            center_control_weight: self.center_control_weight,
            psi_prob: self.psi_prob,
            bot_profile: self.bot_profile,
            use_deployment: self.use_deployment,
            force_mix: self.force_mix.as_str(),
            skill_diversity: self.skill_diversity,
            paired_mirror: self.paired_mirror,
            stitch_prob: self.stitch_prob,
            asymmetric_prob: self.asymmetric_prob,
            asymmetric_archetype: self.asymmetric_archetype,
            freeform_bv_prob: self.freeform_bv_prob,
            base_seed: self.base_seed,
        };
        let psi_max_pool = self.psi_max_pool;

        let step_results: Vec<Result<([f32; 2], bool, Option<u8>), String>> = py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .zip(paths.par_iter())
                .map(|(w, path)| {
                    if path.is_empty() {
                        // Clean no-op freeze for already-completed trajectories in multi-agent unrolls
                        w.last_done_from_psi = false;
                        w.last_done_pair_seed = 0;
                        return Ok(([0.0, 0.0], false, None));
                    }
                    let action = w.cur_tree.decode_path(path)?;
                    let out = w.state.apply_macro_action(action, &mut w.rng)?;
                    if out.done {
                        w.last_done_from_psi = w.cur_from_psi;
                        w.last_done_pair_seed = w.cur_pair_seed;
                        w.episodes_completed += 1;
                        Self::reset_worker(w, &cfg);
                        w.last_policy_phi = w.state.shaping_potential();
                    } else {
                        w.last_done_from_psi = false;
                        w.last_done_pair_seed = 0;
                        Self::maybe_store_psi(w, psi_max_pool);
                        let (g, t) = build_graph_and_action_tree(
                            &w.state,
                            &w.cur_board.2,
                            w.state.active_player,
                        );
                        w.cur_graph = g;
                        w.cur_tree = t;
                    }
                    Ok((out.rewards, out.done, out.winner))
                })
                .collect()
        });

        let n = self.workers.len();
        let mut flat_rewards = Vec::with_capacity(n * 2);
        let mut dones = Vec::with_capacity(n);
        let mut winners = Vec::with_capacity(n);
        for res in step_results {
            let (rew, done, win) = res.map_err(PyValueError::new_err)?;
            flat_rewards.push(rew[0]);
            flat_rewards.push(rew[1]);
            dones.push(done);
            winners.push(win);
        }

        let obs_list = PyList::empty(py);
        for w in &self.workers {
            obs_list.append(pack_observation(py, &w.state, &w.cur_graph, &w.cur_tree)?)?;
        }
        let rew_arr = flat_rewards.into_pyarray(py).reshape([n, 2])?;
        let done_arr = dones.into_pyarray(py);
        Ok((obs_list, rew_arr, done_arr, winners))
    }

    /// Pure Rust `rayon` multi-threaded throughput benchmark: steps all `N` envs `steps_per_env`
    /// times (including full v2 `StateGraph` + `ActionTree` construction + auto-reset).
    /// Returns `(total_env_steps, total_episodes_completed)`.
    fn bench_random_rollout(&mut self, py: Python<'_>, steps_per_env: usize) -> (usize, usize) {
        let cfg = ResetCfg {
            boards: &self.boards,
            mechs: &self.mechs,
            archetype_pools: &self.archetype_pools,
            team_sizes: &self.team_sizes,
            max_rounds: self.max_rounds,
            max_rounds_2sheet: self.max_rounds_2sheet,
            bv_weight: self.bv_weight,
            kill_weight: self.kill_weight,
            shaping_gamma: self.shaping_gamma,
            center_control_weight: self.center_control_weight,
            psi_prob: self.psi_prob,
            bot_profile: self.bot_profile,
            use_deployment: self.use_deployment,
            force_mix: self.force_mix.as_str(),
            skill_diversity: self.skill_diversity,
            paired_mirror: self.paired_mirror,
            stitch_prob: self.stitch_prob,
            asymmetric_prob: self.asymmetric_prob,
            asymmetric_archetype: self.asymmetric_archetype,
            freeform_bv_prob: self.freeform_bv_prob,
            base_seed: self.base_seed,
        };
        let total_eps: usize = py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .map(|w| {
                    let mut eps = 0usize;
                    for _ in 0..steps_per_env {
                        let path = sample_valid_path_rust(&w.cur_tree, &mut w.rng);
                        let action = w.cur_tree.decode_path(&path).unwrap();
                        let out = w.state.apply_macro_action(action, &mut w.rng).unwrap();
                        if out.done {
                            eps += 1;
                            w.episodes_completed += 1;
                            Self::reset_worker(w, &cfg);
                        } else {
                            let (g, t) = build_graph_and_action_tree(
                                &w.state,
                                &w.cur_board.2,
                                w.state.active_player,
                            );
                            w.cur_graph = g;
                            w.cur_tree = t;
                        }
                    }
                    eps
                })
                .sum()
        });
        (self.workers.len() * steps_per_env, total_eps)
    }

    /// Pure Rust `rayon` tactical heuristic bot vs bot throughput benchmark.
    #[pyo3(signature = (steps_per_env, temperature=0.0))]
    fn bench_bot_rollout(
        &mut self,
        py: Python<'_>,
        steps_per_env: usize,
        temperature: f32,
    ) -> (usize, usize) {
        let cfg = ResetCfg {
            boards: &self.boards,
            mechs: &self.mechs,
            archetype_pools: &self.archetype_pools,
            team_sizes: &self.team_sizes,
            max_rounds: self.max_rounds,
            max_rounds_2sheet: self.max_rounds_2sheet,
            bv_weight: self.bv_weight,
            kill_weight: self.kill_weight,
            shaping_gamma: self.shaping_gamma,
            center_control_weight: self.center_control_weight,
            psi_prob: self.psi_prob,
            bot_profile: self.bot_profile,
            use_deployment: self.use_deployment,
            force_mix: self.force_mix.as_str(),
            skill_diversity: self.skill_diversity,
            paired_mirror: self.paired_mirror,
            stitch_prob: self.stitch_prob,
            asymmetric_prob: self.asymmetric_prob,
            asymmetric_archetype: self.asymmetric_archetype,
            freeform_bv_prob: self.freeform_bv_prob,
            base_seed: self.base_seed,
        };
        let bot_profile = self.bot_profile;
        let total_eps: usize = py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .map(|w| {
                    let mut eps = 0usize;
                    for _ in 0..steps_per_env {
                        let path = choose_bot_action_path_with_personality(
                            &w.state,
                            &w.cur_tree,
                            &mut w.rng,
                            temperature,
                            bot_profile,
                            w.bot_personality,
                        );
                        let action = w.cur_tree.decode_path(&path).unwrap();
                        let out = w.state.apply_macro_action(action, &mut w.rng).unwrap();
                        if out.done {
                            eps += 1;
                            w.episodes_completed += 1;
                            Self::reset_worker(w, &cfg);
                        } else {
                            let (g, t) = build_graph_and_action_tree(
                                &w.state,
                                &w.cur_board.2,
                                w.state.active_player,
                            );
                            w.cur_graph = g;
                            w.cur_tree = t;
                        }
                    }
                    eps
                })
                .sum()
        });
        (self.workers.len() * steps_per_env, total_eps)
    }
}

// ---------------------------------------------------------------------------
// Layer 2 & Layer 3 Oracle / Golden Trace / Monte Carlo Verification Helpers
// ---------------------------------------------------------------------------

fn hydrate_unit(board: &Board, v: &serde_json::Value) -> Result<Unit, String> {
    let unit_path = v
        .get("mtf")
        .or_else(|| v.get("unit_file"))
        .or_else(|| v.get("blk"))
        .and_then(|s| s.as_str())
        .ok_or("Missing 'mtf'/'unit_file'/'blk' in unit spec")?;
    let tpl = load_unit_template(unit_path)?;
    let id = v.get("id").and_then(|n| n.as_u64()).unwrap_or(1) as u32;
    let player = v.get("player").and_then(|n| n.as_u64()).unwrap_or(0) as u8;
    let team = v
        .get("team")
        .and_then(|n| n.as_u64())
        .unwrap_or(if player == 0 { 1 } else { 2 }) as u8;
    let x = v.get("x").and_then(|n| n.as_i64()).unwrap_or(0) as i16;
    let y = v.get("y").and_then(|n| n.as_i64()).unwrap_or(0) as i16;
    let facing = Facing::new(v.get("facing").and_then(|n| n.as_u64()).unwrap_or(0) as u8);
    let mut u = Unit::from_unit_template(
        id,
        player,
        team,
        &tpl,
        unit_path.to_string(),
        Coords::new(x, y),
        facing,
        Some(board),
    );
    if let Some(dep) = v.get("deployed").and_then(|b| b.as_bool()) {
        u.deployed = dep;
    }
    if let Some(sf) = v.get("secondary_facing").and_then(|n| n.as_u64()) {
        u.secondary_facing = Facing::new(sf as u8);
    }
    if u.unit_class == UnitClass::Infantry {
        u.facing = Facing::new(0);
        u.secondary_facing = Facing::new(0);
    }
    if let Some(p) = v.get("prone").and_then(|b| b.as_bool()) {
        u.prone = p;
    }
    if let Some(sd) = v.get("shutdown").and_then(|b| b.as_bool()) {
        u.shutdown = sd;
    }
    if let Some(el) = v.get("elevation").and_then(|n| n.as_i64()) {
        u.elevation = el as i32;
    }
    if let Some(h) = v.get("heat").and_then(|n| n.as_i64()) {
        u.heat = h as i32;
    }
    if let Some(hb) = v.get("heat_buildup").and_then(|n| n.as_i64()) {
        u.heat_buildup = hb as i32;
    }
    if let Some(m) = v.get("moved").and_then(|s| s.as_str()) {
        u.moved_this_round = MoveMode::from_megamek_str(m);
    }
    if let Some(dd) = v.get("delta_distance").and_then(|n| n.as_u64()) {
        u.hexes_moved = dd as u8;
    }
    if let Some(g) = v.get("gunnery").and_then(|n| n.as_u64()) {
        u.gunnery = g as u8;
    }
    if let Some(p) = v.get("piloting").and_then(|n| n.as_u64()) {
        u.piloting = p as u8;
    }
    if let Some(ph) = v.get("pilot_hits").and_then(|n| n.as_u64()) {
        u.pilot_hits = ph as u8;
    }
    if let Some(pu) = v.get("pilot_unconscious").and_then(|b| b.as_bool()) {
        u.pilot_unconscious = pu;
    }
    if let Some(pd) = v.get("pilot_dead").and_then(|b| b.as_bool()) {
        u.pilot_dead = pd;
        if pd {
            u.destroyed = true;
        }
    }
    if let Some(sl) = v.get("has_searchlight").and_then(|b| b.as_bool()) {
        u.has_searchlight = sl;
    }
    if let Some(af) = v.get("armor_front").and_then(|a| a.as_array()) {
        for (loc, val) in af.iter().enumerate().take(8) {
            if let Some(n) = val.as_i64() {
                u.armor_front[loc] = (n as i32).max(0);
            }
        }
    }
    if let Some(ar) = v.get("armor_rear").and_then(|a| a.as_array()) {
        for (i, val) in ar.iter().enumerate().take(3) {
            if let Some(n) = val.as_i64() {
                u.armor_rear[i] = (n as i32).max(0);
            }
        }
    }
    if let Some(int_arr) = v.get("internal").and_then(|a| a.as_array()) {
        for (loc, val) in int_arr.iter().enumerate().take(8) {
            if let Some(n) = val.as_i64() {
                u.internal[loc] = (n as i32).max(0);
                // Only mark locations with nonzero original internal structure as destroyed!
                if n <= 0 && u.max_internal[loc] > 0 {
                    if let Some(l) = Location::from_u8(loc as u8) {
                        u.destroy_location(l);
                    }
                }
            }
        }
        if u.unit_class == UnitClass::Infantry {
            u.weight_tons = u.current_weight_tons();
        }
    }
    // Tank-specific damage state hydration
    if let Some(tl) = v.get("turret_locked").and_then(|b| b.as_bool()) {
        u.turret_locked = tl;
    }
    if let Some(im) = v.get("immobilized").and_then(|b| b.as_bool()) {
        u.immobilized = im;
    }
    if let Some(md) = v.get("motive_damage").and_then(|n| n.as_u64()) {
        u.motive_damage = md as u8;
    }
    if let Some(mp) = v.get("motive_penalty").and_then(|n| n.as_u64()) {
        u.motive_penalty = mp as u8;
    }
    if let Some(sh) = v.get("tank_sensor_hits").and_then(|n| n.as_u64()) {
        u.tank_sensor_hits = sh as u8;
    }
    if let Some(eh) = v.get("tank_engine_hit").and_then(|b| b.as_bool()) {
        u.tank_engine_hit = eh;
    }
    if let Some(dh) = v.get("driver_hit").and_then(|b| b.as_bool()) {
        u.driver_hit = dh;
    }
    if let Some(ch) = v.get("commander_hit").and_then(|b| b.as_bool()) {
        u.commander_hit = ch;
    }
    if let Some(st) = v.get("stunned_turns").and_then(|n| n.as_u64()) {
        u.stunned_turns = st as u8;
    }
    if let Some(stab) = v.get("tank_stabilizer_hit").and_then(|a| a.as_array()) {
        for (loc, val) in stab.iter().enumerate().take(8) {
            if let Some(b) = val.as_bool() {
                u.tank_stabilizer_hit[loc] = b;
            }
        }
    }
    if let Some(ammo_arr) = v.get("ammo_shots").and_then(|a| a.as_array()) {
        // Hydrate per-bin remaining shots in matching order by (location, optional weapon kind)
        let mut used = vec![false; u.ammo_bins.len()];
        for ab in ammo_arr {
            let loc_u = ab.get("loc").and_then(|n| n.as_u64()).unwrap_or(99) as u8;
            let shots = ab.get("shots").and_then(|n| n.as_u64()).unwrap_or(0) as u16;
            let dest = ab.get("destroyed").and_then(|b| b.as_bool()).unwrap_or(false);
            let name_lc = ab
                .get("name")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut matched_idx = None;
            if !name_lc.is_empty() {
                for (bi, bin) in u.ammo_bins.iter().enumerate() {
                    if !used[bi]
                        && bin.location.idx() as u8 == loc_u
                        && name_lc.contains(&bin.kind.spec().name.to_ascii_lowercase())
                    {
                        matched_idx = Some(bi);
                        break;
                    }
                }
            }
            if matched_idx.is_none() {
                for (bi, bin) in u.ammo_bins.iter().enumerate() {
                    if !used[bi] && bin.location.idx() as u8 == loc_u {
                        matched_idx = Some(bi);
                        break;
                    }
                }
            }
            if let Some(bi) = matched_idx {
                u.ammo_bins[bi].shots_left = shots;
                u.ammo_bins[bi].destroyed = dest;
                used[bi] = true;
            }
        }
    }
    if let Some(ws_arr) = v.get("weapons_status").and_then(|a| a.as_array()) {
        for (wi, ws) in ws_arr.iter().enumerate() {
            if wi >= u.weapons.len() {
                break;
            }
            if let Some(d) = ws.get("destroyed").and_then(|b| b.as_bool()) {
                if d {
                    u.weapons[wi].destroyed = true;
                }
            }
            if let Some(j) = ws.get("jammed").and_then(|b| b.as_bool()) {
                if j {
                    u.weapons[wi].jammed = true;
                }
            }
            if let Some(used) = ws.get("used_this_round").and_then(|b| b.as_bool()) {
                u.weapons[wi].fired_this_round = used;
                if used {
                    if u.weapons[wi].location == Location::LeftArm {
                        u.arm_fired_this_round[0] = true;
                    } else if u.weapons[wi].location == Location::RightArm {
                        u.arm_fired_this_round[1] = true;
                    }
                }
            }
        }
    }
    if let Some(ibv) = v.get("initial_bv").and_then(|n| n.as_u64()) {
        if ibv > 0 {
            u.initial_bv = ibv as u32;
        }
    }
    if let Some(crits) = v.get("crits_hit").and_then(|a| a.as_array()) {
        for pair in crits {
            if let Some(arr) = pair.as_array() {
                if arr.len() == 2 {
                    if let (Some(loc_u), Some(slot_u)) = (arr[0].as_u64(), arr[1].as_u64()) {
                        if let Some(l) = Location::from_u8(loc_u as u8) {
                            u.mark_crit_hit(l, slot_u as usize);
                        }
                    }
                }
            }
        }
    }
    if let Some(d) = v.get("destroyed").and_then(|b| b.as_bool()) {
        if d {
            u.destroyed = true;
        }
    }
    if let Some(hm) = v.get("has_moved_phase").and_then(|b| b.as_bool()) {
        u.has_moved_phase = hm;
    }
    if let Some(hf) = v.get("has_fired_phase").and_then(|b| b.as_bool()) {
        u.has_fired_phase = hf;
    }
    if let Some(hp) = v.get("has_physical_phase").and_then(|b| b.as_bool()) {
        u.has_physical_phase = hp;
    }
    Ok(u)
}

#[pyfunction]
fn schema_version() -> &'static str {
    crate::schema_version()
}

#[pyfunction]
fn parse_mtf_json(path: &str) -> PyResult<String> {
    let tpl = MechTemplate::from_file(path).map_err(PyValueError::new_err)?;
    serde_json::to_string(&tpl).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn parse_unit_json(path: &str) -> PyResult<String> {
    let tpl = load_unit_template(path).map_err(PyValueError::new_err)?;
    serde_json::to_string(&tpl).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, unit_class, move_mode, sx, sy, facing, prone, walk_mp, run_mp, jump_mp, torso_jump_mp, enemies, friendlies, include_backwards=true))]
#[allow(clippy::too_many_arguments)]
fn calc_paths_unit_json(
    board_path: Option<&str>,
    unit_class: &str,
    move_mode: &str,
    sx: i16,
    sy: i16,
    facing: u8,
    prone: bool,
    walk_mp: u8,
    run_mp: u8,
    jump_mp: u8,
    torso_jump_mp: u8,
    enemies: Vec<(i16, i16)>,
    friendlies: Vec<(i16, i16, String)>,
    include_backwards: bool,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let ucls = parse_unit_class_str(unit_class)?;
    let mmode = parse_ground_move_mode_str(move_mode)?;
    let e_units: Vec<(Coords, UnitClass)> = enemies
        .into_iter()
        .map(|(x, y)| (Coords::new(x, y), UnitClass::BipedMek))
        .collect();
    let mut f_units: Vec<(Coords, UnitClass)> = Vec::with_capacity(friendlies.len());
    for (x, y, cs) in friendlies {
        f_units.push((Coords::new(x, y), parse_unit_class_str(&cs)?));
    }
    let moves = compute_legal_moves_for_mode(
        &board,
        ucls,
        mmode,
        Coords::new(sx, sy),
        Facing::new(facing),
        prone,
        walk_mp,
        run_mp,
        jump_mp,
        torso_jump_mp,
        &e_units,
        &f_units,
        include_backwards,
    );
    serde_json::to_string(&moves).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, unit_class, move_mode, player, deployed_friendlies, deployed_enemies))]
fn calc_deployment_json(
    board_path: Option<&str>,
    unit_class: &str,
    move_mode: &str,
    player: u8,
    deployed_friendlies: Vec<(i16, i16, String)>,
    deployed_enemies: Vec<(i16, i16)>,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let ucls = parse_unit_class_str(unit_class)?;
    let mmode = parse_ground_move_mode_str(move_mode)?;
    let mut f_units = Vec::with_capacity(deployed_friendlies.len());
    for (x, y, cs) in deployed_friendlies {
        f_units.push((Coords::new(x, y), parse_unit_class_str(&cs)?));
    }
    let e_coords: Vec<Coords> = deployed_enemies
        .into_iter()
        .map(|(x, y)| Coords::new(x, y))
        .collect();
    let opts = compute_deployment_options(&board, ucls, mmode, player, &f_units, &e_coords);
    serde_json::to_string(&opts).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn parse_unit_class_str(s: &str) -> PyResult<UnitClass> {
    match s.trim().to_ascii_lowercase().as_str() {
        "biped" | "bipedmek" | "biped_mek" | "mek" => Ok(UnitClass::BipedMek),
        "quad" | "quadmek" | "quad_mek" => Ok(UnitClass::QuadMek),
        "vehicle" | "tank" => Ok(UnitClass::Vehicle),
        "infantry" | "inf" => Ok(UnitClass::Infantry),
        other => Err(PyValueError::new_err(format!("Unknown unit_class '{other}'"))),
    }
}

fn parse_ground_move_mode_str(s: &str) -> PyResult<GroundMoveMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "biped" => Ok(GroundMoveMode::Biped),
        "quad" => Ok(GroundMoveMode::Quad),
        "tracked" => Ok(GroundMoveMode::Tracked),
        "wheeled" => Ok(GroundMoveMode::Wheeled),
        "hover" => Ok(GroundMoveMode::Hover),
        "inf_leg" | "leg" | "foot" => Ok(GroundMoveMode::InfLeg),
        "inf_motorized" | "motorized" => Ok(GroundMoveMode::InfMotorized),
        "inf_jump" | "jump" => Ok(GroundMoveMode::InfJump),
        other => Err(PyValueError::new_err(format!("Unknown move_mode '{other}'"))),
    }
}

#[pyfunction]
fn parse_board_json(path: &str) -> PyResult<String> {
    let board = Board::from_file(path).map_err(PyValueError::new_err)?;
    serde_json::to_string(&board).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, ax, ay, a_elev, a_prone, tx, ty, t_elev, t_prone))]
#[allow(clippy::too_many_arguments)]
fn calc_los_json(
    board_path: Option<&str>,
    ax: i16,
    ay: i16,
    a_elev: i32,
    a_prone: bool,
    tx: i16,
    ty: i16,
    t_elev: i32,
    t_prone: bool,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let res = calculate_los(
        &board,
        Coords::new(ax, ay),
        a_elev,
        a_prone,
        Coords::new(tx, ty),
        t_elev,
        t_prone,
    );
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, sx, sy, facing, prone, walk_mp, run_mp, jump_mp, torso_jump_mp, enemies, friendlies, include_backwards=false))]
#[allow(clippy::too_many_arguments)]
fn calc_paths_json(
    board_path: Option<&str>,
    sx: i16,
    sy: i16,
    facing: u8,
    prone: bool,
    walk_mp: u8,
    run_mp: u8,
    jump_mp: u8,
    torso_jump_mp: u8,
    enemies: Vec<(i16, i16)>,
    friendlies: Vec<(i16, i16)>,
    include_backwards: bool,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let e_coords: Vec<Coords> = enemies.into_iter().map(|(x, y)| Coords::new(x, y)).collect();
    let f_coords: Vec<Coords> = friendlies
        .into_iter()
        .map(|(x, y)| Coords::new(x, y))
        .collect();
    let moves = compute_legal_moves(
        &board,
        Coords::new(sx, sy),
        Facing::new(facing),
        prone,
        walk_mp,
        run_mp,
        jump_mp,
        torso_jump_mp,
        &e_coords,
        &f_coords,
        include_backwards,
    );
    serde_json::to_string(&moves).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, attacker_json, target_json, weapon_idx, torso_twist=0, is_secondary=false))]
fn calc_weapon_to_hit_json(
    board_path: Option<&str>,
    attacker_json: &str,
    target_json: &str,
    weapon_idx: usize,
    torso_twist: i8,
    is_secondary: bool,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let av: serde_json::Value =
        serde_json::from_str(attacker_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let tv: serde_json::Value =
        serde_json::from_str(target_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut attacker = hydrate_unit(&board, &av).map_err(PyValueError::new_err)?;
    if torso_twist != 0 {
        attacker.secondary_facing = attacker.facing.rotate(torso_twist);
    }
    let target = hydrate_unit(&board, &tv).map_err(PyValueError::new_err)?;
    let res = calc_weapon_to_hit(&board, &attacker, &target, weapon_idx, is_secondary, false);
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, attacker_json, target_json, attack_type))]
fn calc_physical_to_hit_json(
    board_path: Option<&str>,
    attacker_json: &str,
    target_json: &str,
    attack_type: &str,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let av: serde_json::Value =
        serde_json::from_str(attacker_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let tv: serde_json::Value =
        serde_json::from_str(target_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let attacker = hydrate_unit(&board, &av).map_err(PyValueError::new_err)?;
    let target = hydrate_unit(&board, &tv).map_err(PyValueError::new_err)?;
    let kind = parse_physical_kind(attack_type)?;
    let res = calc_physical_to_hit(&board, &attacker, &target, kind);
    serde_json::to_string(&res).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn parse_physical_kind(s: &str) -> PyResult<PhysicalKind> {
    match s {
        "punch_left" => Ok(PhysicalKind::PunchLeft),
        "punch_right" => Ok(PhysicalKind::PunchRight),
        "kick_left" => Ok(PhysicalKind::KickLeft),
        "kick_right" => Ok(PhysicalKind::KickRight),
        "push" => Ok(PhysicalKind::Push),
        other => Err(PyValueError::new_err(format!(
            "Unknown physical attack: {other}"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (board_path, units_json, rng_tape))]
fn resolve_heat_json(
    board_path: Option<&str>,
    units_json: &str,
    rng_tape: Vec<(u32, u32)>,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let uv: Vec<serde_json::Value> =
        serde_json::from_str(units_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut units = Vec::with_capacity(uv.len());
    for v in &uv {
        units.push(hydrate_unit(&board, v).map_err(PyValueError::new_err)?);
    }
    let mut tape = TapeRng::new(rng_tape);
    let mut reports = Vec::new();
    resolve_heat_phase(&board, &mut units, &mut tape, &mut reports);
    let out = serde_json::json!({
        "units": units,
        "reports": reports,
        "rng_remaining": tape.remaining(),
    });
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, units_json, attacks_json, rng_tape))]
fn resolve_firing_atomic_json(
    board_path: Option<&str>,
    units_json: &str,
    attacks_json: &str,
    rng_tape: Vec<(u32, u32)>,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let uv: Vec<serde_json::Value> =
        serde_json::from_str(units_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let av: Vec<serde_json::Value> =
        serde_json::from_str(attacks_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut units = Vec::with_capacity(uv.len());
    for v in &uv {
        units.push(hydrate_unit(&board, v).map_err(PyValueError::new_err)?);
    }
    let mut tape = TapeRng::new(rng_tape);
    let mut reports = Vec::new();
    let mut first_target_by_attacker: HashMap<u32, u32> = HashMap::new();
    let mut reqs = Vec::with_capacity(av.len());

    for atk in &av {
        let aid = atk["attacker_id"].as_u64().unwrap_or(0) as u32;
        let tid = atk["target_id"].as_u64().unwrap_or(0) as u32;
        let widx = atk["weapon_idx"].as_u64().unwrap_or(0) as usize;
        let is_sec = match first_target_by_attacker.get(&aid) {
            Some(&pt) => pt != tid,
            None => {
                first_target_by_attacker.insert(aid, tid);
                false
            }
        };
        let torso_twist = atk.get("torso_twist").and_then(|n| n.as_i64()).map(|n| n as i8);
        let aimed_location = atk
            .get("aimed_location")
            .and_then(|n| n.as_i64())
            .filter(|&n| (0..8).contains(&n))
            .and_then(|n| Location::from_u8(n as u8));
        reqs.push(WeaponAttackRequest {
            attacker_id: aid,
            target_id: tid,
            weapon_idx: widx,
            is_secondary: is_sec,
            other_arm_fired_while_prone: false,
            torso_twist,
            aimed_location,
        });
    }

    resolve_firing_batch(&board, &mut units, &reqs, &mut tape, &mut reports);

    let out = serde_json::json!({
        "units": units,
        "reports": reports,
        "rng_remaining": tape.remaining(),
    });
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (board_path, units_json, attacks_json, rng_tape))]
fn resolve_physical_atomic_json(
    board_path: Option<&str>,
    units_json: &str,
    attacks_json: &str,
    rng_tape: Vec<(u32, u32)>,
) -> PyResult<String> {
    let board = match board_path {
        Some(p) if !p.is_empty() => Board::from_file(p).map_err(PyValueError::new_err)?,
        _ => Board::new_clear(16, 17),
    };
    let uv: Vec<serde_json::Value> =
        serde_json::from_str(units_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let av: Vec<serde_json::Value> =
        serde_json::from_str(attacks_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut units = Vec::with_capacity(uv.len());
    for v in &uv {
        units.push(hydrate_unit(&board, v).map_err(PyValueError::new_err)?);
    }
    let mut tape = TapeRng::new(rng_tape);
    let mut reports = Vec::new();
    let mut reqs = Vec::with_capacity(av.len());
    for atk in &av {
        let aid = atk["attacker_id"].as_u64().unwrap_or(0) as u32;
        let tid = atk["target_id"].as_u64().unwrap_or(0) as u32;
        let kind = parse_physical_kind(atk["attack_type"].as_str().unwrap_or(""))?;
        reqs.push(PhysicalAttackRequest {
            attacker_id: aid,
            target_id: tid,
            kind,
        });
    }
    resolve_physical_batch(&board, &mut units, &reqs, &mut tape, &mut reports);

    let out = serde_json::json!({
        "units": units,
        "reports": reports,
        "rng_remaining": tape.remaining(),
    });
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Fast 50,000-trial parallel Monte Carlo combat distribution generator (Layer 3 KS / chi-squared gate).
/// Fires ALL ready weapons of `attacker_mtf` at `target_mtf` at `distance` hexes on a clear board
/// for `trials` independent trials and returns exact hit/damage/location-damage histograms.
#[pyfunction]
#[pyo3(signature = (attacker_mtf, target_mtf, distance=5, trials=50000, seed=42))]
fn run_monte_carlo_salvo_json(
    py: Python<'_>,
    attacker_mtf: &str,
    target_mtf: &str,
    distance: i16,
    trials: usize,
    seed: u64,
) -> PyResult<String> {
    let board = Board::new_clear(16, 17);
    let a_tpl = MechTemplate::from_file(attacker_mtf).map_err(PyValueError::new_err)?;
    let t_tpl = MechTemplate::from_file(target_mtf).map_err(PyValueError::new_err)?;
    let base_a = Unit::from_template(
        1,
        0,
        1,
        &a_tpl,
        attacker_mtf.to_string(),
        Coords::new(4, 8),
        Facing::new(1),
        Some(&board),
    );
    let base_t = Unit::from_template(
        2,
        1,
        2,
        &t_tpl,
        target_mtf.to_string(),
        Coords::new(4 + distance, 8),
        Facing::new(4),
        Some(&board),
    );
    let max_t_hp = base_t.total_armor() + base_t.total_internal();

    // Run `trials` independent salvos in parallel across CPU cores!
    let results: Vec<(i32, [i32; 8], bool, u32)> = py.allow_threads(|| {
        (0..trials)
            .into_par_iter()
            .map(|i| {
                let mut rng = FastRng::from_seed(
                    seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut a = base_a.clone();
                let mut t = base_t.clone();
                let mut reports = Vec::new();
                let mut hits = 0u32;
                for wi in 0..a.weapons.len() {
                    if resolve_weapon_attack(&board, &mut a, &mut t, wi, false, false, &mut rng, &mut reports) {
                        hits += 1;
                    }
                }
                let dmg_dealt = max_t_hp - (t.total_armor() + t.total_internal());
                let mut loc_dmg = [0i32; 8];
                for loc in 0..8 {
                    loc_dmg[loc] = (base_t.armor_front[loc] - t.armor_front[loc])
                        + (base_t.internal[loc] - t.internal[loc]);
                }
                (dmg_dealt, loc_dmg, !t.is_alive(), hits)
            })
            .collect()
    });

    let mut total_dmg_hist: HashMap<i32, usize> = HashMap::new();
    let mut loc_dmg_sum = [0i64; 8];
    let mut kills = 0usize;
    let mut hits_sum = 0u64;
    let mut dmg_sum = 0i64;
    for (dmg, ld, killed, hits) in &results {
        *total_dmg_hist.entry(*dmg).or_insert(0) += 1;
        dmg_sum += *dmg as i64;
        for l in 0..8 {
            loc_dmg_sum[l] += ld[l] as i64;
        }
        if *killed {
            kills += 1;
        }
        hits_sum += *hits as u64;
    }

    let out = serde_json::json!({
        "trials": trials,
        "mean_damage": dmg_sum as f64 / trials as f64,
        "mean_hits": hits_sum as f64 / trials as f64,
        "kill_rate": kills as f64 / trials as f64,
        "loc_damage_means": loc_dmg_sum.map(|s| s as f64 / trials as f64),
        "damage_histogram": total_dmg_hist,
    });
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Fast `rayon`-parallel head-to-head matchup comparing two `BotProfile` heuristics.
/// Returns JSON `{matches, wins_a, wins_b, draws, win_rate_a, avg_rounds, total_steps, steps_per_sec}`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (board_paths, mech_paths, num_matches=128, team_size=2, profile_a="princess", profile_b="legacy", mirror=true, seed=42, max_rounds=30))]
fn bench_bot_matchup_json(
    py: Python<'_>,
    board_paths: Vec<String>,
    mech_paths: Vec<String>,
    num_matches: usize,
    team_size: usize,
    profile_a: &str,
    profile_b: &str,
    mirror: bool,
    seed: u64,
    max_rounds: u16,
) -> PyResult<String> {
    let pa = BotProfile::parse_str(profile_a).map_err(PyValueError::new_err)?;
    let pb = BotProfile::parse_str(profile_b).map_err(PyValueError::new_err)?;
    if mech_paths.is_empty() {
        return Err(PyValueError::new_err("mech_paths must be non-empty"));
    }
    let mut boards = Vec::new();
    if board_paths.is_empty() {
        let b = Board::new_clear(16, 17);
        let c = CachedBoardGraph::from_board(&b);
        boards.push(Arc::new((b, String::new(), c)));
    } else {
        for bp in board_paths {
            let b = Board::from_file(&bp).map_err(PyValueError::new_err)?;
            let c = CachedBoardGraph::from_board(&b);
            boards.push(Arc::new((b, bp, c)));
        }
    }
    let mut mechs = Vec::new();
    for mp in mech_paths {
        let tpl = load_unit_template(&mp).map_err(PyValueError::new_err)?;
        mechs.push(Arc::new((tpl, mp)));
    }

    let t0 = std::time::Instant::now();
    let outcomes: Vec<(Option<u8>, u8, u16, usize)> = py.allow_threads(|| {
        (0..num_matches)
            .into_par_iter()
            .map(|m| {
                // Pair even/odd seeds identically with swapped sides so side bias cancels cleanly!
                let pair_id = (m / 2) as u64;
                let a_side = (m % 2) as u8;
                let mut setup_rng = FastRng::from_seed(
                    seed.wrapping_add(pair_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let bi = setup_rng.random_int(boards.len() as u32) as usize;
                let mut t0_vec = Vec::with_capacity(team_size);
                let mut t1_vec = Vec::with_capacity(team_size);
                for _ in 0..team_size {
                    let m0 = setup_rng.random_int(mechs.len() as u32) as usize;
                    let m1 = if mirror {
                        m0
                    } else {
                        setup_rng.random_int(mechs.len() as u32) as usize
                    };
                    t0_vec.push((mechs[m0].0.clone(), mechs[m0].1.clone()));
                    t1_vec.push((mechs[m1].0.clone(), mechs[m1].1.clone()));
                }
                let mut rng = FastRng::from_seed(
                    seed.wrapping_add((m as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                );
                let b_arc = &boards[bi];
                let (team0, team1) = if a_side == 0 {
                    (&t0_vec, &t1_vec)
                } else {
                    (&t1_vec, &t0_vec)
                };
                let mut state = GameState::new_combined_skirmish(
                    b_arc.0.clone(),
                    b_arc.1.clone(),
                    team0,
                    team1,
                    max_rounds,
                    false,
                    false,
                    &mut rng,
                );
                let mut steps = 0usize;
                while !state.done && steps < 800 {
                    let (_, tree) =
                        build_graph_and_action_tree(&state, &b_arc.2, state.active_player);
                    let prof = if state.active_player == a_side { pa } else { pb };
                    let path =
                        choose_bot_action_path_with_profile(&state, &tree, &mut rng, 0.0, prof);
                    let act = tree.decode_path(&path).unwrap();
                    state.apply_macro_action(act, &mut rng).unwrap();
                    steps += 1;
                }
                (state.winner, a_side, state.round, steps)
            })
            .collect()
    });
    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);

    let mut wins_a = 0usize;
    let mut wins_b = 0usize;
    let mut draws = 0usize;
    let mut rounds_sum = 0u64;
    let mut steps_sum = 0usize;
    for (w, a_side, rnd, st) in outcomes {
        rounds_sum += rnd as u64;
        steps_sum += st;
        match w {
            Some(s) if s == a_side => wins_a += 1,
            Some(_) => wins_b += 1,
            None => draws += 1,
        }
    }
    let out = serde_json::json!({
        "matches": num_matches,
        "profile_a": pa.as_str(),
        "profile_b": pb.as_str(),
        "team_size": team_size,
        "mirror": mirror,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "win_rate_a": wins_a as f64 / (num_matches.max(1) as f64),
        "score_rate_a": (wins_a as f64 + 0.5 * draws as f64) / (num_matches.max(1) as f64),
        "avg_rounds": rounds_sum as f64 / (num_matches.max(1) as f64),
        "total_steps": steps_sum,
        "steps_per_sec": steps_sum as f64 / elapsed,
    });
    serde_json::to_string(&out).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Evaluate our exact compiled Rust tactical bot directly on a live MegaMek game snapshot
/// (serialized by `ParityStateSerializer` + `RLDataPipeline` `TOPOLOGY` hex array) so `bot.rs`
/// can play directly against real headless MegaMek Princess via `RLBotClient`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (width, height, hexes_json, units_json, phase_str, active_player, selectable_ids, pending_attacks_json="[]", temperature=0.0, profile="princess", seed=42))]
fn choose_bot_action_from_parity_json(
    width: u16,
    height: u16,
    hexes_json: &str,
    units_json: &str,
    phase_str: &str,
    active_player: u8,
    selectable_ids: Vec<u32>,
    pending_attacks_json: &str,
    temperature: f32,
    profile: &str,
    seed: u64,
) -> PyResult<String> {
    let prof = BotProfile::parse_str(profile).map_err(PyValueError::new_err)?;
    let raw_hexes: Vec<Vec<f32>> =
        serde_json::from_str(hexes_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let expected = (width as usize) * (height as usize);
    if raw_hexes.len() != expected {
        return Err(PyValueError::new_err(format!(
            "Expected {expected} hexes for {width}x{height}, got {}",
            raw_hexes.len()
        )));
    }
    let mut hexes = Vec::with_capacity(expected);
    for h in &raw_hexes {
        let (elev, woods, water, rough, pavement, road) = if h.len() >= 16 {
            let el = (h[4] * 10.0).round() as i8;
            let wd = if h[6] > 0.5 {
                2u8
            } else if h[5] > 0.5 {
                1u8
            } else {
                0u8
            };
            let wt = (h[7] * 4.0).round().clamp(0.0, 4.0) as u8;
            (el, wd, wt, h[8] > 0.5, h[9] > 0.5, h[10] > 0.5)
        } else {
            let el = h.first().copied().unwrap_or(0.0).round() as i8;
            let wd = h.get(1).copied().unwrap_or(0.0).round().clamp(0.0, 3.0) as u8;
            let wt = h.get(2).copied().unwrap_or(0.0).round().clamp(0.0, 4.0) as u8;
            let pv = h.get(3).copied().unwrap_or(0.0) > 0.5;
            let rg = h.get(5).copied().unwrap_or(0.0) > 0.5;
            (el, wd, wt, rg, pv, false)
        };
        hexes.push(Hex {
            elev,
            woods,
            foliage_elev: if woods > 0 { 2 } else { 0 },
            water,
            rough,
            pavement,
            road,
            road_exits: 0,
            has_unsupported_terrain: false,
        });
    }
    let mean_elev = if hexes.is_empty() {
        0.0
    } else {
        hexes.iter().map(|hx| hx.elev as f32).sum::<f32>() / (hexes.len() as f32)
    };
    let board = Board {
        width,
        height,
        hexes,
        is_clean_v1: true,
        mean_elev,
    };
    let cached = CachedBoardGraph::from_board(&board);

    let uv: Vec<serde_json::Value> =
        serde_json::from_str(units_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut units = Vec::with_capacity(uv.len());
    for v in &uv {
        let mut u = hydrate_unit(&board, v).map_err(PyValueError::new_err)?;
        // Enforce exact selectable set reported by live MegaMek
        if u.player == active_player {
            let is_sel = selectable_ids.contains(&u.id);
            match phase_str.to_ascii_uppercase().as_str() {
                "MOVEMENT" | "MOVEMENT_INFERENCE" => u.has_moved_phase = !is_sel,
                "FIRING" | "WEAPON_INFERENCE" => u.has_fired_phase = !is_sel,
                "PHYSICAL" | "PHYSICAL_INFERENCE" => u.has_physical_phase = !is_sel,
                _ => {}
            }
        }
        units.push(u);
    }

    let phase = match phase_str.to_ascii_uppercase().as_str() {
        "DEPLOYMENT" | "DEPLOYMENT_INFERENCE" => Phase::Deployment,
        "MOVEMENT" | "MOVEMENT_INFERENCE" => Phase::Movement,
        "FIRING" | "WEAPON_INFERENCE" => Phase::Firing,
        "PHYSICAL" | "PHYSICAL_INFERENCE" => Phase::Physical,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unsupported phase '{other}'"
            )));
        }
    };

    let mut pending_weapon_attacks = Vec::new();
    let pv: Vec<serde_json::Value> = serde_json::from_str(pending_attacks_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    for a in &pv {
        if let (Some(aid), Some(tid), Some(widx)) = (
            a.get("attacker_id").and_then(|n| n.as_u64()),
            a.get("target_id").and_then(|n| n.as_u64()),
            a.get("weapon_idx").and_then(|n| n.as_u64()),
        ) {
            pending_weapon_attacks.push(PendingWeaponAttack {
                attacker_id: aid as u32,
                target_id: tid as u32,
                weapon_idx: widx as usize,
                is_secondary: a
                    .get("is_secondary")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false),
                other_arm_fired_while_prone: false,
            });
        }
    }

    let mut rng = FastRng::from_seed(seed);
    let mut state = GameState::new(board, "live_megamek".to_string(), units, 30, false, &mut rng);
    state.phase = phase;
    state.active_player = active_player;
    state.pending_weapon_attacks = pending_weapon_attacks;
    // Restore per-unit phase flags after `GameState::new` rolled Round 1 start
    for v in &uv {
        if let Some(id) = v.get("id").and_then(|n| n.as_u64()).map(|n| n as u32) {
            if let Some(ui) = state.unit_index(id) {
                if let Some(hm) = v.get("has_moved_phase").and_then(|b| b.as_bool()) {
                    state.units[ui].has_moved_phase = hm;
                }
                if let Some(hf) = v.get("has_fired_phase").and_then(|b| b.as_bool()) {
                    state.units[ui].has_fired_phase = hf;
                }
                if let Some(hp) = v.get("has_physical_phase").and_then(|b| b.as_bool()) {
                    state.units[ui].has_physical_phase = hp;
                }
                if state.units[ui].player == active_player {
                    let is_sel = selectable_ids.contains(&id);
                    match phase {
                        Phase::Movement => state.units[ui].has_moved_phase = !is_sel,
                        Phase::Firing => state.units[ui].has_fired_phase = !is_sel,
                        Phase::Physical => state.units[ui].has_physical_phase = !is_sel,
                        _ => {}
                    }
                }
            }
        }
    }

    let (_, tree) = build_graph_and_action_tree(&state, &cached, active_player);
    if tree.num_nodes == 0 {
        return Ok(serde_json::json!({"kind": "pass", "unit_id": selectable_ids.first().copied().unwrap_or(0)}).to_string());
    }
    let path = choose_bot_action_path_with_profile(&state, &tree, &mut rng, temperature, prof);
    let action = tree
        .decode_path(&path)
        .map_err(PyValueError::new_err)?;

    let out = match action {
        MacroAction::Deploy {
            unit_id,
            dest,
            final_facing,
        } => serde_json::json!({
            "kind": "deploy",
            "unit_id": unit_id,
            "dest_x": dest.x,
            "dest_y": dest.y,
            "final_facing": final_facing.as_u8(),
        }),
        MacroAction::Move {
            unit_id,
            dest,
            final_facing,
            mp_used,
            hexes_moved,
            mode,
            ends_prone,
            ..
        } => serde_json::json!({
            "kind": "move",
            "unit_id": unit_id,
            "dest_x": dest.x,
            "dest_y": dest.y,
            "final_facing": final_facing.as_u8(),
            "mp_used": mp_used,
            "hexes_moved": hexes_moved,
            "mode": mode.as_megamek_str(),
            "ends_prone": ends_prone,
        }),
        MacroAction::Fire {
            unit_id,
            torso_twist,
            primary_target,
            weapon_targets,
            ..
        } => serde_json::json!({
            "kind": "fire",
            "unit_id": unit_id,
            "twist": torso_twist,
            "primary_target": primary_target,
            "attacks": weapon_targets.into_iter().map(|(wi, tid)| serde_json::json!({"weapon_idx": wi, "target_id": tid})).collect::<Vec<_>>(),
        }),
        MacroAction::Physical {
            unit_id,
            target_id,
            kind,
        } => serde_json::json!({
            "kind": "physical",
            "unit_id": unit_id,
            "target_id": target_id,
            "attack_type": kind.map(|k| match k {
                PhysicalKind::PunchLeft => "punch_left",
                PhysicalKind::PunchRight => "punch_right",
                PhysicalKind::KickLeft => "kick_left",
                PhysicalKind::KickRight => "kick_right",
                PhysicalKind::Push => "push",
            }),
        }),
        MacroAction::Pass { unit_id } => serde_json::json!({
            "kind": "pass",
            "unit_id": unit_id,
        }),
    };
    Ok(out.to_string())
}

/// Layer 4 Parity Helper: hydrate a live MegaMek game snapshot (either from a `.board` file or
/// raw `TOPOLOGY` hex features + `ParityStateSerializer` unit records) and return the exact
/// canonical observation dictionary produced by `build_graph_and_action_tree` so
/// `test_schema_parity.py` can assert `torch.allclose(..., atol=1e-6)` against `RLTensorBuilder`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (board_path, width, height, hexes_json, units_json, phase_str, active_player, selectable_ids, pending_attacks_json="[]", round=1, turn_counter=0, initiative_winner=0, initial_team_bv=None))]
fn extract_obs_from_parity_json<'py>(
    py: Python<'py>,
    board_path: Option<&str>,
    width: u16,
    height: u16,
    hexes_json: Option<&str>,
    units_json: &str,
    phase_str: &str,
    active_player: u8,
    selectable_ids: Vec<u32>,
    pending_attacks_json: &str,
    round: u16,
    turn_counter: u32,
    initiative_winner: u8,
    initial_team_bv: Option<(f32, f32)>,
) -> PyResult<Bound<'py, PyDict>> {
    let board = if let Some(bp) = board_path.filter(|s| !s.is_empty()) {
        Board::from_file(bp).map_err(PyValueError::new_err)?
    } else {
        let h_str = hexes_json.ok_or_else(|| {
            PyValueError::new_err("Either board_path or hexes_json must be provided")
        })?;
        let raw_hexes: Vec<Vec<f32>> =
            serde_json::from_str(h_str).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let expected = (width as usize) * (height as usize);
        if raw_hexes.len() != expected {
            return Err(PyValueError::new_err(format!(
                "Expected {expected} hexes for {width}x{height}, got {}",
                raw_hexes.len()
            )));
        }
        let mut hexes = Vec::with_capacity(expected);
        for h in &raw_hexes {
            // Support v2.1 16-dim normalized hex rows:
            // [4]=elev/10, [5]=light_woods, [6]=heavy_woods, [7]=water/4, [8]=rough, [9]=pavement, [10]=road
            let (elev, woods, water, rough, pavement, road) = if h.len() >= 16 {
                let el = (h[4] * 10.0).round() as i8;
                let wd = if h[6] > 0.5 {
                    2u8
                } else if h[5] > 0.5 {
                    1u8
                } else {
                    0u8
                };
                let wt = (h[7] * 4.0).round().clamp(0.0, 4.0) as u8;
                (el, wd, wt, h[8] > 0.5, h[9] > 0.5, h[10] > 0.5)
            } else {
                let el = h.first().copied().unwrap_or(0.0).round() as i8;
                let wd = h.get(1).copied().unwrap_or(0.0).round().clamp(0.0, 3.0) as u8;
                let wt = h.get(2).copied().unwrap_or(0.0).round().clamp(0.0, 4.0) as u8;
                let pv = h.get(3).copied().unwrap_or(0.0) > 0.5;
                let rg = h.get(5).copied().unwrap_or(0.0) > 0.5;
                (el, wd, wt, rg, pv, false)
            };
            hexes.push(Hex {
                elev,
                woods,
                foliage_elev: if woods > 0 { 2 } else { 0 },
                water,
                rough,
                pavement,
                road,
                road_exits: 0,
                has_unsupported_terrain: false,
            });
        }
        let mean_elev = if hexes.is_empty() {
            0.0
        } else {
            hexes.iter().map(|hx| hx.elev as f32).sum::<f32>() / (hexes.len() as f32)
        };
        Board {
            width,
            height,
            hexes,
            is_clean_v1: true,
            mean_elev,
        }
    };
    let cached = CachedBoardGraph::from_board(&board);

    let uv: Vec<serde_json::Value> =
        serde_json::from_str(units_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut units = Vec::with_capacity(uv.len());
    for v in &uv {
        units.push(hydrate_unit(&board, v).map_err(PyValueError::new_err)?);
    }

    let phase = match phase_str.to_ascii_uppercase().as_str() {
        "DEPLOYMENT" | "DEPLOYMENT_INFERENCE" => Phase::Deployment,
        "MOVEMENT" | "MOVEMENT_INFERENCE" => Phase::Movement,
        "FIRING" | "WEAPON_INFERENCE" => Phase::Firing,
        "PHYSICAL" | "PHYSICAL_INFERENCE" => Phase::Physical,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unsupported phase '{other}'"
            )));
        }
    };

    let mut pending_weapon_attacks = Vec::new();
    let pv: Vec<serde_json::Value> = serde_json::from_str(pending_attacks_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    for a in &pv {
        if let (Some(aid), Some(tid), Some(widx)) = (
            a.get("attacker_id").and_then(|n| n.as_u64()),
            a.get("target_id").and_then(|n| n.as_u64()),
            a.get("weapon_idx").and_then(|n| n.as_u64()),
        ) {
            pending_weapon_attacks.push(PendingWeaponAttack {
                attacker_id: aid as u32,
                target_id: tid as u32,
                weapon_idx: widx as usize,
                is_secondary: a
                    .get("is_secondary")
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false),
                other_arm_fired_while_prone: false,
            });
        }
    }

    let mut rng = FastRng::from_seed(42);
    let mut state = GameState::new(board, "parity_oracle".to_string(), units, 30, false, &mut rng);
    state.phase = phase;
    state.active_player = active_player;
    state.round = round;
    state.turn_counter = turn_counter;
    state.initiative_winner = initiative_winner;
    state.pending_weapon_attacks = pending_weapon_attacks;
    if let Some((b0, b1)) = initial_team_bv {
        state.initial_team_bv = [b0, b1];
    }

    // Restore exact per-unit phase flags after `GameState::new`
    for v in &uv {
        if let Some(id) = v.get("id").and_then(|n| n.as_u64()).map(|n| n as u32) {
            if let Some(ui) = state.unit_index(id) {
                if let Some(hm) = v.get("has_moved_phase").and_then(|b| b.as_bool()) {
                    state.units[ui].has_moved_phase = hm;
                }
                if let Some(hf) = v.get("has_fired_phase").and_then(|b| b.as_bool()) {
                    state.units[ui].has_fired_phase = hf;
                }
                if let Some(hp) = v.get("has_physical_phase").and_then(|b| b.as_bool()) {
                    state.units[ui].has_physical_phase = hp;
                }
                if let Some(done_flag) = v.get("done").and_then(|b| b.as_bool()) {
                    match phase {
                        Phase::Movement => state.units[ui].has_moved_phase = done_flag,
                        Phase::Firing => state.units[ui].has_fired_phase = done_flag,
                        Phase::Physical => state.units[ui].has_physical_phase = done_flag,
                        _ => {}
                    }
                }
                if state.units[ui].player == active_player && !selectable_ids.is_empty() {
                    let is_sel = selectable_ids.contains(&id);
                    match phase {
                        Phase::Deployment => {
                            if v.get("deployed").is_none() {
                                state.units[ui].deployed = !is_sel;
                            }
                        }
                        Phase::Movement => state.units[ui].has_moved_phase = !is_sel,
                        Phase::Firing => state.units[ui].has_fired_phase = !is_sel,
                        Phase::Physical => state.units[ui].has_physical_phase = !is_sel,
                        _ => {}
                    }
                }
            }
        }
    }

    let sel_opt = if selectable_ids.is_empty() {
        None
    } else {
        Some(selectable_ids.as_slice())
    };
    let (graph, tree) = build_graph_and_action_tree_with_selectable(
        &state,
        &cached,
        active_player,
        sel_opt,
    );
    pack_observation(py, &state, &graph, &tree)
}

#[pyfunction]
fn inspect_clean_board(board_path: &str) -> PyResult<(u16, u16, bool)> {
    let b = Board::from_file(board_path).map_err(PyValueError::new_err)?;
    Ok((b.width, b.height, b.is_clean_v1))
}

#[pyfunction]
fn inspect_clean_unit(unit_path: &str) -> PyResult<(String, String, i32, usize, bool)> {
    let tpl = load_unit_template(unit_path).map_err(PyValueError::new_err)?;
    let (class_tag, chassis, num_weapons) = match &tpl {
        UnitTemplate::Mek(m) => (
            if m.is_quad { "quad_mek" } else { "biped_mek" },
            m.chassis.clone(),
            m.weapons.len(),
        ),
        UnitTemplate::Vehicle(v) => {
            let tag = match v.move_mode {
                GroundMoveMode::Tracked => "tracked_veh",
                GroundMoveMode::Wheeled => "wheeled_veh",
                GroundMoveMode::Hover => "hover_veh",
                _ => "other_veh",
            };
            (tag, v.chassis.clone(), v.weapons.len())
        }
        UnitTemplate::Infantry(inf) => (
            "infantry",
            inf.chassis.clone(),
            if inf.is_supported { 1usize } else { 0usize },
        ),
    };
    let bv = tpl.initial_bv();
    let is_clean_armed = tpl.is_supported() && bv > 0 && num_weapons > 0;
    Ok((class_tag.to_string(), chassis, bv, num_weapons, is_clean_armed))
}

#[pymodule]
pub fn rust_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BattleTechEnv>()?;
    m.add_class::<VecBattleTechEnv>()?;
    m.add_function(wrap_pyfunction!(schema_version, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_clean_board, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_clean_unit, m)?)?;
    m.add_function(wrap_pyfunction!(parse_mtf_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_unit_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_board_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_los_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_paths_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_paths_unit_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_deployment_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_weapon_to_hit_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_physical_to_hit_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_heat_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_firing_atomic_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_physical_atomic_json, m)?)?;
    m.add_function(wrap_pyfunction!(run_monte_carlo_salvo_json, m)?)?;
    m.add_function(wrap_pyfunction!(bench_bot_matchup_json, m)?)?;
    m.add_function(wrap_pyfunction!(choose_bot_action_from_parity_json, m)?)?;
    m.add_function(wrap_pyfunction!(extract_obs_from_parity_json, m)?)?;
    Ok(())
}
