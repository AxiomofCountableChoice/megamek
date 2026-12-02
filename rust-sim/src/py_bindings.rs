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
    build_graph_and_action_tree, ActionTree, CachedBoardGraph, StateGraph, ACTION_FEAT_DIM,
    EDGE_TYPE_NAMES, HEX_FEAT_DIM, UNIT_FEAT_DIM, WEAPON_FEAT_DIM,
};
use crate::board::Board;
use crate::combat::{
    calc_weapon_to_hit, resolve_firing_batch, resolve_weapon_attack, WeaponAttackRequest,
};
use crate::heat::resolve_heat_phase;
use crate::los::calculate_los;
use crate::movement::compute_legal_moves;
use crate::mtf::MechTemplate;
use crate::physical::{
    calc_physical_to_hit, resolve_physical_batch, PhysicalAttackRequest,
};
use crate::rng::{FastRng, RngSource, TapeRng};
use crate::state::GameState;
use crate::types::{Coords, Facing, Location, MoveMode, PhysicalKind};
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
/// matching `schema/v2_schema.json` (zero-copy handoff to `torch.from_numpy()`).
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

/// Single BattleTech RL environment with optional HTML replay recording.
#[pyclass]
pub struct BattleTechEnv {
    board: Board,
    board_path: String,
    cached_board: CachedBoardGraph,
    team0: Vec<(MechTemplate, String)>,
    team1: Vec<(MechTemplate, String)>,
    max_rounds: u16,
    record_replay: bool,
    rng: FastRng,
    state: GameState,
    cur_graph: StateGraph,
    cur_tree: ActionTree,
}

#[pymethods]
impl BattleTechEnv {
    #[new]
    #[pyo3(signature = (board_path, team0_mtfs, team1_mtfs, seed=42, max_rounds=30, record_replay=false))]
    fn new(
        board_path: String,
        team0_mtfs: Vec<String>,
        team1_mtfs: Vec<String>,
        seed: u64,
        max_rounds: u16,
        record_replay: bool,
    ) -> PyResult<Self> {
        let board = if board_path.is_empty() {
            Board::new_clear(16, 17)
        } else {
            Board::from_file(&board_path).map_err(PyValueError::new_err)?
        };
        let cached_board = CachedBoardGraph::from_board(&board);

        let mut team0 = Vec::with_capacity(team0_mtfs.len());
        for p in team0_mtfs {
            let tpl = MechTemplate::from_file(&p).map_err(PyValueError::new_err)?;
            team0.push((tpl, p));
        }
        let mut team1 = Vec::with_capacity(team1_mtfs.len());
        for p in team1_mtfs {
            let tpl = MechTemplate::from_file(&p).map_err(PyValueError::new_err)?;
            team1.push((tpl, p));
        }

        let mut rng = FastRng::from_seed(seed);
        let state = GameState::new_skirmish(
            board.clone(),
            board_path.clone(),
            &team0,
            &team1,
            max_rounds,
            record_replay,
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
        self.state = GameState::new_skirmish(
            self.board.clone(),
            self.board_path.clone(),
            &self.team0,
            &self.team1,
            self.max_rounds,
            self.record_replay,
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
    board_idx: usize,
    team0_indices: Vec<usize>,
    team1_indices: Vec<usize>,
    rng: FastRng,
    state: GameState,
    cur_graph: StateGraph,
    cur_tree: ActionTree,
    episodes_completed: usize,
}

/// Multi-threaded vectorized BattleTech environment powered by `rayon`.
#[pyclass]
pub struct VecBattleTechEnv {
    boards: Vec<Arc<(Board, String, CachedBoardGraph)>>,
    mechs: Vec<Arc<(MechTemplate, String)>>,
    team_size: usize,
    max_rounds: u16,
    workers: Vec<EnvWorker>,
}

impl VecBattleTechEnv {
    fn reset_worker(
        worker: &mut EnvWorker,
        boards: &[Arc<(Board, String, CachedBoardGraph)>],
        mechs: &[Arc<(MechTemplate, String)>],
        team_size: usize,
        max_rounds: u16,
    ) {
        let bi = worker.rng.random_int(boards.len() as u32) as usize;
        worker.board_idx = bi;
        worker.team0_indices.clear();
        worker.team1_indices.clear();
        let mut t0 = Vec::with_capacity(team_size);
        let mut t1 = Vec::with_capacity(team_size);
        for _ in 0..team_size {
            let m0 = worker.rng.random_int(mechs.len() as u32) as usize;
            let m1 = worker.rng.random_int(mechs.len() as u32) as usize;
            worker.team0_indices.push(m0);
            worker.team1_indices.push(m1);
            t0.push((mechs[m0].0.clone(), mechs[m0].1.clone()));
            t1.push((mechs[m1].0.clone(), mechs[m1].1.clone()));
        }
        let b_arc = &boards[bi];
        worker.state = GameState::new_skirmish(
            b_arc.0.clone(),
            b_arc.1.clone(),
            &t0,
            &t1,
            max_rounds,
            false,
            &mut worker.rng,
        );
        let (g, t) =
            build_graph_and_action_tree(&worker.state, &b_arc.2, worker.state.active_player);
        worker.cur_graph = g;
        worker.cur_tree = t;
    }
}

#[pymethods]
impl VecBattleTechEnv {
    #[new]
    #[pyo3(signature = (num_envs, board_paths, mech_paths, team_size=2, seed=42, max_rounds=30))]
    fn new(
        num_envs: usize,
        board_paths: Vec<String>,
        mech_paths: Vec<String>,
        team_size: usize,
        seed: u64,
        max_rounds: u16,
    ) -> PyResult<Self> {
        if num_envs == 0 || mech_paths.is_empty() {
            return Err(PyValueError::new_err(
                "num_envs and mech_paths must be non-empty",
            ));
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

        let mut mechs = Vec::with_capacity(mech_paths.len());
        for mp in mech_paths {
            let tpl = MechTemplate::from_file(&mp).map_err(PyValueError::new_err)?;
            mechs.push(Arc::new((tpl, mp)));
        }

        let workers: Vec<EnvWorker> = (0..num_envs)
            .into_par_iter()
            .map(|i| {
                let mut rng = FastRng::from_seed(
                    seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let bi = rng.random_int(boards.len() as u32) as usize;
                let mut t0_idx = Vec::with_capacity(team_size);
                let mut t1_idx = Vec::with_capacity(team_size);
                let mut t0 = Vec::with_capacity(team_size);
                let mut t1 = Vec::with_capacity(team_size);
                for _ in 0..team_size {
                    let m0 = rng.random_int(mechs.len() as u32) as usize;
                    let m1 = rng.random_int(mechs.len() as u32) as usize;
                    t0_idx.push(m0);
                    t1_idx.push(m1);
                    t0.push((mechs[m0].0.clone(), mechs[m0].1.clone()));
                    t1.push((mechs[m1].0.clone(), mechs[m1].1.clone()));
                }
                let b_arc = &boards[bi];
                let state = GameState::new_skirmish(
                    b_arc.0.clone(),
                    b_arc.1.clone(),
                    &t0,
                    &t1,
                    max_rounds,
                    false,
                    &mut rng,
                );
                let (cur_graph, cur_tree) =
                    build_graph_and_action_tree(&state, &b_arc.2, state.active_player);
                EnvWorker {
                    board_idx: bi,
                    team0_indices: t0_idx,
                    team1_indices: t1_idx,
                    rng,
                    state,
                    cur_graph,
                    cur_tree,
                    episodes_completed: 0,
                }
            })
            .collect();

        Ok(Self {
            boards,
            mechs,
            team_size,
            max_rounds,
            workers,
        })
    }

    fn num_envs(&self) -> usize {
        self.workers.len()
    }

    fn reset_all<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let boards = &self.boards;
        let mechs = &self.mechs;
        let team_size = self.team_size;
        let max_rounds = self.max_rounds;
        py.allow_threads(|| {
            self.workers.par_iter_mut().for_each(|w| {
                Self::reset_worker(w, boards, mechs, team_size, max_rounds);
            });
        });
        let out = PyList::empty(py);
        for w in &self.workers {
            out.append(pack_observation(py, &w.state, &w.cur_graph, &w.cur_tree)?)?;
        }
        Ok(out)
    }

    fn sample_random_paths(&mut self) -> Vec<Vec<usize>> {
        self.workers
            .par_iter_mut()
            .map(|w| sample_valid_path_rust(&w.cur_tree, &mut w.rng))
            .collect()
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

        let boards = &self.boards;
        let mechs = &self.mechs;
        let team_size = self.team_size;
        let max_rounds = self.max_rounds;

        let step_results: Vec<Result<([f32; 2], bool, Option<u8>), String>> = py.allow_threads(|| {
            self.workers
                .par_iter_mut()
                .zip(paths.par_iter())
                .map(|(w, path)| {
                    let action = w.cur_tree.decode_path(path)?;
                    let out = w.state.apply_macro_action(action, &mut w.rng)?;
                    if out.done {
                        w.episodes_completed += 1;
                        Self::reset_worker(w, boards, mechs, team_size, max_rounds);
                    } else {
                        let b_arc = &boards[w.board_idx];
                        let (g, t) =
                            build_graph_and_action_tree(&w.state, &b_arc.2, w.state.active_player);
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
        let boards = &self.boards;
        let mechs = &self.mechs;
        let team_size = self.team_size;
        let max_rounds = self.max_rounds;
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
                            Self::reset_worker(w, boards, mechs, team_size, max_rounds);
                        } else {
                            let b_arc = &boards[w.board_idx];
                            let (g, t) = build_graph_and_action_tree(
                                &w.state,
                                &b_arc.2,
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
    let mtf_path = v
        .get("mtf")
        .and_then(|s| s.as_str())
        .ok_or("Missing 'mtf' in unit spec")?;
    let tpl = MechTemplate::from_file(mtf_path)?;
    let id = v.get("id").and_then(|n| n.as_u64()).unwrap_or(1) as u32;
    let player = v.get("player").and_then(|n| n.as_u64()).unwrap_or(0) as u8;
    let team = v
        .get("team")
        .and_then(|n| n.as_u64())
        .unwrap_or(if player == 0 { 1 } else { 2 }) as u8;
    let x = v.get("x").and_then(|n| n.as_i64()).unwrap_or(0) as i16;
    let y = v.get("y").and_then(|n| n.as_i64()).unwrap_or(0) as i16;
    let facing = Facing::new(v.get("facing").and_then(|n| n.as_u64()).unwrap_or(0) as u8);
    let mut u = Unit::from_template(
        id,
        player,
        team,
        &tpl,
        mtf_path.to_string(),
        Coords::new(x, y),
        facing,
        Some(board),
    );
    if let Some(sf) = v.get("secondary_facing").and_then(|n| n.as_u64()) {
        u.secondary_facing = Facing::new(sf as u8);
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
                if n <= 0 {
                    if let Some(l) = Location::from_u8(loc as u8) {
                        u.destroy_location(l);
                    }
                }
            }
        }
    }
    if let Some(ammo_arr) = v.get("ammo_shots").and_then(|a| a.as_array()) {
        // Hydrate per-bin remaining shots in matching order by location
        let mut used = vec![false; u.ammo_bins.len()];
        for ab in ammo_arr {
            let loc_u = ab.get("loc").and_then(|n| n.as_u64()).unwrap_or(99) as u8;
            let shots = ab.get("shots").and_then(|n| n.as_u64()).unwrap_or(0) as u16;
            let dest = ab.get("destroyed").and_then(|b| b.as_bool()).unwrap_or(false);
            for (bi, bin) in u.ammo_bins.iter_mut().enumerate() {
                if !used[bi] && bin.location.idx() as u8 == loc_u {
                    bin.shots_left = shots;
                    bin.destroyed = dest;
                    used[bi] = true;
                    break;
                }
            }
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

#[pymodule]
pub fn rust_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<BattleTechEnv>()?;
    m.add_class::<VecBattleTechEnv>()?;
    m.add_function(wrap_pyfunction!(schema_version, m)?)?;
    m.add_function(wrap_pyfunction!(parse_mtf_json, m)?)?;
    m.add_function(wrap_pyfunction!(parse_board_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_los_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_paths_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_weapon_to_hit_json, m)?)?;
    m.add_function(wrap_pyfunction!(calc_physical_to_hit_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_heat_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_firing_atomic_json, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_physical_atomic_json, m)?)?;
    m.add_function(wrap_pyfunction!(run_monte_carlo_salvo_json, m)?)?;
    Ok(())
}
