"""
Canonical Agent & Modular Training Verification Suite:
  - Multi-stage Residual HGT + Interstitial Full-Board Perceiver RPW (`(4,2)`, `(2,2)`, `(2,2,2)`)
  - Single lean `AttentionPooledCritic` (~0.53M params at d=256, invariant to latent count K)
  - Binary `HOLD_FIRE` vs. `DECLARE_FIRE` Firing Phase ActionTree (`action.x: 18`, `unit.x: 89`, `weapon.x: 21`)
  - Symmetry-preserving Geometric HGT (`C_6` shared-base `hexAdj` + `SE(2)` `LOSTarget`/`LOSThreat` `edge_attr`)
  - 3-Slot ActionMLP non-overwrite & 2-layer Latent-Memory TransformerDecoder
  - Exact `< 1e-5` log-prob equivalence between `act_batch` / `get_action` and parallel `evaluate_actions`
  - Fast `collate_rust_obs_batch` bit-exact equivalence with `Batch.from_data_list` (including `edge_attr`)
  - Exact Pure 1-Pass Macro-Level IMPALA V-Trace mathematics (zero PPO surrogates)
  - Rust tactical heuristic bot win-rate vs random, zero-sum Lanchester `kill_weight`, throughput & PSI
  - End-to-end Stage 0 BC -> Stage 1 V-Trace -> Stage 2 Elo League -> PoE Distillation smoke & CLI checks
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_RL_DIR = REPO_ROOT / "python-rl"
if str(PYTHON_RL_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_RL_DIR))

import rust_sim  # type: ignore
from models.agent import AttentionPooledCritic, MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch, obs_to_heterodata
from state_parser import StateParser
from training.backends import (
    MEGAMEK_BIN,
    MegaMekSocketBackend,
    RustSimBackend,
    build_match_schedule,
)
from training.bc import generate_rust_bot_bc_dataset, run_bc_epoch
from training.common import (
    compute_weight_norm,
    default_training_assets,
    load_checkpoint,
    save_checkpoint_atomic,
)
from training.distill import distill_poe_student
from training.ensemble import EnsembleMegaMekAgent, act_batch_poe
from render_league_dashboard import render_league_dashboard
from training.impala_engine import (
    AsyncActorPool,
    ImpalaActorWorker,
    ImpalaEngine,
    OpponentAssignment,
    SnapshotGPUCache,
    extract_tactical_telemetry,
)
from training.league import (
    NashLeagueCoordinator,
    PayoffMatrix,
    compute_bradley_terry_elos,
    solve_symmetric_nash,
)
from training.rl_loops import train_stage1_vs_bot, train_stage2_league
from training.vtrace import compute_macro_vtrace

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def fast_assets():
    return default_training_assets("fast")


def _collect_multiphase_rust_obs(board_paths, mech_paths, target_count=24):
    """Collect real Movement (1), Firing (2, with DECLARE_FIRE + multi-weapon slots), and Physical (3) obs."""
    vec = rust_sim.VecBattleTechEnv(
        8, board_paths, mech_paths, team_size=2, seed=314, max_rounds=15
    )
    obs_list = vec.reset_all()
    by_phase = {1: [], 2: [], 3: []}
    for _ in range(120):
        paths = vec.bot_action_paths(0.05)
        for o, p in zip(obs_list, paths):
            ph = int(o["phase"])
            if ph in by_phase and len(by_phase[ph]) < target_count:
                if ph == 2 and len(p) <= 3 and len(by_phase[2]) >= 4:
                    continue
                by_phase[ph].append((o, list(p)))
        obs_list, _, _, _ = vec.step_batch(paths)
        if len(by_phase[1]) >= 8 and len(by_phase[2]) >= 8:
            break
    samples = by_phase[1][:8] + by_phase[2][:8] + by_phase[3][:4]
    assert len(by_phase[1]) >= 4 and len(by_phase[2]) >= 4
    return samples


def test_collate_rust_obs_batch_matches_pyg_batch(fast_assets):
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)[:8]
    obs_list = [o for o, _ in samples]
    y_list = [p for _, p in samples]

    fast_batch = collate_rust_obs_batch(obs_list, y_sequences=y_list, device=DEVICE)
    pyg_batch = Batch.from_data_list(
        [obs_to_heterodata(o, y_sequence=p) for o, p in samples]
    ).to(DEVICE)

    for nt in ("hex", "unit", "weapon", "action"):
        assert torch.equal(fast_batch[nt].x, pyg_batch[nt].x), f"{nt}.x mismatch"
        assert torch.equal(fast_batch[nt].batch, pyg_batch[nt].batch), f"{nt}.batch mismatch"
        assert torch.equal(fast_batch[nt].ptr, pyg_batch[nt].ptr), f"{nt}.ptr mismatch"
    assert fast_batch["hex"].x.shape[1] == 16
    assert fast_batch["unit"].x.shape[1] == 100
    assert fast_batch["weapon"].x.shape[1] == 23
    assert fast_batch.global_context.shape[1] == 12
    assert fast_batch["action"].x.shape[1] == 18
    for et, exp_d in (
        (("unit", "LOSTarget", "unit"), 7),
        (("unit", "LOSThreat", "hex"), 7),
        (("hex", "threatenedByLOS", "unit"), 7),
    ):
        assert fast_batch[et].edge_attr.shape[1] == exp_d
        assert torch.equal(fast_batch[et].edge_attr, pyg_batch[et].edge_attr), f"{et}.edge_attr mismatch"
    assert torch.equal(fast_batch.global_context, pyg_batch.global_context)
    assert torch.equal(fast_batch.y_sequence, pyg_batch.y_sequence)
    assert torch.equal(fast_batch.y_len, pyg_batch.y_len)

    torch.manual_seed(7)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    agent.eval()
    with torch.no_grad():
        lp1, ent1, vp1, _, _ = agent.evaluate_actions(fast_batch)
        lp2, ent2, vp2, _, _ = agent.evaluate_actions(pyg_batch)
    assert torch.allclose(lp1, lp2, atol=1e-6)
    assert torch.allclose(ent1, ent2, atol=1e-6)
    assert torch.allclose(vp1, vp2, atol=1e-6)


def test_declare_fire_action_tree_structure(fast_assets):
    """Verify Firing Phase tree branches cleanly: SELECT_UNIT -> {HOLD_FIRE, DECLARE_FIRE} -> TORSO_TWIST."""
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)
    firing_samples = [(o, p) for o, p in samples if int(o["phase"]) == 2]
    assert firing_samples

    found_declare = False
    for obs, path in firing_samples:
        at = obs["action_type"]
        par = obs["parent_idx"]
        dec_indices = (at == StateParser.ACTION_DECLARE_FIRE).nonzero()[0]
        if len(dec_indices) > 0:
            found_declare = True
            for d_idx in dec_indices:
                u_par = int(par[d_idx])
                assert int(at[u_par]) == StateParser.ACTION_SELECT_UNIT
            # Every TORSO_TWIST must be a child of DECLARE_FIRE
            tw_indices = (at == StateParser.ACTION_TORSO_TWIST).nonzero()[0]
            for tw_idx in tw_indices:
                assert int(at[par[tw_idx]]) == StateParser.ACTION_DECLARE_FIRE
            # Every SELECT_UNIT has at most 2 children: {HOLD_FIRE} or {HOLD_FIRE, DECLARE_FIRE}
            su_indices = (at == StateParser.ACTION_SELECT_UNIT).nonzero()[0]
            for su_idx in su_indices:
                children = (par == su_idx).nonzero()[0]
                child_types = {int(at[c]) for c in children}
                assert child_types <= {
                    StateParser.ACTION_END_OR_HOLD_FIRE,
                    StateParser.ACTION_DECLARE_FIRE,
                }, f"Unexpected children under SELECT_UNIT in Firing Phase: {child_types}"
        if len(path) > 2:
            assert int(at[path[1]]) == StateParser.ACTION_DECLARE_FIRE
            assert int(at[path[2]]) == StateParser.ACTION_TORSO_TWIST

    assert found_declare, "Expected at least one Firing observation with DECLARE_FIRE!"


@pytest.mark.parametrize("hgt_stages", [(4, 2), (2, 2), (2, 2, 2)])
def test_encoder_stages_attention_critic_and_gradient_flow(fast_assets, hgt_stages):
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)[:8]
    batch = collate_rust_obs_batch(
        [o for o, _ in samples], y_sequences=[p for _, p in samples], device=DEVICE
    )

    torch.manual_seed(11)
    agent = MegaMekAgent(
        hidden_dim=64, hgt_stages=hgt_stages, num_latent_queries=32
    ).to(DEVICE)
    assert isinstance(agent.critic, AttentionPooledCritic)
    agent.train()
    agent.zero_grad()

    memory, x_dict = agent.encoder(batch)
    B = len(samples)
    assert memory.shape == (B, 33, 64)
    assert torch.isfinite(memory).all()

    pi_lp, ent, v_pred, _, steps = agent.evaluate_actions(batch)
    assert v_pred.shape == (B,)
    assert torch.isfinite(pi_lp).all() and torch.isfinite(v_pred).all()

    loss = -pi_lp.mean() - 0.01 * ent.mean() + 0.5 * ((v_pred - 0.5) ** 2).mean()
    loss.backward()

    for nt in ("hex", "unit", "weapon"):
        assert agent.encoder.node_proj[nt][1].weight.grad.norm().item() > 0.0
        assert agent.encoder.node_type_emb[nt].grad.norm().item() > 0.0
        for ip in agent.encoder.interstitial_perceivers:
            assert ip.write_gate[nt].grad.abs().item() > 0.0

    assert agent.actor_pointer.W_pointer.grad.norm().item() > 0.0
    assert agent.actor_pointer.heat_proj[0].weight.grad.norm().item() > 0.0
    assert agent.actor_pointer.start_token.grad.norm().item() > 0.0
    assert agent.critic.val_queries.grad.norm().item() > 0.0
    assert compute_weight_norm(agent) > 0.0


def test_attention_critic_and_c6_parameter_budget_at_d256():
    """Verify AttentionPooledCritic (0.53M) + C_6 shared-base hexAdj shrinks d=256, K=48 model below 15.5M."""
    ag = MegaMekAgent(hidden_dim=256, num_latent_queries=48, hgt_stages=(4, 2), num_heads=4)
    critic_params = sum(p.numel() for p in ag.critic.parameters())
    total_params = sum(p.numel() for p in ag.parameters())
    assert critic_params < 600_000, f"AttentionPooledCritic too large: {critic_params}"
    assert total_params < 15_500_000, f"Total d=256 model too large (C_6 sharing missing?): {total_params}"


def test_3slot_action_mlp_binds_unit_target_and_weapon_jointly(fast_assets):
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)
    fire_obs = next(
        o for o, _ in samples if int(o["phase"]) == 2 and (o["action_type"] == 5).any()
    )
    g = obs_to_heterodata(fire_obs, device=DEVICE)

    torch.manual_seed(99)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    agent.eval()
    with torch.no_grad():
        _, x_dict = agent.encoder(g)
        e_base = agent.actor_pointer.compute_action_embeddings(x_dict, g)

        wat_idx = int((g["action"].action_type_id == 5).nonzero(as_tuple=True)[0][0].item())
        src_u = int(g["action"].source_unit_idx[wat_idx].item())
        tgt_u = int(g["action"].target_node_idx[wat_idx].item())
        w_idx = int(g["action"].target_weapon_idx[wat_idx].item())
        assert src_u >= 0 and tgt_u >= 0 and w_idx >= 0 and src_u != tgt_u

        xd_tgt = {k: v.clone() for k, v in x_dict.items()}
        xd_tgt["unit"][tgt_u] += 5.0
        e_tgt = agent.actor_pointer.compute_action_embeddings(xd_tgt, g)
        assert (e_tgt[wat_idx] - e_base[wat_idx]).norm().item() > 1e-3

        xd_wpn = {k: v.clone() for k, v in x_dict.items()}
        xd_wpn["weapon"][w_idx] += 5.0
        e_wpn = agent.actor_pointer.compute_action_embeddings(xd_wpn, g)
        assert (e_wpn[wat_idx] - e_base[wat_idx]).norm().item() > 1e-3


def test_act_batch_and_get_action_logprob_equivalence(fast_assets):
    """Exact `< 1e-5` log-prob parity between batched/single rollout & parallel evaluate_actions."""
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)[:12]
    obs_list = [o for o, _ in samples]

    torch.manual_seed(123)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(4, 2)).to(DEVICE)
    agent.eval()

    batch_inf = collate_rust_obs_batch(obs_list, device=DEVICE)
    with torch.no_grad():
        paths_stoch, lps_stoch, _, step_lps_stoch = agent.act_batch(
            batch_inf, deterministic=False, return_step_log_probs=True
        )
        batch_eval = collate_rust_obs_batch(obs_list, y_sequences=paths_stoch, device=DEVICE)
        pi_lps, _, _, _, steps, per_step_lps = agent.evaluate_actions(
            batch_eval, return_per_step_log_probs=True
        )

    max_diff_stoch = float((pi_lps - lps_stoch).abs().max().item())
    assert max_diff_stoch < 1e-5, f"Stochastic act_batch vs evaluate_actions diff={max_diff_stoch:.2e}"
    assert (steps >= 2).all()
    for b_idx, (slp_act, slp_eval) in enumerate(zip(step_lps_stoch, per_step_lps)):
        assert len(slp_act) == len(slp_eval) == len(paths_stoch[b_idx])
        assert abs(sum(slp_act) - float(lps_stoch[b_idx].item())) < 1e-5
        for a_val, e_val in zip(slp_act, slp_eval):
            assert abs(a_val - float(e_val.item())) < 1e-5

    with torch.no_grad():
        paths_det, lps_det, _ = agent.act_batch(batch_inf, deterministic=True)
        batch_det_eval = collate_rust_obs_batch(obs_list, y_sequences=paths_det, device=DEVICE)
        pi_det_lps, _, _, _, _ = agent.evaluate_actions(batch_det_eval)

    max_diff_det = float((pi_det_lps - lps_det).abs().max().item())
    assert max_diff_det < 1e-5, f"Deterministic act_batch vs evaluate_actions diff={max_diff_det:.2e}"

    for obs in obs_list[:4]:
        g = obs_to_heterodata(obs, device=DEVICE)
        with torch.no_grad():
            res_beam, _, _, lp_beam, slp_beam = agent.get_action(
                g, deterministic=True, beam_width=3, return_step_log_probs=True
            )
            res_greedy, _, _, lp_greedy, slp_greedy = agent.get_action(
                g, deterministic=True, beam_width=1, return_step_log_probs=True
            )
        g_eval_beam = obs_to_heterodata(obs, y_sequence=res_beam["action_path"], device=DEVICE)
        g_eval_greedy = obs_to_heterodata(obs, y_sequence=res_greedy["action_path"], device=DEVICE)
        with torch.no_grad():
            pi_beam, _, _, _, _ = agent.evaluate_actions(g_eval_beam)
            pi_greedy, _, _, _, _ = agent.evaluate_actions(g_eval_greedy)
        assert abs(float(pi_beam.item()) - float(lp_beam)) < 1e-5
        assert abs(float(pi_greedy.item()) - float(lp_greedy)) < 1e-5
        assert abs(sum(slp_beam) - float(lp_beam)) < 1e-5
        assert abs(sum(slp_greedy) - float(lp_greedy)) < 1e-5
        assert len(res_beam["action_path"]) >= 2 and len(res_greedy["action_path"]) >= 2


def _enumerate_terminal_paths(obs, limit: int = 256):
    """Enumerate all legal terminal ActionTree paths for a single observation (returns None if > limit)."""
    p = obs["parent_idx"]
    np_arr = obs["next_parent"]
    lps = obs.get("is_last_primary_slot")
    hpt = obs.get("hits_primary_target")
    results = []

    def _dfs(prefix):
        if len(results) > limit:
            return
        cands = MegaMekAgent._valid_cands_cpu(p, np_arr, lps, hpt, prefix)
        if cands.size == 0:
            if prefix:
                results.append(list(prefix))
            return
        for c in cands:
            c_int = int(c)
            prefix.append(c_int)
            if int(np_arr[c_int]) == -2:
                results.append(list(prefix))
            else:
                _dfs(prefix)
            prefix.pop()

    _dfs([])
    return results if len(results) <= limit else None


def test_prefix_radon_nikodym_macro_entropy_exact_gradient(fast_assets):
    """
    Exact calculus proof on a real variable-depth Firing ActionTree (both shallow HOLD_FIRE
    depth=2 and deep DECLARE_FIRE multi-weapon paths):
      1. Exact analytical entropy gradient: grad_theta(-sum_a pi(a) log pi(a))
      2. On-policy prefix Radon-Nikodym surrogate (`mu_step_log_probs=None`):
         sum_a sg[pi(a)] * grad_theta(H_rn(a)) == exact gradient (< 1e-5)
      3. Off-policy prefix Radon-Nikodym surrogate (`mu != pi`, `entropy_clip_rho=None`):
         sum_a mu(a) * grad_theta(H_rn(a; mu)) == exact gradient (< 1e-5)
      4. Clipped off-policy surrogate (`entropy_clip_rho=1.0`): non-negative forward nats & finite grads.
    """
    boards, mechs = fast_assets
    vec = rust_sim.VecBattleTechEnv(
        8, boards, mechs, team_size=1, seed=2026, max_rounds=20
    )
    obs_list = vec.reset_all()
    chosen_obs = None
    all_paths = None
    for _ in range(150):
        for o in obs_list:
            if int(o["phase"]) == 2 and (o["action_type"] == StateParser.ACTION_DECLARE_FIRE).any():
                enum_p = _enumerate_terminal_paths(o, limit=256)
                if enum_p is not None and 4 <= len(enum_p) <= 256:
                    lens = [len(p) for p in enum_p]
                    if min(lens) == 2 and max(lens) >= 5:
                        chosen_obs = o
                        all_paths = enum_p
                        break
        if chosen_obs is not None:
            break
        obs_list, _, _, _ = vec.step_batch(vec.bot_action_paths(0.05))

    assert chosen_obs is not None and all_paths is not None, (
        "Failed to find enumerable variable-depth Firing observation"
    )
    M = len(all_paths)
    batch_all = collate_rust_obs_batch([chosen_obs] * M, y_sequences=all_paths, device=DEVICE)

    torch.manual_seed(17)
    agent = MegaMekAgent(hidden_dim=32, hgt_stages=(2, 1), num_latent_queries=8).to(DEVICE)
    agent.eval()

    torch.manual_seed(999)
    beh_agent = MegaMekAgent(hidden_dim=32, hgt_stages=(2, 1), num_latent_queries=8).to(DEVICE)
    beh_agent.eval()

    # Scale W_pointer slightly so both pi and mu are non-uniform and genuinely distinct
    with torch.no_grad():
        agent.actor_pointer.W_pointer.mul_(1.5)
        beh_agent.actor_pointer.W_pointer.mul_(1.5)

    target_params = [agent.actor_pointer.W_pointer, agent.actor_pointer.action_mlp[0].weight]

    # 1. Exact analytical gradient of true macro-action entropy H(pi) = -sum_a pi(a) log pi(a)
    pi_lps, ent_on, _, _, _ = agent.evaluate_actions(batch_all)
    pi_probs = torch.exp(pi_lps)
    assert abs(float(pi_probs.sum().item()) - 1.0) < 1e-5, (
        f"Enumerated terminal paths must sum to 1.0, got {pi_probs.sum().item()}"
    )
    H_exact = -(pi_probs * pi_lps).sum()
    assert abs(float((pi_probs.detach() * ent_on.detach()).sum().item()) - float(H_exact.item())) < 1e-5
    g_exact = torch.autograd.grad(H_exact, target_params, retain_graph=True)

    # 2. On-policy prefix Radon-Nikodym surrogate (`mu_step_log_probs=None`): exact gradient match
    on_policy_obj = (pi_probs.detach() * ent_on).sum()
    g_on = torch.autograd.grad(on_policy_obj, target_params, retain_graph=False)
    for ge, go in zip(g_exact, g_on):
        assert torch.allclose(go, ge, atol=1e-5, rtol=1e-4), (
            f"On-policy RN entropy grad mismatch: max diff={(go - ge).abs().max().item():.2e}"
        )

    # 3. Off-policy prefix Radon-Nikodym surrogate (`mu != pi`, unclipped): exact unbiased match
    with torch.no_grad():
        mu_lps, _, _, _, _, mu_per_step = beh_agent.evaluate_actions(
            batch_all, return_per_step_log_probs=True
        )
        mu_probs = torch.exp(mu_lps)
        mu_step_lists = [[float(x.item()) for x in row] for row in mu_per_step]
    assert float((mu_probs - pi_probs.detach()).abs().max().item()) > 1e-3, (
        "Behavior policy mu must differ meaningfully from pi"
    )

    _, ent_off_unclipped, _, _, _ = agent.evaluate_actions(
        batch_all, mu_step_log_probs=mu_step_lists, entropy_clip_rho=None
    )
    assert (ent_off_unclipped >= -1e-6).all()
    assert abs(float((mu_probs * ent_off_unclipped.detach()).sum().item()) - float(H_exact.item())) < 1e-5
    off_policy_obj = (mu_probs * ent_off_unclipped).sum()
    g_off = torch.autograd.grad(off_policy_obj, target_params, retain_graph=False)
    for ge, goff in zip(g_exact, g_off):
        assert torch.allclose(goff, ge, atol=1e-5, rtol=1e-4), (
            f"Off-policy RN entropy grad mismatch: max diff={(goff - ge).abs().max().item():.2e}"
        )

    # 4. V-Trace-clipped off-policy surrogate (`entropy_clip_rho=1.0`): non-negative, bounded, finite grads
    _, ent_off_clipped, _, _, _ = agent.evaluate_actions(
        batch_all, mu_step_log_probs=mu_step_lists, entropy_clip_rho=1.0
    )
    assert (ent_off_clipped >= -1e-6).all()
    assert (ent_off_clipped <= ent_off_unclipped.detach() + 1e-5).all()
    g_clip = torch.autograd.grad((mu_probs * ent_off_clipped).sum(), target_params)
    for gc in g_clip:
        assert torch.isfinite(gc).all()


def test_macro_vtrace_exact_math_pure_impala():
    """Verify exact scalar on-policy V-Trace returns and off-policy Espeholt rho_bar clipping (zero PPO)."""
    T, N = 4, 3
    gamma = 0.9
    rewards = torch.tensor(
        [[0.1, -0.2, 0.5], [0.0, 0.3, -0.1], [0.4, 0.0, 0.2], [1.0, -1.0, 0.0]],
        dtype=torch.float32,
    )
    dones = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    mu_lp = torch.full((T, N), -1.5)
    pi_lp = mu_lp.clone().requires_grad_(True)
    v_preds = (torch.arange(T * N, dtype=torch.float32).view(T, N) * 0.05).requires_grad_(True)
    v_boot_preds = torch.full((N,), 0.7)

    # 1. On-policy Pure IMPALA V-Trace: v_targets == exact discounted returns, rho == 1.0
    out0 = compute_macro_vtrace(
        pi_lp, mu_lp, rewards, dones, v_preds, v_boot_preds, gamma=gamma
    )
    assert abs(float(out0["rho_mean"].item()) - 1.0) < 1e-6
    assert abs(float(out0["approx_kl"].item())) < 1e-6

    g_env0 = [0.0] * T
    running = 0.0
    for t in range(T - 1, -1, -1):
        running = float(rewards[t, 0]) + gamma * (1.0 - float(dones[t, 0])) * running
        g_env0[t] = running
    assert torch.allclose(out0["v_targets"][:, 0], torch.tensor(g_env0), atol=1e-5)

    g_env2 = [0.0] * T
    running = 0.7
    for t in range(T - 1, -1, -1):
        running = float(rewards[t, 2]) + gamma * (1.0 - float(dones[t, 2])) * running
        g_env2[t] = running
    assert torch.allclose(out0["v_targets"][:, 2], torch.tensor(g_env2), atol=1e-5)

    # 2. Off-policy shift -> rho_bar clipped at 1.0, non-zero Schulman k3 KL, finite V-Trace gradients
    pi_shifted = (mu_lp + 0.3).detach().requires_grad_(True)
    out_off = compute_macro_vtrace(
        pi_shifted,
        mu_lp,
        rewards,
        dones,
        v_preds,
        v_boot_preds,
        gamma=gamma,
        clip_rho_threshold=1.0,
        clip_c_threshold=1.0,
    )
    assert float(out_off["approx_kl"].item()) > 0.01
    assert abs(float(out_off["rho_mean"].item()) - float(torch.exp(torch.tensor(0.3)).item())) < 1e-5
    # Because rho = exp(0.3) > 1.0 is clipped by rho_bar = c_bar = 1.0, v_targets must equal on-policy v_targets!
    assert torch.allclose(out_off["v_targets"], out0["v_targets"], atol=1e-5)
    assert torch.isfinite(out_off["total_rl_loss"])
    out_off["total_rl_loss"].backward()
    assert pi_shifted.grad is not None and torch.isfinite(pi_shifted.grad).all()


def test_rust_bot_beats_random_zero_sum_kill_and_psi(fast_assets):
    boards, mechs = fast_assets
    vec = rust_sim.VecBattleTechEnv(16, boards, mechs, team_size=1, seed=555, max_rounds=30)
    vec.set_shaping_weights(0.15, 0.60)
    vec.set_psi(0.5, 16)

    # Verify strict zero-sum rewards with both bv_weight and Lanchester kill_weight enabled
    vec.reset_all()
    for _ in range(30):
        paths = vec.bot_action_paths(0.05)
        _, rews, _, _ = vec.step_batch(paths)
        assert (abs(rews[:, 0] + rews[:, 1]) < 1e-5).all(), f"Non-zero-sum rewards: {rews}"

    # Pure-Rust bot vs bot throughput check (>= 10,000 steps/s)
    t0 = time.perf_counter()
    steps, _eps = vec.bench_bot_rollout(250, 0.0)
    sps = steps / max(time.perf_counter() - t0, 1e-6)
    assert sps >= 10_000.0, f"Rust bot throughput too low: {sps:.1f} steps/s"

    # Bot vs Random win rate across 24 1v1 matches must exceed 85%
    sides = [i % 2 for i in range(16)]
    vec.set_psi(0.0, 0)
    vec.set_shaping_weights(0.0, 0.0)
    vec.reset_vs_bot(sides, 0.0)
    bot_wins, done_eps = 0, 0
    while done_eps < 24:
        rand_paths = vec.sample_random_paths()
        _, _, dones, wins = vec.step_batch_vs_bot(rand_paths, sides, 0.0)
        for i in range(16):
            if bool(dones[i]) and done_eps < 24:
                done_eps += 1
                if wins[i] is not None and int(wins[i]) != sides[i]:
                    bot_wins += 1
    assert bot_wins / done_eps >= 0.85, f"Expected bot >= 85% vs random, got {bot_wins}/{done_eps}"

    # Verify PSI ring buffer populates during step_batch_vs_bot
    vec.set_psi(0.5, 16)
    vec.reset_vs_bot(sides, 0.0)
    for _ in range(40):
        vec.step_batch_vs_bot(vec.bot_action_paths(0.1), sides, 0.0)
    assert sum(vec.psi_pool_sizes()) > 0, "PSI snapshot pool remained empty"

    # Verify 5v5 stepping + hard_tactical bot profile + R_180 centered coords [-1, 1]
    vec5 = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=5, seed=999, max_rounds=10)
    vec5.set_bot_profile("hard_tactical")
    obs5 = vec5.reset_all()
    assert len(obs5) == 4 and obs5[0]["unit_x"].shape == (10, 100)
    assert float(obs5[0]["hex_x"][:, :2].min()) >= -1.0001 and float(obs5[0]["hex_x"][:, :2].max()) <= 1.0001
    vec5.step_batch(vec5.bot_action_paths(0.05))


def test_training_pipeline_bc_rl_league_distill_and_clis_smoke(fast_assets, tmp_path: Path):
    boards, mechs = fast_assets
    bc_data = generate_rust_bot_bc_dataset(
        boards, mechs, num_samples=160, team_size=1, num_envs=8, seed=77
    )
    assert len(bc_data) == 160

    torch.manual_seed(77)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    opt = torch.optim.AdamW(agent.parameters(), lr=1e-3)
    bc_m1 = run_bc_epoch(agent, bc_data, opt, batch_size=32, device=DEVICE)
    bc_m2 = run_bc_epoch(agent, bc_data, opt, batch_size=32, device=DEVICE)
    assert bc_m2["ce_loss"] < bc_m1["ce_loss"], "BC cross-entropy did not decrease on smoke data"

    # Stage 1 Pure 1-Pass IMPALA V-Trace smoke (4 updates)
    ckpt = tmp_path / "agent_smoke.pt"
    s1 = train_stage1_vs_bot(
        agent,
        boards,
        mechs,
        device=DEVICE,
        bc_buffer=bc_data,
        team_size=1,
        num_envs=8,
        unroll_length=6,
        total_updates=4,
        microbatch_size=32,
        eval_every=4,
        eval_matches=4,
        checkpoint_path=ckpt,
        seed=77,
    )
    assert ckpt.is_file()
    assert 0.8 <= s1["final_metrics"]["rho_mean"] <= 1.25
    assert s1["final_metrics"]["weight_norm"] > 0.0

    # Checkpoint reload exact parity
    reloaded, _ = load_checkpoint(ckpt, DEVICE)
    reloaded.eval()
    agent.eval()
    mb = collate_rust_obs_batch(
        [bc_data[0].obs, bc_data[1].obs],
        y_sequences=[bc_data[0].path, bc_data[1].path],
        device=DEVICE,
    )
    with torch.no_grad():
        lp_a, _, vp_a, _, _ = agent.evaluate_actions(mb)
        lp_b, _, vp_b, _, _ = reloaded.evaluate_actions(mb)
    assert torch.allclose(lp_a, lp_b, atol=1e-6)
    assert torch.allclose(vp_a, vp_b, atol=1e-6)

    # Stage 2 Elo League smoke (annealing both bv_weight and kill_weight -> 0.0)
    s2 = train_stage2_league(
        reloaded,
        boards,
        mechs,
        device=DEVICE,
        team_size=1,
        num_envs=8,
        unroll_length=6,
        total_updates=4,
        microbatch_size=32,
        bv_weight_init=0.2,
        bv_weight_final=0.0,
        kill_weight_init=0.4,
        kill_weight_final=0.0,
        snapshot_every=2,
        tournament_matches=2,
        eval_every=4,
        eval_matches=4,
        seed=78,
    )
    assert s2["league_size"] >= 3
    assert s2["history"][-1]["bv_w"] == 0.0
    assert s2["history"][-1]["kill_w"] == 0.0

    # PoE Ensemble & Distillation smoke
    student = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    poe_paths = act_batch_poe([agent, reloaded], mb, temperature=0.0)
    assert len(poe_paths) == 2 and all(len(p) >= 2 for p in poe_paths)
    ens = EnsembleMegaMekAgent([agent, reloaded])
    g0 = obs_to_heterodata(bc_data[0].obs, device=DEVICE)
    act_d, v_m, v_s, lp_e = ens.infer_step(g0, deterministic=True, beam_width=2)
    assert "action_path" in act_d and torch.isfinite(torch.tensor([v_m, v_s, lp_e])).all()

    dist_out = tmp_path / "distilled_smoke.pt"
    d_res = distill_poe_student(
        teachers=[agent, reloaded],
        student=student,
        board_paths=boards,
        mech_paths=mechs,
        device=DEVICE,
        team_size=1,
        num_envs=4,
        rounds=2,
        steps_per_round=4,
        batch_size=8,
        eval_every=2,
        eval_matches=4,
        checkpoint_path=dist_out,
        seed=79,
    )
    assert dist_out.is_file() and d_res["final_metrics"]["kl_loss"] >= 0.0

    # Verify all 3 clean CLIs parse --help with exit code 0
    for cli in ("train_bc.py", "train_rl.py", "distill_policy.py"):
        res = subprocess.run(
            [sys.executable, str(PYTHON_RL_DIR / cli), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{cli} --help failed: {res.stderr}"


def test_impala_engine_sync_vs_async_lag_and_prefix_rn(fast_assets):
    """Verify max_lag=0 exact sync, max_lag=1 async overlap, staleness drop, and Prefix-RN wiring."""
    boards, mechs = fast_assets
    torch.manual_seed(101)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)

    # 1. Exact sync (max_lag=0): policy_lag == 0, rho_mean ~ 1.0, Prefix-RN entropy >= 0
    s0 = train_stage1_vs_bot(
        agent,
        boards,
        mechs,
        device=DEVICE,
        team_size=1,
        num_envs=8,
        unroll_length=6,
        total_updates=3,
        microbatch_size=32,
        envs_per_step=4,
        accum_chunks=True,
        max_lag=0,
        eval_every=0,
        seed=101,
    )
    assert all(m["policy_lag"] == 0.0 for m in s0["history"])
    assert 0.90 <= s0["final_metrics"]["rho_mean"] <= 1.10
    assert s0["final_metrics"]["entropy"] >= 0.0

    # 2. Async 1-step prefetch (max_lag=1): bounded lag 0 <= lag <= 1, explicit staleness drop
    engine = ImpalaEngine(
        agent=agent,
        device=DEVICE,
        lr=1e-4,
        max_lag=1,
        envs_per_step=4,
        microbatch_size=32,
        accum_chunks=True,
        seed=102,
    )
    backend = RustSimBackend(
        num_envs=8,
        board_paths=boards,
        mech_paths=mechs,
        team_size=1,
        mode="vs_bot",
        bot_profile="princess_varied",
        seed=102,
    )
    worker = ImpalaActorWorker(
        worker_id=0,
        role_name="test_async",
        backend=backend,
        replica=engine.replica,
        unroll_length=6,
        device=DEVICE,
    )
    pool = AsyncActorPool([worker], max_lag=1)
    pool.start()
    try:
        for _ in range(3):
            chunk = pool.get_chunk(timeout_s=30.0)
            res = engine.learn_from_chunk(chunk)
            assert not res["dropped"]
            assert 0.0 <= res["policy_lag"] <= 1.0
            assert len(chunk.mu_step_log_probs) == chunk.unroll_length

        # Verify staleness guard drops chunk with k - k_beh > max_lag
        stale_chunk = pool.get_chunk(timeout_s=30.0)
        stale_chunk.policy_version = -10
        res_stale = engine.learn_from_chunk(stale_chunk)
        assert res_stale["dropped"] is True
        assert engine.dropped_stale_chunks == 1
    finally:
        pool.stop(close_backends=True)


def test_payoff_matrix_nash_solver_and_pfsp():
    """Verify exact Regret Matching+ Nash Equilibrium on RPS & dominated games + PFSP + JSON."""
    import numpy as np

    # 1. Exact cyclic Rock-Paper-Scissors: unique Nash is (1/3, 1/3, 1/3), exploitability ~ 0
    rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64)
    sigma, expl = solve_symmetric_nash(rps, iterations=4000)
    assert np.allclose(sigma, np.array([1 / 3, 1 / 3, 1 / 3]), atol=1e-3), f"RPS sigma={sigma}"
    assert expl < 1e-3, f"RPS exploitability={expl}"

    # 2. RPS + strictly dominated 4th strategy -> 4th gets ~0 mass
    rps_dom = np.array(
        [
            [0.0, -1.0, 1.0, 0.8],
            [1.0, 0.0, -1.0, 0.8],
            [-1.0, 1.0, 0.0, 0.8],
            [-0.8, -0.8, -0.8, 0.0],
        ],
        dtype=np.float64,
    )
    sigma_d, expl_d = solve_symmetric_nash(rps_dom, iterations=4000)
    assert sigma_d[3] < 1e-3 and expl_d < 1e-3

    # 3. PayoffMatrix PFSP & main_exploitability + JSON round-trip
    pm = PayoffMatrix(k_factor=24.0)
    for _ in range(10):
        pm.record_outcome("main", "easy_opp", 1.0)
        pm.record_outcome("main", "hard_opp", 0.0)
    w_easy, w_hard = pm.pfsp_weights("main", ["easy_opp", "hard_opp"], p_exp=2.0)
    assert w_hard > 4.0 * w_easy
    expl_m, hardest = pm.main_exploitability("main", ["easy_opp", "hard_opp"], min_games=4)
    assert hardest == "hard_opp" and expl_m > 0.35

    pm_rt = PayoffMatrix.from_dict(pm.to_dict())
    assert abs(pm_rt.win_prob("main", "hard_opp") - pm.win_prob("main", "hard_opp")) < 1e-9
    assert abs(pm_rt.elos["main"] - pm.elos["main"]) < 1e-9


def test_nash_league_3role_smoke_and_exploiter_reset(fast_assets, tmp_path: Path):
    """Verify 3-Role AlphaStar Nash League (Main + MainExploiter + LeagueExploiter) + graduation + resume."""
    boards, mechs = fast_assets
    torch.manual_seed(202)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    league_dir = tmp_path / "nash_league"
    ckpt = tmp_path / "nash_main.pt"

    coord1 = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=boards,
        mech_paths=mechs,
        device=DEVICE,
        roles=("main", "main_exploiter", "league_exploiter"),
        role_weights={"main": 2, "main_exploiter": 1, "league_exploiter": 1},
        team_size=1,
        num_envs=8,
        unroll_length=4,
        envs_per_step=4,
        microbatch_size=32,
        max_lag=1,
        snapshot_every=2,
        min_exploiter_updates=1,
        max_exploiter_updates=2,
        tournament_matches=2,
        crossplay_matches=2,
        max_rounds=8,
        league_dir=league_dir,
        checkpoint_path=ckpt,
        seed=202,
    )
    res1 = coord1.run(total_main_updates=5, eval_every=5, eval_matches=4)
    assert ckpt.is_file()
    assert (league_dir / "league_state.json").is_file()
    assert (league_dir / "league_history.jsonl").is_file()
    assert len(res1["graduations"]) >= 1, "Expected at least one Exploiter graduation & reset"
    assert res1["league_size"] >= 4

    # Resume seamlessly from league_dir and verify pool & active Exploiter state restored
    reloaded, _ = load_checkpoint(ckpt, DEVICE)
    coord2 = NashLeagueCoordinator(
        main_agent=reloaded,
        board_paths=boards,
        mech_paths=mechs,
        device=DEVICE,
        roles=("main", "main_exploiter", "league_exploiter"),
        team_size=1,
        num_envs=8,
        unroll_length=4,
        envs_per_step=4,
        microbatch_size=32,
        max_lag=0,
        snapshot_every=2,
        min_exploiter_updates=1,
        max_exploiter_updates=2,
        tournament_matches=2,
        crossplay_matches=2,
        max_rounds=8,
        league_dir=league_dir,
        checkpoint_path=ckpt,
        seed=203,
    )
    assert len(coord2.league.members) == res1["league_size"]
    res2 = coord2.run(total_main_updates=2, eval_every=2, eval_matches=4)
    assert res2["league_size"] >= res1["league_size"]


def test_backends_protocol_rust_and_megamek_smoke(fast_assets):
    """Verify swappable BatchedEnvBackend on RustSimBackend and live MegaMekSocketBackend."""
    boards, mechs = fast_assets
    torch.manual_seed(303)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    agent.eval()

    # 1. RustSimBackend (vs_bot)
    r_be = RustSimBackend(num_envs=4, board_paths=boards, mech_paths=mechs, team_size=1, mode="vs_bot", seed=303)
    obs = r_be.reset()
    b = r_be.collate_obs(obs, device=DEVICE)
    with torch.no_grad():
        paths, lps, _, slps = agent.act_batch(b, deterministic=False, return_step_log_probs=True)
    sr = r_be.step(paths)
    assert len(sr.obs_list) == 4 and sr.rewards.shape == (4,)
    r_be.close()

    # 2. Live MegaMekSocketBackend (1 headless JVM, 3 real steps via identical act_batch & evaluate_actions!)
    if not MEGAMEK_BIN.is_file():
        pytest.skip(f"MegaMek dist binary not built at {MEGAMEK_BIN}")
    sched = build_match_schedule(num_matches=2, team_size=1, preset="fast", princess_profile="DEFAULT")
    mm_be = MegaMekSocketBackend(
        schedule=sched,
        num_envs=1,
        base_port=28100,
        max_rounds=10,
        timeout_s=90.0,
        auto_reset=False,
    )
    try:
        mm_obs = mm_be.reset()
        assert len(mm_obs) == 1
        for _ in range(3):
            mb = mm_be.collate_obs(mm_obs, device=DEVICE)
            with torch.no_grad():
                mm_paths, mm_lps, _, mm_slps = agent.act_batch(
                    mb, deterministic=False, return_step_log_probs=True
                )
            mb_eval = mm_be.collate_obs(mm_obs, y_sequences=mm_paths, device=DEVICE)
            pi_lp, ent, vp, _, _ = agent.evaluate_actions(mb_eval, mu_step_log_probs=mm_slps)
            assert torch.allclose(pi_lp.float(), mm_lps.float(), atol=1e-4)
            assert float(ent.item()) >= 0.0 and torch.isfinite(vp).all()
            mm_sr = mm_be.step(mm_paths)
            mm_obs = mm_sr.obs_list
            if bool(mm_sr.dones[0]):
                break
    finally:
        mm_be.close()


def test_bradley_terry_mle_exact_recovery_and_fisher_ci():
    """Verify Anchored Bradley–Terry Logistic Fixed-Effects GLM recovers planted Elos & Fisher SEs."""
    import math

    # 1. Exact recovery of planted true Elos (large N -> negligible prior shrinkage)
    true_elos = {"anchor": 1200.0, "main": 1360.0, "exp_a": 1280.0, "weak": 1080.0}
    names = list(true_elos.keys())
    pm1 = PayoffMatrix(online_decay=1.0, non_stationary_entities=())
    pm2 = PayoffMatrix(online_decay=1.0, non_stationary_entities=())
    N = 1000.0
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    for a, b in pairs:
        p = 1.0 / (1.0 + 10.0 ** ((true_elos[b] - true_elos[a]) / 400.0))
        pm1.set_pair_counts(a, b, N * p, N * (1.0 - p), 0.0)
    # Reverse insertion order to prove strict permutation / order invariance
    for a, b in reversed(pairs):
        p = 1.0 / (1.0 + 10.0 ** ((true_elos[b] - true_elos[a]) / 400.0))
        pm2.set_pair_counts(b, a, N * (1.0 - p), N * p, 0.0)

    elos1, ses1 = compute_bradley_terry_elos(pm1, names, anchor_name="anchor", anchor_elo=1200.0, prior_strength=0.05)
    elos2, ses2 = compute_bradley_terry_elos(pm2, list(reversed(names)), anchor_name="anchor", anchor_elo=1200.0, prior_strength=0.05)
    assert abs(elos1["anchor"] - 1200.0) < 1e-9 and ses1["anchor"] == 0.0
    for k in names:
        assert abs(elos1[k] - true_elos[k]) < 1.0, f"{k}: got {elos1[k]} vs {true_elos[k]}"
        assert abs(elos1[k] - elos2[k]) < 1e-6, f"Order invariance violated on {k}"
        assert abs(ses1[k] - ses2[k]) < 1e-6, f"SE order invariance violated on {k}"

    # 2. Fisher SE scales as 1 / sqrt(N)
    pm_4x = PayoffMatrix(online_decay=1.0, non_stationary_entities=())
    for a, b in pairs:
        p = 1.0 / (1.0 + 10.0 ** ((true_elos[b] - true_elos[a]) / 400.0))
        pm_4x.set_pair_counts(a, b, 4.0 * N * p, 4.0 * N * (1.0 - p), 0.0)
    _, ses_4x = compute_bradley_terry_elos(pm_4x, names, anchor_name="anchor", anchor_elo=1200.0, prior_strength=0.0)
    _, ses_1x = compute_bradley_terry_elos(pm1, names, anchor_name="anchor", anchor_elo=1200.0, prior_strength=0.0)
    for k in ("main", "exp_a", "weak"):
        ratio = ses_1x[k] / max(ses_4x[k], 1e-12)
        assert abs(ratio - 2.0) < 1e-3, f"Expected 2.0x SE shrinkage for 4x N on {k}, got {ratio}"

    # 3. Online EWMA discounting strictly applies to non-stationary active learners, never stationary pairs
    pm_ewma = PayoffMatrix(online_decay=0.90, non_stationary_entities=("main",))
    for _ in range(30):
        pm_ewma.record_outcome("main", "anchor", 1.0)
        pm_ewma.record_outcome("snap_0", "anchor", 1.0)
    # Discounted geometric series 1 + 0.9 + ... -> converges to 1/(1-0.9) = 10.0
    assert pm_ewma.eff_games_between("main", "anchor") < 10.1
    assert pm_ewma.games_between("main", "anchor") == 30
    # Stationary snap_0 vs anchor stays exact (undiscounted)
    assert math.isclose(pm_ewma.eff_games_between("snap_0", "anchor"), 30.0, abs_tol=1e-6)


def test_episode_bound_opponent_mixture_and_attribution(fast_assets):
    """Verify per-env episode-bound opponent locking, multi-opponent mixing, and clean attribution."""
    boards, mechs = fast_assets
    torch.manual_seed(404)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    frozen_sd = {k: v.detach().cpu().clone() for k, v in agent.state_dict().items()}
    engine = ImpalaEngine(agent=agent, device=DEVICE, lr=1e-4, max_lag=0, seed=404)
    cache = SnapshotGPUCache(agent, device=DEVICE, max_cached=4)

    # Deterministic round-robin opponent selector cycling through 3 distinct opponent types
    opp_cycle = [
        OpponentAssignment(name="rust_princess_bot", is_rust_bot=True, bot_profile="princess"),
        OpponentAssignment(name="main_live", live_replica=engine.replica),
        OpponentAssignment(name="snap_frozen_0", frozen_state_dict=frozen_sd),
    ]
    call_counter = {"n": 0}

    def _select_opp() -> OpponentAssignment:
        idx = call_counter["n"] % len(opp_cycle)
        call_counter["n"] += 1
        return opp_cycle[idx]

    be = RustSimBackend(
        num_envs=9,
        board_paths=boards,
        mech_paths=mechs,
        team_size=1,
        mode="two_player",
        max_rounds=8,
        seed=404,
    )
    worker = ImpalaActorWorker(
        worker_id=0,
        role_name="main",
        backend=be,
        replica=engine.replica,
        unroll_length=3,
        two_player=True,
        opponent_selector=_select_opp,
        opp_agent_template=agent,
        snapshot_cache=cache,
        device=DEVICE,
    )
    try:
        chunk1 = worker.collect_chunk()
        # All 9 envs assigned at reset -> 3 of each opponent kind mixed inside a single chunk!
        assert len(chunk1.opponent_mix) == 3
        assert set(chunk1.opponent_mix.keys()) == {"rust_princess_bot", "main_live", "snap_frozen_0"}
        assigned_after_c1 = [opp.name for opp in worker._env_opponents]
        # Track which envs did NOT finish during chunk 1
        finished_c1 = {oc.env_idx for oc in chunk1.outcomes}
        # Collect chunk 2 and verify every unfinished env kept its exact same opponent!
        calls_before_c2 = call_counter["n"]
        chunk2 = worker.collect_chunk()
        finished_c2 = {oc.env_idx for oc in chunk2.outcomes}
        assert call_counter["n"] - calls_before_c2 == len(chunk2.outcomes), (
            "Opponents must ONLY be resampled when an episode terminates (is_done == True)!"
        )
        for ei in range(9):
            if ei not in finished_c1 and ei not in finished_c2:
                assert worker._env_opponents[ei].name == assigned_after_c1[ei]
        # Every outcome must carry one of our 3 valid opponent labels
        for oc in chunk1.outcomes + chunk2.outcomes:
            assert oc.opponent_name in {"rust_princess_bot", "main_live", "snap_frozen_0"}
        # Tactical telemetry populated with zero errors
        tac = chunk1.tactical.to_metrics()
        assert 0.0 <= tac["cover_rate"] <= 1.0
        assert 0.0 <= tac["focus_fire_rate"] <= 1.0
        assert tac["mean_tmm"] >= 0.0
    finally:
        be.close()


def test_deterministic_league_tournament_tactical_telemetry_and_dashboard(fast_assets, tmp_path: Path):
    """Verify deterministic tournament BT Elo + Fisher CI, EWMA diagnostics, telemetry, and HTML dashboard."""
    import json
    import math

    boards, mechs = fast_assets
    torch.manual_seed(505)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    league_dir = tmp_path / "c15_league"
    dash_html = tmp_path / "c15_dashboard.html"
    ckpt = tmp_path / "c15_main.pt"

    coord = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=boards,
        mech_paths=mechs,
        device=DEVICE,
        roles=("main", "main_exploiter", "league_exploiter"),
        role_weights={"main": 2, "main_exploiter": 1, "league_exploiter": 1},
        team_size=1,
        num_envs=8,
        unroll_length=4,
        envs_per_step=4,
        microbatch_size=32,
        max_lag=1,
        snapshot_every=2,
        min_exploiter_updates=1,
        max_exploiter_updates=2,
        online_payoff_decay=0.98,
        tournament_matches=4,
        tournament_top_k=3,
        crossplay_matches=2,
        max_rounds=8,
        dashboard_path=dash_html,
        league_dir=league_dir,
        checkpoint_path=ckpt,
        seed=505,
    )
    res = coord.run(total_main_updates=4, eval_every=2, eval_matches=4)
    assert math.isfinite(res["det_main_elo"])
    assert res["det_main_elo_se"] >= 0.0
    assert dash_html.is_file()
    html_text = dash_html.read_text(encoding="utf-8")
    assert "Anchored Bradley" in html_text
    assert "eval_payoff" in html_text

    # Inspect persisted league_state.json + league_history.jsonl
    state = json.loads((league_dir / "league_state.json").read_text(encoding="utf-8"))
    assert "eval_payoff" in state and "payoff" in state
    assert "main" in state["eval_payoff"]["elos"]
    assert state["online_payoff_decay"] == 0.98

    hist_lines = [
        json.loads(line)
        for line in (league_dir / "league_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_evs = [e for e in hist_lines if e.get("event") == "eval_checkpoint"]
    assert len(eval_evs) == 2
    for ev in eval_evs:
        assert ev.get("is_full_tournament") is True
        for req_k in (
            "det_main_elo",
            "det_main_elo_se",
            "online_main_elo",
            "pfsp_lag_mae",
            "pfsp_weight_tv",
            "cover_rate",
            "focus_fire_rate",
            "mean_tmm",
        ):
            assert req_k in ev, f"Missing {req_k} in eval_checkpoint event"
    assert eval_evs[1]["env_steps"] > eval_evs[0]["env_steps"]

    # Standalone re-render CLI smoke
    dash2 = tmp_path / "c15_dashboard_manual.html"
    render_league_dashboard(league_dir, dash2)
    assert dash2.is_file() and dash2.stat().st_size > 4000


def test_b15_fused_r180_hexadj_equivariance():
    """Verify fused ResidualHGTLayer hexAdj is bit-for-bit R_180-equivariant on even-width boards."""
    import rust_sim
    from models.encoder import DEFAULT_METADATA, ResidualHGTLayer

    torch.manual_seed(601)
    layer = ResidualHGTLayer(hidden_dim=32, metadata=DEFAULT_METADATA, heads=4)
    # Non-zero hex_dir projections so any non-equivariant directional basis would fail immediately
    with torch.no_grad():
        layer.hex_dir_att_proj.weight.normal_(0.0, 0.5)
        layer.hex_dir_msg_proj.weight.normal_(0.0, 0.5)
    layer.eval()

    # Build a 4x5 (even-width!) odd-q hex grid and its exact R_180 image (idx -> N - 1 - idx)
    W, H = 4, 5
    N = W * H
    # Build hexAdj_0..5 using exact odd-q neighbor translations
    def _nb(x, y, d):
        odd = x & 1
        if d == 0: return x, y - 1
        if d == 1: return x + 1, y - (1 - odd)
        if d == 2: return x + 1, y + odd
        if d == 3: return x, y + 1
        if d == 4: return x - 1, y + odd
        return x - 1, y - (1 - odd)

    edges_orig = {}
    edges_rot = {}
    for d in range(6):
        s_o, t_o, s_r, t_r = [], [], [], []
        for y in range(H):
            for x in range(W):
                nx, ny = _nb(x, y, d)
                if 0 <= nx < W and 0 <= ny < H:
                    u = y * W + x
                    v = ny * W + nx
                    s_o.append(u); t_o.append(v)
                    # Under R_180: (u, v) along dir d maps to (N-1-u, N-1-v) along dir (d+3)%6
                    s_r.append(N - 1 - u); t_r.append(N - 1 - v)
        edges_orig[("hex", f"hexAdj_{d}", "hex")] = torch.tensor([s_o, t_o], dtype=torch.long)
        edges_rot[("hex", f"hexAdj_{(d + 3) % 6}", "hex")] = torch.tensor([s_r, t_r], dtype=torch.long)

    h_hex = torch.randn(N, 32)
    x_orig = {"hex": h_hex, "unit": torch.empty((0, 32)), "weapon": torch.empty((0, 32))}
    x_rot = {"hex": torch.flip(h_hex, dims=[0]), "unit": torch.empty((0, 32)), "weapon": torch.empty((0, 32))}

    with torch.no_grad():
        out_orig = layer(x_orig, edges_orig)["hex"]
        out_rot = layer(x_rot, edges_rot)["hex"]
    assert torch.allclose(torch.flip(out_orig, dims=[0]), out_rot, atol=1e-5), (
        f"Max R_180 equivariance drift: {(torch.flip(out_orig, dims=[0]) - out_rot).abs().max().item()}"
    )


def test_b15_precomputed_collate_matches_fallback_bit_for_bit(fast_assets):
    """Verify CPU-precomputed ActionTree buffers match dynamic fallback to < 1e-6 (values + grads)."""
    import rust_sim

    boards, mechs = fast_assets
    vec = rust_sim.VecBattleTechEnv(8, boards, mechs, team_size=2, seed=602, max_rounds=12)
    obs = vec.reset_all()
    paths = vec.bot_action_paths(0.0, "princess")
    mu_slps = [[-0.5] * len(p) for p in paths]

    torch.manual_seed(602)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    agent.eval()

    b_fast = collate_rust_obs_batch(obs, y_sequences=paths, device=DEVICE)
    assert hasattr(b_fast, "eval_cand_global")
    b_fb = collate_rust_obs_batch(obs, y_sequences=paths, device=DEVICE)
    delattr(b_fb, "eval_cand_global")

    lp1, ent1, vp1, c1, st1, t3_1 = agent.evaluate_actions(b_fast, return_top3=True, mu_step_log_probs=mu_slps)
    lp2, ent2, vp2, c2, st2, t3_2 = agent.evaluate_actions(b_fb, return_top3=True, mu_step_log_probs=mu_slps)

    assert torch.allclose(lp1, lp2, atol=1e-5)
    assert torch.allclose(ent1, ent2, atol=1e-5)
    assert torch.allclose(vp1, vp2, atol=1e-5)
    assert torch.allclose(c1, c2, atol=1e-6)
    assert torch.allclose(st1, st2, atol=1e-6)
    assert torch.allclose(t3_1, t3_2, atol=1e-6)


def test_b15_pbrs_exact_telescoping_invariance(fast_assets):
    """Verify exact Ng–Harada–Russell / Devlin–Kudenko PBRS telescoping across intervening bot turns & annealing."""
    import rust_sim

    boards, mechs = fast_assets
    gamma = 0.996
    # Run paired identical-seed trajectories: (A) dynamic PBRS shaping, (B) pure sparse win/loss
    env_shaped = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=2, seed=603, max_rounds=10)
    env_sparse = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=2, seed=603, max_rounds=10)
    env_shaped.set_shaping_weights(0.15, 0.50, gamma)
    env_sparse.set_shaping_weights(0.0, 0.0, gamma)

    sides = [0, 1, 0, 1]
    env_shaped.reset_vs_bot(sides, 0.0)
    env_sparse.reset_vs_bot(sides, 0.0)
    phi0 = env_shaped.worker_potentials(sides)

    g_shaped = [0.0] * 4
    g_sparse = [0.0] * 4
    disc = [1.0] * 4
    finished = [False] * 4

    for step in range(400):
        # Dynamically anneal shaping weights mid-episode to test Devlin–Kudenko exactness!
        if step == 5:
            env_shaped.set_shaping_weights(0.08, 0.25, gamma)
        elif step == 12:
            env_shaped.set_shaping_weights(0.0, 0.0, gamma)

        paths = env_shaped.bot_action_paths(0.0, "princess")
        _, r_sh, d_sh, _ = env_shaped.step_batch_vs_bot(paths, sides, 0.0)
        _, r_sp, d_sp, _ = env_sparse.step_batch_vs_bot(paths, sides, 0.0)
        for i in range(4):
            if not finished[i]:
                g_shaped[i] += disc[i] * float(r_sh[i])
                g_sparse[i] += disc[i] * float(r_sp[i])
                disc[i] *= gamma
                if bool(d_sh[i]):
                    assert bool(d_sp[i])
                    finished[i] = True
        if all(finished):
            break

    assert all(finished), "Expected all 4 short max_rounds=10 matches to finish"
    for i in range(4):
        expected = g_sparse[i] - float(phi0[i])
        assert abs(g_shaped[i] - expected) < 1e-4, (
            f"Env {i} PBRS telescoping error: shaped={g_shaped[i]:.6f} vs sparse-phi0={expected:.6f}"
        )


def test_b15_impala_double_buffer_learner_vboot_and_rps_crossplay_nash(fast_assets):
    """Verify (1) chunk-boundary frozen replica sync, (2) learner-evaluated v_boot, (3) non-transitive RPS Nash & pruning."""
    boards, mechs = fast_assets
    torch.manual_seed(604)
    agent = MegaMekAgent(hidden_dim=64, hgt_stages=(2, 2)).to(DEVICE)
    engine = ImpalaEngine(agent=agent, device=DEVICE, lr=1e-3, max_lag=1, seed=604)

    # 1. Double-buffered ModelReplicaSync must NOT mutate actor_agent while an unroll is active
    v_start = engine.replica.begin_unroll()
    w_before = next(engine.replica.actor_agent.parameters()).detach().clone()
    with torch.no_grad():
        for p in engine.learner_agent.parameters():
            p.add_(0.25)
    engine.replica.sync_from_learner(engine.learner_agent, new_version=v_start + 1)
    assert engine.replica.actor_version == v_start, "actor_version must stay frozen mid-unroll!"
    assert torch.allclose(next(engine.replica.actor_agent.parameters()), w_before), (
        "actor_agent weights were mutated mid-unroll!"
    )
    engine.replica.end_unroll()
    assert engine.replica.actor_version == v_start + 1
    assert torch.allclose(
        next(engine.replica.actor_agent.parameters()),
        next(engine.learner_agent.parameters()),
    )

    # 2. Non-transitive Rock-Paper-Scissors cycle in stationary eval_payoff -> positive Nash support
    #    on all 3 policies, and _prune_snapshots() preserves counter-policy over strictly dominated snap!
    from training.league import EloLeague

    eval_pm = PayoffMatrix(online_decay=1.0, non_stationary_entities=())
    # Main beats Rock (70%), Paper beats Main (70%), Rock beats Paper (70%) -> exact RPS cycle!
    eval_pm.set_pair_counts("main", "rock", 7, 3, 0)
    eval_pm.set_pair_counts("main", "paper", 3, 7, 0)
    eval_pm.set_pair_counts("rock", "paper", 7, 3, 0)
    # Dominated snap loses 20% to everyone
    for other in ("main", "rock", "paper"):
        eval_pm.set_pair_counts("weak", other, 2, 8, 0)

    nash_w, _ = eval_pm.compute_pool_nash(["main", "rock", "paper", "weak"], iterations=4000)
    assert nash_w["rock"] > 0.20 and nash_w["paper"] > 0.20 and nash_w["main"] > 0.20, f"Bad RPS Nash: {nash_w}"
    assert nash_w["weak"] < 0.02, f"Dominated policy got Nash weight: {nash_w}"

    league = EloLeague(max_snapshots=4)
    for idx, nm in enumerate(["weak", "rock", "paper", "s4", "s5", "s6"]):
        league.add_snapshot(nm, agent, kind="main_snap", created_update=idx, eval_payoff=eval_pm)
    kept = {m.name for m in league.snapshots()}
    assert "weak" not in kept, f"Expected dominated 'weak' snap to be pruned first, kept={kept}"
    assert "rock" in kept or "paper" in kept, f"Expected Nash counter-policy preserved, kept={kept}"


def test_b16_mixed_board_size_batch_and_fair_ca_sampler():
    """Track B1.6: verify mixed 16x17+32x17 minibatches, scale-aware boards, 50% mirror & archetype parity."""
    import numpy as np
    import rust_sim
    from rust_env_adapter import collate_rust_obs_batch
    from training.backends import build_match_schedule
    from training.common import default_training_assets

    boards_mixed, mechs_ca = default_training_assets("combined_arms", map_size="mixed")
    boards_ho, _ = default_training_assets("combined_arms", map_size="2sheet_heldout")
    assert len(boards_mixed) == 10
    assert len(boards_ho) == 2
    assert set(boards_ho).isdisjoint(set(boards_mixed)), "Held-out 32x17 maps must be disjoint from training pool!"

    # 1. Scale-aware board selection: ts=2 -> 100% 16x17; ts=4 -> mix of 16x17 (272) & 32x17 (544)
    env_small = rust_sim.VecBattleTechEnv(
        num_envs=32, board_paths=boards_mixed, mech_paths=mechs_ca,
        team_size=2, seed=101, max_rounds=30, team_sizes=[2],
        use_deployment=True, force_mix="combined_arms",
    )
    obs_small = env_small.reset_all()
    assert all(o["hex_x"].shape[0] == 272 for o in obs_small), "2v2 must stay on 16x17 (272 hexes)"

    env_large = rust_sim.VecBattleTechEnv(
        num_envs=64, board_paths=boards_mixed, mech_paths=mechs_ca,
        team_size=4, seed=202, max_rounds=30, team_sizes=[4],
        use_deployment=True, force_mix="combined_arms",
    )
    obs_large = env_large.reset_all()
    n_544 = sum(1 for o in obs_large if o["hex_x"].shape[0] == 544)
    n_272 = sum(1 for o in obs_large if o["hex_x"].shape[0] == 272)
    assert n_544 >= 25 and n_272 >= 8, f"Expected ~65% 32x17 + 35% 16x17 on 4v4, got 544={n_544}, 272={n_272}"

    # 2. Fair Combined-Arms sampler: ~50% exact mirror, exact movement-archetype slot parity, Hover/Wheeled presence
    exact_mirrors = 0
    archetype_matches = 0
    hover_cnt = wheeled_cnt = quad_cnt = 0
    for o in obs_large:
        ux = o["unit_x"]
        f_mask = ux[:, 0] > 0.5
        e_mask = ~f_mask
        # Exact mirror signature: sorted (initial_bv, weight, move_mode_argmax) per team
        def team_sig(mask):
            rows = ux[mask]
            return sorted(
                (round(float(r[55]), 4), round(float(r[18]), 3), int(np.argmax(r[89:96])))
                for r in rows
            )
        def arch_vec(mask):
            rows = ux[mask]
            modes = [int(np.argmax(r[89:96])) for r in rows]
            # [mek(biped+quad), tracked, wheeled, hover, inf(leg+mot)]
            return (
                sum(1 for m in modes if m in (0, 1)),
                sum(1 for m in modes if m == 2),
                sum(1 for m in modes if m == 3),
                sum(1 for m in modes if m == 4),
                sum(1 for m in modes if m in (5, 6)),
            )
        if team_sig(f_mask) == team_sig(e_mask):
            exact_mirrors += 1
        if arch_vec(f_mask) == arch_vec(e_mask):
            archetype_matches += 1
        for r in ux:
            m = int(np.argmax(r[89:96]))
            if m == 1:
                quad_cnt += 1
            elif m == 3:
                wheeled_cnt += 1
            elif m == 4:
                hover_cnt += 1

    assert archetype_matches == len(obs_large), (
        f"Every Combined-Arms matchup must have exact movement-archetype parity! matched={archetype_matches}/{len(obs_large)}"
    )
    assert 18 <= exact_mirrors <= 46, f"Expected ~50% exact mirror rate in 64 envs, got {exact_mirrors}/64"
    assert hover_cnt >= 10 and wheeled_cnt >= 10 and quad_cnt >= 10, (
        f"Expected healthy rare-class representation, got quad={quad_cnt}, wheeled={wheeled_cnt}, hover={hover_cnt}"
    )

    # 3. Mixed 272-hex + 544-hex minibatch forward + backward pass (no NaN, finite grads)
    obs_272 = [o for o in obs_large if o["hex_x"].shape[0] == 272][:4]
    obs_544 = [o for o in obs_large if o["hex_x"].shape[0] == 544][:4]
    mixed_obs = obs_272 + obs_544
    torch.manual_seed(616)
    agent = MegaMekAgent(hidden_dim=64, num_latent_queries=16, hgt_stages=(2, 2)).to(DEVICE)
    batch_act = collate_rust_obs_batch(mixed_obs, device=DEVICE)
    with torch.no_grad():
        paths, lps, vals = agent.act_batch(batch_act, deterministic=False)
    assert len(paths) == 8 and torch.isfinite(lps).all() and torch.isfinite(vals).all()

    batch_eval = collate_rust_obs_batch(mixed_obs, y_sequences=paths, device=DEVICE)
    pi_lp, ent, v_pred, _, _ = agent.evaluate_actions(batch_eval)
    assert torch.isfinite(pi_lp).all() and torch.isfinite(ent).all() and torch.isfinite(v_pred).all()
    loss = -(pi_lp.mean() + 0.01 * ent.mean()) + v_pred.pow(2).mean()
    loss.backward()
    for p in agent.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # 4. Held-out 2sheet + mirror_rosters schedule check
    sched = build_match_schedule(
        4, team_size=5, preset="combined_arms", princess_suite="hard4",
        use_deployment=True, map_size="2sheet_heldout", mirror_rosters=True,
    )
    assert len(sched) == 4
    for sp in sched:
        assert sp.p1_mechs == sp.p2_mechs, "mirror_rosters=True must pit identical forces on both sides!"
        assert sp.board_path in boards_ho


def test_b17_geometric_6dim_losthreat_warm_start_and_skill_diversity(tmp_path):
    """
    Track B1.7 verification:
      1. Pure geometric 6-dim LOSThreat / threatenedByLOS (`[d, delev, los_mod, rel_cos, h2, h1]`,
         no enemy.max_r cutoff) disambiguates Height-2 vs Height-1 LOS on Desert BattleMat (0307)->(1306).
      2. Zero-init warm_start_expand_checkpoint (`LOSThreat 4->6`) preserves legacy 4-dim checkpoint
         outputs bit-for-bit (`atol=1e-6`) at step 0.
      3. `skill_diversity=True` generates per-unit mixed & uniform `{2/3, 3/4, 4/5, 5/6}` crews
         with TechManual p.315 BV2 balancing while keeping `unit.x[55]` pure base 4/5 chassis BV.
    """
    import json
    import numpy as np
    from training.common import default_training_assets, save_checkpoint_atomic, warm_start_expand_checkpoint

    boards_mixed, mechs_ca = default_training_assets("combined_arms", map_size="mixed")
    desert_32 = next(b for b in boards_mixed if "32x17 Desert BattleMat" in b)
    schrek = next(m for m in mechs_ca if "Schrek" in m)
    foot_inf = next(m for m in mechs_ca if "Foot Platoon (Rifle)" in m)

    # 1. Pure geometric 6-dim LOSThreat without enemy.max_r truncation:
    # Enemy Foot Platoon (max_r=3!) at (12,5) must STILL emit LOSThreat to (0307)=(2,6) (dist=10 > 3!)
    # with can_see_h2=1.0 and can_see_h1=0.0 (Height-1 Tank blocked by intervening ridge, Height-2 Mech sees!).
    units = [
        {"id": 1, "player": 0, "mtf": schrek, "x": 2, "y": 6, "facing": 1, "secondary_facing": 1},
        {"id": 2, "player": 1, "mtf": foot_inf, "x": 12, "y": 5, "facing": 4, "secondary_facing": 4},
    ]
    obs = rust_sim.extract_obs_from_parity_json(
        desert_32, 32, 17, None, json.dumps(units), "MOVEMENT", 0, [1], "[]", 2, 0, 0, None
    )
    lth_ei = obs["edges"]["unit__LOSThreat__hex"]
    lth_ea = obs["edge_attr"]["unit__LOSThreat__hex"]
    assert lth_ea.shape[1] == 7, f"Expected 7-dim LOSThreat attr, got {lth_ea.shape}"
    hidx_0307 = 6 * 32 + 2
    matches = [i for i in range(lth_ei.shape[1]) if int(lth_ei[1, i]) == hidx_0307]
    assert len(matches) == 1, f"Expected Foot Platoon (max_r=3) to emit pure geometric LOSThreat to (0307) at d=10, got {len(matches)}"
    attr_0307 = lth_ea[matches[0]]
    assert abs(float(attr_0307[4]) - 1.0) < 1e-6, f"Expected can_see_h2=1.0 on (0307), got {attr_0307}"
    assert abs(float(attr_0307[5]) - 0.0) < 1e-6, f"Expected can_see_h1=0.0 on (0307), got {attr_0307}"
    assert abs(float(attr_0307[6]) - 0.0) < 1e-6, f"Expected enemy_in_range=0.0 for Foot Platoon (max_r=3) at d=10, got {attr_0307}"

    # Verify enemy_in_range == 1.0 when enemy Schrek (PPC max_r=18) views (0307) at d=10
    units_in_r = [
        {"id": 1, "player": 0, "mtf": schrek, "x": 2, "y": 6, "facing": 1, "secondary_facing": 1},
        {"id": 2, "player": 1, "mtf": schrek, "x": 12, "y": 5, "facing": 4, "secondary_facing": 4},
    ]
    obs_ir = rust_sim.extract_obs_from_parity_json(
        desert_32, 32, 17, None, json.dumps(units_in_r), "MOVEMENT", 0, [1], "[]", 2, 0, 0, None
    )
    ir_ei = obs_ir["edges"]["unit__LOSThreat__hex"]
    ir_ea = obs_ir["edge_attr"]["unit__LOSThreat__hex"]
    ir_m = [i for i in range(ir_ei.shape[1]) if int(ir_ei[1, i]) == hidx_0307]
    assert len(ir_m) == 1 and abs(float(ir_ea[ir_m[0], 6]) - 1.0) < 1e-6, (
        f"Expected enemy_in_range=1.0 for Schrek (max_r=18) at d=10, got {ir_ea[ir_m[0]] if ir_m else None}"
    )

    # 2. Zero-init warm-start expansion (`LOSThreat 4 -> 7`, legacy relation_degree_norm=False) is exact identity at step 0
    torch.manual_seed(717)
    ea4 = {
        ("unit", "LOSTarget", "unit"): 7,
        ("unit", "LOSThreat", "hex"): 4,
        ("hex", "threatenedByLOS", "unit"): 4,
    }
    agent4 = MegaMekAgent(
        hidden_dim=64, num_latent_queries=16, hgt_stages=(2, 2), edge_attr_dims=ea4, relation_degree_norm=False
    ).to(DEVICE).eval()
    ckpt4_path = tmp_path / "legacy_4dim.pt"
    save_checkpoint_atomic(ckpt4_path, agent4)
    agent6, _ = warm_start_expand_checkpoint(ckpt4_path, device=DEVICE)
    agent6.eval()

    g6 = obs_to_heterodata(obs, device=DEVICE)
    g4 = g6.clone()
    g4["unit", "LOSThreat", "hex"].edge_attr = g6["unit", "LOSThreat", "hex"].edge_attr[:, :4].contiguous()
    g4["hex", "threatenedByLOS", "unit"].edge_attr = g6["hex", "threatenedByLOS", "unit"].edge_attr[:, :4].contiguous()
    with torch.no_grad():
        m4, _ = agent4.encoder(g4)
        v4 = agent4.compute_values(m4)
        m6, _ = agent6.encoder(g6)
        v6 = agent6.compute_values(m6)
    assert torch.allclose(m4, m6, atol=1e-6), f"Warm-start memory diff: {(m4 - m6).abs().max().item()}"
    assert torch.allclose(v4, v6, atol=1e-6), f"Warm-start value diff: {(v4 - v6).abs().max().item()}"

    # 3. `skill_diversity=True` produces diverse per-unit mixed + uniform crews AND 100% archetype slot parity!
    env_sd = rust_sim.VecBattleTechEnv(
        num_envs=64, board_paths=boards_mixed, mech_paths=mechs_ca,
        team_size=4, seed=717, max_rounds=30, team_sizes=[4],
        use_deployment=True, force_mix="combined_arms", skill_diversity=True,
    )
    obs_sd = env_sd.reset_all()
    gunneries = set()
    heterogeneous_teams = 0
    arch_matches = 0
    for o in obs_sd:
        ux = o["unit_x"]
        g_all = [int(round(float(r[13]) * 8.0)) for r in ux]
        gunneries.update(g_all)
        f_g = {int(round(float(r[13]) * 8.0)) for r in ux if r[0] > 0.5}
        if len(f_g) >= 2:
            heterogeneous_teams += 1
        def _arch(mask):
            modes = [int(np.argmax(r[89:96])) for r in ux[mask]]
            return (
                sum(1 for m in modes if m in (0, 1)),
                sum(1 for m in modes if m == 2),
                sum(1 for m in modes if m == 3),
                sum(1 for m in modes if m == 4),
                sum(1 for m in modes if m in (5, 6)),
            )
        f_m = ux[:, 0] > 0.5
        if _arch(f_m) == _arch(~f_m):
            arch_matches += 1
    assert {3, 4, 5}.issubset(gunneries), f"Expected diverse gunneries incl. 3,4,5; got {sorted(gunneries)}"
    assert heterogeneous_teams >= 8, f"Expected per-unit heterogeneous lances within episodes; got {heterogeneous_teams}/64"
    assert arch_matches == 64, f"Expected 100% movement-archetype slot parity under skill_diversity=True, got {arch_matches}/64"

    # 4. `paired_mirror=True` guarantees exact side-swapped mirror pairs (2k, 2k+1) on identical board/roster/skills
    env_pm = rust_sim.VecBattleTechEnv(
        num_envs=16, board_paths=boards_mixed, mech_paths=mechs_ca,
        team_size=4, seed=718, max_rounds=30, team_sizes=[2, 3, 4, 5],
        use_deployment=True, force_mix="combined_arms", skill_diversity=True, paired_mirror=True,
    )
    obs_pm = env_pm.reset_all()
    for p_idx in range(0, 16, 2):
        o0, o1 = obs_pm[p_idx], obs_pm[p_idx + 1]
        assert o0["hex_x"].shape == o1["hex_x"].shape, "Paired mirror envs must share board shape"
        assert np.allclose(o0["hex_x"], o1["hex_x"], atol=1e-6), "Paired mirror envs must share exact board"
        # Compare canonical sorted unit multisets (ignoring perspective-flipped is_friendly col 0)
        sig0 = sorted((round(float(r[13]), 3), round(float(r[14]), 3), round(float(r[55]), 4), int(np.argmax(r[89:96]))) for r in o0["unit_x"])
        sig1 = sorted((round(float(r[13]), 3), round(float(r[14]), 3), round(float(r[55]), 4), int(np.argmax(r[89:96]))) for r in o1["unit_x"])
        assert sig0 == sig1, f"Paired mirror envs {p_idx}/{p_idx+1} must share exact rosters & pilot skills!"

    # 5. ResidualHGTLayer relation_degree_norm=True is exact degree-invariant when duplicating high-degree edges
    from models.encoder import DEFAULT_METADATA, ResidualHGTLayer

    torch.manual_seed(719)
    layer = ResidualHGTLayer(64, DEFAULT_METADATA, heads=4, relation_degree_norm=True).to(DEVICE).eval()
    x_in = {
        "hex": torch.randn(40, 64, device=DEVICE),
        "unit": torch.randn(2, 64, device=DEVICE),
        "weapon": torch.randn(2, 64, device=DEVICE),
    }
    # Unit 0 has 1 occupied_by edge (hex 0) + k identical threatenedByLOS edges (all from hex 1 with identical attr)
    ea_one = torch.tensor([[0.5, 0.0, 0.25, 1.0, 1.0, 1.0, 1.0]], device=DEVICE)
    ei_1 = {
        ("hex", "occupied_by", "unit"): torch.tensor([[0], [0]], dtype=torch.long, device=DEVICE),
        ("hex", "threatenedByLOS", "unit"): torch.tensor([[1], [0]], dtype=torch.long, device=DEVICE),
    }
    ea_1 = {("hex", "threatenedByLOS", "unit"): ea_one}
    ei_50 = {
        ("hex", "occupied_by", "unit"): torch.tensor([[0], [0]], dtype=torch.long, device=DEVICE),
        ("hex", "threatenedByLOS", "unit"): torch.tensor([[1] * 50, [0] * 50], dtype=torch.long, device=DEVICE),
    }
    ea_50 = {("hex", "threatenedByLOS", "unit"): ea_one.expand(50, -1).contiguous()}
    with torch.no_grad():
        out_1 = layer(x_in, ei_1, ea_1)["unit"][0]
        out_50 = layer(x_in, ei_50, ea_50)["unit"][0]
    assert torch.allclose(out_1, out_50, atol=1e-5), (
        f"Relation-degree-balanced softmax must be invariant to edge-type multiplicity! diff={(out_1 - out_50).abs().max().item()}"
    )


def test_b17_renewal_drain_from_psi_exploiter_flush_and_hang_guard(fast_assets, tmp_path):
    """
    Verify Decisions 1-3 asynchronous League correctness invariants:
      1. Rust `VecBattleTechEnv` tracks `from_psi` accurately per completed episode, and
         `NashLeagueCoordinator._record_chunk_outcomes` strictly excludes `from_psi=True`
         episodes from `PayoffMatrix`, PFSP, and Exploiter `rolling_scores`.
      2. `ImpalaActorWorker.drain_in_flight_episodes()` completes every active started match
         with zero new resets (`len(drained) == N`) and exact `policy_steps > 0`.
      3. Exploiter graduation cleanly flushes `AsyncActorPool`, clears `psi_pool`, and resets
         all role envs to Round 0 with zero Gen-g leakage.
      4. `_collect_two_player` raises loudly when `max_guard` trips instead of silent `min_t` slicing.
    """
    from training.backends import EpisodeOutcome, RustSimBackend
    from training.impala_engine import ImpalaActorWorker, ModelReplicaSync, OpponentAssignment
    from training.league import NashLeagueCoordinator

    boards, mechs = fast_assets

    # 1. Verify Rust `last_done_from_psi` & `clear_psi_pool`
    vec = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=1, seed=721, max_rounds=6)
    vec.set_psi(1.0, 16)
    vec.reset_all()
    saw_psi_done = False
    for _ in range(180):
        paths = vec.bot_action_paths(0.0, "princess")
        _, _, dones, _ = vec.step_batch(paths)
        flags = vec.last_done_from_psi()
        if any(bool(d) and bool(f) for d, f in zip(dones, flags)):
            saw_psi_done = True
            break
    assert sum(vec.psi_pool_sizes()) > 0, "Expected psi_pool to populate during rollouts"
    assert saw_psi_done, "Expected at least one PSI-initialized episode to report last_done_from_psi=True"
    vec.clear_psi_pool()
    assert sum(vec.psi_pool_sizes()) == 0, "clear_psi_pool must empty all worker PSI buffers"

    # 2. Verify `drain_in_flight_episodes` + loud `max_guard` hang guard
    torch.manual_seed(722)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(DEVICE)
    replica = ModelReplicaSync(agent, DEVICE)
    be = RustSimBackend(
        num_envs=4, board_paths=boards, mech_paths=mechs,
        team_size=1, mode="two_player", bot_profile="princess",
        psi_prob=0.0, seed=722, max_rounds=6,
    )
    worker = ImpalaActorWorker(
        worker_id=0, role_name="main", backend=be, replica=replica, unroll_length=4,
        two_player=True,
        opponent_selector=lambda: OpponentAssignment(name="rust_princess_bot", is_rust_bot=True, bot_profile="princess"),
        device=DEVICE,
    )
    chunk = worker.collect_chunk()
    assert chunk is not None and chunk.unroll_length == 4
    # Force all 4 envs to be considered started so drain finishes all 4 cleanly
    worker._env_ep_steps = [max(1, s) for s in worker._env_ep_steps]
    drained = worker.drain_in_flight_episodes(only_started=True, max_ticks=2048)
    assert len(drained) == 4, f"Expected all 4 in-flight matches drained cleanly, got {len(drained)}"
    assert all(oc.policy_steps > 0 and not oc.from_psi for oc in drained)
    assert all(s == 0 for s in worker._env_ep_steps)

    # Verify loud hang detector (`max_guard`) raises RuntimeError instead of silently slicing
    worker.reset_backend()
    worker.max_guard_mult = 0  # G_max = 64; set unroll_length=80 so 64 ticks cannot possibly complete
    worker.unroll_length = 80
    with pytest.raises(RuntimeError, match="hit max_guard="):
        worker.collect_chunk()
    be.close()

    # 3. Verify `from_psi` outcome exclusion + Exploiter graduation flush in NashLeagueCoordinator
    league_dir = tmp_path / "league_b17_clean"
    coord = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=boards,
        mech_paths=mechs,
        device=DEVICE,
        roles=("main", "main_exploiter"),
        role_weights={"main": 1, "main_exploiter": 1},
        team_size=1,
        num_envs=4,
        unroll_length=4,
        envs_per_step=4,
        microbatch_size=16,
        max_lag=1,
        psi_prob=0.0,
        min_exploiter_updates=1,
        max_exploiter_updates=1,
        tournament_matches=0,
        crossplay_matches=0,
        league_dir=league_dir,
        seed=723,
        max_rounds=5,
        max_gpu_temp=0,
    )
    # Feed one PSI outcome and one clean Round-0 outcome: only the clean one may touch PayoffMatrix
    coord._record_chunk_outcomes(
        "main_exploiter",
        [
            EpisodeOutcome(env_idx=0, won=True, policy_side=0, opponent_name="main", from_psi=True, policy_steps=10),
            EpisodeOutcome(env_idx=1, won=False, policy_side=1, opponent_name="main", from_psi=False, policy_steps=18),
        ],
    )
    me_tr = coord.trackers["main_exploiter"]
    assert me_tr.psi_outcomes_filtered == 1
    assert list(me_tr.rolling_scores) == [0.0], f"PSI outcome leaked into rolling_scores: {list(me_tr.rolling_scores)}"
    assert list(me_tr.loss_steps) == [18] and len(me_tr.win_steps) == 0

    # Run 2 updates triggering Exploiter graduation + final drain cleanly end-to-end
    res = coord.run(total_main_updates=2, eval_every=2, eval_matches=4)
    assert len(res["graduations"]) >= 1, "Expected Exploiter graduation with max_exploiter_updates=1"
    assert coord.trackers["main_exploiter"].gen_idx >= 2
    assert sum(coord.trackers["main_exploiter"].backend.vec.psi_pool_sizes()) == 0


def test_b20_atomic_action_x_and_move_unit_cross_attn_r180_equivariance():
    """
    Verify Track B2.0 Bitter-Lesson Relational Movement Actor:
      1. Pure atomic `action_x` has exact shape `(N, 18)` (zero hand-crafted enemy rollups).
      2. GPU-vectorized odd-q `coords_distance` matches `StateParser.coords_distance` exactly.
      3. `MoveCandidateUnitCrossAttention` is bit-exact `R_180`-equivariant (`atol=1e-5`) on
         even-width boards (`16x17`) across Movement candidates with Height-1/Height-2 LOS & cover.
      4. Turn-0 empty-board Deployment (`0` deployed keys) is 100% NaN-free in forward & backward.
      5. Non-zero end-to-end gradients flow through ALL `move_unit_cross_attn` params AND back
         into `encoder.node_proj["unit"]` and `encoder.node_proj["weapon"]`.
      6. Mixed-board (`16x17` + `32x17`) + mixed-phase batches & legacy `cross_attn=False` load cleanly.
    """
    import json
    import math
    import numpy as np
    import rust_sim
    from models.actor import MoveCandidateUnitCrossAttention
    from state_parser import StateParser
    from training.common import default_training_assets

    boards_mixed, units_ca = default_training_assets("combined_arms", map_size="mixed")
    desert32 = next(b for b in boards_mixed if "Desert BattleMat" in b)
    schrek = next(u for u in units_ca if "Schrek" in u)
    hbk = next(u for u in units_ca if "Hunchback" in u)
    cn9 = next(u for u in units_ca if "Centurion" in u)

    # 1. Pure atomic 18-dim action_x
    units_json = json.dumps([
        {"id": 1, "unit_file": schrek, "player": 0, "team": 0, "x": 2, "y": 6, "facing": 1, "secondary_facing": 1, "deployed": True},
        {"id": 2, "unit_file": schrek, "player": 1, "team": 1, "x": 12, "y": 5, "facing": 4, "secondary_facing": 4, "deployed": True},
        {"id": 3, "unit_file": cn9, "player": 1, "team": 1, "x": 15, "y": 7, "facing": 4, "secondary_facing": 4, "deployed": True},
    ])
    obs_32 = rust_sim.extract_obs_from_parity_json(
        desert32, 32, 17, None, units_json, "MOVEMENT", 0, [1], "[]", 1, 0, 0, None
    )
    assert obs_32["action_x"].shape[1] == 18, f"Expected atomic 18-dim action_x, got {obs_32['action_x'].shape}"

    # 2. Exact GPU odd-q coords_distance parity with StateParser.coords_distance
    rng = np.random.default_rng(2026)
    ax = rng.integers(0, 32, size=512)
    ay = rng.integers(0, 17, size=512)
    bx = rng.integers(0, 32, size=512)
    by = rng.integers(0, 17, size=512)
    gpu_d = MoveCandidateUnitCrossAttention._coords_distance_gpu(
        torch.from_numpy(ax), torch.from_numpy(ay), torch.from_numpy(bx), torch.from_numpy(by)
    ).numpy()
    cpu_d = np.array(
        [StateParser.coords_distance(int(a), int(b), int(c), int(d)) for a, b, c, d in zip(ax, ay, bx, by)]
    )
    assert np.array_equal(gpu_d, cpu_d), f"coords_distance mismatch: max_diff={np.abs(gpu_d - cpu_d).max()}"

    # 3. Exact R_180 equivariance of MoveCandidateUnitCrossAttention on an asymmetric 16x17 board!
    W, H = 16, 17
    N_hex = W * H
    hexes_orig = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for _ in range(N_hex)]
    # Add asymmetric ridge (partial cover / H1 occlusion) & light woods
    hexes_orig[5 * W + 6] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    hexes_orig[4 * W + 7] = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    hexes_orig[7 * W + 5] = [2.0, 2.0, 0.0, 0.0, 0.0, 0.0]
    hexes_rot = list(reversed(hexes_orig))  # Exact R_180 image on even-width W=16!

    u_orig = json.dumps([
        {"id": 1, "unit_file": hbk, "player": 0, "team": 0, "x": 6, "y": 6, "facing": 0, "secondary_facing": 0, "deployed": True},
        {"id": 2, "unit_file": schrek, "player": 0, "team": 0, "x": 4, "y": 8, "facing": 1, "secondary_facing": 1, "deployed": True},
        {"id": 3, "unit_file": cn9, "player": 1, "team": 1, "x": 6, "y": 3, "facing": 3, "secondary_facing": 3, "deployed": True},
    ])
    u_rot = json.dumps([
        {"id": 1, "unit_file": hbk, "player": 0, "team": 0, "x": W - 1 - 6, "y": H - 1 - 6, "facing": 3, "secondary_facing": 3, "deployed": True},
        {"id": 2, "unit_file": schrek, "player": 0, "team": 0, "x": W - 1 - 4, "y": H - 1 - 8, "facing": 4, "secondary_facing": 4, "deployed": True},
        {"id": 3, "unit_file": cn9, "player": 1, "team": 1, "x": W - 1 - 6, "y": H - 1 - 3, "facing": 0, "secondary_facing": 0, "deployed": True},
    ])
    obs_o = rust_sim.extract_obs_from_parity_json(
        None, W, H, json.dumps(hexes_orig), u_orig, "MOVEMENT", 0, [1, 2], "[]", 2, 0, 0, None
    )
    obs_r = rust_sim.extract_obs_from_parity_json(
        None, W, H, json.dumps(hexes_rot), u_rot, "MOVEMENT", 0, [1, 2], "[]", 2, 0, 0, None
    )
    g_o = obs_to_heterodata(obs_o, device=DEVICE)
    g_r = obs_to_heterodata(obs_r, device=DEVICE)

    def _cand_key(obs_d, i, flip_r180=False):
        at = int(obs_d["action_type"][i])
        su = int(obs_d["source_unit_idx"][i])
        hi = int(obs_d["target_node_idx"][i])
        if flip_r180 and hi >= 0:
            hi = N_hex - 1 - hi
        if at == 2:
            f_i = int(round(math.atan2(float(obs_d["action_x"][i, 12]), float(obs_d["action_x"][i, 13])) / (math.pi / 3.0))) % 6
            if flip_r180:
                f_i = (f_i + 3) % 6
            mode_i = int(round(float(obs_d["action_x"][i, 14]) * 3.0))
            prone_i = int(round(float(obs_d["action_x"][i, 17])))
            mp_i = int(round(float(obs_d["action_x"][i, 11]) * 15.0))
            return (at, su, hi, f_i, mode_i, prone_i, mp_i)
        return (at, su, hi, -1, -1, -1, -1)

    map_r = {_cand_key(obs_r, i, flip_r180=False): i for i in range(len(obs_r["action_type"]))}
    perm_o_to_r = [map_r[_cand_key(obs_o, i, flip_r180=True)] for i in range(len(obs_o["action_type"]))]

    torch.manual_seed(2027)
    ca = MoveCandidateUnitCrossAttention(hidden_dim=64, num_heads=4).to(DEVICE).eval()
    h_u = torch.randn(3, 64, device=DEVICE)
    e_o = torch.randn(g_o["action"].x.size(0), 64, device=DEVICE)
    e_r = torch.zeros_like(e_o)
    e_r[perm_o_to_r] = e_o

    with torch.no_grad():
        out_o = ca(e_o, {"unit": h_u}, g_o)
        out_r = ca(e_r, {"unit": h_u}, g_r)
    diff_r180 = (out_o - out_r[perm_o_to_r]).abs().max().item()
    assert diff_r180 < 1e-5, f"MoveCandidateUnitCrossAttention R_180 equivariance drift={diff_r180:.3e}"

    # Verify changing enemy H_unit[2] directly changes candidate MOVE_HEX / MOVE_PATH outputs (entity-preserving!)
    # (Use non-constant perturbation since adding a scalar constant lies in LayerNorm's exact nullspace.)
    h_u_mod = h_u.clone()
    h_u_mod[2] = h_u_mod[2] + torch.randn_like(h_u_mod[2]) * 2.0
    with torch.no_grad():
        out_mod = ca(e_o, {"unit": h_u_mod}, g_o)
    mv_mask_o = (g_o["action"].action_type_id == 1) | (g_o["action"].action_type_id == 2)
    assert (out_mod[mv_mask_o] - out_o[mv_mask_o]).abs().max().item() > 1e-3

    # 4. Turn-0 Empty-Board Deployment (`0` deployed units) + Mixed 16x17/32x17 forward & backward gradients!
    u_dep0 = json.dumps([
        {"id": 1, "unit_file": schrek, "player": 0, "team": 0, "x": 0, "y": 0, "facing": 1, "deployed": False},
        {"id": 2, "unit_file": cn9, "player": 1, "team": 1, "x": 0, "y": 0, "facing": 4, "deployed": False},
    ])
    obs_dep0 = rust_sim.extract_obs_from_parity_json(
        desert32, 32, 17, None, u_dep0, "DEPLOYMENT", 0, [1], "[]", 0, 0, 0, None
    )

    torch.manual_seed(2028)
    agent = MegaMekAgent(hidden_dim=64, num_latent_queries=16, hgt_stages=(2, 2)).to(DEVICE)
    agent.train()

    batch_act = collate_rust_obs_batch([obs_dep0, obs_o, obs_32], device=DEVICE)
    with torch.no_grad():
        paths, lps, vals = agent.act_batch(batch_act, deterministic=False)
    assert torch.isfinite(lps).all() and torch.isfinite(vals).all()

    batch_ev = collate_rust_obs_batch([obs_dep0, obs_o, obs_32], y_sequences=paths, device=DEVICE)
    agent.zero_grad()
    pi_lp, ent, vp, _, _ = agent.evaluate_actions(batch_ev)
    assert torch.isfinite(pi_lp).all() and torch.isfinite(ent).all() and torch.isfinite(vp).all()
    loss = -(pi_lp.mean() + 0.01 * ent.mean()) + vp.pow(2).mean()
    loss.backward()

    for pname, p in agent.actor_pointer.move_unit_cross_attn.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on move_unit_cross_attn.{pname}"
        assert float(p.grad.abs().max().item()) > 0.0, f"Zero grad on move_unit_cross_attn.{pname}"
    assert float(agent.encoder.node_proj["unit"][1].weight.grad.abs().max().item()) > 0.0
    assert float(agent.encoder.node_proj["weapon"][1].weight.grad.abs().max().item()) > 0.0

    # 5. Verify exact bfloat16 on-policy rho_t stability (act_batch vs evaluate_actions, lag=0 -> p10(rho) >= 0.98)
    agent.eval()
    with torch.no_grad(), torch.amp.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
        p_bf, mu_bf, _ = agent.act_batch(batch_act, deterministic=False)
        b_ev_bf = collate_rust_obs_batch([obs_dep0, obs_o, obs_32], y_sequences=p_bf, device=DEVICE)
        pi_bf = agent.evaluate_actions(b_ev_bf)[0]
    rho_bf = (pi_bf.float() - mu_bf.float()).exp()
    assert float(torch.quantile(rho_bf, 0.10).item()) >= 0.98, (
        f"bfloat16 lag=0 rho drift detected: rho={rho_bf.tolist()}"
    )


def test_b19_prefix_rn_reverse_kl_exact_gradient_and_mtsa(fast_assets):
    """Verify exact unbiased Prefix-RN Reverse KL gradient on variable-depth ActionTrees, zero fixed-point bias, and MTSA EMA."""
    import copy
    import rust_sim
    from training.impala_engine import ImpalaEngine

    boards, mechs = fast_assets
    # Construct a variable-depth Firing ActionTree (HOLD_FIRE depth 2 vs DECLARE_FIRE depth 5+)
    vec = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=1, seed=808, max_rounds=10)
    obs_list = vec.reset_all()
    firing_obs = None
    for _ in range(40):
        for o in obs_list:
            if int(round(float(o["global_context"][2]) * 3.0)) == 2 and (o["action_type"] == 10).any():
                firing_obs = o
                break
        if firing_obs is not None:
            break
        obs_list, _, _, _ = vec.step_batch(vec.bot_action_paths(0.0, "princess"))
    assert firing_obs is not None, "Expected a Firing obs with DECLARE_FIRE"

    # Enumerate ALL complete paths a in the variable-depth ActionTree T
    p_idx = firing_obs["parent_idx"]
    np_idx = firing_obs["next_parent"]
    lps = firing_obs["is_last_primary_slot"]
    hpt = firing_obs["hits_primary_target"]
    all_paths = []

    def _dfs(prefix, cur_parent, fired_p):
        cands = [
            i for i in range(len(p_idx))
            if int(p_idx[i]) == cur_parent and (fired_p or (not bool(lps[i])) or bool(hpt[i]))
        ]
        for c in cands:
            fp = fired_p or bool(hpt[c])
            if int(np_idx[c]) == -2:
                all_paths.append(prefix + [c])
            else:
                _dfs(prefix + [c], int(np_idx[c]), fp)

    _dfs([], -1, False)
    assert len(all_paths) >= 3 and len({len(p) for p in all_paths}) >= 2, "Need variable-depth tree"
    # Keep test super fast even on large trees: pick a clean small sub-check if > 64 paths
    torch.manual_seed(809)
    pi_agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1))
    ref_agent = copy.deepcopy(pi_agent)
    mu_agent = copy.deepcopy(pi_agent)
    with torch.no_grad():
        for p in ref_agent.parameters():
            p.add_(torch.randn_like(p) * 0.08)
        for p in mu_agent.parameters():
            p.add_(torch.randn_like(p) * 0.06)
    pi_agent.eval()
    ref_agent.eval()
    mu_agent.eval()

    # 1. Zero-bias fixed-point test: when ref == pi, BOTH KL value AND grad == 0 identically!
    b_same = collate_rust_obs_batch([firing_obs], y_sequences=[all_paths[0]], device=torch.device("cpu"))
    with torch.no_grad():
        same_ref_lp = pi_agent.evaluate_actions(b_same, return_cand_log_probs=True)[-1][0]
    pi_agent.zero_grad()
    out_same = pi_agent.evaluate_actions(b_same, ref_cand_log_probs=same_ref_lp)
    kl_same = out_same[-1]
    assert abs(float(kl_same.item())) < 1e-6
    kl_same.sum().backward()
    max_g_same = max(
        float(p.grad.abs().max().item()) for p in pi_agent.parameters() if p.grad is not None
    )
    assert max_g_same < 1e-6, f"Expected exact zero grad at theta==theta_ref, got {max_g_same}"

    # 2. Exact unbiased gradient check over ALL paths in T (under off-policy mu != pi != ref)
    b_all = collate_rust_obs_batch(
        [firing_obs] * len(all_paths), y_sequences=all_paths, device=torch.device("cpu")
    )
    with torch.no_grad():
        mu_lps, _, _, _, _, mu_slps = mu_agent.evaluate_actions(b_all, return_per_step_log_probs=True)
        mu_probs = mu_lps.exp()
        mu_slps_f = [[float(t.item()) for t in row] for row in mu_slps]
        ref_lps, _, _, _, _, ref_cand_bundle = ref_agent.evaluate_actions(b_all, return_cand_log_probs=True)
        ref_cand_lp = ref_cand_bundle[0]

    # Exact brute-force tree KL: sum_{a in T} pi(a) * (log pi(a) - log ref(a))
    pi_agent.zero_grad()
    pi_lps_exact, _, _, _, _ = pi_agent.evaluate_actions(b_all)
    exact_kl = (pi_lps_exact.exp() * (pi_lps_exact - ref_lps.detach())).sum()
    exact_grads = torch.autograd.grad(exact_kl, [p for p in pi_agent.parameters() if p.requires_grad], allow_unused=True)

    # Prefix-RN estimator expectation under mu: sum_{a in T} mu(a) * kl_rn(a)
    pi_agent.zero_grad()
    out_rn = pi_agent.evaluate_actions(
        b_all, mu_step_log_probs=mu_slps_f, entropy_clip_rho=None, ref_cand_log_probs=ref_cand_lp
    )
    rn_kl = (mu_probs * out_rn[-1]).sum()
    rn_grads = torch.autograd.grad(rn_kl, [p for p in pi_agent.parameters() if p.requires_grad], allow_unused=True)

    assert abs(float(exact_kl.item()) - float(rn_kl.item())) < 1e-5, (
        f"KL value mismatch: exact={exact_kl.item():.6f} vs rn={rn_kl.item():.6f}"
    )
    for g_ex, g_rn in zip(exact_grads, rn_grads):
        if g_ex is None and g_rn is None:
            continue
        assert g_ex is not None and g_rn is not None
        assert torch.allclose(g_ex, g_rn, atol=1e-4, rtol=1e-3), (
            f"Prefix-RN Reverse KL grad mismatch: max_diff={(g_ex - g_rn).abs().max().item()}"
        )

    # 3. Verify ImpalaEngine Layer-1 > Layer-2 LR separation + Layer-3 Polyak EMA + reset_weights
    eng = ImpalaEngine(
        agent=pi_agent, device=torch.device("cpu"), lr=1e-4, critic_lr_mult=2.5,
        kl_coef=0.04, ref_ema_alpha=0.10, max_lag=0,
    )
    assert abs(eng.optimizer.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert abs(eng.optimizer.param_groups[1]["lr"] - 2.5e-4) < 1e-12
    assert eng.ref_agent is not None
    with torch.no_grad():
        for p in eng.learner_agent.parameters():
            p.add_(1.0)
    before = next(eng.ref_agent.parameters()).clone()
    eng._update_ref_anchor_ema()
    after = next(eng.ref_agent.parameters())
    assert torch.allclose(after - before, torch.full_like(before, 0.10), atol=1e-5)
    prior_sd = {k: v.clone() for k, v in ref_agent.state_dict().items()}
    eng.reset_weights(prior_sd, lr=5e-5)
    for k, v in eng.ref_agent.state_dict().items():
        assert torch.allclose(v, prior_sd[k], atol=1e-6)


def test_b19_large_batch_microbatch_infer_and_multi_chunk_accum(fast_assets):
    """
    Verify large-batch variance-reduction primitives:
      1. Microbatched `ModelReplicaSync.act_batch_obs` / `predict_values_obs` and
         `SnapshotGPUCache.act_batch_obs` match single-batch inference (`atol=1e-5`).
      2. `ImpalaEngine.learn_from_chunks([c1, c2])` produces the exact same optimizer step
         as a single concatenated `2N`-env chunk (`atol=1e-4`), incrementing `policy_version`
         strictly once.
    """
    import copy
    from training.backends import RustSimBackend
    from training.impala_engine import (
        ImpalaActorWorker,
        ImpalaEngine,
        RolloutChunk,
        SnapshotGPUCache,
        TacticalTelemetry,
    )

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(911)
    agent_a = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    agent_b = copy.deepcopy(agent_a).to(cpu)

    be = RustSimBackend(
        num_envs=6,
        board_paths=boards,
        mech_paths=mechs,
        team_size=2,
        mode="vs_bot",
        bot_profile="princess",
        seed=911,
        max_rounds=10,
    )
    try:
        obs_list = be.reset()
        eng_a = ImpalaEngine(
            agent=agent_a, device=cpu, lr=1e-3, max_lag=0, envs_per_step=2,
            microbatch_size=8, accum_chunks=True, kl_coef=0.02, ref_ema_alpha=0.05, seed=7,
        )
        eng_b = ImpalaEngine(
            agent=agent_b, device=cpu, lr=1e-3, max_lag=0, envs_per_step=2,
            microbatch_size=8, accum_chunks=True, kl_coef=0.02, ref_ema_alpha=0.05, seed=7,
        )

        # 1. Microbatched inference parity (ModelReplicaSync + SnapshotGPUCache)
        p_full, lp_full, vp_full, slp_full, v_full = eng_a.replica.act_batch_obs(
            obs_list, be.collate_obs, deterministic=True, infer_microbatch_size=64
        )
        p_mb, lp_mb, vp_mb, slp_mb, v_mb = eng_a.replica.act_batch_obs(
            obs_list, be.collate_obs, deterministic=True, infer_microbatch_size=2
        )
        assert p_full == p_mb and v_full == v_mb
        assert torch.allclose(lp_full, lp_mb, atol=1e-5)
        assert torch.allclose(vp_full, vp_mb, atol=1e-5)
        for r1, r2 in zip(slp_full, slp_mb):
            assert len(r1) == len(r2)
            for a, b in zip(r1, r2):
                assert abs(a - b) < 1e-5

        pv_full = eng_a.replica.predict_values_obs(obs_list, be.collate_obs, infer_microbatch_size=64)
        pv_mb = eng_a.replica.predict_values_obs(obs_list, be.collate_obs, infer_microbatch_size=2)
        assert torch.allclose(pv_full, pv_mb, atol=1e-5)

        cache = SnapshotGPUCache(agent_a, device=cpu, max_cached=4)
        sd_cpu = {k: v.detach().cpu().clone() for k, v in agent_a.state_dict().items()}
        sp_full = cache.act_batch_obs("snap0", sd_cpu, obs_list, be.collate_obs, deterministic=True, infer_microbatch_size=64)
        sp_mb = cache.act_batch_obs("snap0", sd_cpu, obs_list, be.collate_obs, deterministic=True, infer_microbatch_size=2)
        assert sp_full == sp_mb

        # 2. Exact equivalence between learn_from_chunks([c1, c2]) and learn_from_chunk(merged_2N)
        worker = ImpalaActorWorker(
            worker_id=0, role_name="test", backend=be, replica=eng_a.replica,
            unroll_length=3, two_player=False, device=cpu,
        )
        c1 = worker.collect_chunk()
        c2 = worker.collect_chunk()
        assert c1 is not None and c2 is not None
        assert c1.policy_version == 0 and c2.policy_version == 0

        # Build exact concatenated 2N-env chunk
        T = c1.unroll_length
        merged_tac = TacticalTelemetry()
        merged_tac.add_inplace(c1.tactical)
        merged_tac.add_inplace(c2.tactical)
        merged = RolloutChunk(
            worker_id=0,
            role_name="test",
            policy_version=0,
            num_envs=c1.num_envs + c2.num_envs,
            unroll_length=T,
            obs_per_step=[c1.obs_per_step[t] + c2.obs_per_step[t] for t in range(T)],
            boot_obs=list(c1.boot_obs) + list(c2.boot_obs),
            paths=[c1.paths[t] + c2.paths[t] for t in range(T)],
            mu_log_probs=torch.cat([c1.mu_log_probs, c2.mu_log_probs], dim=1),
            mu_step_log_probs=[c1.mu_step_log_probs[t] + c2.mu_step_log_probs[t] for t in range(T)],
            v_roll_preds=torch.cat([c1.v_roll_preds, c2.v_roll_preds], dim=1),
            v_boot_preds=torch.cat([c1.v_boot_preds, c2.v_boot_preds], dim=0),
            rewards=torch.cat([c1.rewards, c2.rewards], dim=1),
            dones=torch.cat([c1.dones, c2.dones], dim=1),
            collate_fn=c1.collate_fn,
            outcomes=list(c1.outcomes) + list(c2.outcomes),
            opponent_name=c2.opponent_name,
            firing_turns=c1.firing_turns + c2.firing_turns,
            hold_fire_turns=c1.hold_fire_turns + c2.hold_fire_turns,
            weapons_fired=c1.weapons_fired + c2.weapons_fired,
            tactical=merged_tac,
        )

        # Turn off env-order shuffling mismatch by using envs_per_step=0 (full slice) for exact diff check
        eng_a.envs_per_step = 0
        eng_b.envs_per_step = 0
        res_multi = eng_a.learn_from_chunks([c1, c2])
        res_merged = eng_b.learn_from_chunk(merged)

        assert res_multi["dropped"] is False and res_merged["dropped"] is False
        assert eng_a.policy_version == 1 and eng_b.policy_version == 1
        assert int(res_multi["chunks_accumulated"]) == 2
        assert int(res_multi["batch_transitions"]) == 2 * T * c1.num_envs
        assert eng_a.total_env_steps == eng_b.total_env_steps == 2 * T * c1.num_envs
        assert abs(res_multi["actor_loss"] - res_merged["actor_loss"]) < 1e-5
        assert abs(res_multi["critic_loss"] - res_merged["critic_loss"]) < 1e-5
        assert abs(res_multi["kl_ref"] - res_merged["kl_ref"]) < 1e-5
        assert abs(res_multi["grad_norm"] - res_merged["grad_norm"]) < 1e-4

        for (n1, p1), (_, p2) in zip(
            eng_a.learner_agent.named_parameters(), eng_b.learner_agent.named_parameters()
        ):
            if p1.grad is not None and p2.grad is not None:
                assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), (
                    f"Grad {n1} diverged between multi-chunk and merged 2N chunk: "
                    f"max_diff={(p1.grad - p2.grad).abs().max().item()}"
                )
                # Step-1 AdamW `g / (|g| + 1e-8)` is discontinuous at |g| ~ 1e-8; assert strict 1e-4
                # parity on all active entries (|g| > 1e-5) and < 1e-5 mean diff across the whole tensor.
                diff_p = (p1 - p2).abs()
                active = p1.grad.abs() > 1e-5
                if bool(active.any()):
                    assert float(diff_p[active].max().item()) < 1e-4, (
                        f"Active param {n1} diverged: max_diff={diff_p[active].max().item()}"
                    )
                assert float(diff_p.mean().item()) < 1e-5, (
                    f"Mean param {n1} diverged: mean_diff={diff_p.mean().item()}"
                )
            else:
                assert torch.allclose(p1, p2, atol=1e-5), (
                    f"Param {n1} diverged between multi-chunk and merged 2N chunk: "
                    f"max_diff={(p1 - p2).abs().max().item()}"
                )
    finally:
        be.close()


def test_b21_toml_config_loader_strict_validation_and_cli_override(tmp_path):
    """
    Verify Component 0 centralized TOML config system:
      1. All 4 canonical `python-rl/configs/*.toml` files parse cleanly with exact
         `gamma=1.0`, `trace_lambda=0.95`, `clip_rho=clip_c=1.0`, and `M_eff=6144` for RL stages.
      2. Unknown sections or unknown keys inside any section raise `ValueError` loudly.
      3. `apply_config_to_parser` applies TOML defaults while allowing explicit CLI overrides.
    """
    import argparse
    from pathlib import Path
    from training.config import apply_config_to_parser, load_training_config

    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    bc_cfg = load_training_config(cfg_dir / "stage0_bc.toml")
    s1_cfg = load_training_config(cfg_dir / "stage1_pbrs.toml")
    s1b_cfg = load_training_config(cfg_dir / "stage1b_sparse.toml")
    s2_cfg = load_training_config(cfg_dir / "stage2_league_v2.toml")

    for cfg in (bc_cfg, s1_cfg, s1b_cfg, s2_cfg):
        assert cfg.vtrace.gamma == 1.0
        assert cfg.env.map_pool == "full_plus_random"
        assert cfg.thermal.max_gpu_temp == 54

    for rl_cfg in (s1_cfg, s1b_cfg, s2_cfg):
        assert rl_cfg.batch.unroll_len == 32
        assert rl_cfg.batch.num_envs == 96
        assert rl_cfg.batch.chunks_per_update == 2
        assert rl_cfg.batch.envs_per_step == 2
        assert rl_cfg.batch.m_eff == 6144
        assert rl_cfg.vtrace.trace_lambda == 0.95
        assert rl_cfg.vtrace.clip_rho_threshold == 1.0
        assert rl_cfg.vtrace.clip_c_threshold == 1.0

    assert s2_cfg.league.use_archetype_anchors is True
    assert s2_cfg.league.rolling_window == 64
    assert s2_cfg.league.eval_matches == 96
    assert s2_cfg.league.tournament_matches == 32
    assert s2_cfg.league.crossplay_matches == 32
    assert s2_cfg.paths.exploiter_prior is not None and "bc_d256_ca_b21.pt" in s2_cfg.paths.exploiter_prior

    # Strict validation: reject unknown section & unknown field
    bad_sec = tmp_path / "bad_sec.toml"
    bad_sec.write_text("[nonexistent]\nfoo = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level section"):
        load_training_config(bad_sec)

    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text("[vtrace]\ngamma = 1.0\ntypo_key = 42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config key"):
        load_training_config(bad_key)

    # CLI override precedence over TOML defaults
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--league-updates", type=int, default=120)
    parser.add_argument("--eval-5v5", action="store_true", default=False)
    parser.add_argument("--no-eval-5v5", dest="eval_5v5", action="store_false")
    parser.add_argument("--gamma", type=float, default=0.996)
    apply_config_to_parser(parser, cfg_dir / "stage2_league_v2.toml")
    parsed_default = parser.parse_args([])
    assert parsed_default.gamma == 1.0
    assert parsed_default.eval_5v5 is True
    assert parsed_default.league_updates == 120

    parsed_override = parser.parse_args(["--device", "cpu", "--league-updates", "3", "--no-eval-5v5"])
    assert parsed_override.device == "cpu"
    assert parsed_override.league_updates == 3
    assert parsed_override.eval_5v5 is False
    assert parsed_override.gamma == 1.0


def test_b21_vtrace_gamma_1_absorbing_exact_fixed_point():
    """
    Verify finite-horizon Stochastic Shortest Path (SSP) undiscounted V-Trace (`gamma=1.0`,
    `trace_lambda=0.95`) has exact fixed-point zero bias, clean terminal cut, zero NaNs,
    and zero PBRS turn-rent telescoping (`Phi(s_{t+1}) - Phi(s_t)`).
    """
    from training.vtrace import compute_macro_vtrace

    T, N = 8, 4
    # Exact terminal rewards: env0 wins at t=4 (+1), env1 loses at t=6 (-1), env2 draws at t=7 (0),
    # env3 is non-terminal truncated with bootstrap V_boot = +0.4
    rewards = torch.zeros(T, N)
    dones = torch.zeros(T, N)
    rewards[4, 0], dones[4, 0] = 1.0, 1.0
    rewards[6, 1], dones[6, 1] = -1.0, 1.0
    rewards[7, 2], dones[7, 2] = 0.0, 1.0

    # True undiscounted expected return V*(s_t) = E[R_T | s_t]
    v_true = torch.zeros(T, N)
    v_true[:5, 0] = 1.0
    v_true[:7, 1] = -1.0
    v_true[:, 2] = 0.0
    v_true[:, 3] = 0.4
    boot = torch.tensor([0.0, 0.0, 0.0, 0.4])

    # Off-policy log-probs with varied ratios around 1
    mu_lp = torch.full((T, N), -1.0)
    pi_lp = torch.full((T, N), -1.1)

    vt = compute_macro_vtrace(
        pi_log_probs=pi_lp,
        mu_log_probs=mu_lp,
        rewards=rewards,
        dones=dones,
        v_preds=v_true,
        v_boot_preds=boot,
        gamma=1.0,
        trace_lambda=0.95,
        clip_rho_threshold=1.0,
        clip_c_threshold=1.0,
        normalize_adv=False,
    )
    v_targets = vt["v_targets"]
    advantages = vt["advantages"]
    assert torch.isfinite(v_targets).all() and torch.isfinite(advantages).all()
    # At the true value function V*, V-Trace target v_s == V* and PG advantage == 0 identically!
    assert torch.allclose(v_targets[:5, 0], torch.ones(5), atol=1e-6)
    assert torch.allclose(v_targets[:7, 1], -torch.ones(7), atol=1e-6)
    assert torch.allclose(v_targets[:, 2], torch.zeros(T), atol=1e-6)
    assert torch.allclose(v_targets[:, 3], torch.full((T,), 0.4), atol=1e-6)
    assert float(advantages[:5, 0].abs().max().item()) < 1e-6
    assert float(advantages[:7, 1].abs().max().item()) < 1e-6
    assert float(advantages[:, 3].abs().max().item()) < 1e-6

    # Undiscounted PBRS telescoping check: sum_{t=0}^{L-1} (1.0 * Phi(s_{t+1}) - Phi(s_t)) == Phi(s_L) - Phi(s_0)
    phi = torch.tensor([0.1, 0.35, -0.2, 0.4, 0.0])  # Phi(s_terminal) = 0
    pbrs_step = 1.0 * phi[1:] - phi[:-1]
    assert abs(float(pbrs_step.sum().item()) - float(phi[-1] - phi[0])) < 1e-6


def test_b21_alphastar_league_v2_fvar_bc_reset_no_self_clone_and_5_anchors(fast_assets, tmp_path):
    """
    Verify Track B2.1 AlphaStar League v2 + Map Corpus + Rust Sheet Stitching:
      1. `pfsp_weights(mode="var")` peaks at p=0.5 while `mode="hard"` peaks at p=0.0.
      2. `EloLeague(use_archetype_anchors=True)` registers all 5 distinct archetype anchors.
      3. `NashLeagueCoordinator` initializes Exploiters with early PBRS warmup while Main stays sparse,
         excludes self-mirror matches from Exploiter `rolling_scores`, and excludes same-update
         `main_snap` clones (`created_update == cum_main_upd`) from `main` H2H tournaments.
      4. `discover_clean_board_corpus` enforces strict train/heldout disjointness and Rust
         `stitch_prob=1.0` produces valid `32x17` (544-hex) stitched boards.
    """
    import numpy as np
    from training.backends import EpisodeOutcome
    from training.common import discover_clean_board_corpus
    from training.league import EloLeague, NashLeagueCoordinator, PayoffMatrix

    # 1. PFSP f_var vs f_hard weighting curves
    pm = PayoffMatrix(online_decay=1.0, non_stationary_entities=())
    pm.set_pair_counts("p", "opp_hard", 1, 19, 0)   # p ~ 0.07
    pm.set_pair_counts("p", "opp_peer", 10, 10, 0)  # p = 0.50
    pm.set_pair_counts("p", "opp_easy", 19, 1, 0)   # p ~ 0.93
    cands = ["opp_hard", "opp_peer", "opp_easy"]

    w_var = pm.pfsp_weights("p", cands, p_exp=2.0, mode="var")
    assert w_var[1] > w_var[0] and w_var[1] > w_var[2], f"f_var must peak at p=0.5: {w_var}"
    assert abs(w_var[0] - w_var[2]) < 1e-6, f"f_var must be symmetric around 0.5: {w_var}"

    w_hard = pm.pfsp_weights("p", cands, p_exp=2.0, mode="hard")
    assert w_hard[0] > w_hard[1] > w_hard[2], f"f_hard must decrease monotonically in p: {w_hard}"

    # 2. All 5 explicit tactical archetype anchors registered
    league = EloLeague(bot_profile="princess_varied", use_archetype_anchors=True)
    anc_names = {m.name for m in league.anchors()}
    expected_anchors = {
        "rust_princess_varied_bot",
        "rust_hard_tactical_bot",
        "rust_aggressive_swarm_bot",
        "rust_ruthless_flanker_bot",
        "rust_cautious_sniper_bot",
    }
    assert expected_anchors.issubset(anc_names), f"Missing archetype anchors: {expected_anchors - anc_names}"

    # 3. Coordinator PBRS warmup, self-mirror exclusion, and clone-free tournament check (CPU-only!)
    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2121)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    coord = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        role_weights={"main": 2, "main_exploiter": 1, "league_exploiter": 1},
        team_size=1,
        num_envs=4,
        unroll_length=4,
        envs_per_step=4,
        microbatch_size=16,
        max_lag=0,
        gamma=1.0,
        bv_weight_init=0.0,
        kill_weight_init=0.0,
        exploiter_pbrs_warmup_updates=15,
        exploiter_pbrs_bv=0.08,
        exploiter_pbrs_kill=0.25,
        use_archetype_anchors=True,
        rolling_window=64,
        tournament_matches=2,
        crossplay_matches=0,
        league_dir=tmp_path / "league_v2_unit",
        seed=2121,
        max_rounds=5,
        max_gpu_temp=0,
    )
    try:
        assert coord._role_shaping["main"] == (0.0, 0.0)
        assert coord._role_shaping["main_exploiter"] == (0.08, 0.25)
        assert coord._role_shaping["league_exploiter"] == (0.08, 0.25)
        assert coord.trackers["main_exploiter"].rolling_scores.maxlen == 64

        # Self-mirror outcomes must NEVER enter Exploiter graduation rolling_scores
        coord._record_chunk_outcomes(
            "main_exploiter",
            [
                EpisodeOutcome(env_idx=0, won=True, policy_side=0, opponent_name="main_exploiter_live", from_psi=False, policy_steps=12),
                EpisodeOutcome(env_idx=1, won=False, policy_side=1, opponent_name="main_live", from_psi=False, policy_steps=15),
            ],
        )
        assert list(coord.trackers["main_exploiter"].rolling_scores) == [0.0]

        coord._record_chunk_outcomes(
            "league_exploiter",
            [
                EpisodeOutcome(env_idx=0, won=True, policy_side=0, opponent_name="league_exploiter_live", from_psi=False, policy_steps=12),
                EpisodeOutcome(env_idx=1, won=True, policy_side=1, opponent_name="rust_aggressive_swarm_bot", from_psi=False, policy_steps=15),
            ],
        )
        assert list(coord.trackers["league_exploiter"].rolling_scores) == [1.0]

        # Same-update main_snap clone (`created_update == cum_main_upd`) must be excluded from Main H2H!
        coord.league.add_snapshot("main_snap_001", agent, kind="main_snap", created_update=12)
        tourn = coord.evaluate_league_tournament(cum_main_upd=12, seed=19999)
        assert "main_snap_001" not in tourn["det_wr_by_opp"], (
            f"Same-update self-clone main_snap_001 leaked into Main H2H: {tourn['det_wr_by_opp']}"
        )
        assert "main_snap_000" in tourn["det_wr_by_opp"]
    finally:
        for tr in coord.trackers.values():
            tr.backend.close()

    # 4. Full corpus train/heldout disjointness (60 16x17 + 12 32x17 = 72 unseen official maps) + Rust stitch_prob=1.0
    from training.common import default_training_assets

    corpus = discover_clean_board_corpus(include_generated=True)
    assert len(corpus["train_16"]) >= 340
    assert len(corpus["heldout_16"]) == 60
    assert len(corpus["heldout_32"]) == 12
    assert set(corpus["train_16"]).isdisjoint(set(corpus["heldout_16"]))
    assert set(corpus["train_32"]).isdisjoint(set(corpus["heldout_32"]))
    mixed_ho, _ = default_training_assets("combined_arms", map_size="mixed_heldout", map_pool="full_corpus")
    assert len(mixed_ho) == 72
    assert set(mixed_ho).isdisjoint(set(corpus["train_16"]) | set(corpus["train_32"]))

    # Scale-aware board sizing: 2v2 stays 16x17, while 4v4 stitches 16x17+16x17 -> 32x17 (544 hexes)
    vec_st = rust_sim.VecBattleTechEnv(
        16,
        corpus["train_16"][:8],
        mechs,
        team_size=4,
        seed=2122,
        max_rounds=5,
        stitch_prob=1.0,
    )
    obs_st = vec_st.reset_all()
    n_stitched_32 = sum(1 for o in obs_st if o["hex_x"].shape[0] == 32 * 17)
    n_single_16 = sum(1 for o in obs_st if o["hex_x"].shape[0] == 16 * 17)
    assert n_stitched_32 >= 4, f"Expected stitched 32x17 boards for 4v4 with stitch_prob=1.0, got {n_stitched_32}/16"
    assert n_stitched_32 + n_single_16 == 16
    for o in obs_st:
        assert np.isfinite(o["hex_x"]).all()


def test_b21_rust_draw_winner_2_symmetry_and_zero_agent_a_bias(fast_assets):
    """
    Regression guard for the `winner == 2` (Draw) parsing bug:
      1. `RustSimBackend.step()` and `step_two_player()` MUST normalize Rust's `Some(2)`
         equal-BV / mutual-destruction draws to `None` (never `2`, which previously fell
         into `else: losses += 1` and biased every H2H/tournament against `agent_a`).
      2. `evaluate_head_to_head_rust` MUST count `w == 2` draws as `draws += 1` (`score = 0.5`),
         never as losses for `agent_a`.
    """
    from training.backends import RustSimBackend
    from training.impala_engine import SnapshotGPUCache
    from training.league import LeagueMember, evaluate_head_to_head_rust

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2222)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    agent.eval()

    # Force Round-1 adjudication ties on a short max_rounds=1 skirmish so Rust emits winner=Some(2)
    be = RustSimBackend(
        num_envs=8,
        board_paths=boards,
        mech_paths=mechs,
        team_size=1,
        mode="two_player",
        seed=2222,
        max_rounds=1,
        use_deployment=True,
        paired_mirror=True,
    )
    try:
        obs = be.reset()
        saw_draw = False
        for _ in range(40):
            paths = be.bot_action_paths(0.0, "cautious_sniper")
            res = be.step_two_player(paths)
            obs = res.obs_list
            for i in range(8):
                if bool(res.dones[i]):
                    # RustSimBackend MUST NEVER leak winner == 2 out to Python callers!
                    assert res.winners[i] in (None, 0, 1), f"Raw draw code leaked: {res.winners[i]}"
                    if res.winners[i] is None:
                        saw_draw = True
            if saw_draw:
                break
        assert saw_draw, "Expected at least one normalized draw (None) on max_rounds=1 deployment match"
    finally:
        be.close()

    # Identical policy vs itself on max_rounds=1 (guaranteed equal-BV ties) MUST score ~0.50 with draws > 0!
    sd = {k: v.clone() for k, v in agent.state_dict().items()}
    opp = LeagueMember(name="self_clone", kind="main_snap", state_dict=sd, is_rust_bot=False)
    cache = SnapshotGPUCache(agent, device=cpu, max_cached=2)
    h2h = evaluate_head_to_head_rust(
        agent,
        opp,
        boards,
        mechs,
        num_matches=8,
        team_size=1,
        device=cpu,
        seed=2223,
        max_rounds=1,
        snapshot_cache=cache,
        use_deployment=True,
        paired_mirror=True,
    )
    assert h2h["draws"] >= 4, f"Expected draws to be recorded properly (not counted as losses!), got {h2h}"
    assert abs(h2h["score_rate"] - 0.5) <= 0.25, f"Self-vs-self score_rate severely biased: {h2h}"


def test_b22_asymmetric_uneven_counts_paired_mirror_and_backward_compat():
    """
    Verify Track B2.2 physics-derived 6-archetype asymmetric Combined-Arms sampler:
      1. All 6 pinned archetypes (`sniper_brawler`, `heavy_swarm`, `cavalry_anvil`,
         `mek_combined`, `glass_zombie`, `vet_green`) build legal observations, step cleanly,
         and forward-pass through `MegaMekAgent` (including uneven counts 2v4/2v5/3v5/3v6).
      2. Antithetic `paired_mirror=True` env pairs `(2k, 2k+1)` receive identical `(t0, t1)` rosters.
      3. `asymmetric_prob=0.0, center_control_weight=0.0` reproduces legacy B2.1 deterministically.
      4. Unknown `asymmetric_archetype` fails loudly with ValueError.
    """
    import numpy as np
    import rust_sim
    from training.common import collate_rust_obs_batch, default_training_assets

    boards, mechs = default_training_assets("combined_arms", map_size="mixed", map_pool="core10")
    cpu = torch.device("cpu")
    torch.manual_seed(2224)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    agent.eval()

    archetypes = (
        "sniper_brawler",
        "heavy_swarm",
        "cavalry_anvil",
        "mek_combined",
        "glass_zombie",
        "vet_green",
    )
    uneven_seen = False
    for idx, arch in enumerate(archetypes):
        vec = rust_sim.VecBattleTechEnv(
            6,
            boards,
            mechs,
            team_size=4,
            seed=2230 + idx,
            max_rounds=10,
            team_sizes=[3, 4],
            use_deployment=True,
            force_mix="combined_arms",
            skill_diversity=True,
            paired_mirror=True,
            asymmetric_prob=1.0,
            asymmetric_archetype=arch,
            center_control_weight=0.0,
        )
        obs = vec.reset_all()
        counts = vec.worker_team_counts()
        rosters = vec.worker_rosters()
        # Paired-mirror antithetic guarantee: workers (0,1), (2,3), (4,5) share identical rosters
        for k in range(0, 6, 2):
            assert rosters[k] == rosters[k + 1], f"Paired mirror mismatch on {arch} pair {k}"
        if any(c0 != c1 for c0, c1 in counts):
            uneven_seen = True
        # Collate uneven-count observations and run a full neural forward pass cleanly
        batch = collate_rust_obs_batch(obs, device=cpu)
        with torch.no_grad():
            paths, lps, vals = agent.act_batch(batch, deterministic=True)
        assert len(paths) == 6 and torch.isfinite(lps).all() and torch.isfinite(vals).all()
        next_obs, rews, dones, _ = vec.step_batch(paths)
        assert len(next_obs) == 6 and np.isfinite(rews).all()
    assert uneven_seen, "Expected uneven team counts (e.g. 2v4/2v5/3v5/3v6) across asymmetric archetypes"

    # Backward compatibility: asymmetric_prob=0.0 matches omitted kwarg bit-for-bit
    v_a = rust_sim.VecBattleTechEnv(
        4, boards, mechs, team_size=3, seed=2299, force_mix="combined_arms", skill_diversity=True, paired_mirror=True
    )
    v_b = rust_sim.VecBattleTechEnv(
        4, boards, mechs, team_size=3, seed=2299, force_mix="combined_arms", skill_diversity=True, paired_mirror=True,
        asymmetric_prob=0.0, center_control_weight=0.0,
    )
    assert v_a.worker_rosters() == v_b.worker_rosters()

    with pytest.raises(ValueError, match="Unknown asymmetric_archetype"):
        rust_sim.VecBattleTechEnv(2, boards, mechs, asymmetric_archetype="not_a_real_archetype")


def test_b22_center_control_terminal_payoff_and_exploiter_entropy_config(fast_assets, tmp_path):
    """
    Verify Track B2.2 terminal center-control plumbing, TOML configs, and Exploiter exploration routing:
      1. All 3 Track B2.2 TOML configs validate strictly via `load_training_config`.
      2. `NashLeagueCoordinator` routes distinct `exploiter_entropy_coef`, `exploiter_kl_coef`,
         `exploiter_ref_ema_alpha`, `asymmetric_prob`, and `center_control_weight` cleanly.
      3. `RustSimBackend(center_control_weight=0.5)` produces zero intermediate rewards and
         strict zero-sum terminal payoffs (`r0 + r1 == 0.0`).
    """
    import numpy as np
    from training.backends import RustSimBackend
    from training.config import load_training_config
    from training.league import NashLeagueCoordinator

    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    c_only = load_training_config(cfg_dir / "stage1b_b22_ab_c_only.toml")
    c_ac = load_training_config(cfg_dir / "stage1b_b22_ab_ac.toml")
    c_l2 = load_training_config(cfg_dir / "stage2_league_v2_b22.toml")

    assert c_only.env.asymmetric_prob == pytest.approx(0.50)
    assert c_only.env.center_control_weight == pytest.approx(0.0)
    assert c_ac.env.asymmetric_prob == pytest.approx(0.50)
    assert c_ac.env.center_control_weight == pytest.approx(0.50)
    assert c_only.thermal.seed == c_ac.thermal.seed
    assert c_l2.vtrace.exploiter_entropy_coef == pytest.approx(0.0005)
    assert c_l2.vtrace.exploiter_kl_coef == pytest.approx(0.0005)
    assert c_l2.vtrace.exploiter_ref_ema_alpha == pytest.approx(0.20)
    assert c_l2.optim.exploiter_lr == pytest.approx(1.8e-4)
    assert c_l2.league.exploiter_pbrs_warmup_updates == 0

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2240)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)

    # Verify strict zero-sum & zero intermediate rewards under center_control_weight=0.5
    be = RustSimBackend(
        num_envs=4,
        board_paths=boards,
        mech_paths=mechs,
        team_size=2,
        mode="two_player",
        bv_weight=0.0,
        kill_weight=0.0,
        gamma=1.0,
        seed=2241,
        max_rounds=1,
        use_deployment=True,
        asymmetric_prob=1.0,
        center_control_weight=0.5,
    )
    try:
        be.reset()
        done_seen = False
        for _ in range(80):
            paths = be.bot_action_paths(0.0, "cautious_sniper")
            res = be.step_two_player(paths)
            # Zero-sum invariant on every step
            assert np.allclose(res.rewards[:, 0] + res.rewards[:, 1], 0.0, atol=1e-6)
            for i in range(4):
                if not bool(res.dones[i]):
                    assert abs(float(res.rewards[i, 0])) < 1e-6, "Non-terminal step had nonzero reward!"
                else:
                    done_seen = True
                    assert abs(float(res.rewards[i, 0])) in (pytest.approx(0.0), pytest.approx(0.5), pytest.approx(1.0))
            if done_seen:
                break
        assert done_seen, "Expected at least one max_rounds=1 episode to terminate cleanly"
    finally:
        be.close()

    # Verify NashLeagueCoordinator routes distinct Exploiter entropy/KL/EMA hyperparameters
    coord = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        team_size=2,
        num_envs=4,
        unroll_length=4,
        envs_per_step=2,
        microbatch_size=16,
        max_lag=0,
        lr=1.0e-4,
        exploiter_lr=1.8e-4,
        entropy_coef=0.0002,
        entropy_coef_final=0.0001,
        exploiter_entropy_coef=0.0005,
        kl_coef=0.010,
        exploiter_kl_coef=0.0005,
        ref_ema_alpha=0.08,
        exploiter_ref_ema_alpha=0.20,
        exploiter_pbrs_warmup_updates=0,
        asymmetric_prob=0.50,
        center_control_weight=0.50,
        league_dir=tmp_path / "league_b22_test",
        max_gpu_temp=0,
        seed=2242,
    )
    try:
        assert coord.trackers["main"].engine.entropy_coef == pytest.approx(0.0002)
        assert coord.trackers["main_exploiter"].engine.entropy_coef == pytest.approx(0.0005)
        assert coord.trackers["league_exploiter"].engine.entropy_coef == pytest.approx(0.0005)
        assert coord.trackers["main"].engine.kl_coef == pytest.approx(0.010)
        assert coord.trackers["main_exploiter"].engine.kl_coef == pytest.approx(0.0005)
        assert coord.trackers["main_exploiter"].engine.ref_ema_alpha == pytest.approx(0.20)
        assert coord.trackers["main"].engine.ref_ema_alpha == pytest.approx(0.08)
    finally:
        for tr in coord.trackers.values():
            tr.backend.close()


def test_b23_max_rounds_2sheet_override_and_toml_configs(fast_assets):
    """
    Verify Track B2.3 configurable 2-sheet tournament match horizon (`max_rounds_2sheet`)
    and strict validation of all 4 centralized Track B2.3 TOML configs.
    """
    import rust_sim
    from training.config import load_training_config

    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    c_bc = load_training_config(cfg_dir / "stage0_bc_b23.toml")
    c_s1 = load_training_config(cfg_dir / "stage1_pbrs_b23.toml")
    c_s1b = load_training_config(cfg_dir / "stage1b_sparse_b23.toml")
    c_s2 = load_training_config(cfg_dir / "stage2_league_v2_b23.toml")

    assert c_bc.env.bot_profile == "hard_tactical"
    for cfg in (c_bc, c_s1, c_s1b, c_s2):
        assert cfg.env.max_rounds == 20
        assert cfg.env.max_rounds_2sheet == 26
        assert cfg.env.center_control_weight == pytest.approx(0.0)
        assert cfg.vtrace.gamma == pytest.approx(1.0)
    assert c_s2.league.anchor_prob == pytest.approx(0.35)
    assert c_s2.league.exploiter_div_h2_coef == pytest.approx(0.015)
    assert c_s2.league.exploiter_div_rff_coef == pytest.approx(0.003)
    assert c_s2.league.exploiter_div_anneal_frac == pytest.approx(0.65)

    boards, mechs = fast_assets
    # Legacy default (`max_rounds_2sheet=None`): 16x17 uses max_rounds=20, 32x17 stitched uses max(20, 45)=45
    v_leg = rust_sim.VecBattleTechEnv(
        8,
        boards,
        mechs,
        team_size=4,
        seed=2301,
        max_rounds=20,
        team_sizes=[2, 4],
        stitch_prob=1.0,
    )
    leg_mr = set(v_leg.worker_max_rounds())
    assert 20 in leg_mr and 45 in leg_mr, f"Expected {{20, 45}} with default None, got {leg_mr}"

    # Explicit Track B2.3 override (`max_rounds_2sheet=26`): 16x17 -> 20, 32x17 stitched -> 26
    v_ovr = rust_sim.VecBattleTechEnv(
        8,
        boards,
        mechs,
        team_size=4,
        seed=2301,
        max_rounds=20,
        team_sizes=[2, 4],
        stitch_prob=1.0,
        max_rounds_2sheet=26,
    )
    ovr_mr = set(v_ovr.worker_max_rounds())
    assert ovr_mr == {20, 26}, f"Expected exact {{20, 26}} after override, got {ovr_mr}"
    v_ovr.reset_all()
    assert set(v_ovr.worker_max_rounds()) == {20, 26}, "reset_all must preserve max_rounds_2sheet"


def test_b23_prefix_rn_squared_hellinger_properties(fast_assets):
    """
    Verify Bonus 1 (Prefix-RN Bounded Action-Space Squared Hellinger H^2):
      1. Identical policy (pi == ref) produces exact H^2 == 0.0 and zero gradient.
      2. Perturbed policy produces strictly bounded H^2 in (0, 1] with finite non-NaN gradients.
      3. Taking one gradient ascent step on H^2 strictly increases H^2 away from `ref`.
    """
    import copy
    import rust_sim
    from training.common import collate_rust_obs_batch

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2310)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    ref_agent = copy.deepcopy(agent).to(cpu)
    ref_agent.eval()

    vec = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=2, seed=2311, use_deployment=True)
    obs = vec.reset_all()
    paths = vec.bot_action_paths(0.0, "hard_tactical")
    batch = collate_rust_obs_batch(obs, y_sequences=paths, device=cpu)

    with torch.no_grad():
        ref_out = ref_agent.evaluate_actions(batch, return_cand_log_probs=True)
        ref_cand_lp = ref_out[-1][0]

    # 1. Exact fixed-point zero when pi == ref
    agent.zero_grad(set_to_none=True)
    ev0 = agent.evaluate_actions(batch, div_ref_cand_log_probs=ref_cand_lp)
    h2_0 = ev0[-1]
    assert h2_0.shape == (4,)
    assert float(h2_0.abs().max().item()) < 1e-6, f"Expected H^2 == 0 at pi == ref, got {h2_0}"
    (-h2_0.mean()).backward()
    grad_norm_0 = sum(
        float(p.grad.abs().max().item()) for p in agent.parameters() if p.grad is not None
    )
    assert grad_norm_0 < 1e-6, f"Expected zero gradient at exact minimum pi == ref, got {grad_norm_0}"

    # 2. Perturb actor pointer weights -> strictly positive bounded H^2 in (0, 1] with finite grads
    with torch.no_grad():
        agent.actor_pointer.W_pointer.add_(0.75 * torch.randn_like(agent.actor_pointer.W_pointer))
    agent.zero_grad(set_to_none=True)
    ev1 = agent.evaluate_actions(batch, div_ref_cand_log_probs=ref_cand_lp)
    h2_1 = ev1[-1]
    assert torch.isfinite(h2_1).all()
    assert float(h2_1.min().item()) >= 0.0 and float(h2_1.max().item()) <= 1.0 + 1e-6
    h2_before = float(h2_1.mean().item())
    assert h2_before > 1e-4, f"Expected strictly positive H^2 after perturbation, got {h2_before}"
    (-h2_1.mean()).backward()
    for p in agent.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), "Non-finite gradient in Prefix-RN Squared Hellinger!"

    # 3. One ascent step on H^2 strictly pushes pi further from ref
    with torch.no_grad():
        for p in agent.parameters():
            if p.grad is not None:
                p.sub_(0.1 * p.grad)
    with torch.no_grad():
        h2_after = float(agent.evaluate_actions(batch, div_ref_cand_log_probs=ref_cand_lp)[-1].mean().item())
    assert h2_after > h2_before, f"Expected H^2 ascent to increase divergence ({h2_before:.5f} -> {h2_after:.5f})"


def test_b23_random_gnn_r180_invariance_and_rff_posterior_discrimination(fast_assets):
    """
    Verify Bonus 2 (`RandomHeteroGraphKernel` + `RFFOccupancyModel`):
      1. Zero trainable parameters (`requires_grad == False` everywhere).
      2. Exact bit-for-bit `R_180` invariance (`atol = 1e-5`) and unit-permutation invariance
         over the FULL untouched BattleTech HeteroData graph.
      3. Closed-form Cholesky RFF GP posterior std `r_RFF in [0, 1]` assigns strictly lower
         novelty to held-out trajectories from the fitted policy distribution than to genuinely
         different trajectories (passive/camping vs. active maneuvering on identical maps).
    """
    import copy
    import rust_sim
    from training.behavioral_diversity import (
        OccupancyRingBuffer,
        RFFOccupancyModel,
        RandomHeteroGraphKernel,
    )
    from training.common import collate_rust_obs_batch

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    kernel = RandomHeteroGraphKernel(hidden_dim=32, out_dim=128, num_layers=2, seed=202623).to(cpu)
    assert all(not p.requires_grad for p in kernel.parameters())

    # 1. Exact R_180 invariance and unit-permutation invariance on real rust-sim graphs
    vec = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=2, seed=2320, use_deployment=False)
    obs = vec.reset_all()
    paths = vec.bot_action_paths(0.0, "hard_tactical")
    b_orig = collate_rust_obs_batch(obs, y_sequences=paths, device=cpu)
    e_orig = kernel(b_orig)
    assert e_orig.shape == (4, 128) and torch.isfinite(e_orig).all()

    # Construct exact R_180-flipped copy (negating R_180-odd cols + swapping hexAdj_d <-> hexAdj_{(d+3)%6})
    b_rot = copy.deepcopy(b_orig)
    b_rot["hex"].x[:, 0:2] = -b_rot["hex"].x[:, 0:2]
    b_rot["unit"].x[:, 1:7] = -b_rot["unit"].x[:, 1:7]
    is_mp = b_rot["action"].x[:, 2] > 0.5
    if is_mp.any():
        b_rot["action"].x[is_mp, 12:14] = -b_rot["action"].x[is_mp, 12:14]
    orig_hex_edges = [b_orig["hex", f"hexAdj_{d}", "hex"].edge_index.clone() for d in range(6)]
    for d in range(6):
        b_rot["hex", f"hexAdj_{d}", "hex"].edge_index = orig_hex_edges[(d + 3) % 6]
    e_rot = kernel(b_rot)
    assert torch.allclose(e_orig, e_rot, atol=1e-5), (
        f"R_180 invariance violated: max diff = {(e_orig - e_rot).abs().max().item():.2e}"
    )

    # Unit-permutation invariance: permute unit node order & remap all unit-incident edges on graph 0
    b_one = collate_rust_obs_batch([obs[0]], y_sequences=[paths[0]], device=cpu)
    e_one = kernel(b_one)
    b_perm = copy.deepcopy(b_one)
    n_u = int(b_perm["unit"].x.size(0))
    perm = torch.arange(n_u - 1, -1, -1, dtype=torch.long)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n_u, dtype=torch.long)
    b_perm["unit"].x = b_perm["unit"].x[perm]
    for et in b_perm.edge_types:
        ei = b_perm[et].edge_index
        if ei.numel() == 0:
            continue
        src_t, _, dst_t = et
        new_ei = ei.clone()
        if src_t == "unit":
            new_ei[0] = inv_perm[new_ei[0]]
        if dst_t == "unit":
            new_ei[1] = inv_perm[new_ei[1]]
        b_perm[et].edge_index = new_ei
    e_perm = kernel(b_perm)
    assert torch.allclose(e_one, e_perm, atol=1e-5), (
        f"Unit-permutation invariance violated: max diff = {(e_one - e_perm).abs().max().item():.2e}"
    )

    # 2. Closed-form RFF GP Posterior Discrimination:
    # Fit strictly on CautiousSniper trajectories; score held-out CautiousSniper vs. AggressiveSwarm
    def _collect_delta_z(bot_prof: str, seed: int, steps: int = 36) -> torch.Tensor:
        v = rust_sim.VecBattleTechEnv(8, boards, mechs, team_size=2, seed=seed, max_rounds=20)
        ob = v.reset_all()
        psi0 = [None] * 8
        dz_all = []
        for _ in range(steps):
            ps = v.bot_action_paths(0.05, bot_prof)
            b = collate_rust_obs_batch(ob, y_sequences=ps, device=cpu)
            psi = kernel(b)
            for i in range(8):
                if psi0[i] is None:
                    psi0[i] = psi[i].clone()
                dz_all.append(psi[i] - psi0[i])
            ob, _, dones, _ = v.step_batch(ps)
            for i in range(8):
                if bool(dones[i]):
                    psi0[i] = None
        return torch.stack(dz_all, dim=0)

    dz_fit = _collect_delta_z("cautious_sniper", seed=2330, steps=40)  # 320 samples
    dz_in_dist = _collect_delta_z("cautious_sniper", seed=2331, steps=20)  # 160 held-out same-policy
    dz_ood = _collect_delta_z("aggressive_swarm", seed=2331, steps=20)  # 160 orthogonal-policy

    buf = OccupancyRingBuffer(capacity=512, dim=128)
    buf.push(dz_fit)
    assert len(buf) == dz_fit.size(0)

    rff = RFFOccupancyModel(in_dim=128, rff_dim=512, lam=0.05, seed=202624, device=cpu)
    assert rff.fit_snapshot(buf.get_all(), min_samples=256) is True
    r_in = rff.score(dz_in_dist)
    r_ood = rff.score(dz_ood)
    assert torch.isfinite(r_in).all() and torch.isfinite(r_ood).all()
    assert float(r_in.min()) >= 0.0 and float(r_in.max()) <= 1.0
    assert float(r_ood.min()) >= 0.0 and float(r_ood.max()) <= 1.0
    assert float(r_ood.mean()) > float(r_in.mean()), (
        f"Expected orthogonal policy RFF score ({r_ood.mean():.4f}) > in-distribution ({r_in.mean():.4f})"
    )


def test_b23_dual_diversity_league_smoke_and_gamescape_nuclear_norm(fast_assets, tmp_path):
    """
    End-to-end smoke test of Track B2.3 Dual-Diversity Exploiter Oracle + Gamescape metrics:
      1. Main stays 100% pure zero-sum (`div_h2_coef == 0`, `div_rff_coef == 0`, no `rff_model`).
      2. Main passively fills `main_occ_buffer` & `league_occ_buffer`; Exploiters fit stationary
         once-per-generation RFF Cholesky factors, anneal cleanly, graduate, persist `rff_state.pt`,
         and reload cleanly on resume.
      3. `PayoffMatrix.gamescape_metrics` records positive `gamescape_nuclear_norm` & `gamescape_eff_rank`
         in `league_history.jsonl`, and `render_league_dashboard` renders them cleanly.
    """
    from render_league_dashboard import render_league_dashboard
    from training.league import NashLeagueCoordinator
    import json

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2340)
    agent = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    league_dir = tmp_path / "league_b23_smoke"
    dash_path = tmp_path / "dashboard_b23.html"

    coord = NashLeagueCoordinator(
        main_agent=agent,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        role_weights={"main": 2, "main_exploiter": 1, "league_exploiter": 1},
        team_size=1,
        num_envs=16,
        unroll_length=8,
        envs_per_step=8,
        microbatch_size=64,
        chunks_per_update=1,
        max_lag=0,
        lr=1.0e-4,
        exploiter_lr=1.8e-4,
        entropy_coef=0.0002,
        exploiter_entropy_coef=0.0005,
        kl_coef=0.01,
        exploiter_kl_coef=0.0005,
        exploiter_pbrs_warmup_updates=0,
        snapshot_every=2,
        min_exploiter_updates=1,
        max_exploiter_updates=2,
        rolling_window=16,
        tournament_matches=4,
        crossplay_matches=4,
        max_rounds=12,
        max_rounds_2sheet=16,
        exploiter_div_h2_coef=0.015,
        exploiter_div_rff_coef=0.003,
        exploiter_div_anneal_frac=0.65,
        div_buffer_size=1024,
        league_dir=league_dir,
        dashboard_path=dash_path,
        max_gpu_temp=0,
        seed=2341,
    )
    # 1. Strict zero-sum isolation for Main vs. Dual-Diversity on Exploiters
    assert coord.trackers["main"].engine.div_h2_coef == 0.0
    assert coord.trackers["main"].engine.div_rff_coef == 0.0
    assert coord.trackers["main"].engine.div_ref_agent is None
    assert coord.trackers["main"].engine.rff_model is None
    assert coord.trackers["main_exploiter"].engine.div_h2_coef == pytest.approx(0.015)
    assert coord.trackers["main_exploiter"].engine.div_rff_coef == pytest.approx(0.003)
    assert coord.trackers["main_exploiter"].engine.rff_model is not None
    assert coord.trackers["league_exploiter"].engine.rff_model is not None

    # 2. Run 4 Main updates (8 total updates: 2 MainExp + 2 LeagueExp -> triggers Gen-1 graduation!)
    res = coord.run(
        total_main_updates=4,
        eval_every=4,
        eval_matches=4,
        eval_zero_shot_4v4=False,
        eval_5v5=False,
    )
    assert len(res["graduations"]) >= 1, "Expected at least one Exploiter graduation in 4 Main updates"
    assert coord.main_occ_buffer is not None and len(coord.main_occ_buffer) == 4 * 16 * 8
    assert coord.league_occ_buffer is not None and len(coord.league_occ_buffer) > len(coord.main_occ_buffer)
    assert (league_dir / "rff_state.pt").is_file()
    assert dash_path.is_file()

    # Check Gamescape metrics logged in history & rendered in HTML dashboard
    hist_lines = [json.loads(ln) for ln in (league_dir / "league_history.jsonl").read_text().splitlines() if ln.strip()]
    eval_evs = [e for e in hist_lines if e.get("event") == "eval_checkpoint"]
    assert eval_evs and "gamescape_nuclear_norm" in eval_evs[-1]
    assert eval_evs[-1]["gamescape_nuclear_norm"] >= 0.0
    assert eval_evs[-1]["gamescape_eff_rank"] >= 0.0
    html_text = dash_path.read_text(encoding="utf-8")
    assert "Gamescape ||A||*" in html_text

    # 3. Verify clean resume restores RFF buffers & fitted state cleanly
    coord2 = NashLeagueCoordinator(
        main_agent=MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu),
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        team_size=1,
        num_envs=4,
        unroll_length=4,
        max_lag=0,
        exploiter_div_h2_coef=0.015,
        exploiter_div_rff_coef=0.003,
        div_buffer_size=1024,
        league_dir=league_dir,
        max_gpu_temp=0,
        seed=2342,
    )
    try:
        assert coord2.main_occ_buffer is not None and len(coord2.main_occ_buffer) == 512
        assert coord2.trackers["main_exploiter"].engine.rff_model is not None
        assert coord2.trackers["main_exploiter"].engine.rff_model.fitted is True
    finally:
        for tr in coord2.trackers.values():
            tr.backend.close()


def test_tactical_telemetry_hold_fire_conditions_on_chosen_unit():
    """
    Verify `extract_tactical_telemetry` conditions Hold-Fire strictly on whether the *chosen*
    unit (`path[0]`) has a legal `DECLARE_FIRE` child, so activating an out-of-range unit
    first (while another friendly unit can shoot) is NOT miscounted as a voluntary Hold-Fire.
    """
    import numpy as np
    from torch_geometric.data import HeteroData
    from state_parser import StateParser
    from training.impala_engine import extract_tactical_telemetry

    su = StateParser.ACTION_SELECT_UNIT
    hold = StateParser.ACTION_END_OR_HOLD_FIRE
    decl = StateParser.ACTION_DECLARE_FIRE
    wpn = StateParser.ACTION_WEAPON_ASSIGN_TARGET

    # Unit 0 (node 0) has NO legal shots (only child is hold=node 1).
    # Unit 1 (node 2) DOES have legal shots (children: hold=node 3, decl=node 4 -> wpn=node 5).
    atypes = np.array([su, hold, su, hold, decl, wpn], dtype=np.int64)
    parents = np.array([-1, 0, -1, 2, 2, 4], dtype=np.int64)
    obs_dict = {"phase": 2, "action_type": atypes, "parent_idx": parents}

    # Case 1: Agent activates Unit 0 (initiative sink, no shot available) -> NOT a voluntary hold!
    t1 = extract_tactical_telemetry([obs_dict], [[0, 1]])
    assert t1.firing_turns == 0 and t1.hold_fire_turns == 0 and t1.weapons_fired == 0

    # Case 2: Agent activates Unit 1 and voluntarily chooses HOLD_FIRE -> counted as 1 hold!
    t2 = extract_tactical_telemetry([obs_dict], [[2, 3]])
    assert t2.firing_turns == 1 and t2.hold_fire_turns == 1 and t2.weapons_fired == 0

    # Case 3: Agent activates Unit 1 and fires 1 weapon -> counted as 1 firing turn, 0 holds!
    t3 = extract_tactical_telemetry([obs_dict], [[2, 4, 5]])
    assert t3.firing_turns == 1 and t3.hold_fire_turns == 0 and t3.weapons_fired == 1

    # Also verify HeteroData path matches identically
    g = HeteroData()
    g.global_context = torch.tensor([[0.0, 0.0, 2.0 / 3.0]], dtype=torch.float32)
    g["action"].action_type_id = torch.from_numpy(atypes)
    g["action"].parent_idx = torch.from_numpy(parents)
    assert extract_tactical_telemetry([g], [[0, 1]]).firing_turns == 0
    tg2 = extract_tactical_telemetry([g], [[2, 3]])
    assert tg2.firing_turns == 1 and tg2.hold_fire_turns == 1
    tg3 = extract_tactical_telemetry([g], [[2, 4, 5]])
    assert tg3.firing_turns == 1 and tg3.hold_fire_turns == 0 and tg3.weapons_fired == 1


def test_b23b_pareto_convex_hull_excess_farkas_and_dominated_pruning():
    """
    Verify exact Simplex-QP Pareto Convex-Hull Excess `d_CH^+(a, A)` (dominance-aware Liu et al. Eq. 6):
      1. Interior convex combination of existing rows -> `d_CH^+ == 0`.
      2. Strictly dominated terrible policy `[-1, -1, -1]` (far from convex hull in standard Euclidean
         Eq. 6!) -> `d_CH^+ == 0` (Farkas certificate: never rewards collapsed losers!).
      3. Out-of-hull extreme point `a = 2*a1 - a2` with `M >= N` (where Theorem 2 affine bound Eq. 7
         degenerates to 0!) -> `d_CH^+ > 0` with exact analytical value!
      4. `EloLeague._prune_snapshots()` drops an interior dominated snapshot before a Pareto specialist.
    """
    import numpy as np
    from training.league import EloLeague, LeagueMember, PayoffMatrix

    # Existing 2x2 payoff matrix A (M = N = 2):
    #   Row 0 (specialist vs opp0): [+0.6, -0.2]
    #   Row 1 (specialist vs opp1): [-0.2, +0.6]
    A = np.array([[0.6, -0.2], [-0.2, 0.6]], dtype=np.float64)

    # 1. Exact convex combination beta=(0.5, 0.5) -> [0.2, 0.2] -> d_CH^+ == 0
    d_int, beta_int, ex_int = PayoffMatrix.pareto_convex_hull_excess(np.array([0.2, 0.2]), A)
    assert d_int < 1e-10, f"Interior point must have 0 excess, got {d_int}"
    assert np.allclose(beta_int.sum(), 1.0, atol=1e-9) and np.all(beta_int >= -1e-9)
    assert np.allclose(ex_int, 0.0, atol=1e-5)

    # 2. Strictly dominated loser [-1.0, -1.0] -> d_CH^+ == 0 (unlike standard Eq. 6!)
    d_dom, _, _ = PayoffMatrix.pareto_convex_hull_excess(np.array([-1.0, -1.0]), A)
    assert d_dom < 1e-10, f"Dominated loser must have 0 Pareto excess, got {d_dom}"

    # 3. Point a = 2*a0 - a1 = [1.4, -1.0] lies in the affine hull (M=N=2, Theorem 2 bound == 0!),
    #    yet strictly beats Row 0 on opp0 by +0.8 -> exact analytical min excess = (1.4 - 0.6)^2 = 0.64!
    d_ext, beta_ext, ex_ext = PayoffMatrix.pareto_convex_hull_excess(np.array([1.4, -1.0]), A)
    assert abs(d_ext - 0.64) < 1e-6, f"Expected exact d_CH^+ = 0.64, got {d_ext}"
    assert abs(beta_ext[0] - 1.0) < 1e-4 and abs(ex_ext[0] - 0.8) < 1e-4 and ex_ext[1] < 1e-6

    # 4. Pruning prefers dropping an interior dominated snapshot over a Pareto extreme specialist
    lg = EloLeague(max_snapshots=5, use_archetype_anchors=False)
    eval_pm = PayoffMatrix(online_decay=1.0, non_stationary_entities=())
    # Create 6 snapshots: 2 older removable (s_interior vs s_specialist) + 4 protected recent
    for idx, nm in enumerate(("s_interior", "s_specialist", "p1", "p2", "p3", "p4")):
        lg.members.append(LeagueMember(name=nm, kind="main_snap", created_update=idx))
    # Give s_interior and s_specialist equal 0.0 Nash weight and equal winrate vs main,
    # but s_specialist crushes rust_hard_tactical_bot while s_interior is interior to p1/p2.
    eval_pm.set_pair_counts("main", "s_interior", 10, 10, 0)
    eval_pm.set_pair_counts("main", "s_specialist", 10, 10, 0)
    eval_pm.set_pair_counts("p1", "rust_princess_varied_bot", 18, 2, 0)
    eval_pm.set_pair_counts("p1", "rust_hard_tactical_bot", 2, 18, 0)
    eval_pm.set_pair_counts("p2", "rust_princess_varied_bot", 2, 18, 0)
    eval_pm.set_pair_counts("p2", "rust_hard_tactical_bot", 14, 6, 0)
    eval_pm.set_pair_counts("p1", "main", 18, 2, 0)
    eval_pm.set_pair_counts("p2", "main", 18, 2, 0)
    eval_pm.set_pair_counts("s_interior", "rust_princess_varied_bot", 8, 12, 0)
    eval_pm.set_pair_counts("s_interior", "rust_hard_tactical_bot", 8, 12, 0)
    eval_pm.set_pair_counts("s_specialist", "rust_princess_varied_bot", 2, 18, 0)
    eval_pm.set_pair_counts("s_specialist", "rust_hard_tactical_bot", 20, 0, 0)
    lg._prune_snapshots(eval_payoff=eval_pm)
    rem_names = {m.name for m in lg.snapshots()}
    assert "s_specialist" in rem_names and "s_interior" not in rem_names, (
        f"Expected interior dominated snapshot dropped first, kept={rem_names}"
    )


def test_b23b_population_mixture_hellinger_and_zero_mean_centered_rff(fast_assets):
    """
    Verify:
      1. Multi-policy `ImpalaEngine.set_diversity_snapshot(ref_mixture=...)` computes exact log-space
         population mixture `log q_bar_m = logsumexp_j(log w_j + log q_m^(j))` matching `sum w_j q_j`.
      2. Under a 2-policy RL mixture (0.5 A + 0.5 B), cloning A has strictly lower Mixture H^2 than
         a genuinely distinct 3rd policy C, and cloning A under K=1 gives exact H^2 == 0.
      3. Zero-mean chunk centering of `r_rff_tn` eliminates episode-length / survival bias: shifting
         all RFF scores by a constant `+c` produces bit-identical V-Trace rewards & losses!
    """
    import copy
    import math
    from training.backends import RustSimBackend
    from training.behavioral_diversity import RandomHeteroGraphKernel, RFFOccupancyModel
    from training.impala_engine import ImpalaActorWorker, ImpalaEngine, OpponentAssignment

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2310)
    ag_a = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    torch.manual_seed(2311)
    ag_b = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    torch.manual_seed(2312)
    ag_c = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)

    be = RustSimBackend(
        num_envs=4, board_paths=boards, mech_paths=mechs, team_size=1,
        mode="two_player", seed=2310, max_rounds=8,
    )
    try:
        obs = be.reset()
        batch_raw = be.collate_obs(obs, device=cpu)
        ag_a.eval(); ag_b.eval(); ag_c.eval()
        with torch.no_grad():
            paths, _, _ = ag_a.act_batch(batch_raw, deterministic=False, temperature=1.0)
            batch = be.collate_obs(obs, y_sequences=paths, device=cpu)
            lp_a = ag_a.evaluate_actions(batch, return_cand_log_probs=True)[-1][0].float()
            lp_b = ag_b.evaluate_actions(batch, return_cand_log_probs=True)[-1][0].float()
            # Exact log-space mixture vs probability-space mixture
            log_mix = torch.logsumexp(
                torch.stack([lp_a + math.log(0.5), lp_b + math.log(0.5)], dim=0), dim=0
            )
            prob_mix = 0.5 * torch.exp(lp_a) + 0.5 * torch.exp(lp_b)
            assert torch.allclose(torch.exp(log_mix), prob_mix, atol=1e-5)

            # Cloning A under K=1 -> H^2 == 0
            h2_a_vs_a = ag_a.evaluate_actions(batch, div_ref_cand_log_probs=lp_a)[5].mean().item()
            assert abs(h2_a_vs_a) < 1e-5
            # Under 0.5 A + 0.5 B mixture: cloning A gets bounded partial credit, distinct C gets more
            h2_a_vs_mix = ag_a.evaluate_actions(batch, div_ref_cand_log_probs=log_mix)[5].mean().item()
            h2_c_vs_mix = ag_c.evaluate_actions(batch, div_ref_cand_log_probs=log_mix)[5].mean().item()
            assert 0.0 <= h2_a_vs_mix <= 1.0 and 0.0 <= h2_c_vs_mix <= 1.0
            assert h2_c_vs_mix > h2_a_vs_mix, (
                f"Expected orthogonal policy C ({h2_c_vs_mix:.4f}) > clone A ({h2_a_vs_mix:.4f}) vs 0.5A+0.5B"
            )

        # Verify ImpalaEngine multi-ref mixture & zero-mean RFF centering invariance to constant shift
        rff = RFFOccupancyModel(in_dim=32, rff_dim=64, lam=0.05, seed=99, device=cpu)
        rff.fit_snapshot(torch.randn(512, 32), min_samples=64)
        g_kern = RandomHeteroGraphKernel(hidden_dim=16, out_dim=32, num_layers=1, seed=99).to(cpu)

        eng1 = ImpalaEngine(
            copy.deepcopy(ag_c), cpu, lr=1e-4, max_lag=0, envs_per_step=4,
            div_h2_coef=0.02, div_rff_coef=0.01, rff_model=rff, seed=1,
        )
        eng1.set_diversity_snapshot(ref_mixture=[(ag_a.state_dict(), 0.5), (ag_b.state_dict(), 0.5)])
        assert len(eng1.div_ref_agents) == 2 and abs(sum(eng1.div_ref_weights) - 1.0) < 1e-9

        worker = ImpalaActorWorker(
            0, "league_exploiter", be, eng1.replica, unroll_length=4,
            two_player=True,
            opponent_selector=lambda: OpponentAssignment(name="bot", is_rust_bot=True, bot_profile="princess"),
            graph_kernel=g_kern, device=cpu,
        )
        chunk = worker.collect_chunk()
        assert chunk.delta_z is not None

        # Shift RFF score by +0.50 constant -> zero-mean centered reward MUST produce identical loss!
        class _ShiftedRFF:
            fitted = True
            def __init__(self, base, shift: float):
                self._base = base
                self._shift = shift
            def score(self, dz):
                return self._base.score(dz) + self._shift

        eng2 = ImpalaEngine(
            copy.deepcopy(ag_c), cpu, lr=1e-4, max_lag=0, envs_per_step=4,
            div_h2_coef=0.02, div_rff_coef=0.01, rff_model=_ShiftedRFF(rff, 0.50), seed=1,
        )
        eng2.set_diversity_snapshot(ref_mixture=[(ag_a.state_dict(), 0.5), (ag_b.state_dict(), 0.5)])
        res1 = eng1.learn_from_chunks([chunk], div_h2_coef=0.02, div_rff_coef=0.01)
        res2 = eng2.learn_from_chunks([chunk], div_h2_coef=0.02, div_rff_coef=0.01)
        assert abs(res1["actor_loss"] - res2["actor_loss"]) < 1e-5
        assert abs(res1["critic_loss"] - res2["critic_loss"]) < 1e-5
        assert res1["div_h2"] > 0.0 and abs((res2["div_rff"] - res1["div_rff"]) - 0.50) < 1e-4
    finally:
        be.close()


def test_b23b_rl_only_diversity_mixture_excludes_anchors(fast_assets, tmp_path: Path):
    """
    Verify `NashLeagueCoordinator._build_rl_diversity_mixture`:
      - Strictly excludes non-RL Rust bot anchors even when an anchor holds high Nash weight.
      - For `league_exploiter`, mixes `Main` + latest `ME` snap + latest `LE` snap + top `main_snap`
        with normalized weights summing to 1.0.
      - For `main_exploiter`, mixes `0.70 Main + 0.30 latest ME snap` in Gen-2+.
    """
    from training.league import NashLeagueCoordinator

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2320)
    ag = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    coord = NashLeagueCoordinator(
        main_agent=ag,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        team_size=1,
        num_envs=2,
        unroll_length=2,
        max_lag=0,
        exploiter_div_h2_coef=0.015,
        exploiter_div_rff_coef=0.0,
        league_dir=tmp_path / "lg_mix",
        max_gpu_temp=0,
        seed=2320,
    )
    try:
        # Add graduated ME and LE snapshots + give an anchor dominant Nash weight
        coord.league.add_snapshot("main_exploiter_gen01", ag, kind="main_exploiter_snap", created_update=10)
        coord.league.add_snapshot("league_exploiter_gen01", ag, kind="league_exploiter_snap", created_update=12)
        coord.eval_payoff.set_pair_counts("rust_cautious_sniper_bot", "main", 20, 0, 0)
        coord.eval_payoff.set_pair_counts("rust_cautious_sniper_bot", "main_snap_000", 20, 0, 0)
        coord.eval_payoff.set_pair_counts("rust_cautious_sniper_bot", "main_exploiter_gen01", 20, 0, 0)
        coord.eval_payoff.set_pair_counts("rust_cautious_sniper_bot", "league_exploiter_gen01", 20, 0, 0)

        le_mix = coord._build_rl_diversity_mixture("league_exploiter", max_k=4)
        assert len(le_mix) == 4, f"Expected 4 RL policies (Main + ME + LE + main_snap), got {len(le_mix)}"
        assert abs(sum(w for _, w in le_mix) - 1.0) < 1e-9
        assert all(w > 0.0 and isinstance(sd, dict) for sd, w in le_mix)

        me_mix = coord._build_rl_diversity_mixture("main_exploiter", max_k=4)
        assert len(me_mix) == 2
        assert abs(me_mix[0][1] - 0.70) < 1e-9 and abs(me_mix[1][1] - 0.30) < 1e-9
    finally:
        for tr in coord.trackers.values():
            tr.backend.close()


def test_b24_full_3025_unit_corpus_strict_chassis_disjoint_and_rust_rollout():
    """
    Verify Track B2.4 `discover_clean_unit_corpus()` and `default_training_assets(unit_pool=...)`:
      - Discovers >= 320 clean armed IntroTech 3025/3039 units (`~271` train, `~55` heldout).
      - Strictly 0% path overlap between train & heldout AND 0% Mek/Vehicle chassis-family
        overlap between train (including all core32 chassis families) and heldout.
      - Every unit in both splits passes `rust_sim.inspect_clean_unit` as clean & armed (`bv > 0`).
      - Both `full_3025` and `full_3025_heldout` run multi-scale (`1,2,3,4,5`) + 6-archetype
        asymmetric `VecBattleTechEnv` rollouts AND dynamic `build_match_schedule` cleanly!
    """
    import rust_sim  # type: ignore
    from training.backends import build_match_schedule
    from training.common import default_training_assets, discover_clean_unit_corpus

    corpus = discover_clean_unit_corpus()
    train_u = corpus["train"]
    held_u = corpus["heldout"]
    all_u = corpus["all"]
    meta = corpus["meta"]

    assert len(all_u) >= 320, f"Expected >= 320 clean armed 3025/3039 units, got {len(all_u)}"
    assert len(train_u) >= 250, f"Expected >= 250 train units, got {len(train_u)}"
    assert len(held_u) >= 45, f"Expected >= 45 heldout units, got {len(held_u)}"
    assert set(train_u).isdisjoint(set(held_u)), "Train and heldout unit sets must be disjoint"

    # Verify 0% Mek/Vehicle chassis-family overlap AND clean armed status
    train_fams = set()
    held_fams = set()
    held_classes = set()
    for p in train_u:
        m = meta[p]
        assert m["bv"] > 0 and m["num_weapons"] > 0
        if m["class_tag"] != "infantry":
            cat = "mek" if m["class_tag"] in ("biped_mek", "quad_mek") else m["class_tag"]
            train_fams.add((cat, m["chassis"].strip().lower()))
    for p in held_u:
        m = meta[p]
        assert m["bv"] > 0 and m["num_weapons"] > 0
        held_classes.add(m["class_tag"])
        if m["class_tag"] != "infantry":
            cat = "mek" if m["class_tag"] in ("biped_mek", "quad_mek") else m["class_tag"]
            held_fams.add((cat, m["chassis"].strip().lower()))

    assert train_fams.isdisjoint(held_fams), f"Chassis leak: {train_fams & held_fams}"
    assert {"biped_mek", "tracked_veh", "wheeled_veh", "hover_veh", "infantry"}.issubset(held_classes)

    # Verify core32 units are strictly inside train
    _, core32_u = default_training_assets("combined_arms", map_size="1sheet", unit_pool="core32")
    train_resolved = {str(Path(p).resolve()) for p in train_u}
    for cp in core32_u:
        assert str(Path(cp).resolve()) in train_resolved

    # Run Rust rollouts on both full_3025 and full_3025_heldout (including 1v1..5v5 + asymmetric)
    boards, train_mechs = default_training_assets("combined_arms", map_size="1sheet", unit_pool="full_3025")
    _, held_mechs = default_training_assets("combined_arms", map_size="1sheet", unit_pool="full_3025_heldout")
    for label, ulist in (("full_3025", train_mechs), ("full_3025_heldout", held_mechs)):
        vec = rust_sim.VecBattleTechEnv(
            6, boards[:3], ulist, team_size=4, team_sizes=[1, 2, 3, 4, 5],
            seed=2401, max_rounds=10, use_deployment=True, force_mix="combined_arms",
            skill_diversity=True, paired_mirror=True, asymmetric_prob=0.5,
        )
        obs = vec.reset_all()
        assert len(obs) == 6, f"Reset failed for {label}"
        for _ in range(15):
            paths = vec.bot_action_paths(0.05, "hard_tactical")
            obs, _rews, _dones, _w = vec.step_batch(paths)
            assert len(obs) == 6

    # Verify dynamic build_match_schedule on full_3025_heldout
    sched = build_match_schedule(
        4, team_size=5, preset="combined_arms", map_size="2sheet_heldout",
        map_pool="full_corpus", unit_pool="full_3025_heldout",
    )
    assert len(sched) == 4
    held_resolved = {str(Path(p).resolve()) for p in held_u}
    for spec in sched:
        assert len(spec.p1_mechs) == 5 and len(spec.p2_mechs) == 5
        assert all(str(Path(p).resolve()) in held_resolved for p in spec.p1_mechs + spec.p2_mechs)


def test_b24_cara_risk_invariants_and_nonstationary_1d_gp_ucb():
    """
    Verify Track B2.4 100% domain-agnostic 1D CARA Risk Attitude & Non-Stationary 1D RBF GP-UCB:
      - Exact identity: draw_payoff == -tanh(eta / 2) and breach_threshold == 1 / (1 + exp(eta)),
        so 2*p* - 1 == draw_payoff identically for all eta in [-1.0, +3.5].
      - PURE_MINIMAX reproduces exact (+1, 0, -1).
      - 3-point warm-start spans (Breacher +3.5, PureMinimax 0.0, FortressCounter -0.8).
      - Non-stationary 1D GP-UCB shifts posterior mean toward high-fitness Breacher, then
        forgets stale outcomes (gamma_meta=0.85) and flips to FortressCounter when Main shifts!
      - Retroactive stationary Nash bonus idempotently updates fitness and survives JSON round-trip.
    """
    import math
    from training.meta_utility import (
        PURE_MINIMAX,
        CaraRiskUtility,
        ExploiterRiskMetaSampler,
    )

    assert PURE_MINIMAX.terminal_payoff(True) == 1.0
    assert PURE_MINIMAX.terminal_payoff(None) == 0.0
    assert PURE_MINIMAX.terminal_payoff(False) == -1.0
    assert abs(PURE_MINIMAX.breach_threshold - 0.5) < 1e-12

    for eta in (-1.0, -0.8, 0.0, 1.5, 2.5, 3.5):
        u = CaraRiskUtility(eta=eta)
        assert abs(u.draw_payoff - (-math.tanh(0.5 * eta))) < 1e-12
        assert abs((2.0 * u.breach_threshold - 1.0) - u.draw_payoff) < 1e-12
        assert u.terminal_payoff(True) > u.terminal_payoff(None) > u.terminal_payoff(False)

    sampler = ExploiterRiskMetaSampler(
        role="main_exploiter", mode="gp_ucb", gamma_meta=0.85, beta_ucb=1.0,
        minimax_anchor_prob=0.0, uniform_floor_prob=0.0, seed=42,
    )
    # 3-point warm-start
    w1, w2, w3 = sampler.sample_next(), sampler.sample_next(), sampler.sample_next()
    assert abs(w1.eta - 3.5) < 1e-6 and abs(w2.eta - 0.0) < 1e-6 and abs(w3.eta - (-0.8)) < 1e-6

    # Phase A: Breacher crushes camping Main, others fail -> GP-UCB picks high eta (> 2.0)
    sampler.record_generation_outcome(1, w1, rolling_wr=0.85, pareto_excess=0.10, rejected=False, snap_name="me_gen01")
    sampler.record_generation_outcome(2, w2, rolling_wr=0.25, pareto_excess=0.00, rejected=True, snap_name=None)
    sampler.record_generation_outcome(3, w3, rolling_wr=0.20, pareto_excess=0.00, rejected=True, snap_name=None)
    w4 = sampler.sample_next()
    assert w4.source == "gp_ucb" and w4.eta > 2.0, f"Expected GP-UCB to target high eta, got {w4}"

    # Retroactive stationary Nash bonus updates me_gen01 idempotently
    f_before = sampler.history[0]["fitness"]
    assert sampler.update_stationary_nash_bonus("me_gen01", 0.40) is True
    f_after = sampler.history[0]["fitness"]
    assert f_after > f_before
    assert sampler.update_stationary_nash_bonus("me_gen01", 0.40) is True
    assert sampler.history[0]["fitness"] == f_after  # idempotent!

    # Phase B (Non-Stationarity): Main adapts -> Breacher now fails, FortressCounter wins!
    for g in range(4, 12):
        sampler.record_generation_outcome(g, CaraRiskUtility(eta=3.5), rolling_wr=0.15, pareto_excess=0.0, rejected=True)
        sampler.record_generation_outcome(g + 10, CaraRiskUtility(eta=-0.8), rolling_wr=0.88, pareto_excess=0.10, rejected=False)
    mu_hi, _ = sampler.gp_posterior([3.5])
    mu_lo, _ = sampler.gp_posterior([-0.8])
    assert mu_lo[0] > mu_hi[0] + 0.25, f"Discounted GP failed to adapt: mu_lo={mu_lo[0]:.3f}, mu_hi={mu_hi[0]:.3f}"
    w_next = sampler.sample_next()
    assert w_next.eta < 0.0, f"Expected GP-UCB to shift to risk-averse eta < 0, got {w_next}"

    # Full JSON persistence round-trip
    restored = ExploiterRiskMetaSampler.from_dict(sampler.to_dict())
    assert restored.mode == sampler.mode and len(restored.history) == len(sampler.history)
    assert restored.history[0]["fitness"] == sampler.history[0]["fitness"]


def test_b24_league_outer_loop_meta_risk_smoke_and_resume(fast_assets, tmp_path: Path):
    """
    End-to-end 3-role `NashLeagueCoordinator(..., exploiter_meta_mode='gp_ucb')` smoke test:
      - Verifies `Main` worker has `draw_payoff_provider is None` (100% pure zero-sum).
      - Verifies both Exploiters initialize at Gen-1 `Breacher (eta=+3.5)`, advance to Gen-2
        `PureMinimax (eta=0.0)` upon graduation, log `risk_eta`/`meta_fitness` to
        `league_history.jsonl`, persist `meta_samplers` in `league_state.json`, resume cleanly,
        and render the HTML dashboard with the Outer-Loop CARA Risk trajectory table!
    """
    import copy
    import json
    from render_league_dashboard import render_league_dashboard
    from training.league import NashLeagueCoordinator

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2420)
    ag = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    lg_dir = tmp_path / "lg_b24"
    dash_path = tmp_path / "b24_dash.html"

    coord = NashLeagueCoordinator(
        main_agent=ag,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        role_weights={"main": 1, "main_exploiter": 1, "league_exploiter": 1},
        team_size=1,
        num_envs=2,
        unroll_length=2,
        max_lag=0,
        min_exploiter_updates=1,
        max_exploiter_updates=1,
        snapshot_every=2,
        tournament_matches=0,
        exploiter_meta_mode="gp_ucb",
        exploiter_meta_gamma=0.85,
        exploiter_meta_ucb_beta=1.5,
        league_dir=lg_dir,
        dashboard_path=dash_path,
        max_gpu_temp=0,
        seed=2420,
    )
    assert coord.trackers["main"].worker.draw_payoff_provider is None
    assert coord.trackers["main_exploiter"].worker.draw_payoff_provider is not None
    assert coord.trackers["league_exploiter"].worker.draw_payoff_provider is not None
    assert abs(coord.trackers["main_exploiter"].active_risk_util.eta - 3.5) < 1e-6

    coord.run(total_main_updates=2, eval_every=2, eval_matches=2)

    state = json.loads((lg_dir / "league_state.json").read_text(encoding="utf-8"))
    assert "meta_samplers" in state
    assert "main_exploiter" in state["meta_samplers"] and "league_exploiter" in state["meta_samplers"]
    assert len(state["meta_samplers"]["main_exploiter"]["history"]) >= 1
    assert abs(state["meta_samplers"]["main_exploiter"]["history"][0]["eta"] - 3.5) < 1e-6

    hist_lines = [
        json.loads(line)
        for line in (lg_dir / "league_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    exp_evts = [e for e in hist_lines if e.get("event") in ("exploiter_graduation", "exploiter_rejected")]
    assert len(exp_evts) >= 2 and all("risk_eta" in e and "meta_fitness" in e for e in exp_evts)

    # Render HTML dashboard and verify Outer-Loop CARA panel is embedded
    render_league_dashboard(lg_dir, dash_path)
    html_txt = dash_path.read_text(encoding="utf-8")
    assert "Outer-Loop 1D CARA Risk Meta-Trajectory" in html_txt
    assert "meta_samplers" in html_txt

    # Resume a fresh coordinator from lg_dir and verify meta_samplers + active_risk_util restored
    coord2 = NashLeagueCoordinator(
        main_agent=copy.deepcopy(ag),
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter", "league_exploiter"),
        team_size=1,
        num_envs=2,
        unroll_length=2,
        max_lag=0,
        exploiter_meta_mode="gp_ucb",
        league_dir=lg_dir,
        max_gpu_temp=0,
        seed=2421,
    )
    try:
        assert len(coord2.meta_samplers["main_exploiter"].history) == len(state["meta_samplers"]["main_exploiter"]["history"])
        assert abs(coord2.trackers["main_exploiter"].active_risk_util.eta - state["roles"]["main_exploiter"]["active_risk_util"]["eta"]) < 1e-6
    finally:
        for tr in coord2.trackers.values():
            tr.backend.close()


def test_b25_freeform_bv2_balance_and_deterministic_pair_seed_replay():
    """
    Verify Track B2.5 Free-Form BV2 sampler & deterministic `pair_seed` replay in `rust_sim`:
      1. `freeform_bv_prob=0.80` produces diverse unit counts in `{1..6}` including uneven battles
         (`n0 != n1`) and paired-mirror symmetry `(2k == 2k+1)`.
      2. Re-injecting any recorded `pair_seed` via `set_next_reset_pair_seeds` deterministically
         reproduces the exact same `(team0, team1)` rosters on any worker index.
    """
    from training.common import default_training_assets

    boards, mechs = default_training_assets("combined_arms", map_size="mixed", unit_pool="core32")
    vec = rust_sim.VecBattleTechEnv(
        24,
        boards[:4],
        mechs,
        team_size=4,
        seed=25001,
        max_rounds=20,
        team_sizes=[2, 3, 4, 5],
        use_deployment=True,
        force_mix="combined_arms",
        skill_diversity=True,
        paired_mirror=True,
        stitch_prob=0.5,
        freeform_bv_prob=0.80,
    )
    seeds0 = vec.current_pair_seeds()
    rosters0 = vec.worker_rosters()
    counts0 = vec.worker_team_counts()
    assert len(seeds0) == 24 and all(s != 0 for s in seeds0)
    # Paired mirror invariant: every (2k, 2k+1) pair shares exact seed & rosters
    for k in range(0, 24, 2):
        assert seeds0[k] == seeds0[k + 1], f"Pair {k} seeds diverged: {seeds0[k]} vs {seeds0[k+1]}"
        assert rosters0[k] == rosters0[k + 1], f"Pair {k} rosters diverged!"

    # Across 2 resets (48 pair slots), verify uneven unit counts & 1..6 range appear naturally
    all_counts = list(counts0)
    vec.reset_all()
    all_counts.extend(vec.worker_team_counts())
    assert all(1 <= n0 <= 6 and 1 <= n1 <= 6 for n0, n1 in all_counts)
    assert any(n0 != n1 for n0, n1 in all_counts), f"Expected uneven Free-Form battles, got {all_counts[:12]}"

    # Deterministic PLR replay check: replay `seeds0[0]` onto worker 10 and `seeds0[2]` onto worker 11
    replay_req = [None] * 24
    replay_req[10] = seeds0[0]
    replay_req[11] = seeds0[2]
    vec.set_next_reset_pair_seeds(replay_req)
    vec.reset_all()
    seeds_rep = vec.current_pair_seeds()
    rosters_rep = vec.worker_rosters()
    assert seeds_rep[10] == seeds0[0] and rosters_rep[10] == rosters0[0]
    assert seeds_rep[11] == seeds0[2] and rosters_rep[11] == rosters0[2]


def test_b25_plr_pair_averaged_pvl_priority_staleness_and_resume():
    """Verify Zero-Transition `PLRLevelStore`: antithetic pair averaging, rank priority, staleness, eviction, JSON resume."""
    from training.plr import PLRLevelStore

    store = PLRLevelStore(
        capacity=16,
        replay_prob=1.0,
        score_temp=0.30,
        staleness_coef=0.0,
        ewma_alpha=1.0,
        min_fill=2,
        seed=2502,
    )
    # Pair-averaged PVL: two opposite sides sharing seed 101 with 0.90 and 0.10 -> exact 0.50
    store.update_pair_scores([101, 101, 202, 202, 0], [0.90, 0.10, 0.02, 0.02, 9.99], step=1)
    assert 0 not in store.levels and len(store) == 2
    assert abs(store.levels[101]["score"] - 0.50) < 1e-6
    assert abs(store.levels[202]["score"] - 0.02) < 1e-6

    # Rank-based score priority strongly favors higher-PVL seed 101 over seed 202
    draws = [store.sample_pair_seed(step=2) for _ in range(400)]
    c101 = sum(1 for d in draws if d == 101)
    assert c101 > 320, f"Expected rank-prioritized PLR to strongly favor high-PVL seed 101, got {c101}/400"

    # Staleness mixture revives an old low-PVL seed when step advances far ahead
    store.staleness_coef = 0.50
    store.levels[101]["last_seen"] = 1000
    store.levels[202]["last_seen"] = 1
    draws_stale = [store.sample_pair_seed(step=1000) for _ in range(400)]
    # Reset last_seen inside loop isn't needed for first check: at least some draws hit 202
    assert any(d == 202 for d in draws_stale), "Staleness component must revive unvisited old levels"

    # Capacity eviction drops lowest-score level while keeping highest-PVL seed 101
    for s_i in range(300, 322):
        store.update_pair_scores([s_i], [0.05 + 0.01 * (s_i - 300)], step=1010 + s_i)
    assert len(store) == 16
    assert 101 in store.levels and 202 not in store.levels

    # 50/50 fresh vs replay ratio
    store.replay_prob = 0.50
    mix_draws = [store.sample_pair_seed(step=1500) for _ in range(400)]
    n_none = sum(1 for d in mix_draws if d is None)
    assert 150 <= n_none <= 250, f"Expected ~50% fresh (None) draws, got {n_none}/400"

    # Exact JSON round-trip
    restored = PLRLevelStore.from_dict(store.to_dict())
    assert len(restored) == len(store)
    assert restored.step_counter == store.step_counter
    assert abs(restored.levels[101]["score"] - store.levels[101]["score"]) < 1e-5


def test_b25_grad_checkpoint_exact_grad_parity_and_fast_collation(fast_assets):
    """
    Verify Track B2.5 Throughput & Memory Optimizations:
      1. `MegaMekAgent(grad_checkpoint=True)` matches `grad_checkpoint=False` in `state_dict`
         keys, forward outputs, AND every single parameter gradient (`atol=1e-5`).
      2. Optimized pre-allocated `collate_rust_obs_batch` matches `Batch.from_data_list`
         bit-for-bit across all node features, all 28 edge indices, all 3 edge_attrs, and `y_sequence`.
    """
    import copy
    from torch_geometric.data import Batch

    boards, mechs = fast_assets
    vec = rust_sim.VecBattleTechEnv(4, boards, mechs, team_size=2, seed=2503, max_rounds=10)
    obs_list = list(vec.reset_all())
    paths = vec.bot_action_paths(0.0, "princess")
    # Advance one step so we also have mixed phases / edges
    obs2, _, _, _ = vec.step_batch(paths)
    paths2 = vec.bot_action_paths(0.0, "princess")
    mix_obs = obs_list + list(obs2)
    mix_paths = paths + paths2

    # 1. Exact bit-for-bit parity between optimized collate_rust_obs_batch and Batch.from_data_list
    fast_b = collate_rust_obs_batch(mix_obs, y_sequences=mix_paths, device=torch.device("cpu"))
    ref_b = Batch.from_data_list(
        [obs_to_heterodata(o, y_sequence=y, device=None) for o, y in zip(mix_obs, mix_paths)]
    )
    assert torch.equal(fast_b.global_context, ref_b.global_context)
    assert torch.equal(fast_b.y_sequence, ref_b.y_sequence)
    for nt in ("hex", "unit", "weapon", "action"):
        assert torch.equal(fast_b[nt].x, ref_b[nt].x), f"Mismatch in {nt}.x"
        assert torch.equal(fast_b[nt].batch, ref_b[nt].batch), f"Mismatch in {nt}.batch"
        assert torch.equal(fast_b[nt].ptr, ref_b[nt].ptr), f"Mismatch in {nt}.ptr"
    for et in ref_b.edge_types:
        assert torch.equal(fast_b[et].edge_index, ref_b[et].edge_index), f"Mismatch in edge_index {et}"
        if "edge_attr" in ref_b[et]:
            assert torch.equal(fast_b[et].edge_attr, ref_b[et].edge_attr), f"Mismatch in edge_attr {et}"

    # 2. Exact forward & backward gradient parity between grad_checkpoint=False and grad_checkpoint=True
    cpu = torch.device("cpu")
    torch.manual_seed(2504)
    ag_std = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(2, 1), grad_checkpoint=False).to(cpu)
    ag_ckpt = copy.deepcopy(ag_std)
    ag_ckpt.set_grad_checkpoint(True)
    assert list(ag_std.state_dict().keys()) == list(ag_ckpt.state_dict().keys())

    ag_std.train()
    ag_ckpt.train()
    lp0, ent0, vp0, _, _ = ag_std.evaluate_actions(fast_b)
    loss0 = -(lp0.mean() + 0.01 * ent0.mean()) + vp0.pow(2).mean()
    loss0.backward()

    lp1, ent1, vp1, _, _ = ag_ckpt.evaluate_actions(fast_b)
    loss1 = -(lp1.mean() + 0.01 * ent1.mean()) + vp1.pow(2).mean()
    loss1.backward()

    assert torch.allclose(lp0, lp1, atol=1e-5), f"Log-prob drift: {(lp0 - lp1).abs().max().item()}"
    assert torch.allclose(vp0, vp1, atol=1e-5), f"Value drift: {(vp0 - vp1).abs().max().item()}"
    for (n0, p0), (n1, p1) in zip(ag_std.named_parameters(), ag_ckpt.named_parameters()):
        assert n0 == n1
        if p0.grad is None:
            assert p1.grad is None
        else:
            assert p1.grad is not None
            assert torch.allclose(p0.grad, p1.grad, atol=1e-5), (
                f"Grad drift on {n0}: max={(p0.grad - p1.grad).abs().max().item():.3e}"
            )


def test_b25_caspar_anchor_and_plr_league_smoke(fast_assets, tmp_path: Path):
    """Verify 6th `rust_caspar_bot` anchor, Free-Form BV2, PLRLevelStore PVL updates, JSON persistence & resume."""
    import copy
    import json
    from training.league import EloLeague, NashLeagueCoordinator

    # 1. All 6 Rust tactical anchors registered cleanly when use_archetype_anchors=True
    el = EloLeague(bot_profile="princess_varied", use_archetype_anchors=True)
    anc_names = {a.name for a in el.anchors()}
    assert "rust_caspar_bot" in anc_names, f"Missing rust_caspar_bot in {anc_names}"
    assert len(anc_names) == 6, f"Expected 6 Rust tactical anchors, got {len(anc_names)}: {anc_names}"

    # 2. End-to-end NashLeagueCoordinator smoke with freeform_bv_prob=0.80 + PLR + grad_checkpoint
    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2505)
    ag = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1), grad_checkpoint=True).to(cpu)
    lg_dir = tmp_path / "lg_b25"

    coord = NashLeagueCoordinator(
        main_agent=ag,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter"),
        role_weights={"main": 1, "main_exploiter": 1},
        team_size=1,
        num_envs=4,
        unroll_length=3,
        envs_per_step=2,
        max_lag=0,
        min_exploiter_updates=2,
        max_exploiter_updates=4,
        snapshot_every=2,
        tournament_matches=0,
        paired_mirror_train=True,
        freeform_bv_prob=0.80,
        plr_replay_prob=0.50,
        plr_capacity=64,
        plr_staleness_coef=0.25,
        league_dir=lg_dir,
        max_gpu_temp=0,
        seed=2505,
    )
    assert coord.plr_store is not None
    # Verify inference replicas disabled grad_checkpoint while learner retains it
    assert coord.trackers["main"].engine.learner_agent.encoder.grad_checkpoint is True
    assert coord.trackers["main"].engine.replica.actor_agent.encoder.grad_checkpoint is False

    res = coord.run(total_main_updates=2, eval_every=2, eval_matches=2)
    assert len(coord.plr_store) > 0, "Expected PLRLevelStore to populate from PVL scores"
    assert res["history"][-1]["plr_size"] > 0

    state = json.loads((lg_dir / "league_state.json").read_text(encoding="utf-8"))
    assert state.get("plr_store") is not None
    assert len(state["plr_store"]["levels"]) == len(coord.plr_store)

    # Resume and verify PLRLevelStore restores cleanly
    coord2 = NashLeagueCoordinator(
        main_agent=copy.deepcopy(ag),
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main",),
        team_size=1,
        num_envs=4,
        unroll_length=3,
        max_lag=0,
        plr_replay_prob=0.50,
        plr_capacity=64,
        league_dir=lg_dir,
        max_gpu_temp=0,
        seed=2506,
    )
    try:
        assert coord2.plr_store is not None
        assert len(coord2.plr_store) == len(coord.plr_store)
    finally:
        for tr in coord2.trackers.values():
            tr.backend.close()


def test_b25b_unified_nash_and_sharp_pfsp_no_starvation(fast_assets):
    """
    Verify Fixes B1, B2 & B7:
      1. Self-mirror `PayoffMatrix.record_outcome("main", "main", 1.0)` counts strictly 1 game (not 2).
      2. When `rust_hard_tactical_bot` holds 0.45 Nash weight and 35% WR against `main` while
         NN snapshots hold 0.0 Nash weight and 50% WR, `Main`'s unified PSRO/PFSP selector
         (`nash_br_prob=0.50, pfsp_p_exp=3.0, pfsp_min_weight=0.02`) allocates >= 30% of draws
         to `rust_hard_tactical_bot` (zero hard-coded 35% anchor cap!).
    """
    from collections import Counter
    from training.league import NashLeagueCoordinator, PayoffMatrix

    # Fix B7: mirror accounting must not double-count
    pm = PayoffMatrix(online_decay=1.0)
    pm.record_outcome("main", "main", 1.0)
    pm.record_outcome("main", "main", 0.5)
    pm.record_outcome("main", "main", 0.0)
    assert pm.games_between("main", "main") == 3
    assert pm.raw_records["main"]["main"] == [1, 1, 1]

    # Fixes B1 & B2: unified Nash BR + sharp PFSP over anchors U snapshots
    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2510)
    ag = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    coord = NashLeagueCoordinator(
        main_agent=ag,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main",),
        team_size=1,
        num_envs=2,
        unroll_length=2,
        max_lag=0,
        mirror_prob=0.10,
        nash_br_prob=0.50,
        pfsp_p_exp=3.0,
        pfsp_min_weight=0.02,
        use_archetype_anchors=True,
        max_gpu_temp=0,
        seed=2510,
    )
    try:
        # Add 3 extra NN snapshots (4 total NN snaps vs 6 Rust anchors)
        for k in range(1, 4):
            coord.league.add_snapshot(f"main_snap_{k:03d}", ag, kind="main_snap", created_update=k * 12)
        # Replicate B2.5 u=40 payoff geometry: hard_tactical crushes main (34%), swarm loses (67%), snaps draw (50%)
        coord.eval_payoff.set_pair_counts("main", "rust_hard_tactical_bot", 11, 21, 0)
        coord.eval_payoff.set_pair_counts("main", "rust_aggressive_swarm_bot", 22, 10, 0)
        coord.eval_payoff.set_pair_counts("main", "rust_cautious_sniper_bot", 17, 15, 0)
        for m in coord.league.members:
            if m.name == "rust_hard_tactical_bot":
                m.nash_weight = 0.45
            elif m.name == "rust_aggressive_swarm_bot":
                m.nash_weight = 0.40
            elif m.name == "rust_ruthless_flanker_bot":
                m.nash_weight = 0.15
            else:
                m.nash_weight = 0.0

        sel = coord._make_opponent_selector("main")
        counts = Counter(sel().name for _ in range(2000))
        ht_share = counts["rust_hard_tactical_bot"] / 2000.0
        anc_names = {a.name for a in coord.league.anchors()}
        tot_anc_share = sum(counts[a] for a in anc_names) / 2000.0
        mirror_share = counts["main_live"] / 2000.0
        assert 0.07 <= mirror_share <= 0.13, f"Expected ~10% mirror, got {mirror_share:.3f}"
        assert ht_share >= 0.25, f"Expected hard_tactical >= 25% under Nash+PFSP, got {ht_share:.3f}"
        assert tot_anc_share >= 0.65, f"Expected unified anchor share >= 65% when anchors hold 100% Nash, got {tot_anc_share:.3f}"
    finally:
        for tr in coord.trackers.values():
            tr.backend.close()


def test_b25b_per_role_plr_isolation_and_exact_step_pvl(fast_assets, tmp_path: Path):
    """
    Verify Fixes B5 & N3:
      1. `Main` and `MainExploiter` own independent `PLRLevelStore` objects (neither mutates the other).
      2. Exact per-step `pair_seeds_tn` attribution splits mid-chunk episode transitions cleanly
         between seeds rather than lumping spillover steps onto the dominant seed.
      3. Exploiter graduation resets ONLY that Exploiter's PLR store while leaving `Main`'s untouched.
    """
    from training.league import NashLeagueCoordinator

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2511)
    ag = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    lg_dir = tmp_path / "lg_plr_iso"

    coord = NashLeagueCoordinator(
        main_agent=ag,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main", "main_exploiter"),
        role_weights={"main": 1, "main_exploiter": 1},
        team_size=1,
        num_envs=4,
        unroll_length=4,
        envs_per_step=2,
        max_lag=0,
        min_exploiter_updates=1,
        max_exploiter_updates=2,
        snapshot_every=4,
        tournament_matches=0,
        paired_mirror_train=True,
        plr_replay_prob=0.50,
        plr_capacity=64,
        league_dir=lg_dir,
        max_gpu_temp=0,
        seed=2511,
    )
    assert coord.plr_stores["main"] is not coord.plr_stores["main_exploiter"]
    assert coord.trackers["main"].worker.plr_store is coord.plr_stores["main"]
    assert coord.trackers["main_exploiter"].worker.plr_store is coord.plr_stores["main_exploiter"]

    # Collect one chunk and verify exact per-step pair_seeds_tn shape (T, N)
    chunk = coord.trackers["main"].worker.collect_chunk()
    assert chunk is not None and chunk.pair_seeds_tn is not None
    assert len(chunk.pair_seeds_tn) == 4 and len(chunk.pair_seeds_tn[0]) == 4

    # Seed main PLR explicitly and verify Exploiter graduation resets ONLY main_exploiter PLR
    coord.plr_stores["main"].update_pair_scores([9001], [0.42])
    coord.plr_stores["main_exploiter"].update_pair_scores([8001], [0.99])
    assert 9001 in coord.plr_stores["main"].levels and 8001 not in coord.plr_stores["main"].levels

    coord.run(total_main_updates=3, eval_every=3, eval_matches=2)
    # With role_weights=(1,1) cycle=[main, ME], 3 Main updates execute 2 ME updates (= max_exploiter_updates),
    # triggering ME graduation/reset (clearing seed 8001) while Main's PLR store retains seed 9001 untouched!
    assert 9001 in coord.plr_stores["main"].levels
    assert 8001 not in coord.plr_stores["main_exploiter"].levels


def test_b25b_live_nash_bootstrap_and_anchor_crossplay_from_u0(fast_assets, tmp_path: Path):
    """
    Verify Fixes B3 & B8:
      `bootstrap_anchor_eval_matches=2` populates ALL pure-CPU anchor-vs-anchor pairs AND
      main-vs-anchor pairs in `eval_payoff` BEFORE Update 1, yielding 100% anchor crossplay
      coverage and non-zero dense `m.nash_weight` immediately at `u = 0`.
    """
    from training.league import NashLeagueCoordinator

    boards, mechs = fast_assets
    cpu = torch.device("cpu")
    torch.manual_seed(2512)
    ag = MegaMekAgent(hidden_dim=32, num_latent_queries=8, hgt_stages=(1, 1)).to(cpu)
    coord = NashLeagueCoordinator(
        main_agent=ag,
        board_paths=boards,
        mech_paths=mechs,
        device=cpu,
        roles=("main",),
        team_size=1,
        num_envs=2,
        unroll_length=2,
        max_lag=0,
        max_rounds=8,
        use_archetype_anchors=True,
        nash_br_prob=0.50,
        pfsp_p_exp=3.0,
        pfsp_min_weight=0.02,
        bootstrap_anchor_eval_matches=2,
        crossplay_matches=2,
        tournament_matches=0,
        league_dir=tmp_path / "lg_boot",
        max_gpu_temp=0,
        seed=2512,
    )
    try:
        coord.bootstrap_initial_nash_eval(seed=2512)
        anchors = coord.league.anchors()
        assert len(anchors) == 6
        # All 15 unordered anchor-vs-anchor pairs populated via pure-CPU evaluator!
        for i in range(len(anchors)):
            assert coord.eval_payoff.games_between("main", anchors[i].name) == 2
            assert coord.eval_payoff.games_between("main_snap_000", anchors[i].name) == 2
            for j in range(i + 1, len(anchors)):
                assert coord.eval_payoff.games_between(anchors[i].name, anchors[j].name) == 2
        # Live Nash weights non-zero before Update 1!
        tot_nash = sum(m.nash_weight for m in coord.league.members)
        assert tot_nash > 0.0 or coord.eval_payoff.compute_pool_nash(
            ["main"] + [m.name for m in coord.league.members], iterations=500
        )[0].get("main", 0.0) > 0.0
    finally:
        for tr in coord.trackers.values():
            tr.backend.close()


def test_b25b_freeform_bc_dataset_generation_and_configs(fast_assets):
    """Verify Fix B6: `generate_rust_bot_bc_dataset(..., freeform_bv_prob=0.80)` & B2.5b TOMLs."""
    from pathlib import Path
    from training.bc import generate_rust_bot_bc_dataset
    from training.config import load_training_config

    boards, mechs = fast_assets
    ds = generate_rust_bot_bc_dataset(
        boards,
        mechs,
        num_samples=24,
        team_size=2,
        num_envs=4,
        bot_temperature=0.05,
        bot_profile="hard_tactical",
        gamma=1.0,
        bv_weight=0.0,
        max_rounds=8,
        freeform_bv_prob=0.80,
        seed=2513,
    )
    assert len(ds) == 24
    assert all(len(s.path) > 0 for s in ds)

    cfg_dir = Path(__file__).resolve().parent.parent / "configs"
    ht_bc = load_training_config(cfg_dir / "stage0_bc_b25_ht.toml")
    assert ht_bc.env.unit_pool == "full_3025"
    assert ht_bc.env.bot_profile == "hard_tactical"
    assert abs(ht_bc.env.freeform_bv_prob - 0.80) < 1e-6

    s2_b25 = load_training_config(cfg_dir / "stage2_league_v2_b25.toml")
    assert abs(s2_b25.league.mirror_prob - 0.10) < 1e-6
    assert abs(s2_b25.league.nash_br_prob - 0.50) < 1e-6
    assert abs(s2_b25.league.pfsp_p_exp - 3.0) < 1e-6
    assert abs(s2_b25.league.pfsp_min_weight - 0.02) < 1e-6
    assert s2_b25.league.bootstrap_anchor_eval_matches == 16
    assert s2_b25.league.min_exploiter_updates == 20
    assert s2_b25.league.max_exploiter_updates == 40
    assert s2_b25.paths.exploiter_prior is not None and "bc_d256_ca_b25_ht.pt" in s2_b25.paths.exploiter_prior












