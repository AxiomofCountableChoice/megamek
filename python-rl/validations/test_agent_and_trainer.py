"""
Canonical Agent & Modular Training Verification Suite:
  - Multi-stage Residual HGT + Interstitial Full-Board Perceiver RPW (`(4,2)`, `(2,2)`, `(2,2,2)`)
  - Single lean `AttentionPooledCritic` (~0.53M params at d=256, invariant to latent count K)
  - Binary `HOLD_FIRE` vs. `DECLARE_FIRE` Firing Phase ActionTree (`action.x: 17`)
  - 3-Slot ActionMLP non-overwrite & 2-layer Latent-Memory TransformerDecoder
  - Exact `< 1e-5` log-prob equivalence between `act_batch` / `get_action` and parallel `evaluate_actions`
  - Fast `collate_rust_obs_batch` bit-exact equivalence with `Batch.from_data_list`
  - Exact Macro-Level IMPALA V-Trace mathematics (Pure 1-Pass `ppo_clip=0.0` & opt-in sync clip)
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
from training.bc import generate_rust_bot_bc_dataset, run_bc_epoch
from training.common import (
    compute_weight_norm,
    default_training_assets,
    load_checkpoint,
    save_checkpoint_atomic,
)
from training.distill import distill_poe_student
from training.ensemble import EnsembleMegaMekAgent, act_batch_poe
from training.rl_loops import train_stage1_vs_bot, train_stage2_league
from training.vtrace import compute_macro_vtrace

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def fast_assets():
    return default_training_assets("fast")


def _collect_multiphase_rust_obs(board_paths, mech_paths, target_count=24):
    """Collect real Movement, Firing (with DECLARE_FIRE + multi-weapon slots), and Physical obs from rust_sim."""
    vec = rust_sim.VecBattleTechEnv(
        8, board_paths, mech_paths, team_size=2, seed=314, max_rounds=15
    )
    obs_list = vec.reset_all()
    by_phase = {0: [], 1: [], 2: []}
    for _ in range(120):
        paths = vec.bot_action_paths(0.05)
        for o, p in zip(obs_list, paths):
            ph = int(o["phase"])
            if ph in by_phase and len(by_phase[ph]) < target_count:
                if ph == 1 and len(p) <= 3 and len(by_phase[1]) >= 4:
                    continue
                by_phase[ph].append((o, list(p)))
        obs_list, _, _, _ = vec.step_batch(paths)
        if len(by_phase[0]) >= 8 and len(by_phase[1]) >= 8:
            break
    samples = by_phase[0][:8] + by_phase[1][:8] + by_phase[2][:4]
    assert len(by_phase[0]) >= 4 and len(by_phase[1]) >= 4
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
    assert fast_batch.global_context.shape[1] == 12
    assert fast_batch["action"].x.shape[1] == 17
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
    firing_samples = [(o, p) for o, p in samples if int(o["phase"]) == 1]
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


def test_attention_critic_parameter_budget_at_d256():
    """Verify lean AttentionPooledCritic shrinks d=256, K=48 model from 41.15M to 15.78M (0.53M Critic)."""
    ag = MegaMekAgent(hidden_dim=256, num_latent_queries=48, hgt_stages=(4, 2), num_heads=4)
    critic_params = sum(p.numel() for p in ag.critic.parameters())
    total_params = sum(p.numel() for p in ag.parameters())
    assert critic_params < 600_000, f"AttentionPooledCritic too large: {critic_params}"
    assert total_params < 16_500_000, f"Total d=256 model too large: {total_params}"


def test_3slot_action_mlp_binds_unit_target_and_weapon_jointly(fast_assets):
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)
    fire_obs = next(
        o for o, _ in samples if int(o["phase"]) == 1 and (o["action_type"] == 5).any()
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
        paths_stoch, lps_stoch, _ = agent.act_batch(batch_inf, deterministic=False)
        batch_eval = collate_rust_obs_batch(obs_list, y_sequences=paths_stoch, device=DEVICE)
        pi_lps, _, _, _, steps = agent.evaluate_actions(batch_eval)

    max_diff_stoch = float((pi_lps - lps_stoch).abs().max().item())
    assert max_diff_stoch < 1e-5, f"Stochastic act_batch vs evaluate_actions diff={max_diff_stoch:.2e}"
    assert (steps >= 2).all()

    with torch.no_grad():
        paths_det, lps_det, _ = agent.act_batch(batch_inf, deterministic=True)
        batch_det_eval = collate_rust_obs_batch(obs_list, y_sequences=paths_det, device=DEVICE)
        pi_det_lps, _, _, _, _ = agent.evaluate_actions(batch_det_eval)

    max_diff_det = float((pi_det_lps - lps_det).abs().max().item())
    assert max_diff_det < 1e-5, f"Deterministic act_batch vs evaluate_actions diff={max_diff_det:.2e}"

    for obs in obs_list[:4]:
        g = obs_to_heterodata(obs, device=DEVICE)
        with torch.no_grad():
            res_beam, _, _, lp_beam = agent.get_action(g, deterministic=True, beam_width=3)
            res_greedy, _, _, lp_greedy = agent.get_action(g, deterministic=True, beam_width=1)
        g_eval_beam = obs_to_heterodata(obs, y_sequence=res_beam["action_path"], device=DEVICE)
        g_eval_greedy = obs_to_heterodata(obs, y_sequence=res_greedy["action_path"], device=DEVICE)
        with torch.no_grad():
            pi_beam, _, _, _, _ = agent.evaluate_actions(g_eval_beam)
            pi_greedy, _, _, _, _ = agent.evaluate_actions(g_eval_greedy)
        assert abs(float(pi_beam.item()) - float(lp_beam)) < 1e-5
        assert abs(float(pi_greedy.item()) - float(lp_greedy)) < 1e-5
        assert len(res_beam["action_path"]) >= 2 and len(res_greedy["action_path"]) >= 2


def test_macro_vtrace_exact_math_pure_and_clipped():
    """Verify exact scalar on-policy V-Trace returns, off-policy rho clipping, and opt-in PPO clip."""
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

    # 1. Pure 1-Pass IMPALA V-Trace (`ppo_clip = 0.0`): on-policy v_targets == exact discounted returns
    out0 = compute_macro_vtrace(
        pi_lp, mu_lp, rewards, dones, v_preds, v_boot_preds, gamma=gamma, ppo_clip=0.0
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

    # 2. Off-policy shift -> non-zero Schulman k3 KL and opt-in macro-PPO clip executes cleanly
    pi_shifted = (mu_lp + 0.3).detach().requires_grad_(True)
    out_ppo = compute_macro_vtrace(
        pi_shifted, mu_lp, rewards, dones, v_preds, v_boot_preds, gamma=gamma, ppo_clip=0.15
    )
    assert float(out_ppo["approx_kl"].item()) > 0.01
    assert torch.isfinite(out_ppo["total_rl_loss"])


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
