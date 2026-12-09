"""
Phase 3 Verification Suite:
  - Multi-stage Residual HGT + Interstitial Full-Board Perceiver RPW (`(4,2)`, `(2,2)`, `(2,2,2)`)
  - 3-Slot ActionMLP non-overwrite & 2-layer Latent-Memory TransformerDecoder
  - Exact `< 1e-5` log-prob equivalence between `act_batch` / `get_action` and parallel `evaluate_actions`
  - Fast `collate_rust_obs_batch` bit-exact equivalence with `Batch.from_data_list`
  - Exact Macro-Level IMPALA V-Trace mathematics & Critic epistemic-bonus isolation
  - Rust tactical heuristic bot win-rate vs random, throughput & in-memory PSI pool
  - End-to-end Stage 0 BC -> Stage 1 V-Trace -> Stage 2 Elo League smoke & checkpoint roundtrip
"""

from __future__ import annotations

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
from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch, obs_to_heterodata
from train_v2 import (
    compute_macro_vtrace,
    default_training_assets,
    generate_rust_bot_bc_dataset,
    load_checkpoint,
    run_bc_epoch,
    save_checkpoint_atomic,
    train_stage1_vs_bot,
    train_stage2_league,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def fast_assets():
    return default_training_assets("fast")


def _collect_multiphase_rust_obs(board_paths, mech_paths, target_count=24):
    """Collect real Movement, Firing (with multi-weapon slots), and Physical obs from rust_sim."""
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
                # Prefer firing turns with > 3 steps (exercises committed heat + bijection guard)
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
    assert torch.equal(fast_batch.global_context, pyg_batch.global_context)
    assert torch.equal(fast_batch.y_sequence, pyg_batch.y_sequence)
    assert torch.equal(fast_batch.y_len, pyg_batch.y_len)

    torch.manual_seed(7)
    agent = MegaMekAgent(hidden_dim=64, ensemble_size=4, hgt_stages=(2, 2)).to(DEVICE)
    agent.eval()
    with torch.no_grad():
        lp1, ent1, vm1, vv1, vp1, _, _ = agent.evaluate_actions(fast_batch)
        lp2, ent2, vm2, vv2, vp2, _, _ = agent.evaluate_actions(pyg_batch)
    assert torch.allclose(lp1, lp2, atol=1e-6)
    assert torch.allclose(ent1, ent2, atol=1e-6)
    assert torch.allclose(vp1, vp2, atol=1e-6)


@pytest.mark.parametrize("hgt_stages", [(4, 2), (2, 2), (2, 2, 2)])
def test_v2_encoder_stages_and_full_gradient_flow(fast_assets, hgt_stages):
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)[:8]
    batch = collate_rust_obs_batch(
        [o for o, _ in samples], y_sequences=[p for _, p in samples], device=DEVICE
    )

    torch.manual_seed(11)
    agent = MegaMekAgent(
        hidden_dim=64, ensemble_size=8, hgt_stages=hgt_stages, num_latent_queries=32
    ).to(DEVICE)
    agent.train()
    agent.zero_grad()

    z, memory, x_dict = agent.encoder(batch)
    B = len(samples)
    assert memory.shape == (B, 33, 64)
    assert z.shape == (B, 33 * 64)
    assert torch.isfinite(z).all() and torch.isfinite(memory).all()

    pi_lp, ent, v_mean, v_var, v_preds, _, steps = agent.evaluate_actions(batch)
    assert v_preds.shape == (B, 8)
    assert torch.isfinite(pi_lp).all() and torch.isfinite(v_preds).all()

    loss = -pi_lp.mean() - 0.01 * ent.mean() + 0.5 * ((v_preds - 0.5) ** 2).mean()
    loss.backward()

    # Verify gradients reach every critical v2 component
    for nt in ("hex", "unit", "weapon"):
        gn = agent.encoder.node_proj[nt][1].weight.grad.norm().item()
        assert gn > 0.0, f"{hgt_stages}: zero grad on node_proj[{nt}]"
        tn = agent.encoder.node_type_emb[nt].grad.norm().item()
        assert tn > 0.0, f"{hgt_stages}: zero grad on node_type_emb[{nt}]"
        for ip in agent.encoder.interstitial_perceivers:
            assert ip.write_gate[nt].grad.abs().item() > 0.0, (
                f"{hgt_stages}: zero grad on interstitial write_gate[{nt}]"
            )

    assert agent.actor_pointer.W_pointer.grad.norm().item() > 0.0
    assert agent.actor_pointer.heat_proj[0].weight.grad.norm().item() > 0.0
    assert agent.actor_pointer.start_token.grad.norm().item() > 0.0
    for ei, head in enumerate(agent.ensembles):
        assert head[1].weight.grad.norm().item() > 0.0, f"zero grad on critic head {ei}"


def test_3slot_action_mlp_binds_unit_target_and_weapon_jointly(fast_assets):
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)
    # Find a firing observation containing at least one WEAPON_ASSIGN_TARGET (type 5)
    fire_obs = next(
        o for o, _ in samples if int(o["phase"]) == 1 and (o["action_type"] == 5).any()
    )
    g = obs_to_heterodata(fire_obs, device=DEVICE)

    torch.manual_seed(99)
    agent = MegaMekAgent(hidden_dim=64, ensemble_size=4, hgt_stages=(2, 2)).to(DEVICE)
    agent.eval()
    with torch.no_grad():
        _, _, x_dict = agent.encoder(g)
        e_base = agent.actor_pointer.compute_action_embeddings(x_dict, g)

        # Pick first WEAPON_ASSIGN_TARGET node
        wat_idx = int((g["action"].action_type_id == 5).nonzero(as_tuple=True)[0][0].item())
        src_u = int(g["action"].source_unit_idx[wat_idx].item())
        tgt_u = int(g["action"].target_node_idx[wat_idx].item())
        w_idx = int(g["action"].target_weapon_idx[wat_idx].item())
        assert src_u >= 0 and tgt_u >= 0 and w_idx >= 0 and src_u != tgt_u

        # Perturb target unit embedding (Slot 2) -> must change e_action[wat_idx]
        xd_tgt = {k: v.clone() for k, v in x_dict.items()}
        xd_tgt["unit"][tgt_u] += 5.0
        e_tgt = agent.actor_pointer.compute_action_embeddings(xd_tgt, g)
        assert (e_tgt[wat_idx] - e_base[wat_idx]).norm().item() > 1e-3

        # Perturb weapon embedding (Slot 3) -> must ALSO change e_action[wat_idx] (no overwrite!)
        xd_wpn = {k: v.clone() for k, v in x_dict.items()}
        xd_wpn["weapon"][w_idx] += 5.0
        e_wpn = agent.actor_pointer.compute_action_embeddings(xd_wpn, g)
        assert (e_wpn[wat_idx] - e_base[wat_idx]).norm().item() > 1e-3


def test_v2_act_batch_and_get_action_logprob_equivalence(fast_assets):
    """Exact `< 1e-5` log-prob parity between batched/single rollout & parallel evaluate_actions."""
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)[:12]
    obs_list = [o for o, _ in samples]

    torch.manual_seed(123)
    agent = MegaMekAgent(hidden_dim=64, ensemble_size=8, hgt_stages=(4, 2)).to(DEVICE)
    agent.eval()

    # 1. Stochastic batched rollout vs parallel teacher-forcing evaluate_actions
    batch_inf = collate_rust_obs_batch(obs_list, device=DEVICE)
    with torch.no_grad():
        paths_stoch, lps_stoch, _, _, _ = agent.act_batch(batch_inf, deterministic=False)
        batch_eval = collate_rust_obs_batch(obs_list, y_sequences=paths_stoch, device=DEVICE)
        pi_lps, _, _, _, _, _, steps = agent.evaluate_actions(batch_eval)

    max_diff_stoch = float((pi_lps - lps_stoch).abs().max().item())
    assert max_diff_stoch < 1e-5, f"Stochastic act_batch vs evaluate_actions diff={max_diff_stoch:.2e}"
    assert (steps >= 2).all()

    # 2. Deterministic batched rollout vs parallel teacher-forcing evaluate_actions
    with torch.no_grad():
        paths_det, lps_det, _, _, _ = agent.act_batch(batch_inf, deterministic=True)
        batch_det_eval = collate_rust_obs_batch(obs_list, y_sequences=paths_det, device=DEVICE)
        pi_det_lps, _, _, _, _, _, _ = agent.evaluate_actions(batch_det_eval)

    max_diff_det = float((pi_det_lps - lps_det).abs().max().item())
    assert max_diff_det < 1e-5, f"Deterministic act_batch vs evaluate_actions diff={max_diff_det:.2e}"

    # 3. Single-graph Beam Search (`beam_width=3` vs greedy `beam_width=1`)
    for obs in obs_list[:4]:
        g = obs_to_heterodata(obs, device=DEVICE)
        with torch.no_grad():
            res_beam, _, _, lp_beam = agent.get_action(g, deterministic=True, beam_width=3)
            res_greedy, _, _, lp_greedy = agent.get_action(g, deterministic=True, beam_width=1)
        g_eval_beam = obs_to_heterodata(obs, y_sequence=res_beam["action_path"], device=DEVICE)
        g_eval_greedy = obs_to_heterodata(obs, y_sequence=res_greedy["action_path"], device=DEVICE)
        with torch.no_grad():
            pi_beam, _, _, _, _, _, _ = agent.evaluate_actions(g_eval_beam)
            pi_greedy, _, _, _, _, _, _ = agent.evaluate_actions(g_eval_greedy)
        assert abs(float(pi_beam.item()) - float(lp_beam)) < 1e-5
        assert abs(float(pi_greedy.item()) - float(lp_greedy)) < 1e-5
        assert len(res_beam["action_path"]) >= 2 and len(res_greedy["action_path"]) >= 2


def test_macro_vtrace_exact_math_and_epistemic_isolation():
    """Verify exact on-policy V-Trace returns, off-policy clipping, and Critic epistemic isolation."""
    T, N, E = 4, 3, 8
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
    v_preds = (torch.arange(T * N * E, dtype=torch.float32).view(T, N, E) * 0.01).requires_grad_(True)
    v_var = torch.full((T, N), 0.25)
    v_boot_preds = torch.full((N, E), 0.7)
    v_boot_var = torch.full((N,), 0.16)

    # 1. On-policy (`pi == mu` -> `rho == 1`): v_targets must equal exact discounted returns
    torch.manual_seed(0)
    out0 = compute_macro_vtrace(
        pi_lp, mu_lp, rewards, dones, v_preds, v_var, v_boot_preds, v_boot_var,
        gamma=gamma, lam_epistemic=0.0,
    )
    assert abs(float(out0["rho_mean"].item()) - 1.0) < 1e-6

    # Manual exact discounted return G_t for env 0 (terminates at t=3) & env 2 (bootstraps v_boot=0.7)
    g_env0 = [0.0] * T
    running = 0.0
    for t in range(T - 1, -1, -1):
        running = float(rewards[t, 0]) + gamma * (1.0 - float(dones[t, 0])) * running
        g_env0[t] = running
    assert torch.allclose(out0["v_targets"][:, 0, 0], torch.tensor(g_env0), atol=1e-5)

    g_env2 = [0.0] * T
    running = 0.7
    for t in range(T - 1, -1, -1):
        running = float(rewards[t, 2]) + gamma * (1.0 - float(dones[t, 2])) * running
        g_env2[t] = running
    assert torch.allclose(out0["v_targets"][:, 2, 0], torch.tensor(g_env2), atol=1e-5)

    # 2. Epistemic bonus MUST ONLY enter Actor advantage — Critic v_targets must be bit-identical!
    torch.manual_seed(0)
    out_ep = compute_macro_vtrace(
        pi_lp, mu_lp, rewards, dones, v_preds, v_var, v_boot_preds, v_boot_var,
        gamma=gamma, lam_epistemic=0.5,
    )
    assert torch.equal(out0["v_targets"], out_ep["v_targets"])
    assert torch.allclose(out0["critic_loss"], out_ep["critic_loss"], atol=0.0)
    assert not torch.allclose(out0["advantages"], out_ep["advantages"])
    # For non-terminal step (t=0, env=0), advantage shifts by gamma * 0.5 * sqrt(0.25 + 1e-6) = 0.225
    adv_shift = float((out_ep["advantages"][0, 0] - out0["advantages"][0, 0]).item())
    assert abs(adv_shift - (gamma * 0.5 * 0.5)) < 1e-4


def test_rust_bot_beats_random_and_psi_works(fast_assets):
    boards, mechs = fast_assets
    vec = rust_sim.VecBattleTechEnv(16, boards, mechs, team_size=1, seed=555, max_rounds=30)
    vec.set_psi(0.5, 16)

    # Pure-Rust bot vs bot throughput check (>= 10,000 steps/s)
    t0 = time.perf_counter()
    steps, eps = vec.bench_bot_rollout(250, 0.0)
    dt = time.perf_counter() - t0
    sps = steps / dt
    assert sps >= 10_000.0, f"Rust bot throughput too low: {sps:.1f} steps/s"

    # Bot vs Random win rate across 24 1v1 matches must exceed 90%
    sides = [i % 2 for i in range(16)]
    vec.set_psi(0.0, 0)
    vec.reset_vs_bot(sides, 0.0)
    random_wins, bot_wins, done_eps = 0, 0, 0
    while done_eps < 24:
        rand_paths = vec.sample_random_paths()
        _, _, dones, wins = vec.step_batch_vs_bot(rand_paths, sides, 0.0)
        for i in range(16):
            if bool(dones[i]) and done_eps < 24:
                done_eps += 1
                if wins[i] == sides[i]:
                    random_wins += 1
                elif wins[i] is not None:
                    bot_wins += 1
    assert bot_wins / done_eps >= 0.85, f"Expected bot >= 85% vs random, got {bot_wins}/{done_eps}"

    # Verify PSI ring buffer populates during step_batch_vs_bot
    vec.set_psi(0.5, 16)
    vec.reset_vs_bot(sides, 0.0)
    for _ in range(40):
        vec.step_batch_vs_bot(vec.bot_action_paths(0.1), sides, 0.0)
    assert sum(vec.psi_pool_sizes()) > 0, "PSI snapshot pool remained empty"


def test_train_v2_end_to_end_stages_smoke(fast_assets, tmp_path: Path):
    boards, mechs = fast_assets
    bc_data = generate_rust_bot_bc_dataset(
        boards, mechs, num_samples=160, team_size=1, num_envs=8, seed=77
    )
    assert len(bc_data) == 160

    torch.manual_seed(77)
    agent = MegaMekAgent(hidden_dim=64, ensemble_size=8, hgt_stages=(2, 2)).to(DEVICE)
    opt = torch.optim.AdamW(agent.parameters(), lr=1e-3)
    bc_m1 = run_bc_epoch(agent, bc_data, opt, batch_size=32, device=DEVICE)
    bc_m2 = run_bc_epoch(agent, bc_data, opt, batch_size=32, device=DEVICE)
    assert bc_m2["ce_loss"] < bc_m1["ce_loss"], "BC cross-entropy did not decrease on smoke data"

    # Stage 1 V-Trace smoke (4 updates)
    ckpt = tmp_path / "v2_smoke.pt"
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
        lp_a, _, _, _, vp_a, _, _ = agent.evaluate_actions(mb)
        lp_b, _, _, _, vp_b, _, _ = reloaded.evaluate_actions(mb)
    assert torch.allclose(lp_a, lp_b, atol=1e-6)
    assert torch.allclose(vp_a, vp_b, atol=1e-6)

    # Stage 2 Elo League smoke (4 updates)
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
        snapshot_every=2,
        seed=78,
    )
    assert s2["league_size"] >= 3


def test_warm_start_expand_v20_to_v21(fast_assets, tmp_path: Path):
    """Verify exact zero-column warm-start expansion from v2.0 (unit:56, weapon:12) to v2.1 (unit:66, weapon:14)."""
    boards, mechs = fast_assets
    samples = _collect_multiphase_rust_obs(boards, mechs)[:4]
    batch_v21 = collate_rust_obs_batch(
        [o for o, _ in samples], y_sequences=[p for _, p in samples], device=DEVICE
    )
    assert batch_v21["unit"].x.size(1) == 66
    assert batch_v21["weapon"].x.size(1) == 14

    # Create a v2.0 agent (unit:56, weapon:12) and save as a v2.0 checkpoint
    torch.manual_seed(42)
    v20_agent = MegaMekAgent(
        hidden_dim=64,
        ensemble_size=8,
        hgt_stages=(2, 2),
        feature_dims={"hex": 16, "unit": 56, "weapon": 12},
    ).to(DEVICE)
    v20_agent.eval()
    ckpt_v20 = tmp_path / "v20_mock.pt"
    torch.save(
        {
            "model_state_dict": v20_agent.state_dict(),
            "hidden_dim": 64,
            "ensemble_size": 8,
            "hgt_stages": [2, 2],
            "num_latent_queries": 32,
            "feature_dims": {"hex": 16, "unit": 56, "weapon": 12},
            "meta": {"schema_version": "2.0"},
        },
        ckpt_v20,
    )

    # Load into v2.1 via warm_start_expand_v20_to_v21
    v21_agent, _ = load_checkpoint(ckpt_v20, DEVICE, allow_v20_expand=True)
    v21_agent.eval()
    assert v21_agent.encoder.feature_dims == {"hex": 16, "unit": 66, "weapon": 14}

    # Preserved columns match bit-for-bit; newly added columns are strictly zero-initialized
    u_w = v21_agent.encoder.node_proj["unit"][1].weight
    w_w = v21_agent.encoder.node_proj["weapon"][1].weight
    assert torch.equal(u_w[:, :56], v20_agent.encoder.node_proj["unit"][1].weight)
    assert torch.equal(w_w[:, :12], v20_agent.encoder.node_proj["weapon"][1].weight)
    assert torch.all(u_w[:, 56:] == 0.0)
    assert torch.all(w_w[:, 12:] == 0.0)
    assert torch.equal(v21_agent.actor_pointer.W_pointer, v20_agent.actor_pointer.W_pointer)

    # Verify clean forward + non-zero gradient flow into newly expanded columns
    v21_agent.train()
    v21_agent.zero_grad()
    batch_nz = batch_v21.clone()
    batch_nz["unit"].x[:, 56:] = 0.5
    batch_nz["weapon"].x[:, 12:] = 0.5
    lp21, _, _, _, vp21, _, _ = v21_agent.evaluate_actions(batch_nz)
    assert torch.isfinite(lp21).all() and torch.isfinite(vp21).all()
    (-lp21.mean() + 0.5 * (vp21 ** 2).mean()).backward()
    assert v21_agent.encoder.node_proj["unit"][1].weight.grad[:, 56:].norm().item() > 0.0
    assert v21_agent.encoder.node_proj["weapon"][1].weight.grad[:, 12:].norm().item() > 0.0

    # Also verify real Phase 3 checkpoint expands cleanly if present on disk
    real_v20 = PYTHON_RL_DIR / "model_objects" / "v2_stage1_2v2_princess.pt"
    if real_v20.is_file():
        loaded_real, _ = load_checkpoint(real_v20, DEVICE, allow_v20_expand=True)
        loaded_real.eval()
        with torch.no_grad():
            lp_r, _, _, _, vp_r, _, _ = loaded_real.evaluate_actions(batch_v21)
        assert torch.isfinite(lp_r).all() and torch.isfinite(vp_r).all()
