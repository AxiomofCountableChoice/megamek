---
name: battletech-rl-training
description: Empirical BattleTech Classic RL training recipes, hyperparameter guardrails, architecture sizing, and live headless MegaMek Princess validation runbook for this repository. Use when launching Stage 0 BC, Stage 1/2 IMPALA V-Trace RL, PoE distillation, or MegaMek Princess gauntlets.
---

# BattleTech Classic RL Training & Validation Runbook

This workspace skill encodes the empirically verified engineering practices and ablation lessons for training and validating `MegaMekAgent` (`schema/state_schema.json`, v`1.0`) in this repository.

## 1. Core Architectural & Simulator Principles
- **Trajectory Generation vs. Validation Split, Multi-Mapsheet Invariance (`--map-size mixed`), & Pilot-Skill Diversity (`--skill-diversity`):** Generate **all** training trajectories (`1v1..5v5`) strictly inside `rust-sim/` (`VecBattleTechEnv`, with exact **$R_{180}$ odd-q board-orientation augmentation** across both `16×17` 1-sheet and standard *Total Warfare* `32×17` 2-sheet BattleMats — scale-aware `1v1–2v2` on `16×17`, `3v3` 50/50, `4v4+` `65%` `32×17` [`max_rounds >= 45`] + `35%` `16×17`, plus `50%` exact-mirror + movement-archetype-matched Combined-Arms lances and optional `--skill-diversity` sampling per-unit mixed + uniform `{2/3, 3/4, 4/5, 5/6}` crews matched within `<= 6%` TechManual p. 315 BV2 while keeping `initial_bv` strictly pure base `4/5` chassis BV). Reserve live headless MegaMek (including held-out unseen `32×17` maps via `--map-size 2sheet_heldout` and pure-skill `--mirror-rosters`) strictly for Layer 2–4 parity verification and validation gauntlets.
- **Lean Symmetry-Preserving Model Sizing (Relation-Degree-Balanced Geometric HGT + `AttentionPooledCritic` + `MoveCandidateUnitCrossAttention`):**
  - Default production scale: `d=256, K=48, hgt_stages=(4,2), num_heads=4, num_val_queries=4, use_move_unit_cross_attn=True` $= 15.41\text{M}$ parameters (`12.34M` Encoder, `2.54M` Actor [incl. `0.554M` `MoveCandidateUnitCrossAttention`], `0.53M` Critic), with bit-for-bit $R_{180}$-invariant double-angle hex-axis basis $[\cos(2(d \bmod 3)\pi/3), \sin(2(d \bmod 3)\pi/3)]$, fused `hexAdj_0..5` batched tensor ops (`ResidualHGTLayer.fuse_hex_adj_edges`), and **Relation-Degree-Balanced HGT Softmax** (`+ rel_bias - log(max(deg_r, 1))`) so high-fan-in `32×17` `LOSThreat` edges never drown out low-degree `occupies`/`LOSTarget` edges.
  - Complete Bitter-Lesson $\sigma$-algebra schema (`1.0`, Track B2.0 TRO 3025 Ground Combined Arms + Alternating Deployment): `hex:16` (centered `[-1,1]`), `unit:100` (abs armor/IS + `committed_round_heat` + `hexes_moved_norm` + `arm_fired_la/ra` + 7-dim `EntityMovementMode` one-hot + 3 Tank damage observables `[motive_penalty/6, stabilizer_damage_frac, crew_injured]` + `is_deployed` at index `99`), `weapon:23` (8-dim location one-hot + `is_anti_infantry_burst`, `is_infantry_weapon`), `global_context:12` (`phase_id/3.0` for `DEPLOYMENT/MOVEMENT/FIRING/PHYSICAL`, `min(turn,300)/300`), pure atomic `action:18` (zero hand-crafted enemy/GATOR movement rollups; $C_6$ `TORSO_TWIST` `{-2..+3}` + `MOVE_PATH` `ends_prone`), plus $SE(2)$-invariant `edge_attr` on `LOSTarget` (7) and pure-geometric `LOSThreat`/`threatenedByLOS` (7: `[dist/24, elev_diff/10, los_mod/4, rel_cos, can_see_h2, can_see_h1, enemy_in_range]`).
  - **Entity-Preserving Movement Cross-Attention Numerical Conditioning Guardrail (`actor.py`, `agent.py`):** `MoveCandidateUnitCrossAttention` refines `MOVE_HEX`/`MOVE_PATH` embeddings against all live deployed units (enemies + allies) via GPU-exact 11-dim $SE(2)/R_{180}$-invariant pairwise geometry. **Always keep `MoveCandidateUnitCrossAttention.out_norm = nn.LayerNorm(d)` AND `float32` execution on cross-attention + bilinear pointer scoring**: without `out_norm`, BC inflates `||e_a|| > 2,000` and causes `bfloat16` `lag=0` logit cancellation (`p10(rho) = 0.08`); with `out_norm + fp32`, `lag=0` holds `p10(rho) = 0.977–0.994` AND BC Top-1 jumps `+1.8 pp` (`87.4% → 89.2%`).
  - Never revert to flattened `(K+1)*d` multi-head Critic ensembles or ad-hoc multi-checkpoint PoE ensembling; one reproducible Tabula Rasa pipeline must output one standalone checkpoint.
  - **Exact Pre-Collation & Double-Buffered IMPALA:** `collate_rust_obs_batch` precomputes flat ActionTree eval plans on CPU so `evaluate_actions` runs zero GPU→CPU→GPU syncs; `ModelReplicaSync` stages weights at chunk boundaries (`begin_unroll`/`end_unroll`, zero mid-unroll mutation) and `learn_from_chunks` evaluates $V_{\omega_k}(g_T)$ strictly under `learner_agent`.
- **Binary Firing ActionTree (`DECLARE_FIRE`):**
  - Firing Phase branches as `SELECT_UNIT → {END_OR_HOLD_FIRE, DECLARE_FIRE} → valid non-empty TORSO_TWISTs → SELECT_PRIMARY_TARGET → canonical weapon slots` (`action.x: 18`, `global_context: 12`).
  - `DECLARE_FIRE` is emitted iff $\ge 1$ twist has $\ge 1$ ready weapon with `to_hit <= 12`, preventing Hold-Fire probability splitting across twists even at `beam_width=1`.

## 2. Empirical Training Recipes & Centralized TOML Configs (`python-rl/configs/`)
- **Centralized Hyperparameter Truth (`training/config.py` + `configs/*.toml`):** All canonical production hyperparameters (`gamma = 1.0`, `trace_lambda = 0.95`, `clip_rho = clip_c = 1.0`, `M_eff = chunks_per_update × num_envs × unroll_len = 2 × 96 × 32 = 6,144`, **`envs_per_step = 2` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** keeping RTX 5090 VRAM flat at `12–15 GiB` and thermals `46–52°C` at `30%` fan, `map_pool = "full_plus_random"`, `stitch_prob = 0.5`, `max_gpu_temp = 54`, AlphaStar League v2 role mix + 5 archetype anchors, plus Track B2.2 `asymmetric_prob`, `center_control_weight`, and dedicated `exploiter_entropy_coef`) live in versioned stdlib-`tomllib` files under `python-rl/configs/`. Pass `--config <file.toml>` to `train_bc.py` or `train_rl.py`; any explicit CLI flag (e.g., `--device cpu`, `--dump-config`) overrides the TOML cleanly, and unknown keys raise `ValueError`.
- **Track B2.1 Phase 2 Verified Champion (`000b3e7d23`, `rl_d256_ca_b21_best.pt` = `main_snap_008.pt`, `#1` Nash `1.00`):**
  - Strictly unseen 72-map `mixed_heldout` `5v5` (`384m`, draw-fixed): **`74.1%` (`278–93–13`, `+14.9 pp` vs. B2.0's `59.2%`, Brier `0.1068`, SignAcc `85.4%`, Sep `+0.777`)**; `main_snap_007` beat B2.0 **`96–26–6` (`77.3%`, `+213.3` Elo)** H2H.
  - Authoritative live MegaMek `hard4` on strictly unseen official held-out maps (`--mirror-rosters`, `--map-pool full_corpus`): **`82.5%` (`33–7`, `2.65×` BV, `10/10 HARD_UTILITY`, `0.2%` Hold-Fire)** across `40m` fair-skill `4/5` (`75.0%` `1sheet_heldout`, `87.5%` `2sheet_heldout`), `37.5%` `1sheet_heldout` Veteran `3/4`, and **`54.5%` (`6–5`, `1.60×` BV)** beating uncompensated Veteran `3/4` on unseen `32×17` (`main_snap_007` check: `93.3%` `14–1` on `2sheet_heldout` `4/5`).
- **Track B2.2 Asymmetric Diversity & Anti-Stalemate Runbook (`python-rl/configs/stage1b_b22_ab_*.toml`, `stage2_league_v2_b22.toml`, `eval_asymmetric_suite.py`):**
  ```bash
  # 1. Baseline asymmetric + 32x17 stalemate audit (pure MegaMek cc_w=0.0, 30/45 rounds)
  python-rl/venv/bin/python3 python-rl/eval_asymmetric_suite.py \
    --ckpt python-rl/model_objects/rl_d256_ca_b21_best.pt --matches 32 --selfplay-matches 32
  ```
- **Track B2.3b Verified Champion (`fedf4eb8b8`, `rl_d256_ca_b23b_best.pt` = `main_snap_009.pt`, `#1` BT `1243.7 ± 21.8`, `#1` Nash `0.450`, all 5 Rust anchors at `0.000` Nash):**
  - Strictly unseen `72`-map Rust H2H vs. `B2.1_Best`: **`52.3%`** (`17–14–33`, `64m mixed_heldout`) & **`53.1%`** (`1–0–15` undefeated, `16m 2sheet_heldout`); specialist calibration: `75.0%` `aggressive_swarm`, `62.5%` `hard_tactical` (Bias `+0.04 pp`), `62.5%` `cautious_sniper`, `56.2%` `ruthless_flanker`.
  - Authoritative live MegaMek `hard4` on strictly unseen official held-out maps (`--mirror-rosters --use-deployment --map-pool full_corpus`, `40/40` completed, `0` orphan JVMs): **`16–0` (`100.0%`, `2.47×` BV, `0.0%` Hold-Fire) UNDEFEATED on unseen `32×17` fair `4/5`**, **`11–5` (`68.8%`) on unseen `16×17` fair `4/5`** → **`84.4%` (`27–5`) combined fair `4/5`** (`+1.9 pp` over B2.1), and **`62.5%` (`5–3`, `1.47×` BV, `+8.0 pp` over B2.1)** beating uncompensated **Veteran `3/4`** on unseen `32×17` (`10/10 HARD_UTILITY`, `10/10 DEFAULT_HARD` across all 40 live games!).
- **Track B2.3 Tabula Rasa Mobile Foundation + Track B2.3b Population-Orthogonal Dual-Diversity & Pareto Convex-Hull Runbook (`python-rl/configs/*_b23.toml`):**
  - Uses coherent mobile `HardTactical` Stage 0 BC (`TMM = 1.01`, `50%` vs `Princess`), tournament-authentic training horizons (`max_rounds = 20, max_rounds_2sheet = 26`, keeping eval strictly at `30 / 45`), pure zero-sum `center_control_weight = 0.0`, and strictly Exploiter-only annealed Dual-Diversity (`exploiter_div_h2_coef = 0.015` RL-only Population-Mixture Prefix-RN Squared Hellinger $\log\bar{q}_m = \operatorname{logsumexp}_j(\log w_j + \log q_m^{(j)})$ excluding non-RL bot anchors + `exploiter_div_rff_coef = 0.003` Zero-Mean Centered Full-Graph $R_{180}$-Sym Random-GNN $\Delta z_t$ once-per-gen Cholesky RFF GP Posterior Std, `exploiter_div_anneal_frac = 0.65`, `anchor_prob = 0.35`, Exact Simplex-QP Pareto Convex-Hull Excess $d_{\text{CH}}^+$ graduation/rejection & pruning, Unexploited-Member Nash Focus, plus Gamescape Nuclear Norm $\|\mathbf{A}\|_*$ & Effective Rank telemetry):
  ```bash
  # Stage 0: Coherent Mobile HardTactical BC (2 x 60k = 120k demos, 20/26 rounds)
  python-rl/venv/bin/python3 python-rl/train_bc.py --config python-rl/configs/stage0_bc_b23.toml
  python-rl/venv/bin/python3 python-rl/train_bc.py --config python-rl/configs/stage0_bc_b23.toml \
    --load python-rl/model_objects/bc_d256_ca_b23_latest.pt --lr 2.5e-4 --seed 43

  # Stage 1 & 1B: Tabula Rasa Pure-IMPALA PBRS -> Pure-Sparse (cc_w=0.0, 20/26 rounds, upgraded authentic bots)
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage1_pbrs_b23.toml
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage1b_sparse_b23.toml

  # Gate 2: Stage 2 AlphaStar League v2 with Bitter-Lesson Dual-Diversity Exploiters (cc_w=0.0)
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage2_league_v2_b23.toml \
    --render-dashboard python-rl/model_objects/league_d256_ca_b23/dashboard.html
  ```
- **Track B2.4 Full 326-Unit IntroTech 3025/3039 Corpus & 1D CARA Risk Outer-Loop Meta-Controller (`4f994505d6`, `rl_d256_ca_b24_best.pt` = `main_snap_007.pt`, `#1` BT `1249.9 ± 42.7`, `GS = 3.86 (r=12.6)`, `XPlay = 92%`):**
  - Expands unit rosters `10.2×` (`--unit-pool full_3025` `275` clean armed train units across `105` chassis families vs. strictly chassis-disjoint `--unit-pool full_3025_heldout` `51` unseen chassis variants across `18` never-seen Mek/Vehicle families + `3` unseen Infantry platoons; proportional Quad scaling in `py_bindings.rs`, `team_sizes = "1,2,3,4,5"` adding crisp `1v1` Mek duels), and equips Stage 2 Exploiters with per-role non-stationary 1D RBF GP-UCB (`--exploiter-meta-mode gp_ucb --exploiter-meta-gamma 0.85 --exploiter-meta-ucb-beta 1.5`, `signal_var=0.09, noise_var=0.005`, 3-point warm-start $\eta \in \{+3.5, 0.0, -0.8\}$ → active GP-UCB at `g >= 4`, breach threshold $p^*(\eta) = \sigma(-\eta)$, `Main` strictly pure `+1/0/-1` `cc_w=0.0`).
  - **Verified Phase 2 Gains:** Both independent per-role GP-UCB samplers ranked `Breacher (+3.50)` #1 and converged on proactive `Skirmisher` (`eta = +2.025 / +1.725`) in Gen-4; on strictly unseen `51` chassis × `72` maps, `rl_d256_ca_b24_best.pt` beat `B2.3b Best` `54.7%` H2H (`6–3–23`), closed every unseen-chassis blind spot (`cautious_sniper +25.0 pp` to `56.2%`, `aggressive_swarm +18.8 pp` to `50.0%`, `heavy_swarm +10.9 pp` to `45.3%`), achieved **`65.6%` (`10.5/16`) live MegaMek double zero-shot** (`32×17` unseen maps × `51` unseen chassis, `4/4 DEFAULT`, `3/4 DEFAULT_HARD`), and set a **new all-time Veteran `3/4` live MegaMek record of `75.0%` (`6–2`, `2.90×` BV, `0` elimination losses, `0.2%` Hold-Fire, `+12.5 pp` over B2.3b)** on unseen `32×17`!
  ```bash
  # Zero-shot unseen-chassis + unseen-map diagnostics (Rust & live MegaMek)
  python-rl/venv/bin/python3 python-rl/eval_asymmetric_suite.py \
    --ckpt python-rl/model_objects/rl_d256_ca_b23b_best.pt --unit-pool full_3025_heldout --matches 32 --selfplay-matches 32
  python-rl/venv/bin/python3 python-rl/eval_critic_calibration.py \
    --ckpt python-rl/model_objects/rl_d256_ca_b23b_best.pt --unit-pool full_3025_heldout --map-size mixed_heldout --matches 16 --team-size 5

  # Phase 2 Warm-Start from B2.3b Best: 60u full_3025 Stage 1B -> 120u Stage 2 Meta-Risk League
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage1b_sparse_b24.toml
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage2_league_v2_b24.toml \
    --render-dashboard python-rl/model_objects/league_d256_ca_b24/dashboard.html
  ```
- **Track B2.5 (Stage 2A) Upstream `0.51.02.4` CASPAR Mutual-Support, Free-Form BV2 & Zero-Transition PLR (`configs/stage*_b25.toml`, `eval_fixed_ladder.py`):**
  - **Upstream MegaMek `0.51.02.4` + Live `--bot-engine caspar`:** Pins Total Warfare (`OptionsConstants.RULES_TW`), mirrors TW p. 102 Depth-1 water partial cover `+1` in `rust-sim/src/combat.rs`, starts `Caspar`'s `Precognition` thread in `PrincessOfflineTrainer.java` (`32–85s` per 5v5 `32×17` match, `0` bridge errors), and restores `level="error"` on bot loggers in `log4j2.xml`. Pre-B2.5 baseline (`rl_d256_ca_b24_best.pt` vs. live CASPAR `hard4` on unseen `32×17`): **`87.5%` (`7–1`, `5.70×` BV)** on `core32`, **`62.5%` (`10–6`, `1.44×` BV, `HARD_UTILITY=1/4`)** on strictly unseen 51-chassis `full_3025_heldout`!
  - **6th Rust Anchor (`rust_caspar_bot`), Free-Form BV2 (`freeform_bv_prob = 0.80`), & Zero-Transition PLR (`plr_replay_prob = 0.50`):** Ports upstream `SupportEnvelope`, `FormationGeometry`, `MutualSupportDeployment`, and `MutualSupportPathRanker` into `rust-sim/src/bot.rs` (`BotProfile::CasparMutualSupport`); adds `sample_freeform_bv2_lances` (`80%` independent `n0, n1 in {1..6}` within `<= 5%` skill-adjusted BV2 + `20%` exact mirror); and wires thread-safe `PLRLevelStore` (`training/plr.py`, ~32 B/level, pair-synchronized replay seeds, zero-cost antithetic pair-averaged PVL scoring directly from V-Trace targets).
  - **Verified RTX 5090 `unroll_len = 64` Thermal & Throughput Geometry (`M_eff = 6,144`):** Benchmarked on `full_3025` + `full_plus_random` + `freeform_bv_prob=0.80` (`collate_rust_obs_batch` pre-allocated optimization: **`5.69 ms` vs. `52.75 ms` PyG, `9.3×` faster**):
    - **`unroll_len = 64, chunks_per_update = 1, envs_per_step = 1, grad_checkpoint = false`** beat EVERY other arm on BOTH speed and thermals: **`129.3 SPS` sync (`47.5s/upd`), `13.06 GiB` VRAM, `52°C` peak (`145W`, `0` thermal pauses)** — matching the exact `64` graphs/slice footprint of B2.4 while **doubling V-Trace horizon `32 → 64`**! (By contrast, `grad_checkpoint = true` added `+35W` HGT recompute heat [`177–179W`], triggering `4–5` ThermalGuard pauses and dropping to `99–110 SPS`; `grad_checkpoint` remains available and exact-gradient-verified for larger future models in Track B2.6.)
  ```bash
  # Permanent Cross-Generational Fixed Benchmark Ladder (BT GLM + Nash across 6 Rust anchors)
  python-rl/venv/bin/python3 python-rl/eval_fixed_ladder.py \
    --unit-pools core32,full_3025_heldout --asymmetric-prob 0.50 --matches 16

  # Track B2.5 Phase 2 Warm-Start from B2.4 Best: 60u Free-Form+PLR Stage 1B -> 120u Stage 2 League
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage1b_sparse_b25.toml
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python-rl/venv/bin/python3 python-rl/train_rl.py \
    --config python-rl/configs/stage2_league_v2_b25.toml \
    --render-dashboard python-rl/model_objects/league_d256_ca_b25/dashboard.html
  ```
- **Canonical Track B2.1 Phase 2 Tabula Rasa Runbook (RTX 5090, `< 60°C` Thermal Guard):**
  ```bash
  # (Optional, already generated) Refresh procedural MegaMek map bank (300 clean maps in ~1.3s CPU)
  java -cp "megamek/build/install/MegaMek/lib/*" megamek.client.bot.rl.MapBankGenerator \
    --out python-rl/generated_maps --count-1sheet 150 --count-2sheet 150 --seed 20260401

  # Stage 0: Coherent Single-Mode BC (full+procedural+stitched corpus, gamma=1.0 MC Critic)
  python-rl/venv/bin/python3 python-rl/train_bc.py --config python-rl/configs/stage0_bc.toml

  # Stage 1: High-SNR Pure-IMPALA PBRS Warmup (M_eff=6,144, gamma=1.0 exact zero-rent telescoping)
  python-rl/venv/bin/python3 python-rl/train_rl.py --config python-rl/configs/stage1_pbrs.toml

  # Stage 1B: Pure-Sparse High-SNR Push (bv=kill=psi=0, gamma=1.0)
  python-rl/venv/bin/python3 python-rl/train_rl.py --config python-rl/configs/stage1b_sparse.toml

  # Stage 2: AlphaStar League v2 (BC-reset Exploiters w/ f_var + PBRS warmup, 5 archetype anchors, 96m/32m clone-free tournaments)
  python-rl/venv/bin/python3 python-rl/train_rl.py --config python-rl/configs/stage2_league_v2.toml \
    --render-dashboard python-rl/model_objects/league_d256_ca_b21/dashboard.html

  # Post-Training Diagnostics: Stratified 5-Archetype Critic Calibration on 72 Unseen Held-Out Maps
  python-rl/venv/bin/python3 python-rl/eval_critic_calibration.py \
    --ckpt python-rl/model_objects/rl_d256_ca_b21_nash.pt --map-size mixed_heldout --matches 32 --team-size 5
  ```

### Stage 0 — Behavioral Cloning (`python-rl/train_bc.py`)
- **Pure Teacher-Forcing CE + Scalar MC Critic MSE (Coherent Single-Mode Teacher):** Use balanced `1v1..5v5` trajectories from `rust-sim` with **`--bot-profile princess`** (the single coherent `DEFAULT` policy) during Stage 0 BC — NOT `princess_varied`, because imitating contradictory unobserved personalities inflates irreducible Bayes entropy. Then switch to **`--bot-profile princess_varied`** (`2/16 DEFAULT`, `4/16 HARD_TACTICAL`, `3/16 AGGRESSIVE_SWARM`, `2/16 RUTHLESS`, `3/16 CAUTIOUS_SNIPER`, `1/16 PIRATE`, `1/16 COHESIVE_LANCE`) for Stage 1/2 RL.
- **Avoid `--winners-only` on Large Scale Mixes:** Prefer multi-chunk fresh datasets (`55k` samples/chunk, `batch_size=128`, `lr=6e-4 -> 3.5e-4 -> 2e-4`, each chunk `< 240s`).
- Example command:
  ```bash
  python-rl/venv/bin/python3 python-rl/train_bc.py \
    --preset extended --team-sizes 1,2,3,4,4,5,5 --bot-profile princess \
    --samples 55000 --num-envs 64 --epochs 3 --batch-size 128 --lr 6e-4 \
    --hidden-dim 256 --num-latent-queries 48 --hgt-stages 4,2 \
    --checkpoint python-rl/model_objects/bc_d256.pt
  ```

### Stage 1 — Long-Horizon Pure 1-Pass Macro-Level IMPALA V-Trace (`python-rl/train_rl.py --stage stage1`)
- **Unified Sync/Async Engine (`training/impala_engine.py` + `training/backends.py`):** Supports `--backend rust|megamek`, `--max-lag 0` (exact sync on-policy, `rho == 1.0`) and `--max-lag 1` (double-buffered chunk-boundary permit-paced pinned-RAM async prefetch, zero disk I/O, zero mid-unroll weight mutation, learner-evaluated $V_{\omega_k}(g_T)$, `p10(rho) = 0.972–0.983`), and exact **unclipped Prefix Radon–Nikodym Macro-Action Entropy** (`entropy_clip_rho=None`, `mu_step_log_probs`). Legacy disk-queue scripts (`impala_master.py`, `impala_worker.py`, `self_play_orchestrator.py`) have been retired.
- **Zero PPO Surrogates, Zero TP, Exact Zero-Sum PBRS:** All PPO code (`ppo_clip`, `target_kl`, multi-epoch V-Trace) has been removed. Every unroll is consumed **exactly once** under exact Espeholt V-Trace (`rho_bar=1.0, c_bar=1.0`), with exact Ng–Harada–Russell / Devlin–Kudenko zero-sum **Potential-Based Reward Shaping** ($\gamma \Phi(g') - \Phi(g)$ with $\Phi(g_{\text{term}}) \equiv 0$, anchored to RL-step boundaries via `last_policy_phi`, smoothly annealed to `bv=0.0, kill=0.0` pure sparse win/loss). Under `max_lag <= 1`, online excursion `w(g) = 1` is justified via Liu et al. (2019, `arXiv:1904.08473` Theorem 2); reserve OPPOSD density-ratio estimation strictly for future high-reuse/offline MegaMek replay.
- **Critical Pure-IMPALA Guardrails — High-SNR Multi-Chunk `M_eff = 6,144` Accumulation + Borkar MTSA Reverse KL:**
  - Never step sequentially across disjoint chunks of the same unroll without `--accum-chunks`: taking multiple unclipped AdamW steps on stale rollouts multiplies effective LR per rollout and triggers Jensen attenuation against deeper multi-weapon alpha strikes.
  - **Recommended Track B2.0 High-SNR Config (`M_eff = 6,144`):** Combine `--num-envs 96 --unroll-len 32 --chunks-per-update 2 --envs-per-step 4 --batch-size 128 --accum-chunks --max-lag 1 --paired-mirror-train --max-gpu-temp 54` (`6,144` antithetic paired-mirror transitions per single AdamW step via `learn_from_chunks`, unified `(M_eff)` global `(adv_mean, adv_std)`, `infer_microbatch_size=64` `no_grad` rollout inference, intra-update `< 60°C` thermal guard every 12 slices, peak VRAM `26–29.7 GiB`, GPU `49–51°C`, `rho=1.000 / p10=0.967–0.988`).
  - **Borkar MTSA + Exact Prefix-RN Moving-Anchor Reverse KL:** Use `critic_lr_mult = 2.5–3.0` (fast critic timescale) and Polyak-EMA magnetic anchor `--kl-coef 0.005–0.012 --ref-ema-alpha 0.08–0.15` (vanishes identically at fixed point $\theta = \theta_{\text{ref}}$).
  - **Tactical Counterfactual Triage Gate (`python-rl/eval_tactical_probes.py`):** After any training run, compare `--ckpt` vs `--baseline` across all 7 controlled counterfactual probes (Cover, TMM, Rear-Arc Flanking, Height-1 `Schrek` Ridge LOS, Pilot-Skill GATOR Calibration, Within-Lance `3/4` vs `5/6` Focus-Fire, and Height-1 Deployment Sightlines) in ~5s on GPU.
  - **Empirical Track B2.0 3-Stage Tabula Rasa Recipe (`bc_d256_ca_b20.pt` → `stage1_prior` → `stage1b_latest` → `rl_d256_ca_b20_best.pt`):**
    1. **Stage 0 Coherent BC (`2 × 55k = 110k` demos, `5` ep/chunk, `lr=5e-4 → 2.5e-4`):** Reached **`val_CE = 0.3250, val_Top1 = 89.22%, val_Top3 = 97.07%`** (`+4.0 pp` over B1.9's 220k BC) and **`47.9%` (`192m`)** vs `princess_varied` straight out of BC (`+15 pp` vs B1.9).
    2. **Stage 1 PBRS (`100` updates / `614k` steps, `M_eff=6,144`, `lr=1.0e-4`, `critic_lr_mult=2.5`, `kl=0.012`, `ref_ema=0.08`, `bv:0.15→0`, `kill:0.50→0`, `psi=0.15`, `gamma=0.999`):** Rapidly activates Critic + Height-1 LOS (`55.2%` 96m best).
    3. **Stage 1B Pure-Sparse Push (`160` updates / `983k` steps, `M_eff=6,144`, `lr=2.0e-4`, `critic_lr_mult=3.0`, `kl=0.005`, `ref_ema=0.15`, `bv=0, kill=0, psi=0`, `gamma=0.999`):** Clean monotonic climb to **`61.5%` (192m PV `sd=T`, `32×17 = 66.0%`)** & **`60.4%` (96m HT `sd=T`)**.
    4. **Stage 2 3-Role Pure-Sparse Nash League (`40` Main / `80` total updates / `492k` steps, `M_eff=6,144`, `anchor_prob=0.30, mirror_prob=0.25, crossplay_matches=24`):** Produced **`league_exploiter_gen01` (`rl_d256_ca_b20_best.pt`, `1293.7` Elo #1, `62.8%` across 384 Rust games, `64.6%` 192m PV `sd=T`, `65.6%` [21–11] Equal-`4/5` H2H vs B1.6 Nash)** and **`89.1%` (`28.5–3.5`, `9.54×` BV on unseen `32×17` at `93.8%` [15–1], `8/8 HARD_UTILITY`)** across 32 live authoritative MegaMek `5v5` Combined Arms `hard4` games!
  - **Known League Dynamics Watch-Out (Next Iteration Focus):** In both B1.9 and B2.0, `league_exploiter_gen01` consistently outperformed `main` (`1293.7` vs `1226.0` Elo) because `league_exploiter` trains against the diverse frozen League + anchors (`kl=0.008`, `lr=1.2e-4`) whereas `main` drifts toward ultra-static woods-camping (`cov=88–90%, TMM=0.34`, exposing it to `0/4` vs Veteran `3/4` `AGGRESSIVE_SWARM` on tight `16×17`). When pushing past `1350+` Elo, raise anchor/exploiter pressure on `main`, include `AGGRESSIVE_SWARM`/rush opponents in Rust anchors, and avoid over-weighting `main` mirror play.
- Example command:
  ```bash
  python-rl/venv/bin/python3 python-rl/train_rl.py \
    --stage stage1 --backend rust --max-lag 1 --preset extended \
    --team-size 4 --team-sizes 1,2,2,3,3,4,4,5,5 --bot-profile princess_varied \
    --num-envs 48 --unroll-len 32 --stage1-updates 36 --batch-size 128 \
    --envs-per-step 8 --accum-chunks --trace-lambda 0.95 --gamma 0.996 \
    --normalize-adv --lr 7.0e-5 --const-lr --resume-optimizer \
    --entropy-coef 0.0001 --critic-coef 1.0 \
    --bv-weight 0.15 --bv-weight-final 0.15 --kill-weight 0.50 --kill-weight-final 0.50 \
    --psi-prob 0.25 --eval-every 36 --eval-matches 64 --eval-zero-shot-4v4 --eval-5v5 \
    --load python-rl/model_objects/bc_d256_latest.pt \
    --checkpoint python-rl/model_objects/rl_d256.pt
  ```

### Stage 2 — AlphaStar-Style 3-Role Dense Cross-Play Nash Self-Play League (`python-rl/train_rl.py --stage league --league-mode nash`)
- Optimize pure sparse win/loss (`--bv-init 0.0 --bv-final 0.0 --kill-init 0.0 --kill-final 0.0`) via `NashLeagueCoordinator` (`training/league.py`) across `main`, `main_exploiter`, and `league_exploiter` (`--role-weights main=2,main_exploiter=1,league_exploiter=1`), resetting graduated Exploiters cleanly back to `--exploiter-prior`, sampling **per-env episode-bound opponent mixtures** (`SnapshotGPUCache`, 3-slot stratified PFSP palette preserving unbiased marginal $p_{\text{PFSP}}$), running **cached one-time stationary CRN snapshot-vs.-snapshot cross-play (`--crossplay-matches 24`, 12 mirrored pairs)** so Regret Matching+ Empirical Nash and `_prune_snapshots()` operate on a dense (`98%+`) low-variance non-transitive payoff matrix, and logging dual-layer PayoffMatrix + anchored Bradley–Terry Elo $\pm$ 95% Fisher CI + `crossplay_coverage` + zero-overhead tactical telemetry (`cover_rate`, `focus_fire_rate`, `mean_tmm`) + EWMA bias–variance diagnostics (`pfsp_lag_mae`, `pfsp_weight_tv`) to `<league-dir>/league_history.jsonl`.
- **Empirical Pure-Sparse League Guardrails (Track C1.5 + B1.5 Calibrated):**
  - Keep `Main` LR disciplined (`--lr 2.0e-5 – 3.5e-5` during 3-role ascent, cosine-annealed down to `8.75e-6` or `3.5e-6` in the final chunk) and `Exploiter` LR at **`--exploiter-lr 3.0e-5 – 3.5e-5`** (higher `4.5e-5 – 5.0e-5` causes pure-sparse Elo oscillation on long 4v4/5v5 horizons).
  - **Calibrated Thresholds & Online EWMA Discount:** Use **`--main-exploiter-threshold 0.55 --league-exploiter-threshold 0.60 --online-payoff-decay 0.98 --crossplay-matches 24`** (verified in Track B1.6's 160-Main-update multi-mapsheet fair-CA run: 5 organic threshold Exploiter graduations, `XPlay = 98.5%`, `BT_Elo = 1353.9 ± 64.7` [`+76.4` Elo over B1.5], `NashW = 0.438`, and live MegaMek `--mirror-rosters` `5v5` Combined Arms `hard4` reaching **`87.5%` [`14–2`, `6.26×` BV] on `16×17`**, **`68.8%` [`11–5`, `0` elimination losses] on unseen `32×17`**, **`78.1%` [`25–7`, 95% CI `[61.2%, 89.0%]`] combined**, and **`10–0` (`100%`) vs. `HARD_UTILITY`** across all 40 live games).
  - **NEVER Use Short Mid-Stage Process Restarts (Right-Censoring Guardrail — Decisions 1–3):** BattleTech wins take ~26–30% more macro-steps than losses (`EpLen(W/L) = 148–151 / 111–123`). Restarting Stage 2 every 4–8 updates truncates in-flight winning matches at `128` Main / `64` Exploiter steps, inverting online payoffs (`main vs main_snap_000`: `39.7%` censored vs. `52.0%` raw / `58.1%` EWMA clean), suppressing Exploiter graduations (`0 → 4`), and misallocating PFSP weights. Always run Stage 1 and Stage 2 inside **ONE persistent continuous process** (relying on `enforce_gpu_thermal_guard(--max-gpu-temp 54)` for `< 60°C` GPU safety) with final shutdown **`drain_in_flight_episodes()`** (`0.0%` tail censoring), **`psi_prob = 0.0`** default in Stage 2 League (with structural `from_psi` outcome isolation in `EpisodeOutcome` whenever PSI is enabled in Stage 1), full **Exploiter graduation flush** (`pool.stop → clear_psi_pool → reset_backend → pool.start`), and `max_guard = 48*T + 64 = 1600` loud hang detection.
  - **In-Process CRN Deterministic Tournaments & Checkpoint Selection:** Run periodic full Common-Random-Number (fixed-seed) deterministic round-robin tournaments cleanly inside the continuous league (`--tournament-every 40 --eval-matches 48 --tournament-matches 16 --tournament-top-k 6 --crossplay-matches 24`) and render the standalone HTML proof dashboard with `python-rl/render_league_dashboard.py` (which plots `DetElo` strictly on full tournaments and keeps stochastic `temp=1.0` online rollout Elo OFF by default). Prefer selecting the canonical deployment checkpoint by **#1 stationary dense-crossplay Bradley–Terry Elo** (e.g., `main_snap_007`, `DetElo = 1233.9`) over a single noisy 16-match fixed-seed eval peak (`u=80`).
  - Follow 3-role Gen-1 Exploiter graduations with a `3,4,4,5,5`-focused final `Main` cosine polish (`--league-mode elo --anchor-prob 0.40 --mirror-prob 0.15 --lr 1.5e-5 -> 3.5e-6`) against the full frozen pool (including graduated Exploiters). Under identical `184`-update budgets from `rl_d256_stage1_prior.pt`, Track C1.5 raised `4v4` conditioned cover rate by **`+9.0 pp` (`84.1%` vs. `75.1%`)** and achieved **`90.0%` (`36/40`, `8.63×` BV)** live `hard4` (`HARD_UTILITY 10/10`, `DEFAULT_HARD 9/10`, `AGGRESSIVE_SWARM 9/10`, `DEFAULT 8/10`), **`100.0%` (`16/16`, `30.74×` BV)** undefeated live `5v5 hard4`, and **`75.0%` (`6/8`, `4.67×` BV)** vs. Veteran `3/4` `DEFAULT_HARD` (double Track C1's `37.5%`).

## 3. Live Headless MegaMek Validation Hygiene (`eval_princess_gauntlet.py`)
1. **Always rebuild MegaMek dist after Java changes:** `./gradlew :megamek:compileJava :megamek:installDist`.
2. **Authentic & Harder Princess Settings (`RLHeadlessRunner.java` + `PrincessOfflineTrainer.java`):** `autoFlee=false`, `forcedWithdrawal=false`, `destinationEdge=NONE`. Supports `--princess-suite hard4` (`DEFAULT`, `DEFAULT_HARD`, `HARD_UTILITY` [`experimental=true` `UtilityPathRanker` + `SwarmContext`], `AGGRESSIVE_SWARM`) and `--princess-suite varied6`, plus `--princess-skill 3/4` for Veteran anti-brittleness stress testing.
3. **Mirrored Lance Pairs (`1v1..5v5`) & Clean Official Boards:** Always evaluate even match counts with `--preset extended` on official `16x17` boards (`-board`) and report **95% Wilson CI**, per-profile WR (specifically calling out `DEFAULT` and `HARD_UTILITY`), surviving BV ratio, greedy `beam=1` Hold-Fire %, and `0` bridge errors.
4. **Always Use `--beam-width 1` (Default) Under Schema `1.0` (`DECLARE_FIRE`):** Greedy `beam=1` avoids beam search's length bias against deeper multi-weapon alpha strikes and runs ~20% faster.
5. **Zero Orphan JVMs:** After any gauntlet wave, confirm `pgrep -af megamek.MegaMek || true` returns empty.
6. **Command Templates (`<= 240s` wave):**
   ```bash
   # Primary Fair-Skill Gate: 5v5 Combined Arms + Deployment on Unseen 32x17 (--mirror-rosters)
   python-rl/venv/bin/python3 python-rl/eval_princess_gauntlet.py \
     --checkpoint python-rl/model_objects/rl_d256_ca_b20_best.pt \
     --preset combined_arms --map-size 2sheet_heldout --mirror-rosters --use-deployment \
     --team-size 5 --matches 16 --workers 4 --device cuda --beam-width 1 \
     --princess-suite hard4 --max-rounds 45 --timeout 280

   # 1-Sheet Fair-Skill Gate: 5v5 Combined Arms + Deployment on 16x17 (--mirror-rosters)
   python-rl/venv/bin/python3 python-rl/eval_princess_gauntlet.py \
     --checkpoint python-rl/model_objects/rl_d256_ca_b20_best.pt \
     --preset combined_arms --map-size 1sheet --mirror-rosters --use-deployment \
     --team-size 5 --matches 16 --workers 4 --device cuda --beam-width 1 \
     --princess-suite hard4 --max-rounds 30 --timeout 260

   # Live Headful GUI Exhibition (5v5 Combined Arms + Deployment on Standard 2-Sheet 32x17)
   python-rl/venv/bin/python3 python-rl/watch_live_match.py \
     --checkpoint python-rl/model_objects/rl_d256_ca_b20_best.pt \
     --preset combined_arms --map-size 2sheet --mirror-rosters --use-deployment \
     --team-size 5 --princess-profile DEFAULT_HARD --turn-delay-ms 650
   ```

## 4. Verification Checklist Before Any Commit
```bash
export PATH="$HOME/.cargo/bin:$PATH"
(cd rust-sim && cargo test --release && cargo kani)
VIRTUAL_ENV="$PWD/python-rl/venv" python-rl/venv/bin/maturin develop --release -m rust-sim/Cargo.toml
./gradlew :megamek:compileJava :megamek:installDist
python-rl/venv/bin/python3 python-rl/validations/test_unified_architecture.py
python-rl/venv/bin/pytest python-rl/validations/test_agent_and_trainer.py python-rl/validations/test_schema_parity.py -q
python-rl/venv/bin/pytest python-rl/validations/test_rust_megamek_parity.py -m "oracle or bisimulation" -q
```
