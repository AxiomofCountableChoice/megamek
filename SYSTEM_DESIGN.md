# BattleTech RL AI: System Design & Implementation Reference

## 1. System Architecture Overview

The system decouples **high-throughput simulation and training** (`rust-sim/` + `python-rl/training/`) from **MegaMek live deployment** (`RLTensorBuilder.java` + `RLBotClient.java`) behind a single canonical tensor contract ([`schema/state_schema.json`](schema/state_schema.json), `"schema_version": "1.0"`), engineered for a 16-thread desktop CPU + NVIDIA RTX 5090 (32 GB VRAM):

* **Training Engine (`rust-sim/`):** A formally verified **TRO 3025 Ground Combined Arms** Classic BattleTech engine (Biped & Quad Mechs, Tracked/Wheeled/Hover Vehicles, Foot/Motorized/Jump Conventional Infantry, Alternating Edge Deployment, Backwards & Lateral Movement) written in Rust with PyO3 + Rayon bindings. It loads authentic MegaMek `.mtf` Mechs, `.blk` Vehicles/Infantry, and `.board` maps from `../mm-data`, augments every board with its exact **$R_{180}$ odd-q automorphism**, runs parallel `1v1..6v6` mixed-force games in RAM ($\ge 10{,}000$ bot steps/sec), clones mid-game snapshots in microseconds for in-memory PSI, and passes zero-copy contiguous NumPy/PyTorch tensors directly to the RTX 5090 learner—used for **all** trajectory generation while keeping RL training **100% model-free** (no rollback/oracle lookahead).
* **Unified Sync/Async Training Library (`python-rl/training/` + CLIs):** Decomposes Stage 0 BC (`train_bc.py`) and unified Sync/Async Pure 1-Pass Macro-Level IMPALA V-Trace + Prefix Radon–Nikodym Entropy RL & 3-Role AlphaStar Nash Self-Play League (`train_rl.py`) over shared primitives (`backends.py`, `impala_engine.py`, `league.py`, `vtrace.py`, `common.py`, `bc.py`, `rl_loops.py`).
* **Verification Harness (`RLParityOracle.java` + `GoldenTraceRecorder.java` + `parity_diagnostics.py`):** 4-Layer verification pipeline combining AWS Kani SMT proofs inside Rust with zero-tolerance differential oracle queries, `TapeMMRandom` golden trace replay, and `atol=1e-6` Layer 4 neural tensor & geometric `edge_attr` parity.
* **Live MegaMek Deployment & Validation Bridge (`RLTensorBuilder.java` + `RLBotClient.java` + `RLDataPipeline.java` + `eval_princess_gauntlet.py`):** Implements the identical `1.0` Combined-Arms schema (`hex:16, unit:100, weapon:23, global_context:12, action:18`, plus $SE(2)$-invariant `LOSTarget:7` & `LOSThreat:7` `edge_attr`, live `GamePhase.DEPLOYMENT`, and persistent Tank turrets) directly in Java with **zero runtime dependency on `rust-sim`**, reserved strictly for Layer 2–4 parity verification, held-out harder-Princess validation gauntlets (`hard4` + Veteran `3/4` stress tests), and live play.

```mermaid
flowchart TD
    SCHEMA["schema/state_schema.json<br/>(Canonical 1.0 Shared Contract)"]

    subgraph RustSim["rust-sim/ (Rust + PyO3 + Rayon, 16 CPU Threads)"]
        ENVS["VecBattleTechEnv<br/>(Parallel 1v1..5v5 + R_180 Board Flips)"]
        PSI["In-Memory PSI Pool<br/>(Microsecond GameState::clone)"]
        BOT["Rust Tactical Heuristic Bot<br/>(PrincessVaried: 3/8 DEFAULT + 2/8 HARD_TACTICAL + 3/8 Modes)"]
    end

    subgraph TrainingPkg["python-rl/training/ + CLIs (RTX 5090 GPU, <60°C Thermal Guard)"]
        NET["MegaMekAgent (15.41M @ d=256, K=48)<br/>(Geometric HGT + Perceiver + AttentionPooledCritic + MoveCandidateUnitCrossAttn Pointer)"]
        CLIS["train_bc.py | train_rl.py | distill_policy.py"]
        VT["training/impala_engine.py + vtrace.py + league.py<br/>Unified Sync/Async M_eff=6144 Pure 1-Pass IMPALA + Prefix-RN Entropy/KL + 3-Role Nash League"]
    end

    subgraph Verify["4-Layer Verification Pyramid"]
        KANI["Layer 1: AWS Kani SMT + proptest"]
        ORACLE["Layer 2: RLParityOracle.java"]
        TRACE["Layer 3: GoldenTraceRecorder + TapeMMRandom"]
        PARITY["Layer 4: test_schema_parity.py (atol=1e-6)"]
    end

    subgraph MegaMekLive["MegaMek JVM (Validation & Live Play Only)"]
        MM["RLTensorBuilder + RLBotClient + RLDataPipeline<br/>(eval_princess_gauntlet.py & Live Play)"]
    end

    SCHEMA -.-> RustSim
    SCHEMA -.-> TrainingPkg
    SCHEMA -.-> MegaMekLive

    ENVS <-->|Zero-Copy NumPy/Torch Tensors| NET
    PSI -.-> ENVS
    BOT <--> ENVS
    CLIS --> VT --> NET

    KANI --> PARITY
    ORACLE --> PARITY
    TRACE --> PARITY
    RustSim --> PARITY

    NET -->|Trained 1.0 Checkpoint| MM
```

---

## 2. Complete End-to-End Neural Architecture (`MegaMekAgent`)

```mermaid
flowchart TD
    subgraph Inputs["Graph Inputs (state_schema.json v1.0)"]
        XH["Hex Nodes<br/>(N_H, 16) — Centered [-1, 1]"]
        XU["Unit Nodes<br/>(N_U, 100) — Full Combined-Arms Sigma-Algebra + is_deployed"]
        XW["Weapon Nodes<br/>(N_W, 23) — 8-dim Loc + Burst/Infantry"]
        CTX["Global Context p_t<br/>(B, 12) — Bounded turn/300"]
        E28["28 Bidirectional Typed Edges<br/>+ SE(2) edge_attr (LOSTarget:7, LOSThreat:7)"]
    end

    subgraph Encoder["Shared Geometric Encoder (12.34M @ d=256, K=48)"]
        PROJ["Per-Type Projection<br/>LayerNorm -> Linear -> d"]
        HGT1["Stage 1: 4x Geometric Pre-Norm ResidualHGTLayer<br/>(Fused R_180 hexAdj + SE(2) edge_attr + Rel-Deg Softmax)"]
        PRPW["Interstitial Perceiver RPW<br/>Read(K=48 over all nodes) -> 2x SelfAttn -> Gated Write"]
        HGT2["Stage 2: 2x Geometric Pre-Norm ResidualHGTLayer<br/>(Fused R_180 hexAdj + SE(2) edge_attr + Rel-Deg Softmax)"]
        PFIN["Final Perceiver Read<br/>Read(K=48) -> 1x SelfAttn -> Z_latent (B, 48, d)"]
        CMLP["Context MLP<br/>LN(12) -> d -> GELU -> d -> z_ctx (B, 1, d)"]
        MEM["Shared Latent Memory M_t<br/>[Z_latent ; z_ctx] (B, 49, d)"]
    end

    subgraph Critic["AttentionPooledCritic (0.53M @ d=256)"]
        VQ["4 Learned Value Queries Q_val (4, d)<br/>Pre-Norm Cross-Attention over M_t -> (B, 4, d)"]
        VFLAT["Residual + Flatten (B, 4d) -> Linear(4d, d)<br/>-> LayerNorm -> GELU -> Linear(d, 1)"]
        VOUT["Scalar Value V(g_t)<br/>(B, 1) — MSE vs Pure Macro V-Trace v_t"]
    end

    subgraph Actor["ActionConditionedPointer Actor (2.54M @ d=256)"]
        ACT_IN["Pure Atomic Action Tree Nodes x_a (N_A, 18)<br/>11 one-hot (incl. DECLARE_FIRE) + 7 atomic cont."]
        GATHER["3-Slot Node Gather<br/>H_srcUnit + H_target(hex/unit) + H_weapon + x_a"]
        AMLP["ActionMLP<br/>Linear(3d+18, d) -> LN -> GELU -> Linear(d, d) -> e_a"]
        MCA["MoveCandidateUnitCrossAttention (0.554M, fp32)<br/>MOVE_HEX/MOVE_PATH <-> Live Units via 11-dim SE(2) r_{a,j}<br/>+ Factored Edge Attn + FFN + out_norm -> e_a'"]
        HIST["Causal Action History<br/>[START, e_{a_0}+h_heat, ..., e_{a_{k-1}}+h_heat] + PosEnc"]
        TDEC["2-Layer Causal TransformerDecoder<br/>Cross-Attending to M_t (B, 49, d) -> s_k (B, d)"]
        PTR["Scaled Bilinear Pointer (fp32)<br/>Logits(zeta) = (s_k W_ptr e_zeta) / sqrt(d)<br/>Masked Softmax over Legal Children C(a_{k-1})"]
    end

    XH & XU & XW --> PROJ
    PROJ --> HGT1
    E28 --> HGT1 & HGT2
    HGT1 --> PRPW --> HGT2
    HGT2 --> PFIN
    CTX --> CMLP
    PFIN & CMLP --> MEM

    MEM --> VQ --> VFLAT --> VOUT

    HGT2 --> GATHER & MCA
    ACT_IN --> GATHER --> AMLP --> MCA
    MCA --> HIST --> TDEC
    MEM --> TDEC
    TDEC & MCA --> PTR
```

---

## 3. 4-Layer Verification Pipeline

1. **Layer 1 — Internal Formal Verification (`rust-sim/src/invariants.rs`, `kani_proofs.rs`):**
   * Compile-time newtypes (`HexIdx`, `Facing(0..6)`, `Location(0..8)`, `Phase`) eliminate illegal states by construction.
   * **AWS Kani (`cargo kani`)** proves 10 SMT harnesses over *all* symbolic inputs (zero panics/overflows, symmetric bounded `intervening_hexes`, gap-free 6-sector firing arcs, acyclic $\le 3$-hop damage-transfer DAG, bounded monotonic cluster tables, and exact $R_{180}$ hex-coordinate involution).
   * `GameState::verify_invariants()` runs inductively across randomized rollouts.
2. **Layer 2 — Pure-Function Differential Oracle (`RLParityOracle.java`):**
   * Headless stdin/stdout JSON-Lines CLI calling MegaMek's live classes (`MekFileParser`, `Board`, `LosEffects`, `ShortestPathFinder`, `WeaponAttackAction`, physical actions, `MekBVCalculator`).
   * **Pass Gate:** 0 mismatches across 348 Level-1 `.mtf` Mechs, clean `16x17` `.board` maps, LOS/cover, pathfinding, GATOR breakdowns, and physical attack checks.
3. **Layer 3 — Princess-vs-Princess Golden Trace Replay & Monte Carlo Proof (`TapeMMRandom.java` + `GoldenTraceRecorder.java`):**
   * Replays full recorded IntroTech Princess-vs-Princess trajectories through `rust-sim` with First-Divergence Diagnostic Cards + 50,000-trial Monte Carlo KS/$\chi^2$ checks ($p > 0.01$).
4. **Layer 4 — End-to-End Neural Tensor Uniformity (`test_schema_parity.py`):**
   * Hydrates 15 diverse mid-game scenarios + live headless MegaMek TCP matches through both Java `RLTensorBuilder` and `rust-sim`, asserting `torch.allclose(..., atol=1e-6)` on all node tensors, 28 edge types, Canonical Action Tree tensors (`DECLARE_FIRE`), and `MegaMekAgent` logits/values.

---

## 4. Module Layout

### 4.1 `rust-sim/` Crate Layout
| Module | Responsibility |
| :--- | :--- |
| `src/types.rs` | Newtypes (`HexIdx`, `Coords`, `Facing`, `Location`, `UnitClass`, `GroundMoveMode`, `WeaponKind[17]`, `InfantryWeaponKind`, `TankCrit`, `CritSlot`) & exact Biped/Quad/Vehicle/Infantry lookup tables |
| `src/mtf.rs`, `src/blk.rs` & `src/bv.rs` | MegaMek `.mtf` (Biped + Quad) & `.blk` (Tracked/Wheeled/Hover Vehicles + Conventional Infantry) parsers and exact 3025 BV calculator |
| `src/board.rs` & `src/los.rs` | MegaMek `.board` parser, clean ground-map filter (`is_clean_v1`), on-the-fly `Board::stitch_horizontal` 2-sheet combiner ($>1.16\text{M}$ unique `32×17` boards), hex math, exact LOS, woods, and partial cover |
| `src/movement.rs` | Exact Walk/Cruise (Forward + Backwards) / Run / Flank / Jump / Quad Lateral Shift Dijkstra pathfinder, combined-arms stacking, Hover water-gliding, `START_W`/`START_E` Deployment options, TMM, and PSR triggers |
| `src/combat.rs` | Biped twist & persistent $C_6$ Tank turret arcs, GATOR to-hit, Quad/Vehicle/Infantry hit & damage tables, Vehicle motive & crit tables, anti-infantry burst damage, ammo explosions |
| `src/physical.rs` & `src/heat.rs` | Punch/Kick/Push resolution, target/self PSRs, heat dissipation, heat scale, shutdown/ammo checks, End Phase |
| `src/state.rs` & `src/action_tree.rs` | Full phase state machine (`Clone` in $\mu\text{s}$), zero-sum BV + Lanchester kill rewards, canonical `StateGraph` + `DECLARE_FIRE` `ActionTree` builder |
| `src/invariants.rs` & `src/kani_proofs.rs` | `verify_invariants()`, `proptest` fuzzers, and 10 `#[kani::proof]` SMT harnesses |
| `src/bot.rs` | Fast Princess & CASPAR tactical heuristic bot with 6 explicit League archetype anchors (`princess_varied`, `hard_tactical`, `caspar`, `aggressive_swarm`, `ruthless_flanker`, `cautious_sniper`) + `princess` (`DEFAULT`) |
| `src/matchup.rs` | Physics-derived 6-archetype asymmetric Combined-Arms sampler + completely Free-Form BV2 independent `1..6` force sampler (`sample_freeform_bv2_lances`, `<= 5%` adjusted BV2) |
| `src/py_bindings.rs` | PyO3 + Rayon `BattleTechEnv` / `VecBattleTechEnv` (`1v1..6v6`, `stitch_prob`, `asymmetric_prob`, `freeform_bv_prob`, deterministic PLR `pair_seed` replay API) returning zero-copy NumPy arrays + `extract_obs_from_parity_json` + `inspect_clean_board` + `inspect_clean_unit` |

### 4.2 `python-rl/` Package & CLI Layout
| File | Responsibility |
| :--- | :--- |
| `models/encoder.py`, `actor.py`, `agent.py` | Multi-stage Relation-Degree-Balanced Geometric HGT (with optional `grad_checkpoint` across `ResidualHGTLayer` blocks) + Interstitial Perceiver Encoder (`M_t`), `AttentionPooledCritic` (`4` value queries), and `ActionConditionedPointer` with `MoveCandidateUnitCrossAttention` (`0.554M`, `out_norm`, `fp32` scoring) (`MegaMekAgent`, `15.41M` @ `d=256`) |
| `state_parser.py`, `rust_env_adapter.py`, `rewards.py`, `env.py` | Bit-exact `1.0` PyG `HeteroData` builders for MegaMek TCP and `rust_sim` (pre-allocated zero-fragmentation edge collation), plus zero-sum `RewardCalculator` (`beta_bv`, `beta_kill`, `beta_vp`) |
| `training/config.py` + `configs/*.toml` | Stdlib-`tomllib` strictly validated typed hyperparameter configs (`stage0_bc*.toml`, `stage1*_b25.toml`, `stage2_league_v2_b25.toml`) + CLI override / `--dump-config` + `resolve_device` |
| `training/common.py` | Asset presets, `discover_clean_board_corpus` (`500` `16×17` + `165` `32×17` train; `72` `mixed_heldout` unseen), `discover_clean_unit_corpus` (`full_3025` `275` train / `full_3025_heldout` `51` strictly unseen chassis), cosine/linear annealing, `compute_weight_norm`, active `< 60°C` `enforce_gpu_thermal_guard`, atomic `1.0` checkpoint save/load, Rust-bot evaluator, HTML replay export |
| `training/backends.py` | Unified `BatchedEnvBackend` protocol (`RustSimBackend` w/ `freeform_bv_prob` + PLR `pair_seed` API + concurrent `MegaMekSocketBackend` JVM pool supporting `--bot-engine princess\|caspar`) |
| `training/plr.py` | Zero-Transition Prioritized Level Replay (`PLRLevelStore`): deterministic `pair_seed` store (~32 B/level), antithetic pair-averaged PVL scoring, rank-based score + linear staleness mixture, JSON resume |
| `training/impala_engine.py` | Unified Sync (`max_lag=0`) / Async (`max_lag>=1`) In-Memory IMPALA Engine (`RolloutChunk` pinned host-RAM queues, chunk-boundary replica sync, `learn_from_chunks` `M_eff = 6,144` exact gradient accumulation, zero-cost per-env PVL extraction & pair-synchronized PLR seed arming, Borkar MTSA `critic_lr_mult` + Polyak-EMA Prefix-RN Reverse KL, Prefix-RN `mu_step_log_probs`, per-env episode-bound opponent mixtures + microbatched `SnapshotGPUCache(max_cached=28)`, intra-update `< 60°C` thermal guard, zero-overhead `TacticalTelemetry`) |
| `training/league.py` | AlphaStar League v2 (`Main`, `MainExploiter` w/ $f_{\text{var}}$, `LeagueExploiter`, 6 archetype anchors incl. `rust_caspar_bot`, 1D CARA Risk GP-UCB outer-loop, Dual-Diversity H²+RFF, Pareto Convex-Hull gate, Zero-Transition PLR, clone-free 96m/32m tournaments), Dual-Layer `PayoffMatrix`, Anchored Bradley–Terry GLM + Fisher 95% CIs, Regret Matching+ Empirical Nash |
| `eval_fixed_ladder.py`, `eval_asymmetric_suite.py`, `eval_critic_calibration.py`, `eval_tactical_probes.py` | Permanent Cross-Generational Fixed Benchmark Ladder (BT GLM + Nash across `core32` & `full_3025_heldout` + 6 Rust anchors), 6-archetype asymmetric & stalemate audit, Critic calibration, and 7 tactical counterfactual probes |
| `megamek/.../rl/MapBankGenerator.java` | Headless live MegaMek procedural `.board` generator (`BoardUtilities.generateRandom` across 6 terrain themes -> `python-rl/generated_maps/`) |
| `render_league_dashboard.py` | Auto-generated standalone interactive HTML Proof-of-Work dashboard reading `league_state.json` + `league_history.jsonl` (Bradley–Terry Elo $\pm$ 95% Fisher CI bands, EWMA $\lambda$ diagnostics, dual PayoffMatrix heatmap toggle, tactical telemetry, optional live MegaMek A/B summary) |
| `training/vtrace.py` | Canonical Pure 1-Pass Macro-Level IMPALA V-Trace (exact Espeholt contraction, zero PPO surrogates, Schulman $k_3$ KL diagnostic) |
| `training/ensemble.py` | Shared `EnsembleMegaMekAgent`, batched `act_batch_poe`, and `segmented_log_softmax` |
| `training/bc.py`, `rl_loops.py`, `distill.py` | Stage 0 BC (Rust & MegaMek `.pt`), Stage 1 & Stage 2 entrypoints over `ImpalaEngine`/`NashLeagueCoordinator`, and optional PoE distillation |
| `train_bc.py`, `train_rl.py`, `distill_policy.py` | Thin CLI entrypoints for Stage 0 BC, Stage 1/2 Unified IMPALA & 3-Role Nash League, and PoE Distillation (`1v1..5v5`, `--backend rust\|megamek`, `--max-lag`) |
| `eval_princess_gauntlet.py` | Parallel headless MegaMek Princess validation gauntlet sharing `training/backends.py` (`-board`, mirrored pairs, `1v1..5v5`, `varied6` & `hard4` suites, `--princess-skill 3/4`, Wilson CI, interactive HTML replay, `--verify-parity`) |

---

## 5. Canonical Tensor Schema Summary (`schema/state_schema.json`, v`"1.0"`)

| Tensor | Shape | Summary |
| :--- | :--- | :--- |
| `data['hex'].x` | `(N_hex, 16)` | Centered `[-1, 1]` coords + physical border margins (`min(x,W-1-x)/16`, `min(y,H-1-y)/17`) + elevation/woods/water/rough/pavement/road/objectives |
| `data['unit'].x` | `(N_unit, 100)` | Centered coords, facing/turret, heat/cap, TMM, MP, skills, status flags, Mek/Quad/Tank crits, class one-hot (`Biped/Vehicle/Infantry/Quad`), 8 front + 3 rear + 8 internal ratios (`0..7`), `initial_bv/3000`, `crew_hits/6`, `is_secondary_facing_locked`, 8 per-location explosive ammo potentials, 8 abs front (`clamp 100/50`) + 3 abs rear + 8 abs internal pts, `committed_round_heat`, `hexes_moved_norm`, `arm_fired_la/ra`, 7-dim `EntityMovementMode` one-hot, `motive_penalty/6`, `stabilizer_damage_frac`, `tank_crew_pen/2`, `is_deployed` |
| `data['weapon'].x` | `(N_weapon, 23)` | Normalized ranges, damage (squad-weighted for Infantry), operable, cluster/rack, pooled `ammo_ratio`, heat, flamer flag, 8-dim categorical location one-hot (`0..7`), `is_rear_mounted`, `tracks_secondary_facing`, `is_anti_infantry_burst`, `is_infantry_weapon` |
| `data.global_context` | `(1, 12)` | `[min(turn,300)/300, round/30, phase/3 (0=Deploy..3=Phys), is_init_winner, my_act/12, enemy_act/12, bv1_norm, bv2_norm, vp1, vp2, W/32, H/34]` |
| `data['action'].x` | `(N_act, 18)` | Pure atomic 11 canonical sub-action type one-hots (including `10: DECLARE_FIRE`) + 7 normalized atomic continuous features (incl. $C_6$ `TORSO_TWIST` `[sin, cos, tw/3]` & `MOVE_PATH` `ends_prone`); bound via 3-slot `ActionMLP` (`H_sourceUnit ⊕ H_targetNode ⊕ H_weapon ⊕ x_action`), refined on `MOVE_HEX`/`MOVE_PATH` via `MoveCandidateUnitCrossAttention` (`11`-dim $SE(2)/R_{180}$ pairwise geometry over all live deployed units, `out_norm`, `fp32`) + 2-dim dynamic committed heat token |
| HGT Edges & `edge_attr` | 28 edge types | 6 fused $R_{180}$ shared-base `hexAdj_0..5` + 12 forward + 10 reverse (all canonically sorted, Relation-Degree-Balanced Softmax), with $SE(2)$-invariant `edge_attr` on `LOSTarget` (7 dims) and `LOSThreat`/`threatenedByLOS` (7 dims: `[dist/24, elev/10, los_mod/4, rel_cos, can_see_h2, can_see_h1, enemy_in_range]`) |
