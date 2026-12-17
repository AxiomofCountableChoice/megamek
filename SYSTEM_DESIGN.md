# BattleTech RL AI: System Design & Implementation Reference

## 1. System Architecture Overview

The system decouples **high-throughput simulation and training** (`rust-sim/` + `python-rl/training/`) from **MegaMek live deployment** (`RLTensorBuilder.java` + `RLBotClient.java`) behind a single canonical tensor contract ([`schema/state_schema.json`](schema/state_schema.json), `"schema_version": "1.0"`), engineered for a 16-thread desktop CPU + NVIDIA RTX 5090 (32 GB VRAM):

* **Training Engine (`rust-sim/`):** A formally verified 3025 IntroTech Classic BattleTech engine written in Rust with PyO3 + Rayon bindings. It loads authentic MegaMek `.mtf` Mechs and `.board` maps from `../mm-data`, runs parallel `1v1..4v4+` games in RAM ($\ge 10{,}000$ bot steps/sec), clones mid-game snapshots in microseconds for in-memory PSI, and passes zero-copy contiguous NumPy/PyTorch tensors directly to the RTX 5090 learner—used for **all** trajectory generation while keeping RL training **100% model-free** (no rollback/oracle lookahead).
* **Modular Training Library (`python-rl/training/` + CLIs):** Decomposes Stage 0 BC (`train_bc.py`), Stage 1/2 Macro-Level IMPALA V-Trace RL (`train_rl.py`), optional Product-of-Experts Online DAgger Soft-Target KL Distillation (`distill_policy.py`), and async multi-worker IMPALA (`impala_master.py`) over shared canonical primitives (`common.py`, `vtrace.py`, `ensemble.py`, `bc.py`, `rl_loops.py`, `distill.py`).
* **Verification Harness (`RLParityOracle.java` + `GoldenTraceRecorder.java` + `parity_diagnostics.py`):** 4-Layer verification pipeline combining AWS Kani SMT proofs inside Rust with zero-tolerance differential oracle queries, `TapeMMRandom` golden trace replay, and `atol=1e-6` Layer 4 neural tensor parity.
* **Live MegaMek Deployment & Validation Bridge (`RLTensorBuilder.java` + `RLBotClient.java` + `RLDataPipeline.java` + `eval_princess_gauntlet.py`):** Implements the identical `1.0` schema (`hex:16, unit:66, weapon:14, global_context:12, action:17`) directly in Java with **zero runtime dependency on `rust-sim`**, reserved strictly for Layer 2–4 parity verification, held-out Princess validation gauntlets, and live play.

```mermaid
flowchart TD
    SCHEMA["schema/state_schema.json<br/>(Canonical 1.0 Shared Contract)"]

    subgraph RustSim["rust-sim/ (Rust + PyO3 + Rayon, 16 CPU Threads)"]
        ENVS["VecBattleTechEnv<br/>(Parallel 1v1..4v4+ 3025 Matches)"]
        PSI["In-Memory PSI Pool<br/>(Microsecond GameState::clone)"]
        BOT["Rust Tactical Heuristic Bot<br/>(PrincessVaried 3/8 DEFAULT + 5 Modes)"]
    end

    subgraph TrainingPkg["python-rl/training/ + CLIs (RTX 5090 GPU)"]
        NET["MegaMekAgent (15.78M @ d=256, K=48)<br/>(Multi-Stage HGT + Perceiver + AttentionPooledCritic + 3-Slot Pointer)"]
        CLIS["train_bc.py | train_rl.py | distill_policy.py | impala_master.py"]
        VT["training/vtrace.py<br/>Pure 1-Pass Macro IMPALA V-Trace + Opt-in Sync Clip"]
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
        XH["Hex Nodes<br/>(N_H, 16)"]
        XU["Unit Nodes<br/>(N_U, 66)"]
        XW["Weapon Nodes<br/>(N_W, 14)"]
        CTX["Global Context p_t<br/>(B, 12)"]
        E28["28 Bidirectional<br/>Typed Edges"]
    end

    subgraph Encoder["Shared Encoder (~13.27M @ d=256, K=48)"]
        PROJ["Per-Type Projection<br/>LayerNorm -> Linear -> d"]
        HGT1["Stage 1: 4x Pre-Norm<br/>ResidualHGTLayer (28 edges)"]
        PRPW["Interstitial Perceiver RPW<br/>Read(K=48 over all nodes) -> 2x SelfAttn -> Gated Write"]
        HGT2["Stage 2: 2x Pre-Norm<br/>ResidualHGTLayer (28 edges)"]
        PFIN["Final Perceiver Read<br/>Read(K=48) -> 1x SelfAttn -> Z_latent (B, 48, d)"]
        CMLP["Context MLP<br/>LN(12) -> d -> GELU -> d -> z_ctx (B, 1, d)"]
        MEM["Shared Latent Memory M_t<br/>[Z_latent ; z_ctx] (B, 49, d)"]
    end

    subgraph Critic["AttentionPooledCritic (~0.53M @ d=256)"]
        VQ["4 Learned Value Queries Q_val (4, d)<br/>Pre-Norm Cross-Attention over M_t -> (B, 4, d)"]
        VFLAT["Residual + Flatten (B, 4d) -> Linear(4d, d)<br/>-> LayerNorm -> GELU -> Linear(d, 1)"]
        VOUT["Scalar Value V(g_t)<br/>(B, 1) — MSE vs Macro V-Trace v_t"]
    end

    subgraph Actor["ActionConditionedPointer Actor (~1.98M @ d=256)"]
        ACT_IN["Action Tree Nodes x_a (N_A, 17)<br/>11 one-hot (incl. DECLARE_FIRE) + 6 cont."]
        GATHER["3-Slot Node Gather<br/>H_srcUnit + H_target(hex/unit) + H_weapon + x_a"]
        AMLP["ActionMLP<br/>Linear(3d+17, d) -> LN -> GELU -> Linear(d, d) -> e_a"]
        HIST["Causal Action History<br/>[START, e_{a_0}+h_heat, ..., e_{a_{k-1}}+h_heat] + PosEnc"]
        TDEC["2-Layer Causal TransformerDecoder<br/>Cross-Attending to M_t (B, 49, d) -> s_k (B, d)"]
        PTR["Scaled Bilinear Pointer<br/>Logits(zeta) = (s_k W_ptr e_zeta) / sqrt(d)<br/>Masked Softmax over Legal Children C(a_{k-1})"]
    end

    XH & XU & XW --> PROJ
    PROJ --> HGT1
    E28 --> HGT1 & HGT2
    HGT1 --> PRPW --> HGT2
    HGT2 --> PFIN
    CTX --> CMLP
    PFIN & CMLP --> MEM

    MEM --> VQ --> VFLAT --> VOUT

    HGT2 --> GATHER
    ACT_IN --> GATHER --> AMLP
    AMLP --> HIST --> TDEC
    MEM --> TDEC
    TDEC & AMLP --> PTR
```

---

## 3. 4-Layer Verification Pipeline

1. **Layer 1 — Internal Formal Verification (`rust-sim/src/invariants.rs`, `kani_proofs.rs`):**
   * Compile-time newtypes (`HexIdx`, `Facing(0..6)`, `Location(0..8)`, `Phase`) eliminate illegal states by construction.
   * **AWS Kani (`cargo kani`)** proves 9 SMT harnesses over *all* symbolic inputs (zero panics/overflows, symmetric bounded `intervening_hexes`, gap-free 6-sector firing arcs, acyclic $\le 3$-hop damage-transfer DAG, bounded monotonic cluster tables).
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
| `src/types.rs` | Newtypes (`HexIdx`, `Coords`, `Facing`, `Location`, `WeaponKind[17]`, `CritSlot`) & exact BattleTech lookup tables |
| `src/mtf.rs` & `src/bv.rs` | MegaMek `.mtf` parser, Level-1 IS Biped filter (~348 Mechs), and exact 3025 BV calculator |
| `src/board.rs` & `src/los.rs` | MegaMek `.board` parser, clean ground-map filter, hex math, exact LOS, woods, and partial cover |
| `src/movement.rs` | Exact Walk / Run / Jump Dijkstra pathfinder, stacking, prone/stand, TMM, and movement PSR triggers |
| `src/combat.rs` | Torso twist, firing arcs, GATOR to-hit breakdown, primary/secondary penalties, damage/transfer DAG, crits & ammo explosions |
| `src/physical.rs` & `src/heat.rs` | Punch/Kick/Push resolution, target/self PSRs, heat dissipation, heat scale, shutdown/ammo checks, End Phase |
| `src/state.rs` & `src/action_tree.rs` | Full phase state machine (`Clone` in $\mu\text{s}$), zero-sum BV + Lanchester kill rewards, canonical `StateGraph` + `DECLARE_FIRE` `ActionTree` builder |
| `src/invariants.rs` & `src/kani_proofs.rs` | `verify_invariants()`, `proptest` fuzzers, and 9 `#[kani::proof]` SMT harnesses |
| `src/bot.rs` | Fast Princess-inspired tactical heuristic bot (`PrincessVaried`: `3/8 DEFAULT` + `5 x 1/8` specialist archetypes) |
| `src/py_bindings.rs` | PyO3 + Rayon `BattleTechEnv` / `VecBattleTechEnv` (`1v1..4v4+`) returning zero-copy NumPy arrays + `extract_obs_from_parity_json` |

### 4.2 `python-rl/` Package & CLI Layout
| File | Responsibility |
| :--- | :--- |
| `models/encoder.py`, `actor.py`, `agent.py` | Multi-stage HGT + Interstitial Perceiver Encoder (`M_t`), `AttentionPooledCritic` (`4` value queries), and `ActionConditionedPointer` (`MegaMekAgent`) |
| `state_parser.py`, `rust_env_adapter.py`, `rewards.py`, `env.py` | Bit-exact `1.0` PyG `HeteroData` builders for MegaMek TCP and `rust_sim`, plus zero-sum `RewardCalculator` (`beta_bv`, `beta_kill`, `beta_vp`) |
| `training/common.py` | Asset presets, cosine/linear annealing, `compute_weight_norm`, atomic `1.0` checkpoint save/load, Rust-bot evaluator, HTML replay export |
| `training/vtrace.py` | Canonical Exact Macro-Level IMPALA V-Trace (`ppo_clip=0.0` default; opt-in sync clip + Schulman $k_3$ KL) shared by `rl_loops.py` & `impala_master.py` |
| `training/ensemble.py` | Shared `EnsembleMegaMekAgent`, batched `act_batch_poe`, and `segmented_log_softmax` |
| `training/bc.py`, `rl_loops.py`, `distill.py` | Stage 0 BC (Rust & MegaMek `.pt`), Stage 1 vs Bot, Stage 2 PFSP Elo League (annealing `bv_weight` & `kill_weight` $\to 0$), and PoE Online DAgger Soft-Target KL distillation |
| `train_bc.py`, `train_rl.py`, `distill_policy.py` | Thin CLI entrypoints for Stage 0 BC, Stage 1/2 RL, and PoE Distillation across `1v1..4v4+` |
| `impala_master.py`, `impala_worker.py` | Asynchronous multi-worker IMPALA learner/worker using Pure 1-Pass Macro V-Trace |
| `eval_princess_gauntlet.py` | Parallel headless MegaMek Princess validation gauntlet (`-board`, mirrored pairs, 6 authentic Princess profiles, Wilson CI, interactive HTML replay, `--verify-parity`) |

---

## 5. Canonical Tensor Schema Summary (`schema/state_schema.json`, v`"1.0"`)

| Tensor | Shape | Summary |
| :--- | :--- | :--- |
| `data['hex'].x` | `(N_hex, 16)` | Normalized coords + physical border margins (`min(x,W-1-x)/16`, `min(y,H-1-y)/17`) + elevation/woods/water/rough/pavement/road/objectives |
| `data['unit'].x` | `(N_unit, 66)` | Normalized facing/torso, heat/cap, TMM, MP, skills, status flags, gyro/engine/sensor/actuator crits, unit class one-hot, 8 front + 3 rear + 8 internal ratios (`Mek.LOC_*`), `initial_bv/3000`, `crew_hits/6`, `is_secondary_facing_locked`, and 8 per-location explosive ammo blast potentials |
| `data['weapon'].x` | `(N_weapon, 14)` | Normalized ranges, damage, operable, cluster/rack, pooled `ammo_ratio`, heat, flamer flag, `location_idx/7`, `is_rear_mounted`, `tracks_secondary_facing` |
| `data.global_context` | `(1, 12)` | `[turn/50, round/30, phase/2, is_init_winner, my_act/12, enemy_act/12, bv1_norm, bv2_norm, vp1, vp2, W/32, H/34]` |
| `data['action'].x` | `(N_act, 17)` | 11 canonical sub-action type one-hots (adding `10: DECLARE_FIRE`) + 6 normalized continuous features; bound via 3-slot `ActionMLP` (`H_sourceUnit ⊕ H_targetNode ⊕ H_weapon ⊕ x_action`) + 2-dim dynamic committed heat token |
| HGT Edges | 28 edge types | 6 `hexAdj_0..5` + 12 forward (`occupies`, `equips`, `targeted`, `moveTypeTMM_0..4`, `movementThreat`, `LOSThreat`, `LOSTarget`, `partialCover`) + 10 reverse (all canonically sorted) |
