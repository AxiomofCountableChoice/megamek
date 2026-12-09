# BattleTech RL AI: System Design & Implementation Reference (v2)

## 1. System Architecture Overview

The v2 system decouples **high-throughput simulation and search** from **MegaMek live deployment** behind a single frozen tensor contract ([`schema/v2_schema.json`](schema/v2_schema.json)), engineered for a 16-thread desktop CPU + NVIDIA RTX 5090 (32 GB VRAM):

* **Training Engine (`rust-sim/`):** A 3025 IntroTech Classic BattleTech engine written in Rust with PyO3 + Rayon bindings. It loads real MegaMek `.mtf` Mechs and `.board` maps from `../mm-data`, runs dozens to hundreds of games in parallel in RAM ($\ge 5{,}000$ env steps/sec), clones mid-game snapshots in microseconds for in-memory PSI, and passes zero-copy contiguous NumPy/PyTorch tensors directly to the RTX 5090 learner—eliminating JVM, TCP, MessagePack, and disk `.pt` IPC bottlenecks while keeping RL training **100% model-free** (no rollback/oracle lookahead).
* **Verification Harness (`RLParityOracle.java` + `GoldenTraceRecorder.java` + `parity_diagnostics.py`):** A 4-Layer Lean-inspired verification pipeline built *before* the Rust rules engine (Phase 1.5), combining AWS Kani SMT proofs inside Rust with zero-tolerance differential oracle queries and `Compute.setRNG(TapeMMRandom)` Princess-vs-Princess golden trace replay against MegaMek.
* **Live MegaMek Deployment Bridge (`RLV2TensorBuilder.java` + `RLBotClient.java` + `RLDataPipeline.java` + `eval_princess_gauntlet.py`):** Implements the identical pure `v2.1` schema (`hex:16, unit:66, weapon:14, global_context:14, action:16`) directly in Java with **zero runtime dependency on `rust-sim`**, supporting live matches and parallel headless Princess gauntlets using single-pass autoregressive policy inference (`p50 = 20.4 ms`, `p95 = 27.9 ms` on 4 CPU threads with `beam_width=3`).

```mermaid
flowchart TD
    SCHEMA["schema/v2_schema.json<br/>(Frozen v2 Shared Contract)"]

    subgraph RustSim ["rust-sim/ (Rust + PyO3 + Rayon, 16 CPU Threads)"]
        ENVS["VecBattleTechEnv<br/>(64-256 Parallel 3025 Matches)"]
        PSI["In-Memory PSI Pool<br/>(Microsecond GameState::clone)"]
        BOT["Rust Tactical Heuristic Bot<br/>(Stage-1 MDP Opponent & BC Gen)"]
    end

    subgraph GPULearner ["python-rl/train_v2.py (RTX 5090 GPU)"]
        NET["MegaMekAgent v2<br/>(Multi-Stage HGT + Full-Board Perceiver + Latent-Memory 3-Slot Pointer)"]
        FIFO["In-Memory FIFO Rollout Queue<br/>(Zero Staleness)"]
        OPT["Stage 1: Macro-Level FIFO V-Trace + Annealed BC<br/>Stage 2: Pure Model-Free V-Trace + Elo Self-Play League"]
    end

    subgraph Verify ["Phase 1.5 / 2 Verification Pyramid"]
        KANI["Layer 1: AWS Kani SMT + proptest"]
        ORACLE["Layer 2: RLParityOracle.java"]
        TRACE["Layer 3: GoldenTraceRecorder + TapeMMRandom"]
        DIFF["parity_diagnostics.py<br/>(First-Divergence Diagnostic Cards)"]
    end

    subgraph MegaMekLive ["MegaMek JVM (Held-Out Benchmark & Live Play)"]
        MM["RLBotClient + RLDataPipeline v2<br/>(Princess Gauntlet & Live Model-Free Play)"]
    end

    SCHEMA -.-> RustSim
    SCHEMA -.-> GPULearner
    SCHEMA -.-> MegaMekLive

    ENVS <-->|Zero-Copy NumPy/Torch Tensors| NET
    PSI -.-> ENVS
    BOT <--> ENVS
    ENVS -->|Fresh Trajectories| FIFO --> OPT --> NET

    KANI --> DIFF
    ORACLE --> DIFF
    TRACE --> DIFF
    RustSim --> DIFF

    NET -->|Trained v2 Checkpoint| MM
```

---

## 2. 4-Layer Lean-Inspired Verification Pipeline (Phase 1.5 $\to$ Phase 2)

Built in **Phase 1.5** as a prerequisite to implementing `rust-sim/`, so every Rust rule module is developed TDD-style against live MegaMek ground truth:

```mermaid
sequenceDiagram
    participant REC as GoldenTraceRecorder.java
    participant RNG as TapeMMRandom (Compute.setRNG)
    participant MM as MegaMek Server (Princess vs Princess)
    participant ORA as RLParityOracle.java
    participant DIAG as parity_diagnostics.py
    participant RS as rust-sim (PyO3)

    Note over REC,MM: Phase 1.5: Record & Self-Replay Golden IntroTech Matches
    REC->>RNG: Compute.setRNG(new TapeMMRandom(RECORD))
    REC->>MM: Run 3025 IntroTech Princess vs Princess on clean 16x17 .board
    MM-->>REC: Capture pre_state, legal_masks, GATOR breakdowns, chosen_action, dice_tape, post_state
    REC->>REC: Save golden_traces/match_*.json
    REC->>MM: Self-Replay under TapeMMRandom(REPLAY) -> Assert 0 diff

    Note over ORA,RS: Phase 2: Drive rust-sim Modules Against Oracle & Golden Traces
    DIAG->>ORA: Layer 2 Batch Queries (348 MTFs, 10k LOS, 500 Paths, 20k GATOR, 2k Physical)
    DIAG->>RS: Evaluate identical inputs in rust-sim
    DIAG->>DIAG: Assert 0 mismatches (else print minimal counterexample)
    DIAG->>RS: Layer 3 Replay golden_traces/match_*.json step-by-step with recorded dice/event tape
    DIAG->>DIAG: Diff rust_post_state vs megamek_post_state -> First-Divergence Diagnostic Card
```

### Verification Layers & Hard Gates
1. **Layer 1 — Internal Formal Verification (`rust-sim/src/invariants.rs`, `kani_proofs.rs`):**
   * Compile-time newtypes (`HexIdx`, `Facing(0..6)`, `Location(0..8)`, `Phase`) eliminate illegal states by construction.
   * **AWS Kani (`cargo kani`)** proves via SMT/CBMC over *all* symbolic inputs: zero panics/overflows, symmetric bounded `intervening_hexes`, gap-free 6-sector firing arcs, acyclic $\le 3$-hop damage-transfer DAG (`LA->LT->CT`, `RA->RT->CT`, `LL->LT->CT`, `RL->RT->CT`), and bounded monotonic cluster tables.
   * `GameState::verify_invariants()` runs inductively across 10,000+ `proptest` randomized rollouts.
2. **Layer 2 — Pure-Function Differential Oracle (`RLParityOracle.java`):**
   * Headless stdin/stdout JSON-Lines CLI calling MegaMek's live classes (`MekFileParser`, `Board`, `LosEffects`, `ShortestPathFinder`, `WeaponAttackAction`, `PunchAttackAction`, `KickAttackAction`, `PushAttackAction`, `MekBVCalculator`).
   * **Pass Gate:** 0 mismatches across all ~348 Level-1 `.mtf` Mechs, clean `16x17` `.board` maps, 10,000+ LOS/cover pairs, 500+ multi-Mech reachability sets, 20,000+ GATOR modifier breakdowns, and 2,000+ physical attack checks.
3. **Layer 3 — Princess-vs-Princess Golden Trace Replay & Monte Carlo Proof (`TapeMMRandom.java` + `GoldenTraceRecorder.java`):**
   * Replays full recorded IntroTech Princess-vs-Princess trajectories through `rust-sim` using the recorded actions and dice/event witnesses, emitting a **First-Divergence Diagnostic Card** (round, phase, unit, action, dice, modifier breakdown, field-by-field diff) on any mismatch.
   * Supplemented by a 50,000-trial unscripted Monte Carlo KS / $\chi^2$ test ($p > 0.01$) across weapon, cluster, crit, PSR, and heat resolutions.
4. **Layer 4 — End-to-End Neural Tensor Uniformity (`test_schema_parity.py`):**
   * Hydrates identical live MegaMek mid-game snapshots into both Java `RLDataPipeline` and `rust-sim`, asserting `torch.allclose(..., atol=1e-6)` on all node tensors, 28 edge types, Canonical Action Tree tensors, and `MegaMekAgent` logits/values.

---

## 3. Execution Pipelines & Module Layout

### 3.1 `rust-sim/` Crate Layout (Phase 2 & 3)
| Module | Responsibility |
| :--- | :--- |
| `src/types.rs` | Newtypes (`HexIdx`, `Coords`, `Facing`, `Location`, `WeaponKind[17]`, `CritSlot`) & exact BattleTech lookup tables |
| `src/mtf.rs` & `src/bv.rs` | MegaMek `.mtf` parser, Level-1 IS Biped filter (~348 Mechs), and exact 3025 BV calculator |
| `src/board.rs` & `src/los.rs` | MegaMek `.board` parser, clean ground-map filter, hex math, exact LOS, woods, and partial cover |
| `src/movement.rs` | Exact Walk / Run / Jump Dijkstra pathfinder, stacking, prone/stand, TMM, and movement PSR triggers |
| `src/combat.rs` | Torso twist, firing arcs, GATOR to-hit breakdown, primary/secondary penalties, damage/transfer DAG, crits & ammo explosions |
| `src/physical.rs` & `src/heat.rs` | Punch/Kick/Push resolution, target/self PSRs, heat dissipation, heat scale, shutdown/ammo checks, End Phase |
| `src/state.rs` & `src/action_tree.rs` | Full phase state machine (`Clone` in $\mu\text{s}$), v2 `StateGraph` + Canonical Weapon-Ordered `ActionTree` builder, rewards & Round-30 cap |
| `src/invariants.rs` & `src/kani_proofs.rs` | `verify_invariants()`, `proptest` fuzzers, and `#[kani::proof]` SMT harnesses |
| `src/bot.rs` | Fast Princess-inspired IntroTech tactical heuristic bot for Stage-1 MDP validation & BC generation |
| `src/py_bindings.rs` | PyO3 + Rayon `BattleTechEnv` / `VecBattleTechEnv` returning zero-copy NumPy arrays + MegaMek JSON state hydration |

### 3.2 Training Pipeline (`python-rl/train_v2.py` — Phase 3)
1. **Stage 0 (BC Warm-Start):** Generates schema-exact trajectories in minutes via `rust-sim` (`bot.rs` vs. `bot.rs`), pre-training the v2 Multi-Stage HGT + Full-Board Perceiver + Latent-Memory 3-Slot Pointer Actor and $E=8$ Critic Ensemble via teacher forcing (including quick encoder stage-depth ablations: `(4, 2)` vs `(2, 2)` vs `(2, 2, 2)`).
2. **Stage 1 (Crawl — Stationary MDP):** Runs `VecBattleTechEnv` against the fixed Rust heuristic bot with in-memory PSI (`GameState::clone()` from mid-game states), feeding a zero-staleness in-memory FIFO queue into **Exact Macro-Level IMPALA V-Trace** + annealed $\mathcal{L}_{\text{BC}}$ + annealed $\Delta\text{BV}$/TP shaping.
3. **Stage 2 (Walk/Run — Model-Free Self-Play Elo League):** Decays $\lambda_{\text{BC}} \to 0$ and $\beta_{\text{BV}}/\beta_{\text{TP}} \to 0$, transitioning to pure zero-sum model-free V-Trace RL against an Elo-tracked League of frozen historical checkpoints + exploiters (with optional future planning extensions such as Sampled-MCTS or world-model search kept cleanly separate in `ARCHITECTURE.md` §4.3).

### 3.3 Live MegaMek Deployment & Princess Gauntlet (Phase 4)
* **Pure `v2.1` TCP MessagePack Bridge (`RLV2TensorBuilder.java` + `RLDataPipeline.java` $\leftrightarrow$ `network.py` + `state_parser.py`):** Emits the exact `v2.1` `schema/v2_schema.json` tensors (Mek, Tank, and Infantry ground combatants, excluding `EjectedCrew` & aerospace), canonical critical-slot weapon ordering, automatic multi-bin ammo switching (`ensureWeaponLoadedFromPool` + `sendAmmoChange`), TW p. 109 primary-first attack ordering, and step-synced combat reports (`drainReports()`), with **zero legacy v1 dual-schema switches** and **zero runtime dependency on `rust-sim`**.
* **Lightweight Model-Free Deployment in `RLBotClient`:** Single forward pass of the trained `MegaMekAgent` with top-$K$ inference-only beam search (`beam_width=3`: `p50 = 20.4 ms`, `p95 = 27.9 ms` on 4 CPU threads; zero simulator rollbacks required).
* **Inspection, Parity & Gauntlet Tooling:** Pure `v2.1` `eval_princess_gauntlet.py` (parallel headless JVMs on official clean `16x17` `.board` files via `-board`, 95% Wilson CI, uncontended latency, interactive HTML replay export with live MegaMek combat reports & Critic $V(s) \pm 2\sigma$ chart, optional `--verify-parity` live audit, and POSIX process-group cleanup), alongside upgraded `test_schema_parity.py`, `inspect_gamelog.py`, `render_game_state.py`, and `interactive_debugger.py`.

---

## 4. Frozen `v2.1` Tensor Schema Summary (`schema/v2_schema.json`)

| Tensor | Shape | Summary |
| :--- | :--- | :--- |
| `data['hex'].x` | `(N_hex, 16)` | Normalized coords + physical border margins (`min(x,W-1-x)/16`, `min(y,H-1-y)/17`) + elevation/woods/water/rough/pavement/road/objectives |
| `data['unit'].x` | `(N_unit, 66)` | Normalized facing/torso, heat/cap, TMM, MP, skills, status flags, gyro/engine/sensor/actuator crits, unit class one-hot, 8 front armor + 3 rear armor + 8 internal ratios (`Mek.LOC_*` order), `initial_bv/3000`, `crew_hits/6`, `is_secondary_facing_locked`, and 8 per-location explosive ammo blast potentials (`min(dmg, 200)/200`) |
| `data['weapon'].x` | `(N_weapon, 14)` | Normalized ranges, damage, operable, cluster/rack, pooled `ammo_ratio`, heat, flamer flag, `location_idx/7`, `is_rear_mounted`, `tracks_secondary_facing` |
| `data.global_context` | `(1, 14)` | `[turn/50, round/30, phase/2, is_init_winner, my_act/12, enemy_act/12, bv1_norm, bv2_norm, vp1, vp2, tp1/10, tp2/10, W/32, H/34]` |
| `data['action'].x` | `(N_act, 16)` | 10 canonical sub-action type one-hots + 6 normalized continuous features (strictly frozen — zero hand-crafted summary heuristics); bound via 3-slot `ActionMLP` (`H_sourceUnit ⊕ H_targetNode ⊕ H_weapon ⊕ x_action`) + 2-dim dynamic committed heat token |
| HGT Edges | 28 edge types | 6 `hexAdj_0..5` + 12 forward (`occupies`, `equips`, `targeted`, `moveTypeTMM_0..4`, `movementThreat`, `LOSThreat`, `LOSTarget`, `partialCover`) + 10 reverse (all sorted canonically) |

---

## 5. Clean `v2.1` Cutover (Legacy v1 Removed)
Phase 4 completed the clean cutover of Java (`RLV2TensorBuilder`, `RLDataPipeline`, `RLBotClient`) and Python (`StateParser`, `MegaMekHGTEncoder`, `ActionConditionedPointer`, `MegaMekAgent`, `ImpalaLearner`) to pure `v2.1`, eliminating all legacy v1 dual-schema compatibility branches while preserving `warm_start_expand_v20_to_v21` in `train_v2.py` to warm-start Phase 3 `v2.0` checkpoints cleanly into `v2.1`.
