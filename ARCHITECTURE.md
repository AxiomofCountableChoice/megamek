# Reinforcement Learning Agent for BattleTech Classic

## Abstract
In this document we specify a Markov Game with which to define a (two-player) game of BattleTech Classic, grounded initially in the **Strict 3025 IntroTech BattleMech** ruleset (with schema readiness for Total Warfare ground combined arms, excluding naval/aerospace elements). MegaMek forms the ground-truth rules oracle and live deployment host; however, JVM throughput limits the volume of training trajectories that can be generated directly. As such, we pair a formally verified, high-throughput **Rust + PyO3** simulator (`rust-sim/`, used for **all** trajectory generation across `1v1..4v4+` lances) with a **Canonical Shared StateGraph & ActionTree Contract** ([`schema/state_schema.json`](schema/state_schema.json), `"schema_version": "1.0"`), a **Multi-Stage Heterogeneous Graph Transformer + Interstitial Full-Board Perceiver + Autoregressive Latent-Memory Pointer** Actor with a lean **Attention-Pooled Scalar Critic**, and a **Macro-Level IMPALA (V-Trace)** training framework with annealed Behavioral Cloning and Perturbed State Initialization—reserving live MegaMek strictly for Layer 2–4 parity verification and held-out Princess validation, so the trained agent deploys natively inside live MegaMek games with zero simulator rollback or oracle lookahead.

---

## 1. BattleTech as a Two-Player Zero-Sum Markov Game

### 1.1 Definition of the State-Space
BattleTech features multiple stochastic elements governed by 2d6 dice rolls (to-hit, cluster, hit-location, critical-hit, piloting-skill, and heat-check rolls) and multiple phases per round requiring distinct legal action structures. BattleTech Classic features 7 phases per round:

1. **_Initiative Phase_**: Determines turn order for the current round, with the initiative winner acting last in subsequent phases (an information advantage).
2. **_Movement Phase (Ground)_**: Movement of ground units (Walk, Run, Jump); encompasses Target Movement Modifiers (TMM), Line of Sight (LOS), cover, range bracketing, objective positioning, and movement Piloting Skill Rolls (PSRs). *(Charge and Death-From-Above attacks are deferred.)*
3. **_Movement Phase (Aerospace)_**: Excluded from scope.
4. **_Weapon Attack Phase_**: Ranged weapon declarations involving torso/turret twisting, primary and secondary target declarations, weapon fire assignments, and LOS ambiguity resolution. All damage and critical hits resolve simultaneously at phase end.
5. **_Physical Attack Phase_**: Physical attacks (Punches, Kicks, Pushes), with damage and PSRs resolved simultaneously at phase end.
6. **_Heat Phase_**: Heat dissipation from operable heat sinks (plus standing-water bonuses) and heat-scale effects (movement/accuracy penalties, shutdown checks, and ammo explosion checks).
7. **_End Phase_**: Pilot consciousness rolls, torso/turret resets, and victory/adjudication checks (including a Round-30 adjudication cap during training).

We represent the board state as an **augmented heterogeneous graph** $(\mathcal{V}, \mathcal{E})$, strictly codified in [`schema/state_schema.json`](schema/state_schema.json) (`"schema_version": "1.0"`).

#### Node Sets ($\mathcal{V} = \mathcal{V}_H \cup \mathcal{V}_U \cup \mathcal{V}_W$)
Rather than encoding hand-crafted heuristics that restrict the representational capacity of the policy class or discard state information, we construct the state map $\phi: \mathcal{G} \to \mathcal{X}$ so that $\sigma(\phi)$ generates the full observable **$\sigma$-algebra** of Classic BattleTech ground combat—making $\phi(g_t)$ a **sufficient statistic** for the Markov transition kernel $\mathbb{P}(\cdot \mid g_t, a_t)$ and reward $\mathcal{R}(g_t, a_t)$. Each node feature vector $x_v \in \mathbb{R}^{d_\tau}$ is scaled into a closed, bounded hyper-rectangle $K_\tau = \prod_{j=1}^{d_\tau} [a_j, b_j]$ of comparable $O(1)$ coordinate scale (typically $[-1, 1.5]$), rendering the finite-dimensional input domain $K_x$ **compact** (Heine–Borel). Because every layer of the architecture (`LayerNorm` with $\varepsilon > 0$, `GELU`, `Softmax`, and affine projections) is $C^\infty$ (hence $C^1$), compactness guarantees via the Extreme Value Theorem that for any fixed parameter vector $\theta$—and uniformly over the training trajectory once `AdamW` confines $\theta_t$ to a compact $\ell_\infty$-box $K_\theta$ (§3.5)—both the input Jacobian $\nabla_x f_\theta$ and parameter gradient $\nabla_\theta \mathcal{L}$ remain strictly bounded, providing global Lipschitz continuity, uniform approximation over the legal state space, and well-conditioned Jacobians through the pre-projection per-node-type `LayerNorm` (preventing large-scale raw features from dominating $\text{Var}(x)$ and suppressing smaller-scale sensitivities):

1. **Hex Nodes ($\mathcal{V}_H$, 16 dims):** Terrain geometry and physical map scale:
   `x/(W-1)`, `y/(H-1)`, `min(x, W-1-x)/16`, `min(y, H-1-y)/17` *(preserving physical hex distance to every map border across `16x17` and `32x34` battlefields)*, `elevation/10`, `light_woods`, `heavy_woods`, `water_depth/4`, `rough`, `pavement`, `road`, `fire_smoke`, `building_cf/100`, `objective_vp/10`, `is_extraction_zone`, `(elevation - mean_elev)/10`.
2. **Entity Nodes ($\mathcal{V}_U$, 66 dims — Combined-Arms Ground $\sigma$-Algebra):** Complete unit status, damage state, and combined-arms ground capabilities in MegaMek's `Mek.LOC_*` ordering (`HD, CT, RT, LT, RA, LA, RL, LL`, mapping Tank `LOC_BODY = 0` and Infantry troopers cleanly):
   `is_friendly`, `x_norm`, `y_norm`, `sin/cos(facing)`, `sin/cos(secondary_facing)`, `heat/30`, `heat_capacity/30`, `armor_ratio`, `internal_ratio`, `tmm/5`, `speed_mode/3`, `gunnery/8`, `piloting/8`, `walk_mp/10`, `run_mp/15`, `jump_mp/10`, `weight/100`, `is_prone`, `is_destroyed`, `is_immobile`, `is_shutdown`, `pilot_unconscious`, `gyro_hits/2`, `engine_hits/3`, `sensor_hits/2`, `la_actuator_penalty/4`, `ra_actuator_penalty/4`, `leg_actuator_hits/8`, `is_done_this_phase`, `unit_class_one_hot(4: BipedMek/Vehicle/Infantry/Other)`, `height/3`, 8 front armor ratios, 3 rear armor ratios (`CT, RT, LT`), 8 internal structure ratios, `initial_bv/3000`, `crew_hits/6`, `is_secondary_facing_locked` *(prone Mek, turretless Tank, or turret-locked Tank)*, and 8 per-location explosive ammo blast potentials `min(explosive_ammo_dmg[loc], 200)/200`.
3. **Weapon Nodes ($\mathcal{V}_W$, 14 dims):** Weapon kinematics, logistics, and mount geometry:
   `min_range/24`, `short_range/24`, `medium_range/24`, `long_range/24`, `max_damage/20`, `is_operable`, `is_cluster`, `rack_size/20`, `ammo_ratio` (`1.0` for energy/unlimited else `min(pooled_shots, 20)/20`), `heat/15`, `is_heat_weapon`, `location_idx/7`, `is_rear_mounted` *(Mek rear-mounted or Tank `LOC_REAR` hull mount)*, `tracks_secondary_facing` *(`1.0` for Mek torso/arm/head, Tank turret/turret2, Infantry 360°; `0.0` for Tank hull mounts or Mek leg mounts)*.

#### Directed & Bidirectional Edge Sets ($\mathcal{E}$, 28 Edge Types)
We define 28 edge types capturing both battlefield geometry and bidirectional message flow (allowing terrain, cover, threat, and reachability covariates to aggregate back into unit and weapon embeddings during HGT message passing):

1. Edges for showing two hexes are adjacent, and which of the 6 hex-sides they connect via ($i \in \{0, \dots, 5\}$, each hop representing exactly 1 physical BattleTech hex):
   $$\mathcal{E}_{\text{hexAdj}_i}: \mathcal{V}_H \to \mathcal{V}_H$$
2. Bidirectional edges showing which hex a unit occupies (and which unit occupies a hex, enabling terrain covariates to flow into unit embeddings):
   $$\mathcal{E}_{\text{occupies}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{occupied\_by}}: \mathcal{V}_H \to \mathcal{V}_U$$
3. Bidirectional edges showing which unit a weapon is equipped to (and which weapons a unit mounts):
   $$\mathcal{E}_{\text{equips}}: \mathcal{V}_W \to \mathcal{V}_U, \quad \mathcal{E}_{\text{equipped\_with}}: \mathcal{V}_U \to \mathcal{V}_W$$
4. Bidirectional edges showing which hexes a unit can move to across TMM brackets ($i \in \{0, \dots, 4\}$), allowing reachable terrain features to aggregate back into the unit's embedding:
   $$\mathcal{E}_{\text{moveTypeTMM}_i}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{reachableTMM}_i}: \mathcal{V}_H \to \mathcal{V}_U$$
5. Bidirectional edges showing which hexes an unactivated enemy can move to (`movementThreat` and its reverse `threatenedByMove`):
   $$\mathcal{E}_{\text{movementThreat}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{threatenedByMove}}: \mathcal{V}_H \to \mathcal{V}_U$$
6. Bidirectional edges showing which hexes are in LOS of enemy units (`LOSThreat` and its reverse `threatenedByLOS`):
   $$\mathcal{E}_{\text{LOSThreat}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{threatenedByLOS}}: \mathcal{V}_H \to \mathcal{V}_U$$
7. Directed edges showing which enemies are in LOS of a unit:
   $$\mathcal{E}_{\text{LOSTarget}}: \mathcal{V}_U \to \mathcal{V}_U$$
8. Bidirectional edges showing which hexes provide partial cover against enemy units (`partialCover` and its reverse `providesCoverAgainst`):
   $$\mathcal{E}_{\text{partialCover}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{providesCoverAgainst}}: \mathcal{V}_H \to \mathcal{V}_U$$
9. Directed edges showing which weapons have declared an attack against which target unit during the firing phase:
   $$\mathcal{E}_{\text{targeted}}: \mathcal{V}_W \to \mathcal{V}_U$$

Defining:
$$\mathcal{V} = \mathcal{V}_U \cup \mathcal{V}_W \cup \mathcal{V}_H, \qquad \mathcal{E} = \bigcup_{e \in \mathcal{T}} \mathcal{E}_e$$

we pair the board graph $(\mathcal{V}, \mathcal{E})$ with global phase metadata vector $p_t \in \mathcal{P} \subset \mathbb{R}^{12}$:
* Turn and round counters (`turn/50`, `round/30`)
* Current phase identifier (`phase_id/2`) and initiative status (`is_init_winner`)
* Remaining unit activations (`my_act/12`, `enemy_act/12`)
* Normalized surviving force Battle Values and Victory Points (`bv1_norm`, `bv2_norm`, `vp1`, `vp2`)
* Absolute battlefield dimensions (`board_width/32`, `board_height/34`)

Let the space of all valid board-states be $\mathcal{B}$, and let $\mathcal{G} \subset \mathcal{P} \times \mathcal{B}$ be the set of all legal game-states. Then any game state is represented as:
$$(p, B) \in \mathcal{G}, \quad \exists (\mathcal{V}, \mathcal{E}) \in \mathcal{B}: B = (\mathcal{V}, \mathcal{E}).$$

---

### 1.2 Definition of the Action-Space: Canonical Bijective Action Tree
BattleTech's action space is extremely sparse and state-dependent (the phase dictates whether movement, ranged fire, or physical combat is legal; weapon combinations depend on LOS, firing arcs, ammo, and heat). Enumerating all flat combinatorial actions across arbitrary boards is infeasible.

However, every BattleTech turn declaration decomposes into a sequence of smaller atomic sub-decisions before the game state advances under the transition kernel. We define $\mathcal{A}$ as the space of all actions and $\mathcal{A}_g$ as the legal action set for state $g \in \mathcal{G}$, encoded directly on `HeteroData['action']` as a **Unified Phase-Agnostic Canonical Action Tree** whose Step-0 roots (`parent_idx = -1`) are always selectable units (`SELECT_UNIT`).

Each tree node belongs to one of 11 sub-action types and carries a 17-dim feature vector $x_{a_k} \in \mathbb{R}^{17}$ (11-dim one-hot type + 6 bounded continuous covariates):

| Type ID | Sub-Action Name | Parent | `next_parent_idx` | Continuous Covariates `[f0..f5]` |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `SELECT_UNIT` | Root (`-1`) | Self | `[phase/2, 0, 0, 0, 0, 0]` |
| `1` | `MOVE_HEX` | `SELECT_UNIT` | Self | `[dist/15, dest_elev/10, has_woods, has_water, cover_flag, best_tmm/5]` |
| `2` | `MOVE_PATH` | `MOVE_HEX` | Terminal (`-2`) | `[mp/15, sin_f, cos_f, mode/3, tmm/5, psr_risk]` |
| `3` | `TORSO_TWIST` | `DECLARE_FIRE` | Self | `[twist (-1, 0, +1), 0, 0, 0, 0, 0]` |
| `4` | `SELECT_PRIMARY_TARGET` | `TORSO_TWIST` | `weapon_slot_0` group | `[num_elig_weapons/10, max_exp_dmg/40, dist/24, target_armor_ratio, 0, 0]` |
| `5` | `WEAPON_ASSIGN_TARGET` | `weapon_slot_i` | `weapon_slot_{i+1}` (or `-2`) | `[P(2d6 >= to_hit), is_primary, exp_dmg/20, heat/15, ammo_ratio, is_rear_arc]` |
| `6` | `WEAPON_SKIP` | `weapon_slot_i` | `weapon_slot_{i+1}` (or `-2`) | `[0, 0, 0, 0, 0, 0]` |
| `7` | `SELECT_PHYSICAL_TARGET` | `SELECT_UNIT` | Self | `[target_armor_ratio, target_is_prone, 0, 0, 0, 0]` |
| `8` | `PHYSICAL_ATTACK` | `SELECT_PHYSICAL_TARGET` | Terminal (`-2`) | `[P(2d6 >= to_hit), atk_type/3, exp_dmg/20, self_psr_risk, 0, 0]` |
| `9` | `END_OR_HOLD_FIRE` | `SELECT_UNIT` | Terminal (`-2`) | `[phase/2, 0, 0, 0, 0, 0]` |
| `10` | `DECLARE_FIRE` | `SELECT_UNIT` | Self | `[phase/2, 0, 0, 0, 0, 0]` |

#### Phase Trajectories, Binary `DECLARE_FIRE` Branching & Weapon-Phase 1-to-1 Bijection
1. **Movement Phase:** `SELECT_UNIT` $\to$ `MOVE_HEX` (reachable hexes only) $\to$ `MOVE_PATH` (facing + Walk/Run/Jump mode; terminal).
2. **Weapon Attack Phase (Binary Hold/Fire + Canonical Weapon-Ordered Bijection):**
   `SELECT_UNIT` $\to$ `{END_OR_HOLD_FIRE (terminal), DECLARE_FIRE}` $\to$ valid non-empty `TORSO_TWIST` $\to$ `SELECT_PRIMARY_TARGET(t^*)` $\to$ step through eligible weapons $w_0, \dots, w_{M-1}$ in **fixed canonical slot order**, selecting at each slot $i$ from `{WEAPON_SKIP(w_i), WEAPON_ASSIGN_TARGET(w_i -> t^*), WEAPON_ASSIGN_TARGET(w_i -> t_sec), ...}`.
   * **Why Binary `HOLD_FIRE` vs. `DECLARE_FIRE`?** Previously, `HOLD_FIRE` competed directly against up to 3 `TORSO_TWIST` siblings under `SELECT_UNIT`, splitting fire probability mass across twists (e.g., `HOLD_FIRE = 0.34` vs. three twists at `0.22` each would cause greedy `beam=1` decoding to hold fire despite $66\%$ total firing probability!). Introducing a single binary **`DECLARE_FIRE`** gate—emitted **if and only if** at least one twist exposes $\ge 1$ ready weapon with $\text{to\_hit} \le 12$—makes the fire/hold decision an exact binary marginal choice and completely eliminates non-functional twist branches without requiring brittle twist-signature deduplication (which would break under future Combined-Arms Tank Turret-Lock rules).
   * **Why Primary-First + Fixed Weapon Order?** Choosing `PRIMARY(t^*)` upfront locks the exact `+0` primary vs. `+1/+2` arc-dependent secondary to-hit penalty for every `(w_i, target)` pair immediately, while fixed weapon slot ordering completely eliminates the $M!$ permutation redundancy of simultaneous weapon declarations.
   * **Strict 1-to-1 Bijection Guard & TW p. 109 Primary-Target Alignment:** Each `SELECT_PRIMARY_TARGET(t^*)` branch precomputes `last_primary_capable_slot`. If zero weapons have fired at $t^*$ upon reaching that slot, `WEAPON_SKIP` and secondary targets are masked out. Under MegaMek's default *Total Warfare* p. 109 rule (`!ADVANCED_COMBAT_NO_FORCED_PRIMARY_TARGETS`), whenever $t^*$ lies outside the attacker's forward arc, forward-arc targets are excluded as secondaries under $t^*$, and `_decode_trajectory` emits primary-target weapon attacks first before secondary-target attacks—guaranteeing every legal firing declaration maps to **exactly one** sequence with identical `+0/+1/+2` modifiers across `rust-sim` and live MegaMek.
   * **Training vs. Deployment Decoding:** Training remains strictly stochastic categorical sampling ($\mu = \pi_{\tilde{\theta}}$) to preserve exact macro-level IMPALA Radon–Nikodym ratios. At evaluation and live MegaMek deployment, **pure step-by-step greedy decoding (`beam_width=1`) is preferred**: because `DECLARE_FIRE` resolves hold-vs.-fire cleanly as a depth-2 binary marginal choice (cutting live MegaMek greedy Hold-Fire from `36.8%` to `0.33%` across 24 4v4 matches), `beam_width=1` avoids unnormalized joint-log-probability beam search's length bias against deeper multi-weapon alpha strikes (`3.76x` vs. `2.77x` surviving BV ratio on paired 12-match Wave 1) while cutting inference latency by `~20%`.
   * **Dynamic Committed Heat:** As weapons fire across slots $0 \dots i-1$, a 2-dim live heat state `[committed_heat/30, (unit_heat + committed_heat - heat_cap)/30]` is injected into the autoregressive decoder without inflating static tree size.
3. **Physical Attack Phase:** `SELECT_UNIT` $\to$ `SELECT_PHYSICAL_TARGET` $\to$ `PHYSICAL_ATTACK` (Punch LA/RA, Kick, Push; terminal), or `SELECT_UNIT` $\to$ `END_OR_HOLD_FIRE` (pass).

Formally, the joint action space is $\mathcal{A} = \mathcal{A}^1 \times \mathcal{A}^2$ (non-active player set $\emptyset$). Parent-child masking (`_get_valid_step_mask`) is 100% phase-agnostic and identical between rollout sampling (`act_batch` / `get_action`) and parallel teacher-forcing evaluation (`evaluate_actions`).

---

### 1.3 Specification of the Transition Dynamics
The turn-based Markov Game transition kernel is:

$$\mathbb{P}: \mathcal{G} \times \mathcal{A}^1 \times \mathcal{A}^2 \mapsto \mathcal{M}_{\mathcal{G}}$$

where $\mathcal{M}_{\mathcal{G}}$ is the space of probability measures over $\mathcal{G}$. Conditional on $(g, a^1 \times a^2)$, declared actions resolve deterministically (movement/facing) or via 2d6 rolls (to-hit, cluster, hit-location, critical hits, PSRs, heat checks) to produce $g'$, satisfying the Markov property.

---

### 1.4 Reward Structure ($R$): Zero-Sum Victory Points + Annealed Lanchester Kill Shaping
To guarantee a competitive Nash Equilibrium and avoid cooperative local minima, the environment strictly enforces a zero-sum constraint at every step: $\mathcal{R}^{(1)}_t = -\mathcal{R}^{(2)}_t$.

Empirical ablations revealed two decisive lessons on BattleTech credit assignment:
1. **Drop Artificial Tertiary Penalties (TP):** External heat/PSR penalties were dropped completely. BattleTech's rules already punish overheating organically via movement reductions, to-hit penalties, shutdown checks, and ammo explosions—and optimal 3025 brawlers routinely push `10–14` heat on lethal focus-fire volleys. Removing TP eliminates hand-crafted heuristic bias in alignment with the bitter lesson.
2. **Lanchester Unit-Destruction BV (`kill_weight`) as a Step-Function Focus-Fire Bridge:** Pure continuous surviving-BV shaping ($\Delta \text{BV}_{\text{surv}}$) rewards spreading damage equally across multiple enemies, whereas multi-unit BattleTech obeys **Lanchester's Square Law**: removing one enemy Mech from the board permanently deletes its outgoing DPS and flanking threat, shifting win probability discontinuously. We therefore decompose dense shaping into continuous armor/structure attrition ($\Delta \text{BV}_{\text{surv}}$) and a **strictly zero-sum discrete unit-destruction step function** ($\Delta \text{BV}_{\text{alive}}$, tracking the sum of initial BVs of currently alive units per side):

$$\mathcal{R}^{(1)}_t = \beta_{\text{obj}} \left(\Delta \text{VP}_t^{(1)} - \Delta \text{VP}_t^{(2)}\right) + \beta_{\text{BV}}(n) \cdot \frac{2\left(\Delta \text{BV}_{\text{surv},t}^{(1)} - \Delta \text{BV}_{\text{surv},t}^{(2)}\right)}{\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)}} + \beta_{\text{kill}}(n) \cdot \frac{2\left(\Delta \text{BV}_{\text{alive},t}^{(1)} - \Delta \text{BV}_{\text{alive},t}^{(2)}\right)}{\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)}}$$

* **Step-Function Properties & Annealing to Sparse Win/Loss:** Whenever an enemy Mech with initial BV $B_k$ is destroyed (headshot, CT destruction, ammo explosion, or 6 pilot hits), $\Delta \text{BV}_{\text{alive}}^{(2)} = -B_k$, emitting an immediate positive step reward $+2\,\beta_{\text{kill}}\, B_k / (\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)})$ (and its exact negation on friendly loss, preserving $\mathcal{R}^{(1)}_t + \mathcal{R}^{(2)}_t = 0$). Because every game-winning wipeout requires killing every enemy unit, $\beta_{\text{kill}}$ is closely aligned with win probability while giving crisp mid-game credit assignment in 100+ turn `4v4` matches. During **Stage 2 Self-Play League**, **both $\beta_{\text{BV}}(n) \to 0$ and $\beta_{\text{kill}}(n) \to 0$ anneal linearly to `0.0`** so asymptotic policies optimize pure sparse win/loss probability (with Round-30 adjudication tiebreak).

### 1.5 Definition of the Markov Game
We formally define BattleTech Classic as the discrete-time, fully-observable Markov Game tuple:

$$\mathcal{M} = \langle \mathcal{G}, \mathcal{A}^1, \mathcal{A}^2, \mathbb{P}, \mathcal{R}, \gamma \rangle$$

---

## 2. Neural Network Architecture

The architecture separates **Shared Global-Local Graph Representation** from **Macro-Value Estimation (Attention-Pooled Scalar Critic)** and **Micro-Tactical Action Selection (3-Slot Autoregressive Latent-Memory Pointer Actor)**.

### 2.0 Complete End-to-End Architecture Diagram (`d=256, K=48` $\approx 15.78\text{M}$ params)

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

### 2.1 Multi-Stage Residual HGT with Interstitial Full-Board Perceiver Enrichment
The state graph $g_t = (b_t, p_t)$ consists of nodes $n \in \mathcal{V}_{b_t}$ and edges $\varepsilon \in \mathcal{E}_{b_t}$ with node-type identifier $\tau(n)$, edge-type identifier $\phi(\varepsilon)$, and 1-hop neighbourhood $\mathcal{N}_{b_t}(n)$.

1. **Normalized Projections:** Each node type $\tau \in \{\text{hex}, \text{unit}, \text{weapon}\}$ passes through `LayerNorm(d_in) -> Linear(d_in, d)` before message passing.
2. **Heterogeneous Graph Transformer (HGT) Message Passing:** Within each Pre-Norm residual HGT layer $l$:
   $$\tilde{h}_n^{(l-1)} = \text{LayerNorm}\!\left(h_n^{(l-1)}\right)$$
   $$Q(n_\iota) = \tilde{h}_{n_\iota}^{(l-1)} W_{Q\text{-}\tau(n_\iota)}, \quad K(n_s) = \tilde{h}_{n_s}^{(l-1)} W_{K\text{-}\tau(n_s)}, \quad V(n_s) = \tilde{h}_{n_s}^{(l-1)} W_{V\text{-}\tau(n_s)}$$
   $$\text{Attention}(n_s, \varepsilon_{s,\iota}, n_\iota) = \underset{\forall n_s \in \mathcal{N}_{b_t}(n_\iota)}{\text{Softmax}} \left( \frac{K(n_s) W^{\text{ATT}}_{\phi(\varepsilon_{s,\iota})} Q(n_\iota)^T}{\sqrt{d}} \cdot \mu_{\langle \tau(n_s), \phi(\varepsilon_{s,\iota}), \tau(n_\iota) \rangle} \right)$$
   $$h_{n_\iota}^{(l)} = h_{n_\iota}^{(l-1)} + \text{GELU} \left( \sum_{n_s \in \mathcal{N}_{b_t}(n_\iota)} \text{Attention}(n_s, \varepsilon_{s,\iota}, n_\iota) \cdot \left(V(n_s) W^{\text{MSG}}_{\phi(\varepsilon_{s,\iota})}\right) W_{A\text{-}\tau(n_\iota)} \right)$$
3. **Interstitial Full-Board Perceiver Read–Process–Write ($O(K \cdot N_{\text{all}})$, zero new edges):**
   To break the 4-hop hex receptive field barrier without $O(N^2)$ attention or feature washout from mean/max pooling, we form $H_{\text{all}} = (H_{\text{hex}} + \tau_{\text{hex}}) \cup (H_{\text{unit}} + \tau_{\text{unit}}) \cup (H_{\text{weapon}} + \tau_{\text{weapon}})$ and interleave a Perceiver RPW block between HGT stages `hgt_stages=(4, 2)` (with $K=32$ at $d=128$ or $K=48$ at $d=256$):
   * **Read:** $Z = \text{MultiHeadAttention}(Q=L,\, K=H_{\text{all}},\, V=H_{\text{all}}) \in \mathbb{R}^{K \times d}$
   * **Process:** $Z' = \text{TransformerBlock}(Z) \in \mathbb{R}^{K \times d}$ (2 layers of dense $K \times K$ latent self-attention)
   * **Write:** $H_v' = H_v + \alpha_v \cdot \text{MultiHeadAttention}(Q=H_v,\, K=Z',\, V=Z')$ for each $v \in \{\text{hex}, \text{unit}, \text{weapon}\}$ (zero-initialized residual gate $\alpha_v$).
4. **Post-Perceiver Local HGT Stage ($L_{\text{post}}=2$) & Shared Latent Memory $M_t$:**
   $L_{\text{post}}$ additional HGT layers refine every candidate hex, unit, and weapon with global context baked in. A final Perceiver Read produces $Z_{\text{latent}} \in \mathbb{R}^{K \times d}$, concatenated with the projected context token $z_{\text{ctx}} = \text{MLP}(\text{LayerNorm}(p_t)) \in \mathbb{R}^{1 \times d}$ to form a single shared **Latent Memory** consumed directly by both Actor and Critic:
   $$M_t = \big[Z_{\text{latent}};\, z_{\text{ctx}}\big] \in \mathbb{R}^{(K+1) \times d}$$

---

### 2.2 3-Slot Action Embeddings & Latent-Memory Transformer Pointer Actor
Every candidate sub-action $a_k \in \mathcal{V}_{\mathcal{A}_g^\eta}$ uses **three dedicated node-embedding slots** (preventing overwrite between target unit and target weapon; unused slots with `idx = -1` are zero-masked to $\mathbf{0} \in \mathbb{R}^d$, while the 11-dim sub-action type one-hot in $x_{a_k} \in \mathbb{R}^{17}$ provides a learned per-type bias):

$$e_{a_k} = \text{ActionMLP}\Big( H_{\text{sourceUnit}} \oplus H_{\text{targetNode (hex or unit)}} \oplus H_{\text{weapon}} \oplus x_{a_k} \Big) \quad \forall a_k \in \mathcal{V}_{\mathcal{A}_g^\eta}$$

Action-tree traversal is modeled as a sequential **Mini-MDP** conditioned on $M_t$ via a 2-layer causal **`TransformerDecoder`**:

1. **Causal Self-Attention + Latent Memory Cross-Attention:**
   $$s_k = \text{TransformerDecoder}\!\Big(\text{tgt} = \big[\text{START},\, e_{a_0} + h_{\text{heat}, 0},\, \dots,\, e_{a_{k-1}} + h_{\text{heat}, k-1}\big],\;\; \text{memory} = M_t\Big)_k$$
   *(During teacher-forcing evaluation, causality allows all steps across a GPU batch to execute in a single parallel FlashAttention/SDPA pass.)*
2. **Scaled Bilinear Pointer Scoring:**
   $$\text{Logits}(\zeta) = \frac{1}{\sqrt{d}} \, s_k^T W_{\text{pointer}} e_\zeta, \qquad \pi_\theta(a \mid g_t) = \prod_{k=0}^{\varphi(a)-1} \frac{\exp\!\left(\text{Logits}(a_k)\right)}{\sum_{\zeta \in \mathcal{C}(a_{k-1})} \exp\!\left(\text{Logits}(\zeta)\right)}$$

---

### 2.3 Attention-Pooled Scalar Macro Critic ($V_\omega(g_t)$)
Earlier iterations flattened $M_t \in \mathbb{R}^{(K+1) \times d}$ into an $(K+1)d$-dimensional vector feeding $E=8$ independent MLP heads (`25.89M` parameters at $d=256, K=48$ — $62.9\%$ of the old `41.15M` model!). Moreover, sharing a single HGT+Perceiver encoder across 8 shallow heads yields correlated epistemic variance estimates without a principled Bayesian mechanism over the latent embeddings.

We replace that flattened 8-head block with a single lean **`AttentionPooledCritic`** (`~0.53M` params at $d=256$, **49× smaller** and $O(d^2)$ invariant to latent length $K$):

1. **Cross-Attention Value Pooling:** $Q_{\text{val}} \in \mathbb{R}^{4 \times d}$ (4 learned value queries) cross-attends into the shared latent memory $M_t \in \mathbb{R}^{(K+1) \times d}$ with Pre-Norm and residual connection:
   $$U_{\text{val}} = Q_{\text{val}} + \text{MultiHeadAttention}\!\Big(Q = \text{LayerNorm}(Q_{\text{val}}),\; K = \text{LayerNorm}(M_t),\; V = \text{LayerNorm}(M_t)\Big) \in \mathbb{R}^{4 \times d}$$
2. **Scalar Value Readout:**
   $$V_\omega(g_t) = W_2 \, \text{GELU}\!\Big(\text{LayerNorm}\!\big(W_1 \, \text{Flatten}(U_{\text{val}}) + b_1\big)\Big) + b_2 \in \mathbb{R}$$
   where $\text{Flatten}(U_{\text{val}}) \in \mathbb{R}^{4d}$ and $\text{GELU}(x) = x\,\Phi(x) = \frac{x}{2}\big[1 + \text{erf}(x/\sqrt{2})\big]$ is the Gaussian Error Linear Unit.

Exploration is driven cleanly through action-tree entropy regularization, Prioritized Fictitious Self-Play (PFSP) League diversity, and Perturbed State Initialization (PSI)—reserving principled distributional RL (**IMPALA + IQN**) and genuinely Bayesian epistemic uncertainty for §4.3.

---

### 2.4 Future Exploration: Spatio-Temporal Stacked Graphs (STGNN)
The current architecture operates strictly on the contemporary spatial graph, as heat, armor, TMM, facing, and LOS threats form a Markovian statistic. If multi-turn momentum or adversarial tracking later proves beneficial, the graph natively extends to a **Spatio-Temporal GNN** by adding Temporal Edges $\mathcal{E}_{\text{temporal}}: \mathcal{V}_{E_{t-i}} \to \mathcal{V}_{E_t}$ without inflating hex-grid memory.

---

## 3. Optimization Framework: Macro-Level IMPALA (V-Trace)

Aligned with Espeholt et al. (2018, IMPALA), trajectory generation runs in parallel CPU threads inside `rust-sim/` (`VecBattleTechEnv` or multi-worker async actors running diverse board/opponent configurations) decoupled from batched GPU optimization (RTX 5090). Core training remains **100% model-free**—using `rust-sim/` strictly as a fast, verified rules engine with zero simulator rollback or lookahead.

Notation: **$t, s, j$** index **macro game turns** in $\mathcal{M}$; **$m \in \{0, \dots, M_t - 1\}$** (with $M_t = \varphi(a_t)$) index **micro sub-actions** traversing the Canonical Action Tree within turn $t$.

### 3.1 Exact Macro-Level Importance Ratios & Scalar V-Trace Targets ($v_t$)
Because the Value Critic $V_\omega(g_t)$ evaluates the **macro board state** $g_t$, both the Critic's V-Trace recursion and the Actor's policy gradient operate strictly at the **macro-action boundary** using the exact Radon–Nikodym derivative of the complete turn action $a_t = (a_{t,0}, \dots, a_{t,M_t-1})$:

$$\rho_t = \frac{\pi_\theta(a_t \mid g_t)}{\mu(a_t \mid g_t)} = \exp\!\left(\sum_{m=0}^{M_t - 1} \Big[\log \pi_\theta(a_{t,m} \mid g_t, a_{t,<m}) - \log \mu(a_{t,m} \mid g_t, a_{t,<m})\Big]\right)$$

$$\bar{\rho}_t = \min\!\left(\bar{\rho},\; \rho_t\right), \qquad c_t = \lambda_{\text{trace}} \min\!\left(\bar{c},\; \rho_t\right)$$

The scalar V-Trace target $v_t$ is defined recursively from detached value estimates $V_{\tilde{\omega}}$:

$$\delta_s V = \bar{\rho}_s \left(r_s + \gamma (1 - d_s) V_{\tilde{\omega}}(g_{s+1}) - V_{\tilde{\omega}}(g_s)\right)$$

$$v_t = V_{\tilde{\omega}}(g_t) + \delta_t V + \gamma (1 - d_t) \, c_t \left(v_{t+1} - V_{\tilde{\omega}}(g_{t+1})\right)$$

Under 1-pass asynchronous consumption, the Espeholt et al. (2018) V-Trace operator is a **contraction mapping** whose unique fixed point is $V^{\pi_{\bar{\rho}}}$ (with $V^{\pi_{\bar{\rho}}} = V^\pi$ as $\bar{\rho} \to \infty$, and tight bias-variance control at $\bar{\rho} = \bar{c} = 1.0$).

### 3.2 Actor Gradient: Pure 1-Pass IMPALA vs. Opt-In Synchronous Multi-Epoch Clipping
The 1-step V-Trace turn advantage is:

$$A_t = r_t + \gamma (1 - d_t) v_{t+1} - V_{\tilde{\omega}}(g_t)$$

1. **Canonical Pure 1-Pass IMPALA V-Trace (`ppo_clip = 0.0`, default):**
   Used in asynchronous multi-worker IMPALA (`impala_master.py`) and single-pass `rust-sim` rollouts (`--vtrace-epochs 1`). Each rollout chunk is consumed once, preserving exact Espeholt contraction guarantees:
   $$\nabla_\theta \hat{L}_{\text{actor}}(\theta) = -\hat{\mathbb{E}} \left[ \bar{\rho}_t \, \nabla_\theta \!\left[\log \pi_\theta(a_t \mid g_t)\right] A_t \right]$$
2. **Opt-In Macro-Level PPO Clipping (`--ppo-clip > 0.0`, `--target-kl > 0.0`):**
   Strictly an opt-in trust-region guard for **synchronous multi-epoch** runs (`--vtrace-epochs > 1`, where reusing the same on-policy chunk shifts $\pi_\theta$ away from $\mu$ on epochs $2+$). Note that PPO clipping replaces IMPALA's exact off-policy V-Trace fixed point with a local trust-region surrogate:
   $$\hat{L}_{\text{actor}}^{\text{clip}}(\theta) = -\hat{\mathbb{E}}\!\left[\min\!\big(\rho_t A_t,\; \text{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon) A_t\big)\right]$$
   paired with the exact non-negative **Schulman $k_3$ KL estimator** $\widehat{D}_{\text{KL}}(\pi_\theta \| \mu) = \hat{\mathbb{E}}[(\rho_t - 1) - \log \rho_t]$ for epoch early stopping.

In both regimes, per-step entropy regularization is summed across all legally masked valid candidates $\mathcal{C}(a_{t,m-1})$:

$$\hat{L}_{\text{entropy}}(\theta) = \hat{\mathbb{E}} \left[ \sum_{m=0}^{M_t - 1} \sum_{\zeta \in \mathcal{C}(a_{t,m-1})} \pi_\theta(\zeta \mid g_t, a_{t,<m}) \log \pi_\theta(\zeta \mid g_t, a_{t,<m}) \right]$$

### 3.3 Critic Gradient (Standard Scalar MSE)
The single `AttentionPooledCritic` minimizes standard Mean Squared Error against the detached V-Trace targets $v_t$:

$$\hat{L}_{\text{critic}}(\omega) = \hat{\mathbb{E}}\!\left[\big(V_\omega(g_t) - v_t\big)^2\right]$$

### 3.4 Unified Co-Training Objective with Annealed Supervised BC
When optional BC co-training is active ($\lambda_{\text{BC}}(n) > 10^{-5}$), the total objective combines RL and teacher-forced BC:

$$\mathcal{L}_{\text{total}} = \hat{L}_{\text{actor}} + c_{\text{crit}}\,\hat{L}_{\text{critic}} + c_{\text{ent}}\,\hat{L}_{\text{entropy}} + \lambda_{\text{BC}}(n)\,\mathcal{L}_{\text{BC}}$$

Once $\lambda_{\text{BC}}(n) \le 10^{-5}$, the expert forward pass is skipped completely.

### 3.5 Parameter-Space Compactness & Optimization Dynamics (`AdamW`)
All trainable parameters $\theta_t \in \mathbb{R}^p$ are updated via decoupled **AdamW** (Loshchilov & Hutter, 2019) with $\beta_1 = 0.9$, $\beta_2 = 0.999$ ($\beta_1^2 < \beta_2$), and $\lambda = 10^{-4}$ across all parameter groups:

$$\theta_t = (1 - \eta_t \lambda)\,\theta_{t-1} - \eta_t u_t, \qquad u_t = \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}$$

By Cauchy–Schwarz on the exponential moment recurrences, the adaptive step is uniformly coordinate-wise bounded independent of $\|\nabla_\theta \mathcal{L}\|$: $\|u_t\|_\infty \le C_{\beta_1, \beta_2} := [(1-\beta_2)(1-\beta_1^2/\beta_2)]^{-1/2} < \infty$. For $0 < \eta_t \lambda \le 1$, unrolling the recurrence yields a strict convex combination:

$$\|\theta_t\|_\infty \le \alpha_t \|\theta_0\|_\infty + (1 - \alpha_t)\frac{C_{\beta_1, \beta_2}}{\lambda} \le \max\!\left(\|\theta_0\|_\infty,\; \frac{C_{\beta_1, \beta_2}}{\lambda}\right) \qquad \forall t \ge 0, \quad \alpha_t := \prod_{s=1}^{t}(1 - \eta_s \lambda)$$

Consequently, the closure $\overline{\{\theta_t\}_{t \ge 0}}$ remains inside a positively invariant **compact** $\ell_\infty$-hypercube $K_\theta$ without requiring an explicit hard projection operator $\Pi_{B_R}$—acting as a momentum-smoothed Frank–Wolfe dynamics over $\|\theta\|_\infty \le 1/\lambda$ (Xie & Li, 2024). Crucially, because $C_{\beta_1,\beta_2}$ does not depend on $\|\nabla_\theta \mathcal{L}\|$, this breaks the circularity of proving bounded gradients on $K_x \times K_\theta$: joint compactness of $K_x \times K_\theta$ holds *a priori*, and our $C^\infty$ architecture then guarantees uniformly bounded $\nabla_x f_\theta$ and $\nabla_\theta \mathcal{L}$ across training. Empirically at $d=256$ (`15.78M` params), pairing `weight_decay=1e-4` with conservative RL fine-tuning learning rates ($\eta \in [3.5\times 10^{-5}, 6.0\times 10^{-5}]$) keeps $\|w\|_2$ flat ($\approx 188.2$) and prevents catastrophic drift from BC representations.

---

## 4. Bootstrapping, Behavioural Cloning, Curriculums & League Training

### 4.1 Behavioural Cloning via Teacher Forcing (`train_bc.py`)
Prior to RL, the Actor undergoes pure Teacher-Forcing Behavioral Cloning over `rust-sim` heuristic bot trajectories (`1v1..4v4+`) generated by a **single coherent teacher policy** (`BotProfile::Princess` / `DEFAULT`) using Segmented Cross-Entropy Loss summed across the canonical hierarchy length $K_t = \varphi(a_t^*)$:

$$\mathcal{L}_{\text{BC}} = \hat{\mathbb{E}} \left[ -\sum_{k=0}^{K_t-1} \log \left( \frac{\exp\!\left(\frac{1}{\sqrt{d}}\, s_{t,k}^T W_{\text{pointer}} e_{a_{t,k}^*}\right)}{\sum_{\zeta \in \mathcal{C}(a_{t,k-1}^*)} \exp\!\left(\frac{1}{\sqrt{d}}\, s_{t,k}^T W_{\text{pointer}} e_\zeta\right)} \right) \right]$$

Simultaneously, the scalar `AttentionPooledCritic` is warm-started via MSE against discounted Monte Carlo returns $G_t$.

* **Why Single-Mode BC Followed by Varied-Opponent RL:** Supervised imitation over a mixture of mutually contradictory, unobserved teacher personalities (`BERSERK` vs. `CAUTIOUS_SNIPER`) forces the conditional policy to output their Bayes-optimal mixture, inflating irreducible cross-entropy and entering RL with overly diffuse action distributions. Cloning a single coherent `DEFAULT` teacher first yields a sharp, low-entropy tactical prior (`val_CE = 0.4157`, `val_Top1 = 83.9%`, `val_Top3 = 96.8%`); opponent diversity (`PrincessVaried`, `3/8 DEFAULT` + `5 × 1/8` specialists) is then introduced in Stage 1 and Stage 2 RL, where maximizing expected zero-sum return naturally induces one coherent best-response policy against all six profiles.

### 4.2 Curriculum, Rust-Only Trajectory Generation & League Training (`train_rl.py`, `distill_policy.py`)
1. **Rust-Only Trajectory Generation / MegaMek Validation Discipline:** All training trajectories (`1v1`, `2v2`, `3v3`, `4v4+`) are generated exclusively inside `rust-sim/` at $>5{,}000$ steps/s. Live headless MegaMek is reserved strictly for Layer 2–4 parity verification and held-out Princess validation gauntlets (`eval_princess_gauntlet.py`).
2. **Stage 1 (Multi-Scale Stationary MDP Validation):** Trains across `1v1..4v4` against `PrincessVaried` (`3/8 DEFAULT` + `1/8` each of `RUTHLESS`, `BERSERK`, `CAUTIOUS_SNIPER`, `COHESIVE_LANCE`, `PIRATE`) with Lanchester `kill_weight` + light `bv_weight` and in-memory PSI (`GameState::clone()`).
3. **Stage 2 (Pure Sparse Self-Play Elo League):** Anneals **both $\beta_{\text{BV}} \to 0$ and $\beta_{\text{kill}} \to 0$** while pitting the learner against a Prioritized Fictitious Self-Play (PFSP) pool of frozen historical checkpoints plus `PrincessVaried` anchors—pushing symmetrically toward the true zero-sum Nash Equilibrium without cyclic forgetting.
4. **Weight-Norm Telemetry & Full Cosine Horizon:** We log global parameter L2 norm ($\|w\|_2$) alongside win rate and save both `_best` and `_latest` checkpoints across full cosine cycles with AdamW weight decay (`1e-4`), avoiding premature early stopping so late-stage generalization / representation sharpening can emerge cleanly.
5. **Optional Product-of-Experts (PoE) Consolidation (`distill_policy.py`):** When consolidating multiple diverse seeds or league specialists into a single fast deployment checkpoint, online DAgger Soft-Target KL Distillation minimizes exact step-level $D_{\text{KL}}(\pi_{\text{PoE}} \| \pi_{\text{student}})$ + scalar Critic MSE without adding inference overhead.

### 4.3 Future Considerations: Distributional RL (IMPALA + IQN), Bayesian Uncertainty & Search
* **Principled Distributional RL — IMPALA + IQN:** Rather than heuristic histogram critics (which introduce fixed-support bin discretization artifacts), BattleTech's heavy-tailed 2d6 aleatoric variance is best captured in a future dedicated pass by wrapping **Implicit Quantile Networks (IQN)** (Dabney et al., 2018) inside IMPALA's off-policy change-of-measure framework (computing a V-Trace quantile target analogue alongside entropy regularization, yielding exact risk-sensitive / tail-aware return distributions).
* **Genuinely Bayesian Epistemic Uncertainty:** Exploring true variational / Bayesian posterior uncertainty over action-conditioned value or policy representations—rather than ad-hoc shared-backbone MLP head ensembles—remains an open research direction if sparse-reward exploration bottlenecks appear in Combined Arms.
* **World-Model / Ground-Truth Search:** Optional evaluation of Sampled/Gumbel MCTS (Hubert et al., 2021; Danihelka et al., 2022) on `rust-sim/` or LeWorldModel (`SIGReg` regularizer, Maes et al., 2026) / SBEED primal-dual Bellman updates (Dai et al., 2018) as future extensions; core Stages 0–2 remain strictly model-free.

---

## 5. Software Architecture, Verification & Inference

### 5.1 Rust Simulation Engine, Verification Pyramid & MegaMek Bridge
* **Training Fast Path (`rust-sim/` $\leftrightarrow$ `python-rl/training/`):** Vectorized 3025 IntroTech matches (`1v1..4v4+`) run across 16 CPU threads via Rayon + PyO3, returning zero-copy contiguous NumPy/PyTorch tensors directly to the RTX 5090 learner.
* **4-Layer Verification Standard:** (1) Rust newtypes + **AWS Kani** SMT proofs (`cargo kani`) + `proptest` fuzzing; (2) Zero-mismatch differential oracle (`RLParityOracle.java`) across 348 `.mtf` Mechs, clean `16x17` boards, LOS, pathfinding, GATOR, physical; (3) `TapeMMRandom` golden-trace replay + 50k-trial Monte Carlo KS/$\chi^2$ checks; (4) `torch.allclose(..., atol=1e-6)` tensor & logit parity between live MegaMek Java (`RLTensorBuilder.java`) and `rust-sim/` (`test_schema_parity.py`).
* **Live MegaMek API Contract:** Streams static topology (`V_H`, `E_adj`) once per match and lightweight MessagePack step deltas conforming to [`schema/state_schema.json`](schema/state_schema.json) (`"1.0"`) with zero runtime dependency on `rust-sim/`.

### 5.2 Inference Time Considerations
With the lean `AttentionPooledCritic`, a full `d=256, K=48` deployment checkpoint is only `15.78M` parameters (down `2.61x` from `41.15M`; `182 MB` on disk) and runs purely via a single forward pass of the Multi-Stage HGT + Perceiver Encoder and Latent-Memory Pointer Decoder at greedy `beam_width=1` (zero simulator rollbacks at runtime), delivering `27.8 ms` median CPU latency (`53 ms` under 6-JVM parallel CUDA load) and `atol=1e-6` live tensor parity inside MegaMek games.

---

## 6. References
1. **IMPALA & V-Trace:** Espeholt, L., et al. (2018). *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*.
2. **SBEED (Primal-Dual Optimization):** Dai, B., et al. (2018). *SBEED: Convergent Reinforcement Learning with Nonlinear Function Approximation*. ICML 2018.
3. **Heterogeneous Graph Transformer:** Hu, Z., et al. (2020). *Heterogeneous Graph Transformer*. WWW 2020.
4. **AlphaStar:** Vinyals, O., et al. (2019). *Grandmaster level in StarCraft II using multi-agent reinforcement learning*. Nature.
5. **Perceiver IO:** Jaegle, A., et al. (2021). *Perceiver IO: A General Architecture for Structured Inputs & Outputs*. ICLR 2022.
6. **Implicit Quantile Networks:** Dabney, W., et al. (2018). *Implicit Quantile Networks for Distributional Reinforcement Learning*. ICML 2018.
7. **MuZero & Gumbel MuZero:** Schrittwieser, J., et al. (2020); Hubert, T., et al. (2021); Danihelka, I., et al. (2022).
8. **LeWorldModel:** Maes, L., et al. (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*.
9. **Kani Rust Verifier:** AWS (2022). *Kani: A Bit-Precise Model Checker for Rust*.
10. **AdamW (Decoupled Weight Decay):** Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. ICLR 2019 (`arXiv:1711.05101`).
11. **Implicit Bias of AdamW ($\ell_\infty$ Constrained / Frank–Wolfe):** Xie, S., & Li, Z. (2024). *Implicit Bias of AdamW: $\ell_\infty$ Norm Constrained Optimization*. ICML 2024 (`arXiv:2404.04454`).
