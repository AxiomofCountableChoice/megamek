# Reinforcement Learning Agent for BattleTech Classic (v2 Architecture)

## Abstract
In this document we specify a Markov Game with which to define a (two-player) game of BattleTech Classic, grounded initially in the **Strict 3025 IntroTech BattleMech** ruleset (with extensibility to TotalWar ground rules, excluding naval/aerospace elements). MegaMek would normally form an ideal simulator for BattleTech's rules; however, the throughput of the current MegaMek implementation limits the volume of game trajectories that can be generated in a reasonable amount of time. As such, the approach taken pairs a formally verified, high-throughput **Rust + PyO3** simulator (`rust-sim/`) with a **Frozen v2 Shared StateGraph & Canonical ActionTree Contract** (`schema/v2_schema.json`), a **Multi-Stage Heterogeneous Graph Transformer + Perceiver + Autoregressive Latent-Memory Pointer** neural architecture, and an **In-Memory Async Macro-Level IMPALA (V-Trace)** training framework with annealed Behavioral Cloning and Perturbed State Initialization—preserving full compatibility between the Rust training simulator and production MegaMek so the trained agent can be deployed directly inside live MegaMek games without relying on simulator rollback/oracle lookahead.

---

## 1. BattleTech as a Two-Player Zero-Sum Markov Game

### 1.1 Definition of the State-Space
BattleTech is a game that features multiple stochastic elements governed by 2d6 dice rolls (to-hit, cluster, hit-location, critical-hit, piloting-skill, and heat-check rolls), and additionally features multiple phases per round that require differing sets of actions from the players. BattleTech Classic features 7 phases per round:

1. **_Initiative Phase_**: Here the order of play is determined for the current round, with the winner of initiative acting last in each of the subsequent phases—giving them an information advantage.
2. **_Movement Phase (Ground)_**: Movement of ground units (Walk, Run, Jump); important considerations include accrual of Target Movement Modifiers (TMM), positioning to avoid or gain Line of Sight (LOS), taking advantage of cover and range bracketing, objective positioning, and movement Piloting Skill Rolls (PSRs). *(Charge and Death-From-Above attacks are deferred to v2.)*
3. **_Movement Phase (Aerospace)_**: As above, except for Aerospace units (excluded from scope).
4. **_Weapon Attack Phase_**: Ranged weapon phase involving torso/turret twisting, primary and secondary target declarations, weapon fire assignments, and resolution of LOS ambiguity. All damage and critical hits are resolved simultaneously at the end of the phase.
5. **_Physical Attack Phase_**: Specific to physical attacks (Punches, Kicks, Pushes), with damage and PSRs again resolved simultaneously at the end of the phase.
6. **_Heat Phase_**: Heat dissipation from operable heat sinks (plus standing-water bonuses) and heat-scale effects (movement penalties, accuracy penalties, shutdown checks, and ammo explosion checks).
7. **_End Phase_**: Pilot consciousness rolls, torso/turret resets, and victory/adjudication checks (including a Round-30 adjudication cap during training). This signals the end of the current round and the start of the next one.

Given the structure above, there are two essential components of state: the current board configuration and the phase/turn metadata. We represent the board state as an **augmented heterogeneous graph** $(\mathcal{V}, \mathcal{E})$, strictly codified in [`schema/v2_schema.json`](schema/v2_schema.json).

#### Node Sets ($\mathcal{V} = \mathcal{V}_H \cup \mathcal{V}_U \cup \mathcal{V}_W$)
To represent the information each node contains while preventing unbounded covariates from distorting `LayerNorm` and hurting generalisability across board sizes and unit classes, all raw continuous node features are scaled to bounded $O(1)$ ranges (typically $[-1, 1.5]$) and passed through per-node-type `LayerNorm` before projection:

1. **Hex Nodes ($\mathcal{V}_H$, 16 dims):** Encode terrain geometry *and* physical map scale:
   `x/(W-1)`, `y/(H-1)`, `min(x, W-1-x)/16`, `min(y, H-1-y)/17` *(preserving physical hex distance to every map border across `16x17` and `32x34` battlefields)*, `elevation/10`, `light_woods`, `heavy_woods`, `water_depth/4`, `rough`, `pavement`, `road`, `fire_smoke`, `building_cf/100`, `objective_vp/10`, `is_extraction_zone`, `(elevation - mean_elev)/10`.
2. **Entity Nodes ($\mathcal{V}_U$, 66 dims — `v2.1` Combined-Arms Ground $\sigma$-Algebra):** Encode complete unit status, damage state, and combined-arms ground capabilities in MegaMek's `Mek.LOC_*` ordering (`HD, CT, RT, LT, RA, LA, RL, LL`, mapping Tank `LOC_BODY = 0` and Infantry troopers cleanly):
   `is_friendly`, `x_norm`, `y_norm`, `sin/cos(facing)`, `sin/cos(secondary_facing)`, `heat/30`, `heat_capacity/30`, `armor_ratio`, `internal_ratio`, `tmm/5`, `speed_mode/3`, `gunnery/8`, `piloting/8`, `walk_mp/10`, `run_mp/15`, `jump_mp/10`, `weight/100`, `is_prone`, `is_destroyed`, `is_immobile`, `is_shutdown`, `pilot_unconscious`, `gyro_hits/2`, `engine_hits/3`, `sensor_hits/2`, `la_actuator_penalty/4`, `ra_actuator_penalty/4`, `leg_actuator_hits/8`, `is_done_this_phase`, `unit_class_one_hot(4: BipedMek/Vehicle/Infantry/Other)`, `height/3`, 8 front armor ratios, 3 rear armor ratios (`CT, RT, LT`), 8 internal structure ratios, `initial_bv/3000`, plus `v2.1` genuine state-space completions: `crew_hits/6`, `is_secondary_facing_locked` *(prone Mek, turretless Tank, or turret-locked Tank)*, and 8 per-location explosive ammo blast potentials `min(explosive_ammo_dmg[loc], 200)/200`.
3. **Weapon Nodes ($\mathcal{V}_W$, 14 dims — `v2.1`):** Encode weapon kinematics, logistics, and mount geometry:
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

Defining the sets:
$$\mathcal{V} = \mathcal{V}_U \cup \mathcal{V}_W \cup \mathcal{V}_H, \qquad \mathcal{E} = \bigcup_{e \in \mathcal{T}} \mathcal{E}_e, \qquad \mathcal{T} = \left\lbrace \text{hexAdj}_i, \text{occupies}, \text{occupied\_by}, \text{equips}, \dots \right\rbrace$$

we have that the graph $(\mathcal{V}, \mathcal{E})$ represents the game board-state at any given time. To capture meta-information and physical battlefield scale, we let $\mathcal{P} \subset \mathbb{R}^{14}$ be the space of global phase metadata vectors $p_t$:
* Turn and round counters (`turn/50`, `round/30`)
* Current phase identifier (`phase_id/2`) and initiative status (`is_init_winner`)
* Remaining unit activations (`my_act/12`, `enemy_act/12`)
* Normalized force Battle Values, Victory Points, and Tertiary Penalties (`bv1_norm`, `bv2_norm`, `vp1`, `vp2`, `tp1/10`, `tp2/10`)
* Absolute battlefield dimensions (`board_width/32`, `board_height/34`)

Let the space of all valid board-states be $\mathcal{B}$, and let $\mathcal{G} \subset \mathcal{P} \times \mathcal{B}$ be the set of all legal game-states. Then any game state is represented as:
$$(p, B) \in \mathcal{G}, \quad \exists (\mathcal{V}, \mathcal{E}) \in \mathcal{B}: B = (\mathcal{V}, \mathcal{E}).$$

---

### 1.2 Definition of the Action-Space: Canonical Bijective Action Tree
BattleTech's action space is extremely sparse and state-dependent (the phase dictates whether movement, ranged fire, or physical combat is legal; weapon combinations depend on LOS, firing arcs, ammo, and heat). Enumerating all flat combinatorial actions across arbitrary boards is infeasible.

However, every BattleTech turn declaration decomposes into a sequence of smaller atomic sub-decisions before the game state advances under the transition kernel. We define $\mathcal{A}$ as the space of all actions and $\mathcal{A}_g$ as the legal action set for state $g \in \mathcal{G}$, encoded directly on `HeteroData['action']` as a **Unified Phase-Agnostic Canonical Action Tree** whose Step-0 roots (`parent_idx = -1`) are always selectable units (`SELECT_UNIT`).

Each tree node belongs to one of 10 sub-action types and carries a 16-dim feature vector $x_{a_k} \in \mathbb{R}^{16}$ (10-dim one-hot type + 6 bounded continuous covariates):

| Type ID | Sub-Action Name | Parent | `next_parent_idx` | Continuous Covariates `[f0..f5]` |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `SELECT_UNIT` | Root (`-1`) | Self | `[phase/2, 0, 0, 0, 0, 0]` |
| `1` | `MOVE_HEX` | `SELECT_UNIT` | Self | `[dist/15, dest_elev/10, has_woods, has_water, cover_flag, best_tmm/5]` |
| `2` | `MOVE_PATH` | `MOVE_HEX` | Terminal (`-2`) | `[mp/15, sin_f, cos_f, mode/3, tmm/5, psr_risk]` |
| `3` | `TORSO_TWIST` | `SELECT_UNIT` | Self | `[twist (-1, 0, +1), 0, 0, 0, 0, 0]` |
| `4` | `SELECT_PRIMARY_TARGET` | `TORSO_TWIST` | `weapon_slot_0` group | `[num_elig_weapons/10, max_exp_dmg/40, dist/24, target_armor_ratio, 0, 0]` |
| `5` | `WEAPON_ASSIGN_TARGET` | `weapon_slot_i` | `weapon_slot_{i+1}` (or `-2`) | `[P(2d6 >= to_hit), is_primary, exp_dmg/20, heat/15, ammo_ratio, is_rear_arc]` |
| `6` | `WEAPON_SKIP` | `weapon_slot_i` | `weapon_slot_{i+1}` (or `-2`) | `[0, 0, 0, 0, 0, 0]` |
| `7` | `SELECT_PHYSICAL_TARGET` | `SELECT_UNIT` | Self | `[target_armor_ratio, target_is_prone, 0, 0, 0, 0]` |
| `8` | `PHYSICAL_ATTACK` | `SELECT_PHYSICAL_TARGET` | Terminal (`-2`) | `[P(2d6 >= to_hit), atk_type/3, exp_dmg/20, self_psr_risk, 0, 0]` |
| `9` | `END_OR_HOLD_FIRE` | `TORSO_TWIST` / `SELECT_UNIT` | Terminal (`-2`) | `[phase/2, 0, 0, 0, 0, 0]` |

#### Phase Trajectories & Weapon-Phase 1-to-1 Bijection
1. **Movement Phase:** `SELECT_UNIT` $\to$ `MOVE_HEX` (reachable hexes only) $\to$ `MOVE_PATH` (facing + Walk/Run/Jump mode; terminal).
2. **Weapon Attack Phase (Canonical Weapon-Ordered Bijection):**
   `SELECT_UNIT` $\to$ `TORSO_TWIST` $\to$ `END_OR_HOLD_FIRE` *(terminal)* **OR** `SELECT_PRIMARY_TARGET(t^*)` $\to$ step through eligible weapons $w_0, \dots, w_{M-1}$ in **fixed canonical slot order**, selecting at each slot $i$ from `{WEAPON_SKIP(w_i), WEAPON_ASSIGN_TARGET(w_i -> t^*), WEAPON_ASSIGN_TARGET(w_i -> t_sec), ...}`.
   * **Why Primary-First + Fixed Weapon Order?** Choosing `PRIMARY(t^*)` upfront locks the exact `+0` primary vs. `+1/+2` arc-dependent secondary to-hit penalty for every `(w_i, target)` pair immediately, while fixed weapon slot ordering completely eliminates the $M!$ permutation redundancy of simultaneous weapon declarations.
   * **Strict 1-to-1 Bijection Guard & TW p. 109 Primary-Target Alignment:** Each `SELECT_PRIMARY_TARGET(t^*)` branch precomputes `last_primary_capable_slot`. If zero weapons have fired at $t^*$ upon reaching that slot, `WEAPON_SKIP` and secondary targets are masked out. Under MegaMek's default *Total Warfare* p. 109 rule (`!ADVANCED_COMBAT_NO_FORCED_PRIMARY_TARGETS`), whenever $t^*$ lies outside the attacker's forward arc, forward-arc targets are excluded as secondaries under $t^*$ (so the forward-arc target is always declared Primary), and `_decode_trajectory` emits primary-target weapon attacks first before secondary-target attacks—guaranteeing every legal BattleTech firing declaration maps to **exactly one** sequence with identical `+0` / `+1` / `+2` modifiers across `rust-sim` and live MegaMek.
   * **Training vs. Deployment Search:** Training remains strictly stochastic categorical sampling ($\mu = \pi_{\tilde{\theta}}$) to preserve exact macro-level IMPALA Radon–Nikodym ratios without distortion; deterministic top-$K$ beam search (`beam_width=3`) is used strictly at evaluation and live MegaMek deployment to eliminate greedy depth-1 `HOLD_FIRE` bias.
   * **Dynamic Committed Heat:** As weapons fire across slots $0 \dots i-1$, a 2-dim live heat state `[committed_heat/30, (unit_heat + committed_heat - heat_cap)/30]` is injected into the autoregressive decoder without inflating static tree size.
3. **Physical Attack Phase:** `SELECT_UNIT` $\to$ `SELECT_PHYSICAL_TARGET` $\to$ `PHYSICAL_ATTACK` (Punch LA/RA, Kick, Push; terminal), or `SELECT_UNIT` $\to$ `END_OR_HOLD_FIRE` (pass).

Formally, the joint action space is the Cartesian product $\mathcal{A} = \mathcal{A}^1 \times \mathcal{A}^2$, where the non-active player's legal action set is $\emptyset$. Letting the active player be $\eta \in \{0, 1\}$, we represent $\mathcal{A}_{g^\eta}$ as the tree above with nodes $\mathcal{V}_{\mathcal{A}_{g^\eta}}$ and parent-child masking encoded directly on `HeteroData['action']` so the mask-generation function `_get_valid_step_mask` is 100% phase-agnostic and identical between rollout inference (`get_action`) and batch evaluation (`evaluate_actions`).

---

### 1.3 Specification of the Transition Dynamics
Considering the formulation as a turn-based Markov Game, we specify the transition dynamics via the transition kernel:

$$\mathbb{P}: \mathcal{G} \times \mathcal{A}^1 \times \mathcal{A}^2 \mapsto \mathcal{M}_{\mathcal{G}}$$

where $\mathcal{M}_{\mathcal{G}}$ is the space of probability measures over $\mathcal{G}$. Conditional on game state $g \in \mathcal{G}$ and legal action $a^1 \times a^2 \in \mathcal{A}_g^1 \times \mathcal{A}_g^2$, any declared action resolves either deterministically (movement/facing) or via a defined sequence of 2d6 rolls against target numbers (to-hit, cluster, hit-location, critical hits, PSRs, heat checks) to produce $g'$. Because the distribution over $g'$ is fully determined by $(g, a^1 \times a^2)$, the process satisfies the Markov property.

---

### 1.4 Reward Structure ($R$)
To guarantee a competitive Nash Equilibrium and prevent cooperative local minima (e.g., a "truce" where agents refuse to engage to avoid penalties), the environment strictly enforces a zero-sum constraint at every time-step: $\mathcal{R}^{(1)}_t = -\mathcal{R}^{(2)}_t$. While the true game objective is the sparse terminal win/loss outcome, we introduce annealed auxiliary dense rewards to accelerate early credit assignment.

Rewards combine Victory Points (VP, covering terminal win/loss $\pm 1.0$ and interim objective scoring), dynamically normalized Battle Value changes ($\Delta\text{BV}$), and Tertiary Penalties (TP), weighted by $\beta_{\text{obj}}, \beta_{\text{BV}}(n), \beta_{\text{TP}}(n) \in [0, \infty)$:

$$\mathcal{R}^{(1)}_t = \beta_{\text{obj}} \left(\Delta \text{VP}_t^{(1)} - \Delta \text{VP}_t^{(2)}\right) + \beta_{\text{BV}}(n) \cdot \frac{2\left(\Delta \text{BV}^{(1)}_t - \Delta \text{BV}^{(2)}_t\right)}{\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)}} + \beta_{\text{TP}}(n) \left( \sum_{i \in \texttt{units}_2} \text{TP}^{(2)}_{i,t} - \sum_{j \in \texttt{units}_1} \text{TP}^{(1)}_{j,t} \right)$$

* **BV Sign Convention:** Taking armor/internal/weapon damage reduces current BV ($\Delta\text{BV} < 0$), so inflicting damage on Player 2 ($\Delta\text{BV}^{(2)}_t < 0$) contributes positively to $\mathcal{R}^{(1)}_t$, normalized against total starting match BV ($\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)}$, preserved across mid-game PSI loads).
* **Tertiary Penalties (TP):** Let $\mathbb{I}$ denote an indicator function. Tertiary penalties shape behaviour strictly around rule-set debuffs or unforced Piloting Skill Rolls (PSRs). Any penalty incurred by Player 1 is explicitly awarded to Player 2, preserving the zero-sum mirror and natively rewarding heat-inducing weapons (e.g., Flamers) for unit $i$ of player $\eta \in \{1, 2\}$ on round $t$:
  $$\text{TP}^{(\eta)}_{i, t} = \epsilon_{\text{mov}}\mathbb{I}_{\{\text{Heat} \ge 5\}} + \epsilon_{\text{acc}}\mathbb{I}_{\{\text{Heat} \ge 8\}} + \epsilon_{\text{shut}}\mathbb{I}_{\{\text{Heat} \ge 14\}} + \epsilon_{\text{ammo}}\mathbb{I}_{\{\text{Heat} \ge 19 \land \text{Ammo}\}} + \epsilon_{\text{psr}}\mathbb{I}_{\{\text{UnforcedPSR}\}}$$
* **Shaping Annealing & Round-30 Adjudication:** $\beta_{\text{BV}}(n)$ and $\beta_{\text{TP}}(n)$ accelerate early Stage-1 learning and anneal cleanly toward `0` during Stage-2 League Self-Play so asymptotic policies optimize true win probability rather than BV preservation. Matches reaching **Round 30** terminate via adjudication (BV ratio tiebreak or draw `0.0`).

### 1.5 Definition of the Markov Game
We formally define BattleTech Classic as the discrete-time, fully-observable Markov Game tuple:

$$\mathcal{M} = \langle \mathcal{G}, \mathcal{A}^1, \mathcal{A}^2, \mathbb{P}, \mathcal{R}, \gamma \rangle$$

---

## 2. Neural Network Architecture (v2)

The architecture explicitly separates **Macro-Strategy (Value Estimation & Global Latent Memory)** from **Micro-Tactics (Autoregressive Pointer Policy)**, using a **Multi-Stage Heterogeneous Graph Transformer (HGT)** with an interstitial **Full-Board Perceiver Read–Process–Write** bottleneck. This resolves both v1 bottlenecks: the 4-hop hex receptive field limit (which previously blinded the agent to multi-turn terrain landmarks like distant sniper ridges) and the $O(|A| \cdot |V|)$ per-candidate full-board attention cost.

### 2.1 Multi-Stage Residual HGT with Interstitial Full-Board Perceiver Enrichment
The state graph $g_t = (b_t, p_t)$ consists of nodes $n \in \mathcal{V}_{b_t}$ and edges $\varepsilon \in \mathcal{E}_{b_t}$ with node-type identifier $\tau(n)$, edge-type identifier $\phi(\varepsilon)$, and 1-hop neighbourhood $\mathcal{N}_{b_t}(n)$.

1. **Normalized Projections:** Each node type $\tau \in \{\text{hex}, \text{unit}, \text{weapon}\}$ passes through `LayerNorm(d_in) -> Linear(d_in, d)` before message passing.
2. **Heterogeneous Graph Transformer (HGT) Message Passing:** Within each HGT layer $l$, discrete node types $\tau(n)$ and edge types $\phi(\varepsilon)$ select specialized projection matrices for directed edge $\varepsilon_{s,\iota}$ from source $n_s$ to target $n_\iota$ (applied with Pre-Norm residual connections to prevent over-smoothing):
   $$\tilde{h}_n^{(l-1)} = \text{LayerNorm}\!\left(h_n^{(l-1)}\right)$$
   $$Q(n_\iota) = \tilde{h}_{n_\iota}^{(l-1)} W_{Q\text{-}\tau(n_\iota)}, \quad K(n_s) = \tilde{h}_{n_s}^{(l-1)} W_{K\text{-}\tau(n_s)}, \quad V(n_s) = \tilde{h}_{n_s}^{(l-1)} W_{V\text{-}\tau(n_s)}$$
   $$\text{Attention}(n_s, \varepsilon_{s,\iota}, n_\iota) = \underset{\forall n_s \in \mathcal{N}_{b_t}(n_\iota)}{\text{Softmax}} \left( \frac{K(n_s) W^{\text{ATT}}_{\phi(\varepsilon_{s,\iota})} Q(n_\iota)^T}{\sqrt{d}} \cdot \mu_{\langle \tau(n_s), \phi(\varepsilon_{s,\iota}), \tau(n_\iota) \rangle} \right)$$
   $$h_{n_\iota}^{(l)} = h_{n_\iota}^{(l-1)} + \text{GELU} \left( \sum_{n_s \in \mathcal{N}_{b_t}(n_\iota)} \text{Attention}(n_s, \varepsilon_{s,\iota}, n_\iota) \cdot \left(V(n_s) W^{\text{MSG}}_{\phi(\varepsilon_{s,\iota})}\right) W_{A\text{-}\tau(n_\iota)} \right)$$
3. **Interstitial Full-Board Perceiver Read–Process–Write ($O(K \cdot N_{\text{all}})$, zero new edges):**
   Representing a dynamically sized heterogeneous board via naive mean/max pooling destroys critical localized extrema (e.g., an exposed enemy rear torso, a distant wooded hill, or a vulnerable objective hex) via feature washout. Furthermore, attending only over unit/weapon nodes blinds the latent bottleneck to multi-turn terrain landmarks outside immediate reach. Because Perceiver cross-attention with $K=32$ queries is **linear** in total node count $N_{\text{all}} = |\mathcal{V}_H| + |\mathcal{V}_U| + |\mathcal{V}_W|$, we form $H_{\text{all}} = (H_{\text{hex}} + \tau_{\text{hex}}) \cup (H_{\text{unit}} + \tau_{\text{unit}}) \cup (H_{\text{weapon}} + \tau_{\text{weapon}})$ (using learned node-type embeddings $\tau \in \mathbb{R}^d$) and interleave a Perceiver Read–Process–Write block between parameterized HGT stages `hgt_stages=(L_pre, L_post)` (default `(4, 2)`, empirically ablated against `(2, 2)` and `(2, 2, 2)` during Stage-0 BC):
   * **Read:** $K=32$ learnable latent queries $L \in \mathbb{R}^{K \times d}$ attend across **all** board nodes $H_{\text{all}}$:
     $$Z = \text{MultiHeadAttention}\!\left(Q=L,\; K=H_{\text{all}},\; V=H_{\text{all}}\right) \in \mathbb{R}^{K \times d}$$
   * **Process:** $1\text{–}2$ layers of dense $K \times K$ latent self-attention allow terrain-landmark latents and unit-capability latents to interact globally across the entire battlefield:
     $$Z' = \text{TransformerBlock}(Z) \in \mathbb{R}^{K \times d}$$
   * **Write (Broadcast Back to Original Nodes):** Every `hex`, `unit`, and `weapon` node queries $Z'$ via gated residual cross-attention—preserving the exact node set $\mathcal{V}$ and all 28 typed edges $\mathcal{E}$ untouched (no coarsened/latent edges needed):
     $$H_v' = H_v + \alpha_v \cdot \text{MultiHeadAttention}\!\left(Q=H_v,\; K=Z',\; V=Z'\right), \qquad \forall v \in \{\text{hex}, \text{unit}, \text{weapon}\}$$
4. **Post-Perceiver Local HGT Stage ($L_{\text{post}}$ layers) & Final Read:** $L_{\text{post}}$ additional HGT layers run over the exact same 28 edges $\mathcal{E}$ on top of $H'$, refining every candidate stepping-stone hex and target with global context baked in. A final Perceiver Read over $H_{\text{all}}^{(L_{\text{pre}} + L_{\text{post}})}$ produces $Z_{\text{latent}} \in \mathbb{R}^{K \times d}$.
5. **Global Latent Memory & Strategic Summary:**
   We preserve the un-flattened Perceiver latent sequence concatenated with the projected context token as a fixed-size **Actor Decoder Memory** $M_t \in \mathbb{R}^{(K+1) \times d}$ (`33` tokens regardless of map size), while flattening it into $z_{\text{global}}$ for the Value Critic:
   $$z_{\text{ctx}} = \text{MLP}(\text{LayerNorm}(p_t)), \qquad M_t = \big[Z_{\text{latent}};\, z_{\text{ctx}}\big] \in \mathbb{R}^{(K+1) \times d}, \qquad z_{\text{global}} = \text{Flatten}(Z_{\text{latent}}) \oplus z_{\text{ctx}}$$

---

### 2.2 3-Slot Action Embeddings & Latent-Memory Transformer Pointer Actor
While $z_{\text{global}}$ is sufficient for macro evaluation, pointer selection requires exact node-level spatial resolution. Because `WEAPON_ASSIGN_TARGET(w_i -> target_j)` binds both a specific weapon and a specific target simultaneously, every candidate sub-action $a_k \in \mathcal{V}_{\mathcal{A}_g^\eta}$ uses **three dedicated node-embedding slots** (preventing overwrite between target unit and target weapon; unused slots with `idx = -1` are zero-masked to $\mathbf{0} \in \mathbb{R}^d$, while the 10-dim sub-action type one-hot in $x_{a_k}$ provides a distinct learned per-type bias):

$$e_{a_k} = \text{ActionMLP}\Big( H_{\text{sourceUnit}} \oplus H_{\text{targetNode (hex or unit)}} \oplus H_{\text{weapon}} \oplus x_{a_k} \Big) \quad \forall a_k \in \mathcal{V}_{\mathcal{A}_g^\eta}$$

Action-tree traversal is modeled as a sequential **Mini-MDP** conditioned on the fixed-size latent board memory $M_t$ using a 2-layer causal **`TransformerDecoder`** (eliminating both the 32:1 `z_global -> s_0` compression bottleneck and variable-length full-board cross-attention):

1. **Causal Self-Attention + Latent Memory Cross-Attention:** At autoregressive step $k$, the decoder integrates the Mini-MDP action history $[\text{START},\, e_{a_0} + h_{\text{heat}, 0},\, \dots,\, e_{a_{k-1}} + h_{\text{heat}, k-1}]$ (where $h_{\text{heat}, i}$ is the projected 2-dim dynamic committed heat token) and cross-attends directly against the $K+1 = 33$ Perceiver memory tokens $M_t = [Z_{\text{latent}};\, z_{\text{ctx}}]$:
   $$s_k = \text{TransformerDecoder}\!\Big(\text{tgt} = \big[\text{START},\, e_{a_0} + h_{\text{heat}, 0},\, \dots,\, e_{a_{k-1}} + h_{\text{heat}, k-1}\big],\;\; \text{memory} = M_t\Big)_k$$
   *(During teacher-forcing training in `evaluate_actions`, causality allows all $K$ step states $[s_0, \dots, s_{K-1}]$ across an entire GPU batch to be computed in a single parallel FlashAttention/SDPA call with zero padding masks on `memory`.)*
2. **Fast Bilinear Pointer Scoring:** Because every candidate embedding $e_\zeta$ already carries exact un-pooled spatial/entity resolution from $H_{b_t}$ (enriched by HGT + Perceiver write-back), all legally masked candidates $\zeta \in \mathcal{C}(a_{k-1})$ are scored via the scaled bilinear form with learnable $W_{\text{pointer}} \in \mathbb{R}^{d \times d}$:
   $$\text{Logits}(\zeta) = \frac{1}{\sqrt{d}} \, s_k^T W_{\text{pointer}} e_\zeta$$

Letting $\varphi(a)$ be the depth of terminal leaf $a$ and $\mathcal{C}(a_{k-1})$ be the legally masked valid children at step $k$, the Actor policy over complete turn actions is:

$$\pi_\theta(a \mid g_t) = \prod_{k=0}^{\varphi(a)-1} \frac{\exp\!\left(\text{Logits}(a_k)\right)}{\sum_{\zeta \in \mathcal{C}(a_{k-1})} \exp\!\left(\text{Logits}(\zeta)\right)}$$

---

### 2.3 Value Estimation & Epistemic Uncertainty (Critic)
To model the heavy-tailed aleatoric variance of the 2d6 and target-number randomization mechanisms in BattleTech, Distributional RL (e.g., Implicit Quantile Networks — IQN) was considered to model the full future-return distribution; due to its additional complexity, IQN is reserved as a future extension (§4.3).

Currently, the Value Estimator $V_\omega$ evaluates expected return solely from the fixed-size macro summary $z_{\text{global}}$ via an ensemble of $E=8$ independent MLP critic heads $V_{\omega_e}(z_{\text{global}})$. Epistemic uncertainty is quantified by the posterior ensemble variance:

$$V_{\omega_e}(g_t) = \text{ValueMLP}_e(z_{\text{global}}), \qquad \bar{V}_\omega(g_t) = \mathbb{E}_E\!\left[V_{\omega_e}(g_t)\right], \qquad \sigma_\omega^2(g_t) = \mathbb{V}_E\!\left[V_{\omega_e}(g_t)\right]$$

where $\omega = \oplus_{e=1}^E \omega_e$.

---

### 2.4 Future Exploration: Spatio-Temporal Stacked Graphs (STGNN)
The current architecture relies strictly on the contemporary spatial graph, as current heat, armour thresholds, TMM, facing, and LOS threats likely form a sufficient Markovian statistic. However, if empirical testing reveals difficulty deducing multi-turn momentum, adversarial tracking, or heat trajectories from a static frame, the graph natively extends to a **Spatio-Temporal GNN** by retaining active entity nodes from the previous $k$ phases ($\mathcal{V}_{E_{t-k:t-1}}$) with Temporal Edges:

$$\mathcal{E}_{\text{temporal}}: \mathcal{V}_{E_{t-i}} \to \mathcal{V}_{E_t}$$

linking historical entity states directly to present embeddings without inflating hex-grid memory.

---

## 3. Optimization Framework: In-Memory Async IMPALA (Macro-Level V-Trace)

Aligned with Espeholt et al. (2018, IMPALA), we decouple trajectory generation (parallel CPU simulation threads in `rust-sim/`) from batched GPU optimization (RTX 5090), using clipped importance weights (V-Trace) and entropy regularisation to stabilize off-policy updates. Crucially, core training remains **100% model-free**—using `rust-sim/` strictly as a fast, faithful environment without abusing ground-truth state rollbacks or oracle lookahead during training or inference.

To keep notation unambiguous throughout this section, we use **$t, s, j$** strictly for **macro game turns** in $\mathcal{M}$ and **$m \in \{0, \dots, M_t - 1\}$** (with $M_t = \varphi(a_t)$) strictly for **micro sub-actions** traversing the Canonical Action Tree within turn $t$.

Assume we collect $N$ fresh trajectories from a low-latency **in-memory FIFO queue** (each trajectory consumed once upon arrival, keeping policy lag to ~1–3 gradient steps rather than hundreds of steps in a stale disk buffer):

$$\left\lbrace g_{t,i}, a_{t,i}, r_{t,i} \right\rbrace_{t=1}^{T_i} \sim \mu_i$$

generated under behaviour policy $\mu_i = \pi_{\tilde{\theta}}$ with prior value parameters $\tilde{\omega}$, where $\hat{\mathbb{E}}$ denotes empirical expectation over batches drawn from the queue. For clarity we drop the trajectory index $i$ below.

### 3.1 Exact Macro-Level Importance Ratios & Per-Head V-Trace Targets ($v_{t,e}(\tilde{\omega}_e)$)
Because the Value Critic $V_\omega(g_t)$ evaluates the **macro board state** $g_t$, both the Critic's V-Trace recursion and the Actor's policy gradient operate cleanly at the **macro-action level** using the exact Radon-Nikodym derivative of the complete turn action $a_t = (a_{t,0}, \dots, a_{t,M_t-1})$:

$$\rho_t = \frac{\pi_\theta(a_t \mid g_t)}{\mu(a_t \mid g_t)} = \exp\!\left(\sum_{m=0}^{M_t - 1} \Big[\log \pi_\theta(a_{t,m} \mid g_t, a_{t,<m}) - \log \mu(a_{t,m} \mid g_t, a_{t,<m})\Big]\right)$$

$$\bar{\rho}_t = \min\!\left(\bar{\rho},\; \rho_t\right), \qquad c_t = \min\!\left(\bar{c},\; \rho_t\right)$$

* **Preventing Ratio Collapse Structurally:** Rather than introducing biased per-sub-step ratio heuristics upfront, macro $\rho_t$ stays tightly concentrated near $1.0$ through three structural mechanisms: (1) **zero-staleness in-memory FIFO consumption** enabled by `rust-sim/` (keeping per-sub-step drift $\sim 1\text{–}2\%$ so even a 10-weapon turn satisfies $0.98^{10} \approx 0.82$), (2) the minimal-length **Canonical Bijective Action Tree**, and (3) a bounded V-Trace unroll horizon $n$.

To preserve epistemic diversity across the $E=8$ Critic heads, each head $e \in \{1, \dots, E\}$ computes its own V-Trace target $v_{t,e}(\tilde{\omega}_e)$ from its own value predictions $V_{\tilde{\omega}_e}$ (strictly excluding the epistemic bonus from the V-Trace recursion so the Critic remains an unbiased estimator of extrinsic return):

$$v_{t,e}(\tilde{\omega}_e) = V_{\tilde{\omega}_e}(g_t) + \sum_{s=t}^{T \wedge (t+n-1)} \gamma^{s-t} \left(\prod_{j=t}^{s-1} c_j\right) \delta_{s,e} V$$

where:

$$\delta_{s,e} V = \bar{\rho}_s \left(r_s + \gamma V_{\tilde{\omega}_e}(g_{s+1}) - V_{\tilde{\omega}_e}(g_s)\right)$$

with backward recursive form:

$$v_{t,e}(\tilde{\omega}_e) = V_{\tilde{\omega}_e}(g_t) + \delta_{t,e} V + \gamma \cdot c_t \left(v_{t+1,e}(\tilde{\omega}_e) - V_{\tilde{\omega}_e}(g_{t+1})\right), \qquad \bar{v}_t(\tilde{\omega}) = \frac{1}{E}\sum_{e=1}^E v_{t,e}(\tilde{\omega}_e).$$

### 3.2 Actor Gradient with Annealed Epistemic Bonus & Entropy Smoothing
To inject epistemic exploration without biasing the Critic's V-Trace targets, the annealed posterior standard deviation $\lambda_{\text{epistemic}}(n)\sqrt{\sigma_{\tilde{\omega}}^2(g_{t+1}) + \epsilon}$ is added strictly to the Actor's 1-step turn advantage $A_t$:

$$A_t = r_t + \gamma \left\lbrace \bar{v}_{t+1}(\tilde{\omega}) + \lambda_{\text{epistemic}}(n) \sqrt{\sigma_{\tilde{\omega}}^2(g_{t+1}) + \epsilon} \right\rbrace - \bar{V}_{\tilde{\omega}}(g_t)$$

Aligned identically with the macro-level V-Trace importance weight $\bar{\rho}_t$ in §3.1, the Actor policy gradient is:

$$\nabla_\theta \hat{L}_{\text{actor}}(\theta) = -\hat{\mathbb{E}} \left[ \bar{\rho}_t \, \nabla_\theta \!\left[\log \pi_\theta(a_t \mid g_t)\right] A_t \right] = -\hat{\mathbb{E}} \left[ \bar{\rho}_t \left(\sum_{m=0}^{M_t - 1} \nabla_\theta \!\left[\log \pi_\theta(a_{t,m} \mid g_t, a_{t,<m})\right]\right) A_t \right]$$

*(Diagnostic Fallback: We monitor `VTrace/Rho_Mean` and `VTrace/Rho_P10` continuously in TensorBoard. Only if empirical tail collapse ever emerges on long high-weapon Assault Mech turns would we consider switching the Actor update to AlphaStar's factorized per-sub-step ratio $\bar{\rho}_{t,m} = \min(\bar{\rho}, \pi_\theta(a_{t,m})/\mu(a_{t,m}))$—accepting minor prefix-conditioning off-policy bias for variance reduction—or introducing an explicit intermediate-step Critic head $V_\omega(s_{t,m})$.)*

To prevent premature policy collapse across the action tree, we include per-step entropy regularisation summed across all legally masked valid candidates $\mathcal{C}(a_{t,m-1})$:

$$\nabla_\theta \hat{L}_{\text{entropy}}(\theta) = \hat{\mathbb{E}} \left[ \sum_{m=0}^{M_t - 1} \sum_{\zeta \in \mathcal{C}(a_{t,m-1})} \nabla_\theta \!\left[\pi_\theta(\zeta \mid g_t, a_{t,<m}) \log \pi_\theta(\zeta \mid g_t, a_{t,<m})\right] \right]$$

### 3.3 Critic Gradient (Bootstrapped Ensemble Mean Squared Error)
Following Bootstrapped DQN (Osband et al., 2016), each Critic head $e \in \{1, \dots, E\}$ is initialized with independent random parameters and trained with an independent Bernoulli bootstrap mask $m_e \sim \text{Bernoulli}(p_{\text{boot}})$ ($p_{\text{boot}} = 0.63 \approx 1 - e^{-1}$) sampled per trajectory against its own V-Trace target $v_{t,e}(\tilde{\omega}_e)$:

$$\nabla_{\omega_e} \hat{L}_{\text{critic}}(\omega_e) = \hat{\mathbb{E}} \left[ m_e \cdot 2 \cdot \left(V_{\omega_e}(g_t) - v_{t,e}(\tilde{\omega}_e)\right) \cdot \nabla_{\omega_e} \!\left[V_{\omega_e}(g_t)\right] \right]$$

### 3.4 Unified Co-Training Objective with Annealed Supervised BC
During early IMPALA training, the RL loss is co-trained alongside an annealed supervised Behavioral Cloning loss $\mathcal{L}_{\text{BC}}$ sampled from an expert buffer $\mathcal{B}_{\text{expert}}$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RL}} + \lambda_{\text{BC}}(n)\,\mathcal{L}_{\text{BC}}, \qquad \mathcal{L}_{\text{RL}} = \hat{L}_{\text{actor}} + 0.5\,\hat{L}_{\text{critic}} + c_{\text{ent}}\,\hat{L}_{\text{entropy}}$$

where $\lambda_{\text{BC}}(n)$ follows a configurable warmup-and-decay schedule (`cosine`, `linear`, or `exponential`) to `0`. Once $\lambda_{\text{BC}}(n) \le 10^{-5}$, the learner skips the $\mathcal{B}_{\text{expert}}$ forward pass completely, dedicating 100% of GPU compute to pure off-policy V-Trace updates.

---

## 4. Bootstrapping, Behavioural Cloning, Curriculums & League Training

Due to the sparsity and combinatorial depth of BattleTech, learning *tabula rasa* from Round 1 is sample-inefficient. Rather than waiting days for JVM rollouts, `rust-sim/src/bot.rs` provides a fast, Princess-inspired IntroTech tactical heuristic bot capable of generating tens of thousands of schema-exact trajectories and in-memory mid-game PSI snapshots in minutes (see [BC_PROCESS.md](BC_PROCESS.md)).

### 4.1 Behavioural Cloning via Teacher Forcing
Prior to RL training, the Actor network undergoes Behavioural Cloning via Teacher Forcing over the bijective Canonical Action Tree. The objective is the Segmented Cross-Entropy Loss summed across the hierarchy length $K_t = \varphi(a_t^*)$:

$$\mathcal{L}_{\text{BC}} = \hat{\mathbb{E}} \left[ -\sum_{k=0}^{K_t-1} \log \left( \frac{\exp\!\left(\frac{1}{\sqrt{d}}\, s_{t,k}^T W_{\text{pointer}} e_{a_{t,k}^*}\right)}{\sum_{\zeta \in \mathcal{C}(a_{t,k-1}^*)} \exp\!\left(\frac{1}{\sqrt{d}}\, s_{t,k}^T W_{\text{pointer}} e_\zeta\right)} \right) \right]$$

where $\left\lbrace g_t,\, a_t^* = \{a_{t,k}^*\}_{k=0}^{K_t-1} \right\rbrace_{t=1}^T$ are the canonicalized expert trajectories (with every firing plan mapping 1-to-1 to a unique sequence). Simultaneously, the 8 Critic heads are warm-started with bootstrapped Monte Carlo returns $G_t$.

### 4.2 Learning Curriculum & League Training ("Crawl $\to$ Walk $\to$ Run")
Following Behavioral Cloning (Stage 0), the RL agent progresses through a structured curriculum:
1. **_Static Gunnery:_** 1v1 stationary targets (verifying GATOR range bracketing, torso twist, primary/secondary targeting, and heat discipline).
2. **_Manoeuvre & Fire:_** Pathfinding, LOS, woods/cover, elevation, and TMM optimization.
3. **_Objective Control:_** Introduction of extraction zones and King-of-the-Hill hexes (future v2 expansion).
4. **_The Baseline Duel (Stationary MDP Validation — Stage 1):_** Reactive tactics (`1v1` $\to$ `2v2` $\to$ `4v4`) against the fixed Rust tactical heuristic bot (collapsing the Markov Game into a stationary MDP for clean convergence verification), with periodic held-out validation against real headless **MegaMek Princess**.
5. **_Self-Play & League Training (Stage 2):_** Anneals dense BV/TP shaping to `0` and progresses symmetrically toward the true-game Nash Equilibrium using League Training—pitting the agent against an Elo-tracked pool of frozen historical checkpoints (main agents and exploiters) to guarantee robustness without cyclic forgetting.

### 4.3 Future Considerations: Planning, Distributional RL & World Models
Depending on empirical performance of the model-free learner, several principled extensions remain open for later exploration:

* **Distributional RL (IQN) & World-Model Planning (MuZero / LeWorldModel):** Given BattleTech's heavy-tailed 2d6 aleatoric variance, pairing an **Implicit Quantile Network (IQN)** Critic with a learned dynamics planner (MuZero-style) could allow learning directly from sparse win/loss rewards without dense shaping, staying closer to the true Nash Equilibrium. Incorporating recent work such as **Maes et al. (LeWorldModel)**—in particular the **SIGReg** regularisation term in place of MuZero's $L^2$ regulariser on the dynamics learner and encoder—may mitigate representation collapse.
* **Dynamics Stability vs. Bellman Iteration:** Unlike direct Bellman-iteration methods, MuZero relies on accurately learning stochastic transition dynamics under a shifting policy; in a high-variance dice environment like BattleTech, learned-dynamics errors can compound with less smoothing than direct value iteration. Primal-dual Bellman approaches such as **Dai et al. (SBEED)** remain attractive for learning stably over a fixed representation.
* **Optional Ground-Truth Search (Sampled / Gumbel MCTS):** Because `rust-sim/` supports microsecond `GameState::clone()`, an *optional* later experiment could evaluate **Sampled/Gumbel MCTS** (Hubert et al., 2021; Danihelka et al., 2022) directly on the Rust rules engine (avoiding learned-dynamics drift) as an upper-bound planner or optional test-time boost. Core Stages 0–2 intentionally remain **purely model-free** so the agent learns genuine reactive tactical judgment without relying on oracle rollbacks.

---

## 5. Software Architecture, Verification & Inference

### 5.1 Rust Simulation Engine, Verification Pyramid & MegaMek Bridge
* **Training Fast Path (`rust-sim/` $\leftrightarrow$ `python-rl/`):** Vectorized 3025 IntroTech matches run across 16 CPU threads via Rayon + PyO3, returning zero-copy contiguous NumPy/PyTorch tensors directly to the RTX 5090 learner with in-memory FIFO queues and microsecond in-memory PSI resets (`GameState::clone()`).
* **4-Layer Lean-Inspired Verification Standard:** To guarantee zero sim-to-real drift against MegaMek's 3025 IntroTech ruleset (detailed in [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md)), `rust-sim/` is gated by:
  1. *Layer 1 (Internal Formal Axioms):* Rust newtype invariants + **AWS Kani** SMT proofs (`#[kani::proof]`) + 10k-rollout `proptest` fuzzing.
  2. *Layer 2 (Pure-Function Differential Oracle):* Zero-mismatch parity via `RLParityOracle.java` across all ~348 Level-1 `.mtf` Mechs, clean `16x17` `.board` maps, 10k+ LOS pairs, 500+ pathfinding sets, 20k+ GATOR breakdowns, and 2k+ physical checks.
  3. *Layer 3 (Princess-vs-Princess Golden Trace Replay):* Lockstep replay of MegaMek Princess-vs-Princess matches recorded under `Compute.setRNG(TapeMMRandom)` with First-Divergence Diagnostic Cards + 50k-trial Monte Carlo KS/$\chi^2$ checks ($p > 0.01$).
  4. *Layer 4 (End-to-End Neural Tensor Parity):* `torch.allclose(..., atol=1e-6)` across every `HeteroData` tensor and `MegaMekAgent` logit produced by MegaMek Java vs. `rust-sim/`.
* **Live MegaMek API Contract & Delta Serialization:** For live matches and Princess gauntlets, MegaMek streams static topology (`V_H`, `E_adj`) once per match and lightweight MessagePack step deltas (`V_U`, `V_W`, ephemeral edges, Canonical Action Tree, and combat reports) conforming to [`schema/v2_schema.json`](schema/v2_schema.json).

### 5.2 Inference Time Considerations
Because the core trained agent relies purely on a single forward pass of the Multi-Stage HGT + Perceiver Encoder and the Latent-Memory Pointer Decoder's autoregressive sampling (requiring no simulator rollbacks or tree search at runtime), inference is exceptionally lightweight (~10–20 ms per turn), enabling seamless deployment inside live MegaMek games on consumer CPUs without dedicated GPU support.

---

## 6. References
1. **IMPALA & V-Trace:** Espeholt, L., et al. (2018). *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures*.
2. **SBEED (Primal-Dual Optimization):** Dai, B., et al. (2018). *SBEED: Convergent Reinforcement Learning with Nonlinear Function Approximation*. ICML 2018.
3. **Heterogeneous Graph Transformer:** Hu, Z., et al. (2020). *Heterogeneous Graph Transformer*. WWW 2020.
4. **AlphaStar:** Vinyals, O., et al. (2019). *Grandmaster level in StarCraft II using multi-agent reinforcement learning*. Nature.
5. **Perceiver IO:** Jaegle, A., et al. (2021). *Perceiver IO: A General Architecture for Structured Inputs & Outputs*. ICLR 2022.
6. **Epistemic Exploration Ensembles:** Osband, I., et al. (2016). *Deep Exploration via Bootstrapped DQN*. NIPS 2016.
7. **Implicit Quantile Networks:** Dabney, W., et al. (2018). *Implicit Quantile Networks for Distributional Reinforcement Learning*. ICML 2018.
8. **MuZero:** Schrittwieser, J., et al. (2020). *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*. Nature 2020.
9. **Sampled & Gumbel MuZero:** Hubert, T., et al. (2021), *Learning and Planning in Complex Action Spaces* (ICML 2021); Danihelka, I., et al. (2022), *Policy Improvement by Planning with Gumbel* (ICLR 2022).
10. **LeWorldModel:** Maes, L., et al. (2026). *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels*. Arxiv Pre-print 2026.
11. **Kani Rust Verifier:** AWS (2022). *Kani: A Bit-Precise Model Checker for Rust*.
