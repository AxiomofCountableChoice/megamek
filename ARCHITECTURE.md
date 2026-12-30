# Reinforcement Learning Agent for BattleTech Classic

## Abstract
In this document we specify a Markov Game with which to define a (two-player) game of BattleTech Classic, grounded in the **TRO 3025 Total Warfare Ground Combined Arms** ruleset (**Biped & Quad BattleMechs**, **Tracked / Wheeled / Hover Combat Vehicles**, **Foot / Motorized / Jump Conventional Infantry**, **Alternating Edge-Zone Deployment**, and **Backwards / Lateral Movement**, excluding naval/aerospace elements). MegaMek forms the ground-truth rules oracle and live deployment host; however, JVM throughput limits the volume of training trajectories that can be generated directly. As such, we pair a formally verified, high-throughput **Rust + PyO3** simulator (`rust-sim/`, used for **all** trajectory generation across `1v1..6v6` mixed forces) with a **Canonical Shared StateGraph & ActionTree Contract** ([`schema/state_schema.json`](schema/state_schema.json), `"schema_version": "1.0"`), a **Multi-Stage Heterogeneous Graph Transformer + Interstitial Full-Board Perceiver + Autoregressive Latent-Memory Pointer** Actor with a lean **Attention-Pooled Scalar Critic**, and a **Macro-Level IMPALA (V-Trace)** training framework with annealed Behavioral Cloning and Perturbed State Initialization—reserving live MegaMek strictly for Layer 2–4 parity verification and held-out Princess validation, so the trained agent deploys natively inside live MegaMek games with zero simulator rollback or oracle lookahead.

---

## 1. BattleTech as a Two-Player Zero-Sum Markov Game

### 1.1 Definition of the State-Space
BattleTech features multiple stochastic elements governed by 2d6 dice rolls (to-hit, cluster, hit-location, critical-hit, piloting-skill, motive-damage, and heat-check rolls) and multiple phases per round requiring distinct legal action structures. BattleTech Classic skirmishes begin with an alternating **_Deployment Phase_** (`Board.START_W` vs. `Board.START_E`, 3-hex depth) followed by 7 phases per round:

0. **_Deployment Phase_**: Alternating placement of ground units onto legal edge-zone hexes (`START_W` / `START_E`) with chosen initial facing, reacting dynamically to opponent placements.
1. **_Initiative Phase_**: Determines turn order for the current round, with the initiative winner acting last in subsequent phases (an information advantage).
2. **_Movement Phase (Ground)_**: Movement of Biped/Quad Mechs, Tracked/Wheeled/Hover Vehicles, and Foot/Motorized/Jump Infantry (Forward/Backwards Walk & Cruise, Run/Flank, Jump, Quad Lateral Shift, friendly combined-arms stacking); encompasses Target Movement Modifiers (TMM), Line of Sight (LOS), cover, range bracketing, objective positioning, and movement Piloting Skill Rolls (PSRs). *(Charge, Ram, Death-From-Above, and Anti-Mek Swarm/Leg attacks are deferred to Track B2.)*
3. **_Movement Phase (Aerospace)_**: Excluded from scope.
4. **_Weapon Attack Phase_**: Ranged weapon declarations involving Biped torso twists ($\{-1, 0, +1\}$), Tank turret rotations ($C_6$: $\{-2, -1, 0, +1, +2, +3\}$), Quad/turretless/locked/360° Infantry fixed facing ($\{0\}$), primary and secondary target declarations, weapon fire assignments, and LOS ambiguity resolution. All damage, motive hits, and critical hits resolve simultaneously at phase end.
5. **_Physical Attack Phase_**: Mech physical attacks (Biped Punches/Kicks/Pushes, Quad Kicks), with damage and PSRs resolved simultaneously at phase end (Vehicles and Conventional Infantry skip physical combat in Track B).
6. **_Heat Phase_**: Heat dissipation for BattleMechs from operable heat sinks (plus standing-water bonuses) and heat-scale effects (movement/accuracy penalties, shutdown checks, and ammo explosion checks); Vehicles and Infantry track zero heat.
7. **_End Phase_**: Pilot consciousness rolls, Tank stun decrement, Mek torso & unlocked Tank turret resets to hull facing (`Tank.java::newRound`, `MovePathHandler.java` — while **locked** Tank turrets persist their relative offset rigidly across moves and rounds), and victory/adjudication checks (including a Round-30 adjudication cap during training).

We represent the board state as an **augmented heterogeneous graph** $(\mathcal{V}, \mathcal{E})$, strictly codified in [`schema/state_schema.json`](schema/state_schema.json) (`"schema_version": "1.0"`).

#### Node Sets ($\mathcal{V} = \mathcal{V}_H \cup \mathcal{V}_U \cup \mathcal{V}_W$)
Rather than encoding hand-crafted heuristics that restrict the representational capacity of the policy class or discard state information, we construct the state map $\phi: \mathcal{G} \to \mathcal{X}$ so that $\sigma(\phi)$ generates the full observable **$\sigma$-algebra** of Classic BattleTech ground combat—making $\phi(g_t)$ a **sufficient statistic** for the Markov transition kernel $\mathbb{P}(\cdot \mid g_t, a_t)$ and reward $\mathcal{R}(g_t, a_t)$. Each node feature vector $x_v \in \mathbb{R}^{d_\tau}$ is scaled into a closed, bounded hyper-rectangle $K_\tau = \prod_{j=1}^{d_\tau} [a_j, b_j]$ of comparable $O(1)$ coordinate scale (typically $[-1, 1.5]$), rendering the finite-dimensional input domain $K_x$ **compact** (Heine–Borel). Because every layer of the architecture (`LayerNorm` with $\varepsilon > 0$, `GELU`, `Softmax`, and affine projections) is $C^\infty$ (hence $C^1$), compactness guarantees via the Extreme Value Theorem that for any fixed parameter vector $\theta$—and uniformly over the training trajectory once `AdamW` confines $\Theta_k$ to a compact $\ell_\infty$-box $K_\Theta$ (§3.6)—both the input Jacobian $\nabla_x f_\theta$ and parameter gradient $\nabla_\theta \mathcal{L}$ remain strictly bounded, providing global Lipschitz continuity, uniform approximation over the legal state space, and well-conditioned Jacobians through the pre-projection per-node-type `LayerNorm` (preventing large-scale raw features from dominating $\text{Var}(x)$ and suppressing smaller-scale sensitivities):

1. **Hex Nodes ($\mathcal{V}_H$, 16 dims):** Centered $R_{180}$-symmetric terrain geometry and physical map scale:
   `2*(x/(W-1))-1`, `2*(y/(H-1))-1` *(centered in $[-1, 1]$ so $180^\circ$ map rotation is exact sign-flip negation $(x, y) \mapsto (-x, -y)$)*, `min(x, W-1-x)/16`, `min(y, H-1-y)/17` *(preserving physical hex distance to every map border across `16x17` and `32x34` battlefields)*, `elevation/10`, `light_woods`, `heavy_woods`, `water_depth/4`, `rough`, `pavement`, `road`, `fire_smoke`, `building_cf/100`, `objective_vp/10`, `is_extraction_zone`, `(elevation - mean_elev)/10`.
2. **Entity Nodes ($\mathcal{V}_U$, 100 dims — Complete Combined-Arms Ground $\sigma$-Algebra):** Complete unit status, relative + absolute damage state, intra-round heat/movement/arm-fire memory, deployment status, and combined-arms ground capabilities in MegaMek's `0..7` location ordering (`HD, CT, RT, LT, RA, LA, RL, LL` for Biped/Quad Meks [where `RA/LA` = Front Right/Left Legs on Quads], mapping Tank `BODY/FRONT/RIGHT/LEFT/REAR/TURRET` and Infantry troopers cleanly):
   * `0..57`: `is_friendly`, centered `x_norm`, `y_norm` $\in [-1, 1]$ (`0, 0` while undeployed), `sin/cos(facing)`, `sin/cos(secondary_facing)`, `heat/30`, `heat_capacity/30`, `armor_ratio`, `internal_ratio`, `tmm/5`, `speed_mode/3`, `gunnery/8`, `piloting/8`, `walk_mp/10`, `run_mp/15`, `jump_mp/10`, `weight/100`, `is_prone`, `is_destroyed`, `is_immobile`, `is_shutdown`, `pilot_unconscious` *(incl. Tank `stunned_turns > 0`)*, `gyro_hits/2`, `engine_hits/3` *(incl. Tank `engine_hit`)*, `sensor_hits/2` *(incl. Tank `sensor_hits`)*, `la_actuator_penalty/4`, `ra_actuator_penalty/4`, `leg_actuator_hits/8` *(all 4 legs on Quads)*, `is_done_this_phase`, `unit_class_one_hot(4: BipedMek/Vehicle/Infantry/QuadMek)`, `height/3`, 8 front armor ratios, 3 rear armor ratios (`CT, RT, LT`), 8 internal structure ratios, `initial_bv/3000`, `crew_hits/6`, `is_secondary_facing_locked` *(prone Mek, Quad Mek, turretless Tank, turret-locked Tank, or 360° Infantry)*.
   * `58..65`: 8 per-location explosive ammo blast potentials `min(explosive_ammo_dmg[loc], 200)/200`.
   * `66..84`: **Absolute remaining armor & internal structure** — 8 front armor (`min(armor, 100)/50`, unclipped through 80-armor Assault Tanks like *Demolisher*), 3 rear armor `CT/RT/LT` (`min(rear, 30)/20`), 8 internal structure (`min(internal, 52.5)/35`) — closing the critical $\sigma$-algebra gap where ratio-only features conflated a Locust's 50% CT (`5` pts) with an Atlas's 50% CT (`23` pts) against fixed discrete weapon damages (`5, 8, 10, 20`).
   * `85..88`: **Intra-round Markov state** — `committed_round_heat` (`min(move_heat + heat_buildup + pending_weapon_heat, 45)/30`), `hexes_moved_norm` (`min(hexes_moved, 15)/15`, disambiguating Jump heat & movement distance beyond TMM), and `arm_fired_la`, `arm_fired_ra` *(closing the Physical Phase Punch legality $\sigma$-algebra gap)*.
   * `89..99`: **Combined-Arms Movement Mode, Tank Damage Observables & Deployment Status** — 7-dim `EntityMovementMode` one-hot (`BIPED, QUAD, TRACKED, WHEELED, HOVER, INF_LEG, INF_MOTORIZED`, where `InfJump` sets `INF_LEG=1` + `jump_mp > 0`), `motive_penalty/6`, `stabilizer_damage_frac` (`damaged_weapon_locs / max(weapon_locs, 1)`), `(driver_hit + commander_hit)/2`, and `is_deployed` (`1.0` if deployed on-board else `0.0`, explicitly disambiguating undeployed units from a deployed unit at center hex `(0.0, 0.0)`).
3. **Weapon Nodes ($\mathcal{V}_W$, 23 dims):** Weapon kinematics, logistics, anti-infantry properties, and exact categorical mount geometry:
   `min_range/24`, `short_range/24`, `medium_range/24`, `long_range/24`, `max_damage/20` *(using `inf.getDamagePerTrooper() * inf.getShootingStrength()` for Conventional Infantry so primary + secondary support weapons are reflected accurately)*, `is_operable`, `is_cluster`, `rack_size/20`, `ammo_ratio` (`1.0` for energy/unlimited else `min(pooled_shots, 20)/20`), `heat/15`, `is_heat_weapon`, **8-dim categorical location one-hot** (`loc_0_hd..loc_7_ll`), `is_rear_mounted` *(Mek rear-mounted or Tank `LOC_REAR` hull mount)*, `tracks_secondary_facing` *(`1.0` for Mek torso/arm/head, Tank turret/turret2, Infantry 360°; `0.0` for Tank hull mounts or Mek leg mounts)*, `is_anti_infantry_burst` *(`1.0` for MG, Flamer, Small Laser, and Infantry weapons)*, `is_infantry_weapon` *(`1.0` for platoon trooper-scaled weapons)*.

#### Directed & Bidirectional Edge Sets ($\mathcal{E}$, 28 Edge Types + $SE(2)$-Invariant Edge Attributes)
We define 28 edge types capturing both battlefield geometry and bidirectional message flow, paired with exact **$SE(2)$-invariant continuous edge attributes** on LOS relations so tactical range, elevation advantage, woods modifiers, and firing/aspect angles are directly observable without memorizing absolute map coordinates:

1. Hex adjacency edges connecting the 6 hex-sides ($i \in \{0, \dots, 5\}$, each hop representing exactly 1 physical BattleTech hex), parameterized via a **$C_6$ shared-base relational kernel** (§2.1):
   $$\mathcal{E}_{\text{hexAdj}_i}: \mathcal{V}_H \to \mathcal{V}_H$$
2. Bidirectional occupancy edges (`occupies`, `occupied_by`):
   $$\mathcal{E}_{\text{occupies}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{occupied\_by}}: \mathcal{V}_H \to \mathcal{V}_U$$
3. Bidirectional equipment edges (`equips`, `equipped_with`):
   $$\mathcal{E}_{\text{equips}}: \mathcal{V}_W \to \mathcal{V}_U, \quad \mathcal{E}_{\text{equipped\_with}}: \mathcal{V}_U \to \mathcal{V}_W$$
4. Bidirectional reachability edges across TMM brackets ($i \in \{0, \dots, 4\}$):
   $$\mathcal{E}_{\text{moveTypeTMM}_i}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{reachableTMM}_i}: \mathcal{V}_H \to \mathcal{V}_U$$
5. Bidirectional enemy movement-threat edges (`movementThreat`, `threatenedByMove`):
   $$\mathcal{E}_{\text{movementThreat}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{threatenedByMove}}: \mathcal{V}_H \to \mathcal{V}_U$$
6. Bidirectional pure-geometric enemy-to-candidate-hex LOS edges (`LOSThreat`, `threatenedByLOS`, emitted without `enemy.max_r` range truncation whenever `can_see_h2 || can_see_h1`), each carrying a **7-dim $SE(2)$-invariant `edge_attr`** `e_LOSThreat = [dist/24, (elev_e - elev_h)/10, los_mod/4, cos(bearing(e->h) - facing_e), can_see_h2, can_see_h1, enemy_in_range]` *(disambiguating Height-2 standing Mech LOS at `-water_depth` vs. Height-1 Tank/Infantry/Prone-Mech/Hover-surface LOS at `elev = 0`, marking `dist <= enemy.max_ready_weapon_range` without suppressing long-range geometric visibility, and exposing full-board sightlines during `32x17` Deployment and asymmetric range matchups)*:
   $$\mathcal{E}_{\text{LOSThreat}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{threatenedByLOS}}: \mathcal{V}_H \to \mathcal{V}_U$$
7. Directed unit-to-unit LOS edges (`LOSTarget`), carrying a **7-dim $SE(2)$-invariant `edge_attr`** `e_LOSTarget = [dist/24, (elev_u - elev_t)/10, los_mod/4, sin/cos(bearing(u->t) - sec_facing_u), sin/cos(bearing(t->u) - facing_t)]` *(strictly invariant under $R_{180}$ board rotation and hex translation!)*:
   $$\mathcal{E}_{\text{LOSTarget}}: \mathcal{V}_U \to \mathcal{V}_U$$
8. Bidirectional partial-cover edges (`partialCover`, `providesCoverAgainst`):
   $$\mathcal{E}_{\text{partialCover}}: \mathcal{V}_U \to \mathcal{V}_H, \quad \mathcal{E}_{\text{providesCoverAgainst}}: \mathcal{V}_H \to \mathcal{V}_U$$
9. Directed declared-attack edges during the Firing Phase (`targeted`):
   $$\mathcal{E}_{\text{targeted}}: \mathcal{V}_W \to \mathcal{V}_U$$

Defining:
$$\mathcal{V} = \mathcal{V}_U \cup \mathcal{V}_W \cup \mathcal{V}_H, \qquad \mathcal{E} = \bigcup_{e \in \mathcal{T}} \mathcal{E}_e$$

we pair the board graph $(\mathcal{V}, \mathcal{E})$ with strictly compact global phase metadata vector $p_t \in \mathcal{P} \subset [0, 1]^{12}$:
* Bounded turn and round counters (`min(turn, 300)/300`, `round/30`) — eliminating the unbounded `turn/50` drift in 4v4/5v5 matches
* Current phase identifier (`phase_id/3`, where `0=Deployment, 1=Movement, 2=Weapon, 3=Physical`) and initiative status (`is_init_winner`)
* Remaining unit activations (`my_act/12`, `enemy_act/12`)
* Normalized surviving force Battle Values and Victory Points (`bv1_norm`, `bv2_norm`, `vp1`, `vp2`)
* Absolute battlefield dimensions (`board_width/32`, `board_height/34`)

Let the space of all valid board-states be $\mathcal{B}$, and let $\mathcal{G} \subset \mathcal{P} \times \mathcal{B}$ be the set of all legal game-states. Then any game state is represented as:
$$(p, B) \in \mathcal{G}, \quad \exists (\mathcal{V}, \mathcal{E}) \in \mathcal{B}: B = (\mathcal{V}, \mathcal{E}).$$

---

### 1.2 Definition of the Action-Space: Canonical Bijective Action Tree
BattleTech's action space is extremely sparse and state-dependent (the phase dictates whether movement, ranged fire, or physical combat is legal; weapon combinations depend on LOS, firing arcs, ammo, and heat). Enumerating all flat combinatorial actions across arbitrary boards is infeasible.

However, every BattleTech turn declaration decomposes into a sequence of smaller atomic sub-decisions before the game state advances under the transition kernel. We define $\mathcal{A}$ as the space of all actions and $\mathcal{A}_g$ as the legal action set for state $g \in \mathcal{G}$, encoded directly on `HeteroData['action']` as a **Unified Phase-Agnostic Canonical Action Tree** whose Step-0 roots (`parent_idx = -1`) are always selectable units (`SELECT_UNIT`).

Each tree node belongs to one of 11 sub-action types and carries an 18-dim feature vector $x_{a_k} \in \mathbb{R}^{18}$ (11-dim one-hot type + 7 bounded continuous covariates):

| Type ID | Sub-Action Name | Parent | `next_parent_idx` | Continuous Covariates `[f0..f6]` |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `SELECT_UNIT` | Root (`-1`) | Self | `[phase/3, 0, 0, 0, 0, 0, 0]` |
| `1` | `MOVE_HEX` | `SELECT_UNIT` | Self | `[dist/15, dest_elev/10, has_woods, has_water, cover_flag, best_tmm/5, 0]` |
| `2` | `MOVE_PATH` | `MOVE_HEX` | Terminal (`-2`) | `[mp/15, sin_f, cos_f, mode/3, tmm/5, psr_risk, ends_prone]` |
| `3` | `TORSO_TWIST` | `DECLARE_FIRE` | Self | `[sin(tw·π/3), cos(tw·π/3), tw/3, 0, 0, 0, 0]` ($C_6$ periodic) |
| `4` | `SELECT_PRIMARY_TARGET` | `TORSO_TWIST` | `weapon_slot_0` group | `[num_elig_weapons/10, max_exp_dmg/40, dist/24, target_armor_ratio, 0, 0, 0]` |
| `5` | `WEAPON_ASSIGN_TARGET` | `weapon_slot_i` | `weapon_slot_{i+1}` (or `-2`) | `[P(2d6 >= to_hit), is_primary, exp_dmg/20, heat/15, ammo_ratio, is_rear_arc, 0]` |
| `6` | `WEAPON_SKIP` | `weapon_slot_i` | `weapon_slot_{i+1}` (or `-2`) | `[0, 0, 0, 0, 0, 0, 0]` |
| `7` | `SELECT_PHYSICAL_TARGET` | `SELECT_UNIT` | Self | `[target_armor_ratio, target_is_prone, 0, 0, 0, 0, 0]` |
| `8` | `PHYSICAL_ATTACK` | `SELECT_PHYSICAL_TARGET` | Terminal (`-2`) | `[P(2d6 >= to_hit), atk_type/3, exp_dmg/20, self_psr_risk, 0, 0, 0]` |
| `9` | `END_OR_HOLD_FIRE` | `SELECT_UNIT` | Terminal (`-2`) | `[phase/3, 0, 0, 0, 0, 0, 0]` |
| `10` | `DECLARE_FIRE` | `SELECT_UNIT` | Self | `[phase/3, 0, 0, 0, 0, 0, 0]` |

#### Phase Trajectories, Binary `DECLARE_FIRE` Branching & Weapon-Phase 1-to-1 Bijection
0. **Deployment Phase:** Reuses the exact 3-step Movement ActionTree (`SELECT_UNIT` $\to$ `MOVE_HEX` [legal home-edge hexes in `START_W`/`START_E`] $\to$ `MOVE_PATH` [initial facing `0..5`, `0` for Infantry; `mode=0, mp=0, tmm=0`; terminal]) with zero new sub-action types. Undeployed units emit zero `occupies`/`LOSTarget`/`LOSThreat` edges until placed; once deployed, they immediately appear on the board graph so subsequent alternating placements counter-deploy against live positions.
1. **Movement Phase:** `SELECT_UNIT` $\to$ `MOVE_HEX` (reachable hexes only) $\to$ `MOVE_PATH` (facing + Forward/Backwards Walk/Cruise, Run/Flank, Jump, or Quad Lateral Shift; terminal).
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

### 1.4 Reward Structure ($R$): Zero-Sum Victory Points + Exact Potential-Based Lanchester Shaping
To guarantee a competitive Nash Equilibrium and avoid cooperative local minima, the environment strictly enforces a zero-sum constraint at every step: $\mathcal{R}^{(1)}_t = -\mathcal{R}^{(2)}_t$.

Empirical ablations and formal analysis establish three design principles for BattleTech credit assignment:
1. **Drop Artificial Tertiary Penalties (TP):** External heat/PSR penalties were dropped completely. BattleTech's rules already punish overheating organically via movement reductions, to-hit penalties, shutdown checks, and ammo explosions—and optimal 3025 brawlers routinely push `10–14` heat on lethal focus-fire volleys. Removing TP eliminates hand-crafted heuristic bias in alignment with the bitter lesson.
2. **Exact Zero-Sum Potential-Based Reward Shaping (Ng, Harada & Russell, 1999; Devlin & Kudenko, 2012):** Undiscounted difference shaping $\Phi(s') - \Phi(s)$ injects a path-dependent turn rent $(1-\gamma)\sum_{t=1}^{T-1}\gamma^{t-1}\Phi(s_t)$ under $\gamma < 1$, distorting optimal policies toward early glass-cannon trades or stalling while ahead. We instead define the strictly zero-sum potential over continuous armor/structure attrition ($\text{BV}_{\text{surv}}$) and Lanchester unit survival ($\text{BV}_{\text{alive}}$, encoding Lanchester's Square Law where removing one enemy unit permanently deletes its outgoing DPS):

$$\Phi_t(s) \triangleq \begin{cases} 0 & \text{if } s \text{ is terminal}, \\[6pt] \beta_{\text{BV}}(t)\,\dfrac{2\!\left(\text{BV}_{\text{surv}}^{(1)}(s) - \text{BV}_{\text{surv}}^{(2)}(s)\right)}{\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)}} + \beta_{\text{kill}}(t)\,\dfrac{2\!\left(\text{BV}_{\text{alive}}^{(1)}(s) - \text{BV}_{\text{alive}}^{(2)}(s)\right)}{\text{BV}_{\text{init}}^{(1)} + \text{BV}_{\text{init}}^{(2)}} & \text{otherwise,} \end{cases}$$

$$\mathcal{R}^{(1)}_t = \beta_{\text{obj}}\!\left(\Delta \text{VP}_t^{(1)} - \Delta \text{VP}_t^{(2)}\right) + \underbrace{\Big(\gamma\,\Phi_{t+1}(s_{t+1}) - \Phi_t(s_t)\Big)}_{\text{Exact policy-invariant PBRS}} \qquad \big(\text{terminal } \pm 1.0 \text{ win/loss}\big).$$

* **Finite-Horizon Undiscounted SSP Objective ($\gamma = 1.0$, $\lambda_{\text{trace}} = 0.95$):** Because every BattleTech skirmish terminates cleanly within a hard finite horizon (elimination or Round-30 / Round-45 adjudication, absorbing $d_t = 1$), BattleTech is a **finite-horizon Stochastic Shortest Path (SSP)** Markov game. Setting $\gamma = 1.0$ eliminates artificial discounting bias on slow strategic maneuvers (where $\gamma = 0.996$ over 180 macro-turns attenuates terminal victory values to $0.996^{180} \approx 0.49$) while preserving V-Trace's finite-horizon stability via absorbing episode termination and $\bar{c}_t = \lambda_{\text{trace}} \min(1, \rho_t)$ (`trace_lambda = 0.95`, `clip_rho = clip_c = 1.0`). Under $\gamma = 1.0$, PBRS reduces to exact zero-turn-rent telescoping $\sum_{t=0}^{T-1}(\Phi_{t+1}(s_{t+1}) - \Phi_t(s_t)) = \Phi_T(s_T) - \Phi_0(s_0) = -\Phi_0(s_0)$—even while $\beta_{\text{BV}}(t)$ and $\beta_{\text{kill}}(t)$ anneal dynamically toward `0.0` (Devlin & Kudenko, 2012). During Stage 1 (and brief Exploiter gen warmups) this accelerates multi-unit focus-fire value learning with zero optimal-policy distortion; during Stage 1B and Stage 2 `Main` Self-Play, $\beta_{\text{BV}} = \beta_{\text{kill}} = 0.0$ strictly optimizes pure sparse `±1.0` win/loss probability (with Round-30/45 adjudication tiebreak).
* **Strictly-Terminal Zero-Sum $R_{180}$-Invariant Cumulative Center-Control Adjudication (Track B2.2, $\alpha_{\text{cc}} \in [0, 1]$):** Under symmetric `32×17` pure-deathmatch rules (deployment edges `26–30` hexes apart — outside all IS 3025 weapon ranges), `(Edge-Camp, Edge-Camp)` forms a degenerate local Nash equilibrium (`Draw = 0.0`) that cannot be broken by policy-invariant PBRS. To break zero-contact stalemates **without** introducing non-terminal shaping rewards, `GameState::adjudicate_max_rounds` optionally parameterizes a strictly terminal tiebreak weight $\alpha_{\text{cc}} \in [0, 1]$ (`center_control_weight`, `0.0` during standard MegaMek evaluation): at every non-terminal turn $t < T$, reward remains identically `0.0`; only when `round == max_rounds` **and** surviving adjusted BV ratios are effectively tied ($|r_0 - r_1| < 0.02$), the terminal payoff awards $\pm \alpha_{\text{cc}}$ to the team with strictly lower **cumulative round-averaged** BV-weighted odd-q Euclidean distance to exact board center $(c_x^\star, c_y^\star) = \frac{1}{2}(\text{IdealHex}(0,0) + \text{IdealHex}(W-1, H-1))$ (margin $\ge 0.5$ hex pitch). Setting $\alpha_{\text{cc}} = 0.5$ guarantees: (i) real combat victories ($\pm 1.0$) strictly dominate positional timeouts ($\pm 0.5$), (ii) `(Edge-Camp, Edge-Camp)` is strictly dominated, (iii) cumulative round averaging closes late "Round-44 sprint" cheese, and (iv) exact zero-sum ($R^{(0)} + R^{(1)} \equiv 0$) and $R_{180}$ invariance hold to machine precision.

### 1.5 Definition of the Markov Game
We formally define BattleTech Classic as the discrete-time, fully-observable Markov Game tuple:

$$\mathcal{M} = \langle \mathcal{G}, \mathcal{A}^1, \mathcal{A}^2, \mathbb{P}, \mathcal{R}, \gamma \rangle$$

---

## 2. Neural Network Architecture

The architecture separates **Shared Global-Local Graph Representation** from **Macro-Value Estimation (Attention-Pooled Scalar Critic)** and **Micro-Tactical Action Selection (3-Slot Autoregressive Latent-Memory Pointer Actor)**.

### 2.0 Complete End-to-End Architecture Diagram (`d=256, K=48` $= 15.41\text{M}$ params)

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

### 2.1 Symmetry-Preserving Geometric HGT with Interstitial Full-Board Perceiver
The state graph $g_t = (b_t, p_t)$ consists of nodes $n \in \mathcal{V}_{b_t}$, typed edges $\varepsilon \in \mathcal{E}_{b_t}$ with optional $SE(2)$-invariant edge attribute $e_\varepsilon \in \mathbb{R}^{d_\varepsilon}$, node-type identifier $\tau(n)$, edge-type identifier $\phi(\varepsilon)$, and 1-hop neighbourhood $\mathcal{N}_{b_t}(n)$.

1. **Normalized Projections:** Each node type $\tau \in \{\text{hex}, \text{unit}, \text{weapon}\}$ passes through `LayerNorm(d_in) -> Linear(d_in, d)` before message passing.
2. **Geometric Residual HGT Message Passing ($C_6$ Shared-Base `hexAdj` + $SE(2)$ `edge_attr`):** Within each Pre-Norm residual HGT layer $l$:
   $$\tilde{h}_n^{(l-1)} = \text{LayerNorm}\!\left(h_n^{(l-1)}\right)$$
   $$Q(n_\iota) = \tilde{h}_{n_\iota}^{(l-1)} W_{Q\text{-}\tau(n_\iota)}, \quad K(n_s) = \tilde{h}_{n_s}^{(l-1)} W_{K\text{-}\tau(n_s)}, \quad V(n_s) = \tilde{h}_{n_s}^{(l-1)} W_{V\text{-}\tau(n_s)}$$
   * **Fused $R_{180}$-Equivariant Shared-Base Hex Adjacency:** Rather than allocating 6 completely unshared $(d \times d)$ compass weight matrices (or launching 6 sequential Python loops per layer), all 6 `hexAdj_0..5` edge lists are fused once per forward pass into one batched tensor sharing **one base hex-lattice kernel** $(W^{\text{ATT}}_{\text{hexAdj}}, W^{\text{MSG}}_{\text{hexAdj}})$ modulated by the exact **$R_{180}$-invariant double-angle hex-axis embedding** $v_{\text{axis}}(d) = (\cos(2(d\bmod 3)\pi/3),\, \sin(2(d\bmod 3)\pi/3)) \in \mathbb{R}^2$—preserving all 3 hex-grid corridor axes (N–S, NE–SW, NW–SE) while remaining bit-for-bit invariant under $180^\circ$ rotation $d \mapsto (d+3)\bmod 6$ (cutting `~0.94M` parameters and eliminating 30 redundant kernel launches per forward pass). *(Note: because raw node coordinates `hex.x[0..1]` and compass facings `unit.x[3..6]` still carry global orientation, full network $R_{180}$ symmetry is reinforced via paired `Board::rotated_180()` data augmentation alongside exact $SE(2)$-invariant `edge_attr` and $R_{180}$-equivariant `hexAdj` layers.)*
   * **$SE(2)$-Invariant Edge Conditioning & Relation-Degree-Balanced Softmax:** On `LOSTarget` ($d_\varepsilon = 7$) and `LOSThreat` / `threatenedByLOS` ($d_\varepsilon = 7$), edge attributes add a learned per-head attention logit bias $b_{\phi}(e_\varepsilon) \in \mathbb{R}^H$ and residual message offset $m_{\phi}(e_\varepsilon) \in \mathbb{R}^d$, making relative range, elevation differential, woods modifiers, Height-1/Height-2 visibility, in-range status, and firing/aspect arcs directly visible in 1-hop message passing. To prevent high-fan-in relations (e.g., `~544` `threatenedByLOS` edges onto a single unit on `32×17` maps) from drowning out low-degree relations (`occupies` degree `1`, `equips` degree `3–6`, `LOSTarget` degree `1–5`) inside the joint per-destination softmax, each relation $\phi$ adds a learnable per-head prior bias $c_\phi \in \mathbb{R}^H$ minus $\log\!\big(\max(\deg_\phi(n_\iota), 1)\big)$, ensuring uniform initial attention mass across edge types regardless of board size (`16×17` vs. `32×17`):
   $$\text{Attention}(n_s, \varepsilon_{s,\iota}, n_\iota) = \underset{\forall n_s \in \mathcal{N}_{b_t}(n_\iota)}{\text{Softmax}} \left( \frac{K(n_s) W^{\text{ATT}}_{\phi(\varepsilon_{s,\iota})} Q(n_\iota)^T}{\sqrt{d_h}} \cdot \mu_{\langle \tau(n_s), \phi(\varepsilon_{s,\iota}), \tau(n_\iota) \rangle} + b_{\phi(\varepsilon_{s,\iota})}(e_{\varepsilon_{s,\iota}}) + c_{\phi(\varepsilon_{s,\iota})} - \log\!\big(\max(\deg_{\phi(\varepsilon_{s,\iota})}(n_\iota), 1)\big) \right)$$
   $$h_{n_\iota}^{(l)} = h_{n_\iota}^{(l-1)} + \text{GELU} \left( \sum_{n_s \in \mathcal{N}_{b_t}(n_\iota)} \text{Attention}(n_s, \varepsilon_{s,\iota}, n_\iota) \cdot \left(V(n_s) W^{\text{MSG}}_{\phi(\varepsilon_{s,\iota})} + m_{\phi(\varepsilon_{s,\iota})}(e_{\varepsilon_{s,\iota}})\right) W_{A\text{-}\tau(n_\iota)} \right)$$
   * **Exact $R_{180}$ Board Automorphism Augmentation:** On even-width BattleTech odd-q boards (`16x17`, `32x34`), rotating the board $180^\circ$ ($(x, y) \mapsto (W-1-x, H-1-y)$, facing $f \mapsto (f+3)\bmod 6$, `road_exits` bit-rotated by 3) is an **exact graph automorphism** that preserves hex adjacency, LOS, range, elevation, and every $SE(2)$-invariant `edge_attr` bit-for-bit. `VecBattleTechEnv` pairs each board with its exact $R_{180}$ twin during training so West-vs.-East tactical deployment symmetry is learned natively without directional overfitting.
3. **Interstitial Full-Board Perceiver Read–Process–Write ($O(K \cdot N_{\text{all}})$, zero new edges):**
   To break the 4-hop hex receptive field barrier without $O(N^2)$ attention or feature washout from mean/max pooling, we form $H_{\text{all}} = (H_{\text{hex}} + \tau_{\text{hex}}) \cup (H_{\text{unit}} + \tau_{\text{unit}}) \cup (H_{\text{weapon}} + \tau_{\text{weapon}})$ and interleave a Perceiver RPW block between HGT stages `hgt_stages=(4, 2)` (with $K=32$ at $d=128$ or $K=48$ at $d=256$):
   * **Read:** $Z = \text{MultiHeadAttention}(Q=L,\, K=H_{\text{all}},\, V=H_{\text{all}}) \in \mathbb{R}^{K \times d}$
   * **Process:** $Z' = \text{TransformerBlock}(Z) \in \mathbb{R}^{K \times d}$ (2 layers of dense $K \times K$ latent self-attention)
   * **Write:** $H_v' = H_v + \alpha_v \cdot \text{MultiHeadAttention}(Q=H_v,\, K=Z',\, V=Z')$ for each $v \in \{\text{hex}, \text{unit}, \text{weapon}\}$ (zero-initialized residual gate $\alpha_v$).
4. **Post-Perceiver Local HGT Stage ($L_{\text{post}}=2$) & Shared Latent Memory $M_t$:**
   $L_{\text{post}}$ additional HGT layers refine every candidate hex, unit, and weapon with global context baked in. A final Perceiver Read produces $Z_{\text{latent}} \in \mathbb{R}^{K \times d}$, concatenated with the projected context token $z_{\text{ctx}} = \text{MLP}(\text{LayerNorm}(p_t)) \in \mathbb{R}^{1 \times d}$ to form a single shared **Latent Memory** consumed directly by both Actor and Critic:
   $$M_t = \big[Z_{\text{latent}};\, z_{\text{ctx}}\big] \in \mathbb{R}^{(K+1) \times d}$$

---

### 2.2 3-Slot Atomic Action Embeddings, Entity-Preserving Movement Cross-Attention & Latent-Memory Pointer Actor
Every candidate sub-action $a_k \in \mathcal{V}_{\mathcal{A}_g^\eta}$ uses **three dedicated node-embedding slots** (preventing overwrite between target unit and target weapon; unused slots with `idx = -1` are zero-masked to $\mathbf{0} \in \mathbb{R}^d$, while the 11-dim sub-action type one-hot in pure atomic $x_{a_k} \in \mathbb{R}^{18}$ provides a learned per-type bias):

$$e_{a_k}^{(0)} = \text{ActionMLP}\Big( H_{\text{sourceUnit}} \oplus H_{\text{targetNode (hex or unit)}} \oplus H_{\text{weapon}} \oplus x_{a_k} \Big) \quad \forall a_k \in \mathcal{V}_{\mathcal{A}_g^\eta}$$

#### Entity-Preserving Movement/Deployment Cross-Attention (`MoveCandidateUnitCrossAttention`, `0.554M` @ $d=256$)
Because each Movement or Deployment candidate (`MOVE_HEX` or `MOVE_PATH`) represents a **hypothetical future state** $(h_a, f_a)$ for active unit $u$ that does not yet exist on the static board graph, `H_hex[h_a]` alone cannot tell which *specific* enemy sits in `u`'s rear arc from `h_a`, which enemy's weapon brackets match `d(h_a, j)`, or which ally creates a flanking crossfire. Rather than compressing enemy statistics into hand-crafted scalar GATOR/enemy-fraction rollups inside `action.x` (which destroy per-entity identity, ally coordination, and violate the Bitter Lesson), we keep `action.x` strictly **atomic (18 dims)** and refine every `MOVE_HEX` and `MOVE_PATH` embedding $e_a^{(0)}$ via **Factored Edge-Conditioned Multi-Head Cross-Attention** over **all live deployed units** $j \in \mathcal{U}_{\text{live}} \setminus \{u\}$ (both enemies and allies):

1. **Exact GPU-Vectorized 11-Dim $SE(2)/R_{180}$-Invariant Pairwise Geometry $r_{a,j}$:** Computed directly from exact MegaMek odd-q `coords_distance`, `IdealHex` unit direction vectors (zero `atan2`), surface/submerged elevation delta, and the graph's existing `LOSThreat` + `partialCover` tables:
   $$r_{a,j} = \Big[\tfrac{d(h_a, j)}{24},\; \tfrac{\Delta\text{elev}_{a,j}}{10},\; \text{can\_see}_{\text{eff}},\; \text{can\_see}_{h1},\; \tfrac{\text{los\_mod}_{\text{eff}}}{4},\; \text{pcover}_{\text{eff}},\; \sin\Delta\phi_{a\to j}\cdot\mathbb{I}_{\text{MP}},\; \cos\Delta\phi_{a\to j}\cdot\mathbb{I}_{\text{MP}},\; \sin\Delta\phi_{j\to a},\; \cos\Delta\phi_{j\to a},\; \mathbb{I}_{\text{MP}}\Big] \in \mathbb{R}^{11}$$
   where $\Delta\phi_{a\to j} = \theta(h_a \to j) - f_a$ (candidate facing arc) and $\Delta\phi_{j\to a} = \theta(j \to h_a) - f_j$ (target's front/flank/rear aspect arc), giving exact bit-for-bit $R_{180}$-equivariance on asymmetric boards and NaN-safe zero-key fallback on empty Turn-0 Deployment boards.
2. **Factored Bilinear Edge Attention & Bounded-Scale `out_norm` (`fp32`):** Embedding $\tilde{r}_{a,j} = \text{MLP}_{\text{rel}}(r_{a,j}) \in \mathbb{R}^{32}$ avoids materializing $(M, U, H, d_h)$ edge tensors via head-wise projections $(W_{rK}, W_{rQ}, W_{rV})$:
   $$\alpha_{a,j}^{(h)} = \underset{j \in \mathcal{U}_{\text{live}}\setminus\{u\}}{\text{Softmax}}\!\left(\frac{Q_a^{(h)} K_j^{(h)T} + (Q_a^{(h)} W_{rK}^{(h)})\tilde{r}_{a,j} + (K_j^{(h)} W_{rQ}^{(h)})\tilde{r}_{a,j}}{\sqrt{d_h}}\right), \qquad z_a^{(h)} = \sum_j \alpha_{a,j}^{(h)}\!\left(V_j^{(h)} + \tilde{r}_{a,j} W_{rV}^{(h)}\right)$$
   $$e_a^{\text{mid}} = e_a^{(0)} + W_O\!\left(\bigoplus_h z_a^{(h)}\right), \qquad e_a = \text{LayerNorm}_{\text{out}}\!\Big(e_a^{\text{mid}} + \text{FFN}\big(\text{LayerNorm}(e_a^{\text{mid}})\big)\Big)$$
   *Numerical Conditioning & `bfloat16` Parity:* Applying a final bounded-scale `LayerNorm_out` on $e_a$ (mirroring the TransformerDecoder's output norm on $s_k$) and executing `MoveCandidateUnitCrossAttention` + bilinear pointer scoring in **`float32`** prevents supervised Cross-Entropy BC from inflating $\|e_a\|_2 \gg 10^3$ (which otherwise amplifies `0.02` `bfloat16` rounding error into multi-nat logit drift between batched rollout inference and learner evaluation).

Action-tree traversal is modeled as a sequential **Mini-MDP** conditioned on $M_t$ via a 2-layer causal **`TransformerDecoder`**:

1. **Causal Self-Attention + Latent Memory Cross-Attention:**
   $$s_k = \text{TransformerDecoder}\!\Big(\text{tgt} = \big[\text{START},\, e_{a_0} + h_{\text{heat}, 0},\, \dots,\, e_{a_{k-1}} + h_{\text{heat}, k-1}\big],\;\; \text{memory} = M_t\Big)_k$$
   *(During teacher-forcing evaluation, causality allows all steps across a GPU batch to execute in a single parallel FlashAttention/SDPA pass.)*
2. **Scaled Bilinear Pointer Scoring (`fp32`):**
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

Aligned with Espeholt et al. (2018, IMPALA), trajectory generation runs in parallel CPU threads (`rust-sim/` `VecBattleTechEnv`, or heterogeneous multi-worker async actors running diverse board/opponent configurations) decoupled from batched GPU optimization (RTX 5090). Core training remains **100% model-free**—using `rust-sim/` strictly as a fast, verified rules engine with zero simulator rollback or lookahead.

**Notation:**
* $\Theta = (\theta_{\text{enc}}, \theta_{\text{act}}, \theta_{\text{crit}}) \in \mathbb{R}^p$ denotes all trainable parameters, partitioned into actor parameters $\theta = (\theta_{\text{enc}}, \theta_{\text{act}})$ defining $\pi_\theta(a \mid g)$ and critic parameters $\omega = (\theta_{\text{enc}}, \theta_{\text{crit}})$ defining $V_\omega(g)$ (sharing the HGT + Perceiver backbone $\theta_{\text{enc}}$).
* $k \in \mathbb{N}$ indexes **master/learner gradient updates** ($\Theta_k \mapsto \Theta_{k+1}$); $t, s \in \{0, \dots, T-1\}$ index **macro game turns** in $\mathcal{M}$; $m \in \{0, \dots, M(a_t) - 1\}$ (with $M(a_t) = \varphi(a_t)$) index **micro sub-actions** traversing the Canonical Action Tree within turn $t$.
* $\mathrm{sg}[\cdot]$ denotes the stop-gradient operator (`.detach()`), and $\gamma_t \triangleq \gamma(1 - d_t)$ denotes the terminal-masked turn discount.

---

### 3.1 Population Objectives & Exact Population Gradients (Under Target Policy $\pi_\theta$)

Before introducing off-policy action reweighting, we clarify how the state-visitation measure is generated and how trajectory divergence is controlled in **both** directions of time from any turn state $g_t$:

* **Generative Behavior Occupancy ($g_0 \to g_t$):** Starting from an initial board/lance/PSI state $g_0 \sim d_0$, rolling out frozen worker behavior policy $\mu^{(w)}$ through the game transition kernel $P$ induces the discounted occupancy $d_{\mu^{(w)}}(g) \triangleq (1 - \gamma)\sum_{t=0}^{\infty}\gamma^t\,\mathbb{P}(g_t = g \mid g_0 \sim d_0,\, \mu^{(w)})$, and sampling workers with weights $\{p_w\}$ defines the mixture occupancy $d_{\bar{\mu}}(g) \triangleq \sum_{w=1}^{W} p_w\, d_{\mu^{(w)}}(g)$.
* **Backward Trajectory Divergence (Excursion Objective vs. Stationary Density-Ratio Correction):** Converting $g_t \sim d_{\bar{\mu}}$ into the target occupancy $d_{\pi_\theta}$ of the start-state objective $J(\theta) = \mathbb{E}_{g_0 \sim d_0}[V^{\pi_\theta}(g_0)]$ via pathwise past importance products $\prod_{s=0}^{t-1} \pi_\theta(a_s \mid g_s)/\mu(a_s \mid g_s)$ suffers exponential variance growth ("curse of horizon", Liu et al., 2018). While exact stationary state density-ratio correction $w(g) = d_{\pi_\theta}(g)/d_{\bar{\mu}}(g)$ *is* theoretically tractable without horizon explosion via the Bellman flow-conservation root $L(w, f) = 0$ over a characteristic RKHS (**OPPOSD**, Liu, Swaminathan, Agarwal & Brunskill, 2019, Theorem 2), we deliberately retain the **$w \equiv 1$ off-policy excursion objective** (Degris et al., 2012; Espeholt et al., 2018) over the $\theta$-independent behavior occupancy $d = d_{\bar{\mu}}$—with **all action expectations taken under $\pi_\theta(\cdot \mid g)$** and $\pi_{\text{eval}}$ held fixed during differentiation (Imani et al., 2018):
  $$\|d_{\bar{\mu}} - d_{\pi_{\theta_k}}\|_1 \;\le\; \frac{2\gamma}{1 - \gamma}\,\mathbb{E}_{g \sim d_{\bar{\mu}}}\!\Big[\mathrm{TV}\big(\bar{\mu}(\cdot \mid g),\; \pi_{\theta_k}(\cdot \mid g)\big)\Big] = O\!\left(\frac{\tau_{\max}\,\eta_k}{1 - \gamma}\right).$$
  In 1-pass `max_lag <= 1` IMPALA, $\mu = \pi_{\theta_{k-1}}$ is a single `3.5e-5` AdamW update behind $\pi_{\theta_k}$ (`approx_kl ~ 1e-4–1e-3`, so $w^*(g) \approx 1 \pm 0.02$) and shifts on every update—meaning a 3rd-timescale learned ratio $w_\psi(g)$ over evolving 12k-dim Perceiver embeddings would inject far more estimation variance than the tiny $O(\eta_k)$ excursion bias it removes. OPPOSD / DualDICE is cleanly reserved for any future offline or high-reuse replay-buffer training over slow live MegaMek trajectories where $d_{\bar{\mu}}$ is stationary and far from $d_{\pi_\theta}$. *(Meanwhile, keeping $d$ fixed retains IMPALA's myopic per-state entropy regularizer rather than Soft Actor-Critic's cumulative future-entropy value function.)*
* **Forward Trajectory Divergence ($g_t \to g_T$):** Multi-step credit assignment along future behavior rollouts $(g_t, a_t, \dots, g_T)$ is controlled by **Retrace($\lambda$)-style trace cutting** (Munos et al., 2016) generalized to state-value critics via **V-Trace** (Espeholt et al., 2018, §3.3), where $\bar{c}_s = \lambda_{\text{trace}}\min(\bar{c}, \rho_s)$ automatically truncates diverging future trajectories and $\bar{\rho}_s = \min(\bar{\rho}, \rho_s)$ bounds 1-step variance with fixed point $V^{\pi_{\bar{\rho}}}$.

Let $\pi_{\text{eval}}$ denote the evaluation policy supplying turn credit ($\pi_{\text{eval}} = \pi_\theta$ on-policy or under unclipped importance weights; $\pi_{\text{eval}} = \pi_{\bar{\rho}}$ under finite V-Trace clipping §3.3), and let $\mathcal{R}$ denote the multi-step V-Trace Bellman operator with fixed detached bootstrap critic $V_{\tilde{\omega}}$.

#### 1. Population Loss Terms
1. **Actor (Policy Improvement) Objective:** Maximize expected state–action value under $\pi_\theta(\cdot \mid g)$ (equivalently minimize $L_{\text{actor}}$):
   $$L_{\text{actor}}(\theta) \triangleq -\,\mathbb{E}_{g \sim d}\!\left[\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}\!\big[Q^{\pi_{\text{eval}}}(g, a)\big]\right]$$
2. **Macro-Action Entropy Objective:** By the chain rule of Shannon entropy over variable-depth ActionTrees, each micro-step conditional entropy $H_m(\theta; g, a_{<m}) \triangleq -\sum_{\zeta \in \mathcal{C}(a_{m-1})} \pi_\theta(\zeta \mid g, a_{<m}) \log \pi_\theta(\zeta \mid g, a_{<m})$ depends only on the realized prefix $a_{<m}$:
   $$L_{\text{entropy}}(\theta) \triangleq \mathbb{E}_{g \sim d}\!\Big[-H\big(\pi_\theta(\cdot \mid g)\big)\Big] = -\,\mathbb{E}_{g \sim d}\!\left[\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}\!\left[\sum_{m=0}^{M(a) - 1} H_m(\theta; g, a_{<m})\right]\right]$$
3. **Critic (Projected Bellman Evaluation) Objective:** Regress $V_\omega(g)$ toward the population V-Trace Bellman target $(\mathcal{R} V_{\tilde{\omega}})(g)$ (holding $\tilde{\omega}$ fixed as a semi-gradient target):
   $$L_{\text{critic}}(\omega) \triangleq \mathbb{E}_{g \sim d}\!\left[\big(V_\omega(g) - (\mathcal{R} V_{\tilde{\omega}})(g)\big)^2\right]$$

#### 2. Exact Population Gradients
Because $d(g)$ is $\theta$-independent and our $C^\infty$ architecture on the compact joint domain $K_x \times K_\Theta$ (§1, §3.6) guarantees a uniform finite gradient bound $\|\nabla_\Theta(\cdot)\| \le M < \infty$ (integrable under probability measure $d$), the **Dominated Convergence Theorem (DCT)** justifies commuting $\nabla_\Theta$ inside the outer state expectation $\mathbb{E}_{g \sim d}[\cdot]$. For the inner action expectation, each legal ActionTree $\mathcal{A}(g)$ is finite, so $\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}[\cdot] = \sum_{a \in \mathcal{A}(g)} \pi_\theta(a \mid g)\,[\cdot]$ is a finite sum against the $\theta$-independent counting measure; differentiating term-by-term and applying $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$ re-expresses each gradient under $\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}$:

1. **Actor Population Gradient:** Subtracting any state-only baseline $V_{\tilde{\omega}}(g)$ leaves the expectation identically unchanged because $\sum_a \nabla_\theta \pi_\theta(a \mid g)\, V_{\tilde{\omega}}(g) = V_{\tilde{\omega}}(g)\,\nabla_\theta 1 = 0$, yielding the macro-level score-function gradient:
   $$\nabla_\theta L_{\text{actor}}(\theta) = -\,\mathbb{E}_{g \sim d}\!\left[\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}\!\Big[\nabla_\theta \log \pi_\theta(a \mid g)\, A^{\pi_{\text{eval}}}(g, a)\Big]\right], \qquad A^{\pi_{\text{eval}}}(g, a) \triangleq Q^{\pi_{\text{eval}}}(g, a) - V_{\tilde{\omega}}(g)$$
2. **Macro-Action Entropy Population Gradient:** Marginalizing every leaf $a \succ a_{<m}$ through its non-terminal prefix $a_{<m}$ gives $L_{\text{entropy}}(\theta) = -\mathbb{E}_{g \sim d}\!\left[\sum_{m \ge 0}\sum_{a_{<m}} \pi_\theta(a_{<m} \mid g)\,H_m(\theta; g, a_{<m})\right]$. Because **both** the prefix probability $\pi_\theta(a_{<m} \mid g)$ and the local conditional entropy $H_m(\theta; g, a_{<m})$ depend on $\theta$, the product rule yields **two** terms (with all $k \ge m$ score terms identically zero in expectation):
   $$\nabla_\theta L_{\text{entropy}}(\theta) = -\,\mathbb{E}_{g \sim d}\!\left[\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}\!\left[\underbrace{\sum_{m=0}^{M(a) - 1} \nabla_\theta H_m(\theta; g, a_{<m})}_{\text{Pathwise local conditional entropy}} \;+\; \underbrace{\sum_{k=0}^{M(a) - 2} \nabla_\theta \log \pi_\theta(a_k \mid g, a_{<k}) \sum_{m=k+1}^{M(a) - 1} H_m(\theta; g, a_{<m})}_{\text{Score-function downstream subtree-entropy bonus}}\right]\right]$$
   The second term is crucial in variable-depth ActionTrees: it propagates downstream subtree uncertainty $H_{>k} = \sum_{m>k} H_m$ backward to branching decisions such as `HOLD_FIRE` ($M=2$, $H_{>1}=0$) vs. `DECLARE_FIRE` ($M \in [5, 10]$, $H_{>1} > 0$), driving exploration into uncertain multi-weapon subtrees and decaying automatically to $0$ as those subtrees sharpen.
3. **Critic Population Semi-Gradient:** Differentiating w.r.t. $\omega$ with $\tilde{\omega}$ detached:
   $$\nabla_\omega L_{\text{critic}}(\omega) = 2\,\mathbb{E}_{g \sim d}\!\Big[\big(V_\omega(g) - (\mathcal{R} V_{\tilde{\omega}})(g)\big)\,\nabla_\omega V_\omega(g)\Big]$$

---

### 3.2 Multi-Behavior Trajectory Sampling & Policy Lag (`max_lag`)

In practice, the learner does not have closed-form access to $\mathbb{E}_{a \sim \pi_\theta(\cdot \mid g)}$ across BattleTech's combinatorial action space, nor must every rollout come from the exact current learner weights $\theta_k$. Instead, $W \ge 1$ parallel actor workers generate trajectories concurrently from a **family of frozen behavior policies** $\{\mu^{(w)}\}_{w=1}^{W}$:

* **Per-Worker Behavior Policy:** At the start of an unroll, actor $w \in \{1, \dots, W\}$ holds a frozen snapshot $\mu^{(w)} \triangleq \pi_{\theta_{k_{\text{beh}}^{(w)}}}$ tagged with integer learner version $k_{\text{beh}}^{(w)} \le k$ (optionally tempered by rollout temperature $T_{\text{roll}}$). Because $\pi_{\theta_k}$ and every $\mu^{(w)}$ are finite-temperature softmax distributions over the exact same legal ActionTree mask $\mathcal{C}(a_{m-1})$, **absolute continuity $\pi_{\theta_k}(\cdot \mid g) \ll \mu^{(w)}(\cdot \mid g)$ holds identically** for every worker and state.
* **Environment & Opponent Randomization:** Each parallel environment $n \in \{1, \dots, N_w\}$ independently randomizes initial board map, lance composition, team size (`1v1..5v5`), side assignment, Perturbed State Initialization (PSI) snapshot $g_0 \sim d_0$, independent 2d6 PRNG stream, and opponent policy $\pi_{\text{opp}}^{(w,n)} \sim \mathcal{P}_{\text{opp}}$ (`PrincessVaried` in Stage 1; PFSP historical snapshots + bot anchors in Stage 2).
* **Version-Tagged Rollout Chunk:** Actor $w$ steps $N_w$ environments for $T$ macro turns and emits a chunk storing **per-micro-step** behavior log-probabilities:
  $$\mathcal{B}^{(w)} = \left(k_{\text{beh}}^{(w)},\; \Big\{\big(g_t^{(n)},\, a_t^{(n)},\, \big\{\log \mu^{(w)}(a_{t,m}^{(n)} \mid g_t^{(n)}, a_{t,<m}^{(n)})\big\}_{m=0}^{M(a_t^{(n)})-1},\, r_t^{(n)},\, d_t^{(n)}\big)_{t=0}^{T-1},\; g_T^{(n)}\Big\}_{n=1}^{N_w}\right)$$
* **Policy Lag $\tau$ & `max_lag` ($\tau_{\max}$):** When the master at update step $k$ consumes chunk $\mathcal{B}^{(w)}$, the exact integer policy lag is $\tau^{(w)} \triangleq k - k_{\text{beh}}^{(w)} \in \mathbb{Z}_{\ge 0}$. Enforcing the hard bound
  $$0 \le k - k_{\text{beh}}^{(w)} \le \tau_{\max}$$
  via producer backpressure and consumer staleness dropping unifies synchronous and asynchronous IMPALA under one parameter:
  * **$\tau_{\max} = 0$ (Synchronous On-Policy):** $k_{\text{beh}}^{(w)} \equiv k$, so $\mu^{(w)} = \pi_{\theta_k}$ identically ($\rho_t = 1$, $d_{\bar{\mu}} = d_{\pi_{\theta_k}}$).
  * **$\tau_{\max} = 1$ (1-Step Prefetch Async IMPALA):** CPU actors simulate chunk $\mathcal{B}_k$ under $\theta_k$ concurrently while the GPU executes update $k \to k+1$ on $\mathcal{B}_{k-1}$ ($\tau = 1$), achieving full CPU/GPU overlap while strictly bounding parameter drift via AdamW's uniform step bound (§3.6):
    $$\|\theta_k - \theta_{k_{\text{beh}}^{(w)}}\|_\infty \le \tau_{\max}\,\eta\,\big(C_{\beta_1,\beta_2} + \lambda_{\text{wd}} R_\Theta\big) \quad\Longrightarrow\quad D_{\mathrm{KL}}\!\big(\mu^{(w)}(\cdot \mid g_t) \,\|\, \pi_{\theta_k}(\cdot \mid g_t)\big) = O\!\left(M(a_t)\,\tau_{\max}^2\,\eta^2\right)$$
    Bounding $\tau_{\max} \le 1$ is critical on variable-depth ActionTrees because macro-turn KL scales linearly with depth $M(a_t)$ and quadratically with lag $\tau^2$: uncontrolled multi-step lag ($\tau \gg 1$) causes concave clipping $\bar{\rho}_t = \min(1, \rho_t)$ to selectively attenuate deep alpha-strike trees ($M \approx 8$) more heavily than shallow `HOLD_FIRE` turns ($M = 2$).

#### Multi-Behavior Tower Identity & Radon–Nikodym $\to$ DCT Interchange
Suppose the master draws a minibatch $\mathcal{M}_k$ by sampling workers $w$ with mixture weights $\{p_w\}_{w=1}^{W}$ ($\sum_w p_w = 1$), defining the $\theta$-independent mixture state-visitation measure $d_{\bar{\mu}}(g) \triangleq \sum_{w=1}^{W} p_w\, d_{\mu^{(w)}}(g)$. Because **each transition records its own generating worker's exact micro-step log-probabilities $\log \mu^{(w)}(a_{t,m} \mid g_t, a_{t,<m})$**, the per-sample Radon–Nikodym derivative cancels $\mu^{(w)}$ **individually inside each worker's conditional expectation**—without ever requiring the unknown mixture action density $\bar{\mu}(a \mid g)$:

$$\mathbb{E}_{w \sim p}\!\left[\mathbb{E}_{g \sim d_{\mu^{(w)}}}\!\left[\mathbb{E}_{a \sim \mu^{(w)}(\cdot \mid g)}\!\left[\frac{\pi_{\theta_k}(a \mid g)}{\mu^{(w)}(a \mid g)}\, F_{\theta_k}(g, a)\right]\right]\right] = \sum_{w=1}^{W} p_w\,\mathbb{E}_{g \sim d_{\mu^{(w)}}}\!\Big[\mathbb{E}_{a \sim \pi_{\theta_k}(\cdot \mid g)}\!\big[F_{\theta_k}(g, a)\big]\Big] = \mathbb{E}_{g \sim d_{\bar{\mu}}}\!\Big[\mathbb{E}_{a \sim \pi_{\theta_k}(\cdot \mid g)}\!\big[F_{\theta_k}(g, a)\big]\Big]$$

The exact same tower cancellation holds prefix-by-prefix via $\rho_{<m}^{(w)}(\theta) = \pi_\theta(a_{<m} \mid g) / \mu^{(w)}(a_{<m} \mid g)$ on variable-depth trees, which directly justifies interchanging differentiation and expectation under the behavior measure via the **Dominated Convergence Theorem (DCT)**:
1. **$\theta$-Independent Sampling Measure:** Neither $p_w$, $d_{\mu^{(w)}}$, nor $\mu^{(w)}(\cdot \mid g)$ depends on the active learner parameters $\theta$.
2. **Uniformly Integrable Dominating Bound via Compactness ($K_x \times K_\Theta$, §1 & §3.6):** Because logits are continuous on the compact joint domain $K_x \times K_\Theta$, they are uniformly bounded in $[-B, B]$, guaranteeing a strict uniform lower bound $\mu^{(w)}(a_m \mid g, a_{<m}) \ge c_{\min} > 0$ on every legal micro-action. Consequently, $\rho_{<m}^{(w)}(\theta) \le c_{\min}^{-M_{\max}} < \infty$ and $\big\|\nabla_\theta\!\big[\rho_{<m}^{(w)}(\theta)\, H_m(\theta; g, a_{<m})\big]\big\| \le M' < \infty$ uniformly on $K_x \times K_\Theta$.
3. **Exact Differentiation Inside $\mathbb{E}_{\mu^{(w)}}$:** By DCT, $\nabla_\theta$ passes straight through all three expectations under $\mu^{(w)}$:
   $$\nabla_\theta L_{\text{entropy}}(\theta) = -\,\mathbb{E}_{w \sim p,\, g \sim d_{\mu^{(w)}},\, a \sim \mu^{(w)}(\cdot \mid g)}\!\left[\sum_{m=0}^{M(a) - 1} \nabla_\theta\!\Big(\rho_{<m}^{(w)}(\theta)\, H_m(\theta; g, a_{<m})\Big)\right]$$
   (and analogously $\nabla_\theta L_{\text{actor}}(\theta) = -\,\mathbb{E}_{w, g, a \sim \mu^{(w)}}[\nabla_\theta \rho^{(w)}(\theta)\, A^{\pi_{\text{eval}}}(g, a)]$), turning sample-wise autodiff differentiation over trajectories drawn from $\{\mu^{(w)}\}$ directly into unbiased stochastic estimators of the population gradients in §3.1.

---

### 3.3 Stochastic Gradient Estimators, V-Trace & Exact Unbiasedness Accounting (Zero PPO Surrogates)

Because `rust-sim/` generates fresh multi-lance trajectories cheaply in parallel Rayon threads, **all PPO trust-region surrogates (`ppo_clip`, `target_kl`, multi-epoch batch reuse) have been removed completely**. Every rollout chunk $\mathcal{B}^{(w)}$ is consumed **strictly once** (Pure 1-Pass Macro-Level IMPALA V-Trace).

#### 1. Macro-Level Importance Ratios & Scalar V-Trace Targets ($v_t$)
For each transition $(g_t, a_t, r_t, d_t)$ generated by worker $w$ under $\mu^{(w)}$, both the Critic's V-Trace recursion and the Actor's policy gradient operate strictly at the **macro-action boundary** using the joint Radon–Nikodym derivative:

$$\rho_t^{(w)} = \frac{\pi_{\theta_k}(a_t \mid g_t)}{\mu^{(w)}(a_t \mid g_t)} = \exp\!\left(\sum_{m=0}^{M(a_t) - 1} \Big[\log \pi_{\theta_k}(a_{t,m} \mid g_t, a_{t,<m}) - \log \mu^{(w)}(a_{t,m} \mid g_t, a_{t,<m})\Big]\right)$$

$$\bar{\rho}_t = \min\!\left(\bar{\rho},\; \mathrm{sg}\!\big[\rho_t^{(w)}\big]\right), \qquad \bar{c}_t = \lambda_{\text{trace}} \min\!\left(\bar{c},\; \mathrm{sg}\!\big[\rho_t^{(w)}\big]\right)$$

Here $\bar{c}_t$ generalizes Munos et al.'s (2016) Retrace($\lambda$) trace-cutting coefficient—truncating forward credit propagation whenever future behavior actions diverge from $\pi_{\theta_k}$ without shifting the contraction fixed point—while $\bar{\rho}_t$ controls 1-step variance on the state-value TD error $\delta_s V$ and determines the contraction fixed point $V^{\pi_{\bar{\rho}}}$ (Espeholt et al., 2018).

The scalar V-Trace target $v_t$ and 1-step turn advantage $A_t$ are computed backward over the $T$-turn unroll using detached value predictions $V_{\tilde{\omega}} = \mathrm{sg}[V_{\omega_k}]$:

$$\delta_s V = \bar{\rho}_s \Big(r_s + \gamma_s V_{\tilde{\omega}}(g_{s+1}) - V_{\tilde{\omega}}(g_s)\Big), \qquad v_t = V_{\tilde{\omega}}(g_t) + \delta_t V + \gamma_t \bar{c}_t \big(v_{t+1} - V_{\tilde{\omega}}(g_{t+1})\big), \qquad v_T = V_{\tilde{\omega}}(g_T)$$

$$A_t = r_t + \gamma_t v_{t+1} - V_{\tilde{\omega}}(g_t)$$

*(When `--normalize-adv` is active, we standardize $A_t$ using full-unroll $(T \times N)$ statistics $(\bar{A}, \sigma_A)$ rather than per-subchunk statistics to avoid subchunk sign/variance inversion; subtracting a constant baseline $\bar{A}$ preserves zero-mean score-function invariance, while dividing by $\sigma_A$ uniformly rescales the step size.)*

We also log the non-negative **Schulman $k_3$ KL diagnostic** $\widehat{D}_{\text{KL}}(\pi_{\theta_k} \| \mu) = \hat{\mathbb{E}}[(\rho_t - 1) - \log \rho_t]$ purely for off-policy lag observability (strictly diagnostic, never gating or clipping the objective).

#### 2. Stochastic Loss & Gradient Estimators Over a Minibatch $\mathcal{M}_k$ of $N \times T$ Turns
1. **Stochastic Actor Gradient:**
   $$\hat{L}_{\text{actor}}(\theta_k) = -\frac{1}{NT}\sum_{n=1}^{N}\sum_{t=0}^{T-1} \bar{\rho}_t^{(n)} \log \pi_{\theta_k}(a_t^{(n)} \mid g_t^{(n)})\, A_t^{(n)}, \qquad \hat{g}_{\text{actor}}(\theta_k) = -\frac{1}{NT}\sum_{n=1}^{N}\sum_{t=0}^{T-1} \bar{\rho}_t^{(n)} \nabla_\theta \log \pi_{\theta_k}(a_t^{(n)} \mid g_t^{(n)})\, A_t^{(n)}$$
2. **Stochastic Macro-Action Entropy Surrogate & Gradient (Unclipped Prefix Radon–Nikodym / DiCE):**
   Differentiating $-\sum_m H_m(\theta)$ naively along fixed discrete sample indices $a_t^{(n)} \sim \mu^{(w)}$ drops both the measure shift $\pi_{\theta_k}/\mu^{(w)}$ and the downstream subtree-entropy score term. Defining the **exact unclipped prefix Radon–Nikodym derivative**
   $$\rho_{t,<m}^{(w)}(\theta_k) \triangleq \frac{\pi_{\theta_k}(a_{t,<m} \mid g_t)}{\mu^{(w)}(a_{t,<m} \mid g_t)} = \exp\!\left(\sum_{j=0}^{m-1} \Big[\log \pi_{\theta_k}(a_{t,j} \mid g_t, a_{t,<j}) - \log \mu^{(w)}(a_{t,j} \mid g_t, a_{t,<j})\Big]\right), \qquad \rho_{t,<0}^{(w)} \equiv 1,$$
   `MegaMekAgent.evaluate_actions` evaluates the DiCE-style empirical surrogate (Foerster et al., 2018) **without `1.0` clipping** (`entropy_clip_rho = None` under `max_lag <= 1`):
   $$\hat{L}_{\text{entropy}}(\theta_k) = -\frac{1}{NT}\sum_{n=1}^{N}\sum_{t=0}^{T-1}\sum_{m=0}^{M(a_t^{(n)}) - 1} \mathrm{sg}\!\big[\rho_{t,<m}^{(w)}\big]\,\Big(H_m(\theta_k; g_t^{(n)}, a_{t,<m}^{(n)}) + \big(\log \pi_{\theta_k}(a_{t,<m}^{(n)} \mid g_t^{(n)}) - \mathrm{sg}[\log \pi_{\theta_k}(a_{t,<m}^{(n)} \mid g_t^{(n)})]\big)\cdot \mathrm{sg}\!\big[H_m(\theta_k; g_t^{(n)}, a_{t,<m}^{(n)})\big]\Big)$$
   Why **unclipped** $\rho_{t,<m}^{(w)}$ instead of $\min(1, \rho_{t,<m})$? Because unlike V-Trace's multi-turn product $\prod \gamma \bar{c}_s$, $\rho_{t,<m}^{(w)}$ spans only a single-turn prefix ($m < M(a_t) \le 8$) tightly concentrated around `1.0` under `max_lag <= 1`. Capping an un-baselined positive score term $H_m > 0$ at `1.0` introduces a systematic asymmetric bias $-H_m \sum_{\pi > \mu}(1 - \mu/\pi)\nabla_\theta \pi_\theta \neq 0$ pulling $\pi_\theta$ back toward $\mu$ whenever $\pi > \mu$; leaving $\rho_{t,<m}^{(w)}$ unclipped restores **exact zero bias** (`< 1e-5` on exhaustive variable-depth trees) while preserving exact non-negative forward nats $\hat{\mathbb{E}}[\sum_m \rho_{t,<m} H_m] \ge 0$ and Rao–Blackwellizing all zero-mean $j \ge m$ score terms.
3. **Stochastic Critic MSE Semi-Gradient:**
   $$\hat{L}_{\text{critic}}(\omega_k) = \frac{1}{NT}\sum_{n=1}^{N}\sum_{t=0}^{T-1}\big(V_{\omega_k}(g_t^{(n)}) - v_t^{(n)}\big)^2, \qquad \hat{g}_{\text{critic}}(\omega_k) = \frac{2}{NT}\sum_{n=1}^{N}\sum_{t=0}^{T-1}\big(V_{\omega_k}(g_t^{(n)}) - v_t^{(n)}\big)\,\nabla_\omega V_{\omega_k}(g_t^{(n)})$$
4. **Borkar Multi-Timescale Stochastic Approximation (MTSA) & Exact Prefix-RN Moving-Anchor Reverse KL (MDPO / R-NaD):**
   Because Actor, Critic, and the non-stationary Nash League opponent distribution form a coupled multi-timescale dynamical system, we enforce explicit **3-layer timescale separation** (`impala_engine.py`):
   * **Fast Critic Timescale (`critic_lr_mult = 2.5–3.0×`):** The scalar `AttentionPooledCritic` steps `2.5–3.0×` faster than the Actor/Encoder so $V_{\omega_k}(g)$ tracks the moving target policy $V^{\pi_{\theta_k}}$ tightly before large policy updates occur.
   * **Slow Polyak-EMA Magnetic Anchor ($\pi_{\text{ref}}$, `ref_ema_alpha = 0.08–0.15`):** A non-gradient reference copy $\Theta_{\text{ref}} \leftarrow (1 - \alpha_{\text{ref}})\Theta_{\text{ref}} + \alpha_{\text{ref}}\Theta_k$ advances smoothly behind the learner, regularizing each update via the **exact zero-bias variable-depth ActionTree Prefix-RN Reverse KL** $D_{\mathrm{KL}}(\pi_{\theta_k}(\cdot \mid g_t) \,\|\, \pi_{\text{ref}}(\cdot \mid g_t))$:
     $$\hat{L}_{\text{KL}}(\theta_k) = \frac{1}{NT}\sum_{n,t}\sum_{m=0}^{M(a_t^{(n)})-1} \mathrm{sg}\!\big[\rho_{t,<m}^{(w)}\big]\,\Big(d_m(\theta_k) + \big(\log \pi_{\theta_k}(a_{t,<m}^{(n)} \mid g_t^{(n)}) - \mathrm{sg}[\log \pi_{\theta_k}(a_{t,<m}^{(n)} \mid g_t^{(n)})]\big)\cdot \mathrm{sg}[d_m(\theta_k)]\Big)$$
     where $d_m(\theta_k) \triangleq \sum_{\zeta \in \mathcal{C}(a_{m-1})} \pi_{\theta_k}(\zeta \mid g_t, a_{<m})\big[\log \pi_{\theta_k}(\zeta \mid g_t, a_{<m}) - \log \pi_{\text{ref}}(\zeta \mid g_t, a_{<m})\big]$. Crucially, both $\hat{L}_{\text{KL}}$ and $\nabla_\theta \hat{L}_{\text{KL}}$ vanish identically at any fixed point $\theta_k = \theta_{\text{ref}}$—providing Mirror-Descent / R-NaD rotational damping across cyclic self-play dynamics without shifting the Nash equilibrium!

#### 3. Exact Unbiasedness & Bias–Variance Accounting
By the Multi-Behavior Tower Identity (§3.2) and the law of total expectation over randomized environments and workers $\mathcal{M}_k$:

| Stochastic Estimator | Exact Unbiased Regime ($\mathbb{E}[\hat{g}] = \nabla L_{\text{pop}}$) | Controlled Bias Under Finite Clipping ($\bar{\rho} = \bar{c} = 1.0$, $\tau_{\max} \ge 1$) |
| :--- | :--- | :--- |
| **Critic $\hat{g}_{\text{critic}}(\omega_k)$** | **Always strictly unbiased** for the projected V-Trace Bellman semi-gradient $\nabla_\omega \mathbb{E}_{d_{\bar{\mu}}}[(V_\omega - \mathcal{R} V_{\tilde{\omega}})^2]$ (evaluating both $V_{\omega_k}(g_t)$ and bootstrap $V_{\tilde{\omega}}(g_T)$ under current $\omega_k$). | Zero estimation bias w.r.t. $\mathcal{R}$. Espeholt et al. (2018, Theorem 1) proves tabular $\mathcal{R}$ is an $L_\infty$ contraction to $V^{\pi_{\bar{\rho}}}$; under our shared nonlinear HGT+Perceiver backbone and off-policy $d_{\bar{\mu}}$, stability is maintained empirically via $\tau_{\max} \le 1$, Pre-Norm residuals, and gradient clipping. |
| **Entropy $\hat{g}_{\text{entropy}}(\theta_k)$** | **Strictly unbiased** for $\nabla_\theta L_{\text{entropy}}(\theta_k)$ under $d_{\bar{\mu}}$ with unclipped $\rho_{t,<m}^{(w)}$ (verified to `< 1e-5` on exhaustive variable-depth trees both on- and off-policy). | Unclipped by default under $\tau_{\max} \le 1$, eliminating the `min(1, pi/mu)` clipping bias while maintaining tiny gradient variance ($c_{\text{ent}} \le 3\times 10^{-4}$). |
| **Actor $\hat{g}_{\text{actor}}(\theta_k)$** | **Strictly unbiased** for the off-policy excursion gradient $\nabla_\theta L_{\text{actor}}(\theta_k)$ under $d_{\bar{\mu}}$ when $\bar{\rho} = \bar{c} = \infty$ (with exact $V^{\pi_{\theta_k}}$); at $\tau_{\max} = 0$, $d_{\bar{\mu}} = d_{\pi_{\theta_k}}$ recovers the exact Sutton–McAllester policy gradient. | Trades exploding $\rho_t \gg 1$ variance for an explicit, bounded bias toward the clipped-importance policy $\pi_{\bar{\rho}}(a \mid g) \propto \min(\bar{\rho}\,\mu^{(w)}(a \mid g),\, \pi_{\theta_k}(a \mid g))$, with $\mathrm{TV}(\pi_{\bar{\rho}}, \pi_{\theta_k}) = O(\sqrt{M(a_t)}\,\tau_{\max}\,\eta)$ and state-occupancy shift $\|d_{\bar{\mu}} - d_{\pi_{\theta_k}}\|_1 = O(\tau_{\max}\eta/(1-\gamma))$. |

---

### 3.4 Multi-Trajectory Randomization & Anisotropic Minibatch Noise

Let $\hat{g}^{(n)} \triangleq \frac{1}{T}\sum_{t=0}^{T-1} \hat{g}_t^{(n)}$ denote the combined RL gradient averaged across the $T$-turn unroll of environment $n \in \{1, \dots, N\}$, where $\hat{g}_t^{(n)}$ combines actor, critic, and entropy terms. Writing the minibatch gradient as a perturbation of the population gradient conditioned on the training filtration $\mathcal{F}_k$:

$$\hat{g}(\Theta_k; \mathcal{M}_k) = \frac{1}{N}\sum_{n=1}^{N} \hat{g}^{(n)} = \nabla_\Theta \mathcal{L}_{\text{pop}}(\Theta_k) + b_{\text{clip}}(\Theta_k; \tau_{\max}) + \xi_k, \qquad \mathbb{E}[\xi_k \mid \mathcal{F}_k] = \mathbf{0}$$

where $b_{\text{clip}} = \mathbf{0}$ in the exact unbiased regimes above (§3.3). Two structural properties of the zero-mean stochastic noise $\xi_k$ govern optimization stability and tactical generalization:

1. **Why Multi-Trajectory Randomization Beats Single-Trajectory Pulls ($1/N$ Covariance Scaling):**
   A single rollout trajectory $(g_0, \dots, g_{T-1})$ is a strongly autocorrelated Markov chain tied to one board, lance matchup, opponent mode, and dice realization. Its gradient covariance contains $O(T^2)$ cross-turn correlation terms:
   $$\Sigma_{\text{traj}}(\Theta_k) \triangleq \mathrm{Cov}\!\left(\frac{1}{T}\sum_{t=0}^{T-1} \hat{g}_t^{(1)} \;\middle|\; \mathcal{F}_k\right) = \frac{1}{T^2}\sum_{t=0}^{T-1}\sum_{t'=0}^{T-1}\mathrm{Cov}\!\big(\hat{g}_t^{(1)}, \hat{g}_{t'}^{(1)} \mid \mathcal{F}_k\big)$$
   Because the $N$ parallel environments in $\mathcal{M}_k$ are conditionally independent given $\mathcal{F}_k$ (independently randomized across maps, lances, team sizes, PSI states, opponent profiles, and 2d6 streams) and accumulated across all $N$ trajectories before a single optimizer step (`--accum-chunks`), the minibatch noise covariance shrinks cleanly inversely with $N$:
   $$\Sigma(\Theta_k) \triangleq \mathrm{Cov}\!\big(\xi_k \mid \mathcal{F}_k\big) = \frac{1}{N}\,\Sigma_{\text{traj}}(\Theta_k)$$
   *(Effective independent sample count scales primarily with the number of randomized parallel trajectories $N$—further scaled cleanly to **$M_{\text{eff}} = C \cdot N \cdot T = 6{,}144$** via exact multi-chunk gradient accumulation `ImpalaEngine.learn_from_chunks` (`--chunks-per-update C`, unified $(M_{\text{eff}})$ global advantage stats, antithetic `--paired-mirror-train`, and `infer_microbatch_size = 64` `no_grad` rollout inference) while keeping peak backward VRAM strictly bounded by `envs_per_step = 4` and GPU thermals `< 60°C` via intra-update thermal guards!)*
2. **Anisotropic Minibatch Noise & Implicit Loss-Landscape Smoothing:**
   Crucially, $\Sigma(\Theta_k)$ is **strongly anisotropic and parameter-dependent** ($\Sigma(\Theta_k) \neq \sigma^2 I$). Near stationary basins, the empirical gradient noise covariance closely aligns with the **Fisher Information / Generalized Gauss–Newton curvature** of the objective—exhibiting large variance along high-curvature (sharp) directions and small variance along flat directions. Under stochastic-gradient diffusion dynamics (Zhu et al., 2019), anisotropic noise preferentially destabilizes **sharp, brittle local optima** (e.g., policies overfit to a single map geometry or one Princess behavioral quirk) while remaining stable inside **wide, flat basins** that generalize across unseen `4v4`/`5v5` boards and harder Princess settings.
   * *Preconditioning Caveat (`AdamW`):* Because `AdamW` rescales each coordinate by $D_k^{-1} = \mathrm{diag}(\sqrt{\hat{v}_k} + \varepsilon)^{-1}$, diagonal preconditioning partially homogenizes coordinate-wise noise variance relative to plain SGD; however, off-diagonal curvature coupling in $D_k^{-1}\Sigma(\Theta_k)D_k^{-1}$ and the finite effective noise scale $\eta / N$ still provide essential implicit landscape smoothing—making moderate randomized trajectory batches ($N = 32\text{–}64$, $NT \approx 1{,}024\text{–}2{,}048$ turns) paired with decoupled weight decay (`1e-4`) superior to both noisy single-trajectory pulls and overly large deterministic batches.

---

### 3.5 Unified Co-Training Objective with Annealed Supervised BC
When optional BC co-training is active ($\lambda_{\text{BC}}(k) > 10^{-5}$), the total stochastic objective combines the three RL terms with teacher-forced BC:

$$\mathcal{L}_{\text{total}}(\Theta_k) = \hat{L}_{\text{actor}}(\theta_k) + c_{\text{crit}}\,\hat{L}_{\text{critic}}(\omega_k) + c_{\text{ent}}\,\hat{L}_{\text{entropy}}(\theta_k) + \lambda_{\text{BC}}(k)\,\mathcal{L}_{\text{BC}}(\theta_k)$$

Once $\lambda_{\text{BC}}(k) \le 10^{-5}$, the expert forward pass is skipped completely.

### 3.6 Parameter-Space Compactness & Optimization Dynamics (`AdamW`)
All trainable parameters $\Theta_k \in \mathbb{R}^p$ are updated via decoupled **AdamW** (Loshchilov & Hutter, 2019) with $\beta_1 = 0.9$, $\beta_2 = 0.999$ ($\beta_1^2 < \beta_2$), and weight decay $\lambda_{\text{wd}} = 10^{-4}$ across all parameter groups:

$$\Theta_k = (1 - \eta_k \lambda_{\text{wd}})\,\Theta_{k-1} - \eta_k u_k, \qquad u_k = \frac{\hat{m}_k}{\sqrt{\hat{v}_k} + \varepsilon}$$

By Cauchy–Schwarz on the bias-corrected exponential moment recurrences ($m_k = (1-\beta_1)\sum_{j=1}^k \beta_1^{k-j} g_j$, $v_k = (1-\beta_2)\sum_{j=1}^k \beta_2^{k-j} g_j^2$), the adaptive step is uniformly coordinate-wise bounded independent of $\|\nabla_\Theta \mathcal{L}\|$:

$$\|u_k\|_\infty \le \frac{1-\beta_1}{1-\beta_1^k}\sqrt{\frac{1-\beta_2^k}{1-\beta_2}\cdot\frac{1-(\beta_1^2/\beta_2)^k}{1-\beta_1^2/\beta_2}} \le C_{\beta_1, \beta_2} := \frac{1-\beta_1}{\sqrt{(1-\beta_2)(1-\beta_1^2/\beta_2)}} \approx 7.27 \quad (\beta_1 = 0.9,\, \beta_2 = 0.999;\; = 1.0 \text{ at } k = 1).$$

For $0 < \eta_k \lambda_{\text{wd}} \le 1$, unrolling the recurrence yields a strict convex combination:

$$\|\Theta_k\|_\infty \le \alpha_k \|\Theta_0\|_\infty + (1 - \alpha_k)\frac{C_{\beta_1, \beta_2}}{\lambda_{\text{wd}}} \le R_\Theta := \max\!\left(\|\Theta_0\|_\infty,\; \frac{C_{\beta_1, \beta_2}}{\lambda_{\text{wd}}}\right) \qquad \forall k \ge 0, \quad \alpha_k := \prod_{s=1}^{k}(1 - \eta_s \lambda_{\text{wd}}).$$

Consequently, $\overline{\{\Theta_k\}_{k \ge 0}}$ remains inside a positively invariant **compact** $\ell_\infty$-hypercube $K_\Theta$ without an explicit hard projection operator $\Pi_{B_R}$—acting as a momentum-smoothed Frank–Wolfe dynamics over $\|\Theta\|_\infty \le 1/\lambda_{\text{wd}}$ (Xie & Li, 2024). Because $C_{\beta_1,\beta_2}$ is gradient-independent, this provides a clean **qualitative existence guarantee** justifying DCT interchange on $K_x \times K_\Theta$ (§3.2). Note that numerically $R_\Theta \approx 7.27 / 10^{-4} \approx 72{,}700$ is too loose to serve as a practical stability certificate; empirical training stability at $d=256$ (`15.41M` params) comes from Pre-Norm residuals, `MoveCandidateUnitCrossAttention.out_norm` + `fp32` pointer scoring, gradient clipping (`max_grad_norm = 0.5–1.0`), high-SNR `M_eff = 6,144` multi-chunk accumulation, Borkar MTSA Reverse-KL damping, and direct monitoring of global $\|w\|_2$.

---

## 4. Bootstrapping, Behavioural Cloning, Curriculums & League Training

### 4.1 Behavioural Cloning via Teacher Forcing (`train_bc.py`)
Prior to RL, the Actor undergoes pure Teacher-Forcing Behavioral Cloning over `rust-sim` heuristic bot trajectories (`1v1..4v4+`) generated by a **single coherent teacher policy** (`BotProfile::Princess` / `DEFAULT`) using Segmented Cross-Entropy Loss summed across the canonical hierarchy length $K_t = \varphi(a_t^*)$:

$$\mathcal{L}_{\text{BC}} = \hat{\mathbb{E}} \left[ -\sum_{k=0}^{K_t-1} \log \left( \frac{\exp\!\left(\frac{1}{\sqrt{d}}\, s_{t,k}^T W_{\text{pointer}} e_{a_{t,k}^*}\right)}{\sum_{\zeta \in \mathcal{C}(a_{t,k-1}^*)} \exp\!\left(\frac{1}{\sqrt{d}}\, s_{t,k}^T W_{\text{pointer}} e_\zeta\right)} \right) \right]$$

Simultaneously, the scalar `AttentionPooledCritic` is warm-started via MSE against discounted Monte Carlo returns $G_t$.

* **Why Single-Mode BC Followed by Varied-Opponent RL:** Supervised imitation over a mixture of mutually contradictory, unobserved teacher personalities (`BERSERK` vs. `CAUTIOUS_SNIPER`) forces the conditional policy to output their Bayes-optimal mixture, inflating irreducible cross-entropy and entering RL with overly diffuse action distributions. Cloning a single coherent `DEFAULT` teacher first yields a sharp, low-entropy tactical prior (`val_CE = 0.4157`, `val_Top1 = 83.9%`, `val_Top3 = 96.8%`); opponent diversity (`PrincessVaried`: `2/16 DEFAULT`, `4/16 HARD_TACTICAL`, `3/16 AGGRESSIVE_SWARM`, `2/16 RUTHLESS`, `3/16 CAUTIOUS_SNIPER`, `1/16 PIRATE`, `1/16 COHESIVE_LANCE`) is then introduced in Stage 1 and Stage 2 RL, where maximizing expected zero-sum return naturally induces one coherent best-response policy against all profiles.

### 4.2 Single-Pipeline Reproducibility, Curriculum & League Training (`train_rl.py`)
1. **Principled Single-Pipeline Discipline (No Ad-Hoc Checkpoint Ensembling):** Training must be a single, reproducible end-to-end pipeline (`Stage 0 Coherent BC` $\to$ `Stage 1 Long-Horizon Pure-IMPALA` $\to$ `Stage 2 PFSP Self-Play League`) that outputs **one** standalone deployment model. Rather than hiding representation or credit-assignment weaknesses behind post-hoc Product-of-Experts checkpoint averaging, performance gains come strictly from (a) complete $\sigma$-algebra & strict compactness, (b) symmetry-preserving geometric HGT ($C_6$ + $SE(2)$ + $R_{180}$), and (c) long-horizon (`unroll_len = 32`) Pure 1-Pass Macro-Level IMPALA V-Trace. *(Optional PoE distillation in `distill_policy.py` remains available strictly as a general tool for consolidating distinct league specialists if ever needed, not as part of the canonical training recipe.)*
2. **Rust-Only Trajectory Generation / MegaMek Validation Discipline:** All training trajectories (`1v1..5v5`) are generated exclusively inside `rust-sim/` at $>5{,}000$ steps/s. Live headless MegaMek is reserved strictly for Layer 2–4 parity verification and held-out harder-Princess validation gauntlets (`eval_princess_gauntlet.py`, testing `DEFAULT`, `DEFAULT_HARD`, `HARD_UTILITY` [`experimental=true` `UtilityPathRanker` + `SwarmContext`], `AGGRESSIVE_SWARM`, plus a Veteran `3/4` pilot anti-brittleness stress test).
3. **Stage 1 & 1B (Multi-Scale, Full-Corpus + Stitched + Procedural Map Diversity, Pure-IMPALA):** Trains across `2v2..5v5` (`--config python-rl/configs/stage1_pbrs.toml` $\to$ `stage1b_sparse.toml`, centralized stdlib-`tomllib` typed configs with explicit `M_eff = chunks_per_update × num_envs × unroll_len = 2 × 96 × 32 = 6,144`, `envs_per_step = 4`, $\gamma = 1.0, \lambda_{\text{trace}} = 0.95$) against `PrincessVaried` (sampling across all 6 tactical personalities) using smoothly annealed exact zero-sum PBRS (`kill_weight`, `bv_weight` $\to 0$) followed by pure-sparse `bv = kill = psi = 0`.
   * **Full Official + Procedural + Stitched Battlefield Corpus (`--map-pool full_plus_random --stitch-prob 0.5`):** Eliminates 10-map overfitting by combining all IntroTech-clean official MegaMek sheets (validated automatically via `rust_sim.inspect_clean_board`) with a live MegaMek procedural `.board` bank (`MapBankGenerator.java` invoking `BoardUtilities.generateRandom` across 6 terrain themes), yielding `500` training `16×17` sheets (`351` official + `149` procedural) + `165` training `32×17` sheets (`17` official + `148` procedural) while strictly holding out **`60` unseen official `16×17` + `12` unseen official `32×17` (`72` total `mixed_heldout`)** boards across all biomes for low-variance evaluation. Furthermore, Rust `Board::stitch_horizontal(west, east, rot_w, rot_e)` stitches pairs of `16×17` sheets on-the-fly with independent $R_{180}$ flips (`500 × 500 × 4 = 1.00M` unique `32×17` battlefields in RAM). Scale-aware sizing pairs `1v1–2v2` onto `16×17`, `3v3` 50/50 across `16×17` and `32×17`, and `4v4+` `65%` onto `32×17` (`max_rounds >= 45`) + `35%` onto `16×17`.
   * **Fair Combined-Arms Matchup Safeguards & Track B2.2 Physics-Derived 6-Archetype Asymmetric Task Distribution (`sample_balanced_lances` + `matchup.rs`):** Under `force_mix="combined_arms"`, standard episodes enforce `50%` exact-mirror and `50%` movement-archetype-matched forces within $\le 6\%$ adjusted BV2. To force maneuver warfare, high-TMM cavalry flanking, initiative-sink play, LOS-masked breaching, and priority threat deletion without hand-crafted rewards or schema changes, setting `asymmetric_prob > 0` (`0.50` in Track B2.2) mixes in **6 physics-derived asymmetric Combined-Arms archetypes** computed purely from `UnitTemplate` physical fields (weapon range profile, MP/Hover/Jump mobility, alpha-to-durability ratio, unit class, base BV) — all balanced within $\le 6\%$ TechManual p. 315 adjusted BV2 with exact antithetic `paired_mirror` side swaps: **(1) Sniper vs. Brawler**, **(2) Few Heavy vs. Swarm (`2v4`, `2v5`, `3v5`, `3v6`)**, **(3) Cavalry vs. Slow Anvil**, **(4) Pure BattleMechs vs. Armor + Infantry**, **(5) Glass-Cannon Ambushers vs. Durable Zombies**, and **(6) Compact Veteran/Ace (`2–3`) vs. Larger Green Force (`4–6`)**.
4. **Stage 2 (AlphaStar-Principled 3-Role Nash Self-Play League v2, `training/league.py`, `configs/stage2_league_v2*.toml`):** Optimizes pure sparse win/loss ($\beta_{\text{BV}} = \beta_{\text{kill}} = 0$, $\gamma = 1.0$, **`psi_prob = 0.0`** for pure start-to-finish Round-0 occupancy $d_{\bar{\mu}}$) across three concurrent persistent renewal-stream roles sharing one GPU learner (`2 Main : 1 MainExploiter : 1 LeagueExploiter`) with independent per-role `policy_version` lag isolation (`max_lag = 1`) and **5 distinct authentic MegaMek-calibrated Rust tactical archetype anchors** (`princess_varied`, `hard_tactical` [porting `BasicPathRanker.java` `movementMod` TMM mobility & `0.6 × maxRange` `crowdingTolerance`], `aggressive_swarm`, `ruthless_flanker`, `cautious_sniper` [porting unclamped `<= 21`-hex standoff, mid-board ridge-holding, `0.6 × maxRange` kiting, and `UtilityPathRanker.java` open-exposure/LOS-breaking fallback]):
   * **`Main`:** `15%` live mirror (preventing passive mirror camping), `25%` $f_{\text{hard}}$-PFSP over all 5 tactical archetype anchors, `15%` $f_{\text{hard}}$-PFSP focused specifically on graduated Exploiters & forgotten opponents ($\hat{p} < 0.50$), and `45%` $f_{\text{hard}}$-PFSP over all frozen snapshots, stabilized by Magnetic Mirror Descent (`kl_coef = 0.010`, `ref_ema_alpha = 0.08`, `entropy_coef: 0.0002 → 0.0001`).
   * **`MainExploiter` & `LeagueExploiter` (Pre-Self-Play Reset Prior + Dedicated Best-Response Exploration & Variance Control):** Rather than resetting to cold Stage 0 BC (~`1000` Elo, which spends ~40 of its 60 single-GPU updates re-learning basic survival) or to live `Main` (which inherits `Main`'s self-play blind spots), Track B2.2 resets Exploiters to our **pure pre-self-play Stage 1B prior** (`rl_d256_ca_b21_stage1b_latest.pt`, ~`1240` Elo, `0%` self-play contamination, `exploiter_pbrs_warmup_updates = 0`). To actively explore orthogonal best-response basins while keeping asynchronous `max_lag = 1` V-Trace importance ratios low-variance (`p10(ρ) >= 0.96`), Exploiters use dedicated best-response hyperparameters: hotter **`exploiter_lr = 1.8e-4`**, higher dedicated **`exploiter_entropy_coef = 0.0005`** (`2.5–5×` `Main`), and a whisper-light trust-region **`exploiter_kl_coef = 0.0005`** toward a fast-moving Polyak-EMA anchor (**`exploiter_ref_ema_alpha = 0.20`**, half-life ~3 updates). `MainExploiter` plays `15%` self-mirror (excluded from graduation `rolling_scores`) + `85%` against live `Main` / $f_{\text{var}}$-weighted `main_snap`s (graduating at `>= 55%` over `64` games); `LeagueExploiter` plays `15%` self-mirror + `85%` $f_{\text{hard}}$-PFSP across the full frozen pool + 5 anchors (graduating at `>= 60%`). On graduation, each Exploiter **atomically clears its online PFSP slate, flushes its prefetched `AsyncActorPool` chunk, clears `psi_pool`, and resets all $N$ envs back to Round 0**.
   * **Clone-Free High-Precision CRN Tournaments:** `evaluate_league_tournament` evaluates `96` anchor matches and `32` mirrored H2H/cross-play matches (`tournament_top_k = 5`), explicitly excluding same-update `main_snap` clones (`created_update == cum_main_upd`) from `Main`'s H2H roster while still cross-playing them against all frozen snapshots and non-primary anchors in `eval_payoff`, tightening Bradley–Terry 95% Fisher CIs to $\approx \pm 25\text{–}35$ Elo.
   * **Unbiased Renewal-Stream Persistence & Zero-Censoring Drain:** Each role runs unbroken across the full stage inside one persistent process (preventing short-wave process restarts from right-censoring longer winning episodes, where winning games require ~22%+ more policy macro-steps than fast losses). On Stage 1/2 completion, `drain_in_flight_episodes()` plays out remaining started in-flight matches with zero new resets so online `PayoffMatrix` tallies have strictly `0.0%` tail censoring, while `EpisodeOutcome.from_psi` structurally excludes any PSI-spawned episodes from `PayoffMatrix`, PFSP, and Exploiter graduation windows. Inside `_collect_two_player`, `max_guard = 48*T + 64` acts strictly as a loud hang detector (never silently slicing `min_t..T-1` out of the renewal stream).
5. **Weight-Norm Telemetry & Full Cosine Horizon:** We log global parameter L2 norm ($\|w\|_2$) alongside win rate and save both `_best` and `_latest` checkpoints across full cosine cycles with AdamW weight decay (`1e-4`), avoiding premature early stopping so late-stage generalization / representation sharpening can emerge cleanly.

#### 4.2.1 Per-Env Episode-Bound Opponent Mixtures & PFSP Mixture Occupancy ($d_{\bar{\mu}}$)
When rolling out $N$ parallel environments in two-player self-play, sampling a single shared opponent per unroll chunk creates two structural flaws: (i) **mid-episode opponent swapping** whenever a game spans multiple $T$-turn chunks (corrupting opponent attribution and making the environment non-Markovian mid-game), and (ii) **high across-update gradient variance** where one update step pushes `Main` strictly against one specialist opponent while the next pushes against another.

Instead, `ImpalaActorWorker` locks every parallel environment $i \in \{1, \dots, N\}$ to a dedicated **episode-bound opponent** $j_i \sim p_{\text{PFSP}}(\cdot \mid \text{role})$ sampled strictly upon `reset()` and episode completion (`is_done[i] == True`), grouping opponent turns by identity for fused batched inference over a thread-safe GPU LRU `SnapshotGPUCache` (`max_cached = 12`). Because each episode runs start-to-finish against a fixed opponent $j_i$, every AdamW update evaluates a clean $N$-sample Monte Carlo integral directly over the exact **PFSP mixture occupancy measure**:

$$d_{\bar{\mu}}^{\text{PFSP}}(g) \;\triangleq\; \sum_{j \in \mathcal{P}} p_{\text{PFSP}}(j)\, d_{\mu,\, \pi_j}(g), \qquad f_{\text{hard}}(p) = (1 - p)^2 + \varepsilon_{\min}, \qquad f_{\text{var}}(p) = 4p(1 - p) + \varepsilon_{\min}$$

preserving the exact Multi-Behavior Tower Identity (§3.2) across opponents, yielding zero mid-episode attribution drift, and turning opponent diversity into an exact within-minibatch regularizer rather than sequential oscillation.

#### 4.2.2 Dual-Layer `PayoffMatrix`, Anchored Bradley–Terry GLM & Fisher-Information 95% CIs
Sequential K-factor Elo updates ($\Delta R = K(s - \hat{p})$) suffer from two fatal artifacts under self-play: path-dependent random-walk drift (so Elo oscillates even when true strength is monotonic) and conflating noisy online training games with stationary frozen policies. We replace online K-factor Elo with a principled **Dual-Layer `PayoffMatrix`**:

1. **Online Control Layer (Exponentially Discounted Effective Counts for Active Learners):**
   Because live learners (`main`, `main_exploiter`, `league_exploiter`) are non-stationary while frozen snapshots and bot anchors are stationary, whenever a match involves a non-stationary learner $a$, we exponentially discount only that pair's effective tallies before adding the new outcome $s \in \{0, 0.5, 1\}$:
   $$W_{a,j}^{(t)} = \lambda\, W_{a,j}^{(t-1)} + \mathbf{1}[s=1], \qquad N_{a,j}^{(t)} = \lambda\, N_{a,j}^{(t-1)} + 1 \qquad (\lambda = 0.98 \implies t_{1/2} \approx 34\text{ games},\; N_{\text{eff}} \to 50)$$
   Stationary frozen-vs-frozen pairs keep $\lambda = 1.0$ (exact cumulative counts). Because online rollouts run `Main` stochastically ($\tau = 1.0$) against deterministic Rust anchors ($\tau_{\text{bot}} = 0.02$) over potentially shifting scale curricula, `payoff` serves strictly as the **PFSP opponent-weighting controller** rather than a greedy policy-strength gauge.
2. **Ground-Truth Diagnostic Layer (CRN Deterministic Tournament + Fixed-Effects Bradley–Terry GLM):**
   At each full tournament checkpoint (`--tournament-matches > 0`), `evaluate_league_tournament` runs clean **deterministic ($\tau = 0.0$), 50/50 mirrored round-robin matches using Common Random Numbers (CRN — fixed held-out benchmark seeds across updates)** of live `Main` against anchors, graduated Exploiters, and top-$K$ historical `main_snap`s—storing exact counts in a separate stationary matrix `eval_payoff` (caching each frozen snapshot's baseline vs. the primary anchor once so the comparison graph stays well-connected across generations, and never polluting `eval_payoff` with intermediate `--tournament-matches 0` checks).

   Given pairwise win counts $w_{ij}$ and totals $N_{ij} = w_{ij} + w_{ji}$, the **Bradley–Terry Maximum Likelihood Estimator** is algebraically identical to a **Binomial Generalized Linear Model (GLM)** with canonical logit link and per-entity fixed effects $\beta_i \in \mathbb{R}$ (with primary anchor fixed at $\beta_0 \equiv 0 \iff R_0 = 1200$):
   $$\mathbb{P}(i \text{ beats } j) = \sigma(\beta_i - \beta_j) = \frac{1}{1 + e^{-(\beta_i - \beta_j)}}, \qquad R_i = 1200 + \frac{400}{\ln 10}\,\beta_i$$
   We solve the globally strictly concave penalized log-likelihood (weak $\alpha_0 = 0.25$ symmetric tie-anchor prior guaranteeing finite MLE even on 100%-win edges) to machine precision via **Hunter's (2004) Minorization–Maximization (MM)** fixed-point iteration. Because the logit is the canonical link of the Binomial family, the **Observed and Expected Fisher Information matrices coincide identically** and form the weighted **Graph Laplacian** of the match network:
   $$I_{ii}(\hat{\boldsymbol{\beta}}) = \sum_{j \neq i} N_{ij}\,\hat{p}_{ij}(1 - \hat{p}_{ij}) + \alpha_{\text{prior}}, \qquad I_{ij}(\hat{\boldsymbol{\beta}}) = -N_{ij}\,\hat{p}_{ij}(1 - \hat{p}_{ij}) \;\; (i \neq j)$$
   Inverting the anchor-reduced $(K-1)\times(K-1)$ block $I_{-0}^{-1}$ gives exact order-invariant asymptotic standard errors and 95% confidence intervals for every entity's fixed-effect rating:
   $$\mathrm{SE}(\hat{R}_i) = \frac{400}{\ln 10}\sqrt{\big[I_{-0}^{-1}\big]_{ii}}, \qquad \mathrm{CI}_{95\%}(R_i) = \hat{R}_i \pm 1.96\,\mathrm{SE}(\hat{R}_i), \qquad \mathrm{SE}(\hat{R}_0) \equiv 0$$
3. **EWMA $\lambda$ Bias–Variance Compass:** To empirically validate and tune the online discount $\lambda$ without guessing, we track two complementary quantities at every tournament checkpoint:
   * **`pfsp_lag_mae` (Bias):** Mean absolute discrepancy $\frac{1}{|\mathcal{R}|}\sum_{j \in \mathcal{R}} \big|\hat{P}_{\text{online}}(\text{main}, j) - \hat{P}_{\text{det}}(\text{main}, j)\big|$. Persistently high lag (`> 0.12`) signals $\lambda$ is too large (stale online history lagging behind `Main`'s true improvement).
   * **`pfsp_weight_tv` (Variance / Turnover):** Total Variation shift $\frac{1}{2}\|p_{\text{PFSP}}^{(t)} - p_{\text{PFSP}}^{(t-1)}\|_1$ alongside online $\mathrm{SE}(\hat{R}_{\text{online}})$. High turnover/wide CIs signal $\lambda$ is too small (chasing finite-sample noise across opponents).
   * **Dense Cross-Play Empirical Nash Equilibrium & Stationary Pruning:** Rather than solving Regret Matching+ over a star graph where unplayed frozen-snapshot pairs default to phantom draws (`0.5`), `evaluate_league_tournament` runs cached **one-time stationary snapshot-vs.-snapshot CRN cross-play** (`--crossplay-matches 24`, 12 mirrored pairs permanently stored in `eval_payoff` so pairwise binomial SE stays $\le 10.2\%$ and Nash-support bootstrap variance stays tight) whenever a new frozen snapshot enters the tournament roster. Regret Matching+ then solves the genuinely dense antisymmetric payoff matrix to detect real non-transitive cycles, reports `DetNashExploitability` $\max_j(0.5 - P_{\text{det}}(\text{main}, j))$ and `crossplay_coverage`, and drives `_prune_snapshots()` directly from stationary `eval_payoff` Nash weights so essential counter-policies are preserved.

#### 4.2.3 Zero-Overhead Tactical Behavior Telemetry
Directly from existing batched observations and chosen paths (zero schema changes, zero extra GPU forward passes), `extract_tactical_telemetry` records conditioned tactical indicators on both online rollouts and deterministic tournaments:
* **`cover_rate` / `woods_rate`:** Fraction of movement decisions selecting a cover (`action_x[:, 15] > 0.5`) or woods (`action_x[:, 13] > 0.5`) `MOVE_HEX`, strictly conditioned on turns where at least one legal sibling `MOVE_HEX` offered cover/woods.
* **`focus_fire_rate`:** Fraction of `SELECT_PRIMARY_TARGET` decisions choosing either an enemy already targeted by a friendly weapon this round (`weapon__targeted__unit` edges) or the lowest remaining armor+internal enemy, strictly conditioned on $\ge 2$ legal targets.
* **`mean_tmm`, `hold_fire_rate`, `wpn_per_fire`:** Evasion (`MOVE_PATH` `action_x[:, 15] * 5.0`), voluntary Hold-Fire discipline, and firepower density per firing turn—auto-rendered into a standalone interactive HTML dashboard via `python-rl/render_league_dashboard.py`.

#### 4.2.4 Bitter-Lesson Dual-Diversity Exploiter Oracle & Empirical Gamescape Telemetry (Track B2.3)
To prevent Exploiters initialized in `Main`'s behavioral basin from collapsing onto duplicate local best responses without introducing hand-crafted tactical features or corrupting the zero-sum game, Track B2.3 equips Exploiters (`main_exploiter`, `league_exploiter`) with a **100% Bitter-Lesson, strictly Exploiter-only Dual-Diversity Oracle** (`training/behavioral_diversity.py`) while keeping **`Main` and `PayoffMatrix` $\mathbf{A}$ strictly 100% pure zero-sum BattleTech (`cc_w = 0.0`, zero intrinsic rewards on `Main`)**:

1. **Bonus 1 — Exact Trajectory Radon–Nikodym Cancellation via RL-Population Mixture Prefix-RN Squared Hellinger ($H^2 \in [0, 1]$):**
   Because exogenous map/roster distribution $P(g_0)$ and 2d6 transition physics $P(g_{t+1} \mid g_t, a_t)$ cancel identically in $\log \frac{\mathrm{d}\mathbb{P}_{\pi_i', \pi_{E_{-i}}}(\tau)}{\mathrm{d}\mathbb{P}_{\pi_E}(\tau)} = \sum_t \log \frac{\pi_i'(a_t \mid g_t)}{\pi_E(a_t \mid g_t)}$, comparing the Exploiter against a **generation-frozen RL-only population mixture** $\bar{q}_m(\zeta) = \sum_{j=1}^K w_j q_m^{(j)}(\zeta)$ ($\log \bar{q}_m = \operatorname{logsumexp}_j(\log w_j + \log q_m^{(j)})$, strictly excluding non-RL Rust bot anchors — `Main` [+ `0.30` prior `ME` in Gen-2+] for `MainExploiter`, and `Main` + latest `ME` + latest prior `LE` + top Nash `main_snap` weighted by $0.5\,w_{\text{Nash}}^{\text{RL}} + 0.5/K$ for `LeagueExploiter`, matching Liu et al. Eq. 2) on the **untouched 544-hex graph** isolates pure controllable RL policy orthogonality with zero dropped features. Using exact depth-normalized Prefix-RN **Squared Hellinger distance** avoids unbounded KL blow-ups and satisfies two-sided TV bounds $H^2 \le \mathrm{TV} \le \sqrt{2}H$:
   $$H^2(p_m, \bar{q}_m) = 1 - \sum_{\zeta} \exp\!\Big(\tfrac{1}{2}(\log p_\zeta + \log \bar{q}_\zeta)\Big) \in [0, 1], \qquad \overline{H^2}_b = \frac{1}{\max(M(a_b), 1)}\sum_{m=0}^{M(a_b)-1}\rho_{<m}\Big(H^2(p_m, \bar{q}_m) + (\log\pi(a_{<m}) - \mathrm{sg}[\log\pi(a_{<m})])\mathrm{sg}[H^2(p_m, \bar{q}_m)]\Big)$$
2. **Bonus 2 — Full-Graph $R_{180}$-Invariant Random-GNN $\Delta z_t$ + Once-Per-Generation Zero-Mean Centered RFF Cholesky GP Posterior Std ($r^{\text{RFF}} \in [0, 1]$):**
   A separate permanently-frozen 2-layer random heterogeneous GNN (`RandomHeteroGraphKernel`, ~25k orthogonal weights, `< 0.3 ms`/batch, immune to learned feature collapse) consumes **100% of the untouched `HeteroData` graph + chosen `action.x`** with exact $R_{180}$ symmetrization $\psi_{\text{rand}}^{\text{sym}}(g, a) = \frac{1}{2}(\tilde{\psi}(g, a) + \tilde{\psi}(R_{180}(g), a)) \in \mathbb{R}^{128}$ and algebraic Round-0 episode displacement $\Delta z_{i,t} = \psi_{\text{rand}}^{\text{sym}}(g_{i,t}, a_{i,t}) - \psi_{\text{rand}}^{\text{sym}}(g_{i,0}, a_{i,0})$. `Main` (and active/graduated Exploiters) passively stream $\Delta z_t$ into `16,384`-entry FIFO ring buffers (`MainOccupancyBuffer` for `MainExploiter`, `LeagueOccupancyBuffer` for `LeagueExploiter`). **Strictly once per Exploiter generation** (`< 5 ms` GPU Cholesky, zero SGD, zero mid-generation non-stationarity), we fit Bochner Random Fourier Features $\phi(\tilde{z}) = \sqrt{\frac{2}{512}}\cos(W\tilde{z} + b)$ to $C_{\mathcal{D}} = \frac{1}{|\mathcal{D}|}\Phi_{\mathcal{D}}^T \Phi_{\mathcal{D}} + \lambda I = L L^T$ ($\lambda = 0.05$) and score Exploiter rollouts via exact normalized GP posterior std, **zero-mean centered per chunk** ($\tilde{r}^{\text{RFF}}_t = r^{\text{RFF}}_t - \bar{r}^{\text{RFF}}_{\text{chunk}}$) so $\gamma = 1.0$ induces **zero survival / stalling bias** while preserving 100% of the relative novelty gradient:
   $$r^{\text{RFF}}(\Delta z_t) = \mathrm{clip}\!\left(\sqrt{\lambda}\,\big\|L^{-1}\phi(\tilde{z}_t)\big\|_2,\; 0,\; 1\right) \in [0, 1], \qquad \tilde{r}^{\text{RFF}}_t = r^{\text{RFF}}(\Delta z_t) - \operatorname{mean}_{\text{chunk}}\big(r^{\text{RFF}}\big)$$
   Both bonuses linearly anneal to `0.0` over `exploiter_div_anneal_frac = 0.65` of `max_exploiter_updates`, leaving the final `35%` to polish strictly on pure BattleTech win rate.
3. **Constructive Pareto Convex-Hull Enlargement Gate & Pruning (Dominance-Aware Liu et al. Eq. 6) + Unexploited-Member Nash Focus:**
   Rather than Theorem 2's affine lower bound Eq. (7) (which collapses to `0` once $M \ge N$), `PayoffMatrix.pareto_convex_hull_excess` solves the **exact** smooth simplex QP via FISTA with adaptive restart (`< 0.15 ms` on CPU):
   $$d_{\text{CH}}^+(\mathbf{a}, \mathbf{A}) = \min_{\boldsymbol{\beta} \in \Delta^M} \big\|\max(\mathbf{0},\; \mathbf{a} - \mathbf{A}^\top \boldsymbol{\beta})\big\|_2^2, \qquad \delta_{\text{CH}}^+ = \sqrt{\frac{d_{\text{CH}}^+}{N_{\text{obs}}}}$$
   By Farkas' Lemma, $\delta_{\text{CH}}^+ = 0$ iff an existing mixed strategy weakly dominates $\mathbf{a}$ on every opponent. At `max_updates`, Exploiters failing both competence (`rollWR < 48%`) and Pareto enlargement ($\delta_{\text{CH}}^+ < 0.025$) are cleanly rejected and reset rather than bloating the snapshot pool; `_prune_snapshots()` similarly drops interior dominated snapshots first while preserving extreme-point specialists; and `LeagueExploiter` dedicates `20%` of episodes to targeting high-Nash unexploited members (graduated Exploiters + anchors). Alongside this, every deterministic tournament logs **Gamescape Nuclear Norm** $\|\mathbf{A}\|_* = \sum_i \sigma_i(\mathbf{A})$ and **Effective Rank** $\exp(-\sum_i p_i \log p_i)$ of stationary `eval_payoff` directly to `league_history.jsonl` and the HTML dashboard.
4. **Tournament-Authentic Training Horizons (`max_rounds_2sheet`):** Training uses competitive Classic BattleTech round caps (`max_rounds = 20` on `16×17`, `max_rounds_2sheet = 26` on `32×17`), halving worst-case `32×17` V-Trace bootstrap hops from `7` to `3–4` while keeping all deterministic tournaments, `eval_asymmetric_suite.py`, and live MegaMek gauntlets strictly on standard `30 / 45` rules.

### 4.3 Future Milestones: Track B2 (3025 Polish), Track D (TRO 3050: Battle Armor & MASC/Superchargers), & Post-Self-Play Uncertainty
We sequence rule expansions strictly by era authenticity and $\sigma$-algebra cleanliness so every milestone maintains `atol = 1e-6` 4-layer parity:
* **Track B2 (Optional 3025 Total Warfare Polish):** Indirect LRM Fire + Spotting (`TW p. 111`), Charge / Ram / Death-From-Above, Anti-Mek Leg/Swarm Infantry attacks, Buildings / Fire / Smoke (`hex.x[11..12]`), and VTOLs.
* **Track D (TRO 3050 Era Expansion — Battle Armor, MASC / Superchargers, & 3050 Tech):**
  * **MASC & Superchargers (Zero Tree-Depth Increase):** Because BattleTech's MASC/Supercharger failure probability depends strictly on the discrete consecutive-turn usage counter $c_t \in \{0, 1, 2, \dots\}$ (target roll $3+/5+/7+/10+$ on 2d6 for MASC; $3+/5+/7+/9+$ for Supercharger; automatic failure on $c_t \ge 4$), the Markov state requires only `+4` bounded scalars in `unit.x`: `[has_masc, masc_fail_prob(c_t), has_supercharger, supercharger_fail_prob(c_t)]`. In `MOVE_PATH`, `NextStepsAdjacencyMap` emits standard-run and boosted-run candidate paths differentiated solely by `+2` flags `[uses_masc, uses_supercharger]` (zero extra ActionTree depth; `psr_risk` naturally reflects equipment failure/leg-seize hazard).
  * **Battle Armor (*Elemental*, IS *Standard*) & 3050 Tech:** Introduces trooper-level armored squads (`armor/IS[1..5]`, no excess spillover, multi-weapon simultaneous fire, OmniMech mechanized riding, core Anti-Mek Swarm/Leg) alongside Double Heat Sinks, XL Engines, CASE, and 3050 weapons (ER/Pulse Lasers, Gauss, Ultra/LB-X AC, Streak SRM).
* **Post-Self-Play Distributional RL & Epistemic Uncertainty:** We intentionally keep both aleatoric distributional modeling and epistemic uncertainty exploration **out** of the current Pure-IMPALA baseline so we first measure how far complete $\sigma$-algebra + geometric symmetry + Pure 1-Pass IMPALA reach through self-play alone. When we revisit uncertainty modeling in a dedicated follow-up milestone:
* **Principled Distributional RL — IMPALA + IQN (Aleatoric):** Wrapping **Implicit Quantile Networks (IQN)** (Dabney et al., 2018) inside IMPALA models BattleTech's heavy-tailed 2d6 return distribution without fixed-support histogram discretization artifacts. In the Stackelberg bilevel actor-critic formulation, the Actor still maximizes expected return $V_\omega(g_t) = \mathbb{E}_{\tau \sim U(0,1)}[Z_\omega(g_t; \tau)]$ (preserving the exact policy-gradient Stackelberg structure whenever the Actor remains risk-neutral), while **one key mathematical nuance** must be handled carefully: unlike the linear scalar Bellman operator, multi-step off-policy quantile recursion does not automatically satisfy an exact $L_\infty$/Wasserstein contraction under arbitrary $\bar{\rho} < \infty$ unless quantiles are properly coupled (e.g., quantile-coupled V-Trace / Retrace target transport) and proved empirically to outperform the scalar Critic.
* **Principled Epistemic Uncertainty (Epinet / Bootstrapped Randomized Prior):** If sparse-reward exploration bottlenecks emerge during Self-Play or Combined Arms, epistemic uncertainty should be modeled cleanly via an **Epinet** (Osband et al., 2023) or Bootstrapped Randomized Prior network conditioned on detached latent memory (`M_t.detach()`) with an independent reference prior—never via ad-hoc shared-backbone MLP head variance.
* **World-Model / Ground-Truth Search:** Optional evaluation of Sampled/Gumbel MCTS (Hubert et al., 2021; Danihelka et al., 2022) on `rust-sim/` or LeWorldModel (`SIGReg` regularizer, Maes et al., 2026) / SBEED primal-dual Bellman updates (Dai et al., 2018); core Stages 0–2 remain strictly model-free.

---

## 5. Software Architecture, Verification & Inference

### 5.1 Rust Simulation Engine, Verification Pyramid & MegaMek Bridge
* **Training Fast Path (`rust-sim/` $\leftrightarrow$ `python-rl/training/`):** Vectorized 3025 IntroTech matches (`1v1..4v4+`) run across 16 CPU threads via Rayon + PyO3, returning zero-copy contiguous NumPy/PyTorch tensors directly to the RTX 5090 learner.
* **4-Layer Verification Standard:** (1) Rust newtypes + **AWS Kani** SMT proofs (`cargo kani`) + `proptest` fuzzing; (2) Zero-mismatch differential oracle (`RLParityOracle.java`) across 348 `.mtf` Mechs, clean `16x17` boards, LOS, pathfinding, GATOR, physical; (3) `TapeMMRandom` golden-trace replay + 50k-trial Monte Carlo KS/$\chi^2$ checks; (4) `torch.allclose(..., atol=1e-6)` tensor & logit parity between live MegaMek Java (`RLTensorBuilder.java`) and `rust-sim/` (`test_schema_parity.py`).
* **Live MegaMek API Contract:** Streams static topology (`V_H`, `E_adj`) once per match and lightweight MessagePack step deltas conforming to [`schema/state_schema.json`](schema/state_schema.json) (`"1.0"`) with zero runtime dependency on `rust-sim/`.

### 5.2 Inference Time Considerations
With the lean `AttentionPooledCritic` (`0.53M`), $C_6$ shared-base `hexAdj` kernels, and factored `MoveCandidateUnitCrossAttention` (`0.554M`), a full `d=256, K=48` deployment checkpoint is only `15.41M` parameters (`12.34M` Encoder, `2.54M` Actor, `0.53M` Critic) and runs purely via a single forward pass of the Geometric HGT + Perceiver Encoder and Relational Latent-Memory Pointer Decoder at greedy `beam_width=1` (zero simulator rollbacks at runtime), delivering low-latency CPU/CUDA inference and `atol=1e-6` live tensor parity inside MegaMek games.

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
12. **Off-Policy Actor-Critic:** Degris, T., White, M., & Sutton, R. S. (2012). *Off-Policy Actor-Critic*. ICML 2012 (`arXiv:1205.4839`).
13. **DiCE (Exact Differentiable Monte-Carlo Estimator):** Foerster, J., Farquhar, G., Al-Shedivat, M., Rocktäschel, T., Xing, E. P., & Whiteson, S. (2018). *DiCE: The Infinitely Differentiable Monte-Carlo Estimator*. ICML 2018 (`arXiv:1802.05098`).
14. **Anisotropic Minibatch Noise & Flat Minima:** Zhu, Z., Wu, J., Yu, B., Wu, L., & Ma, J. (2019). *The Anisotropic Noise in Stochastic Gradient Descent: Its Behavior of Escaping from Sharp Minima and Regularization Effects*. ICML 2019 (`arXiv:1803.00195`).
15. **Policy Gradient Theorem:** Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (2000). *Policy Gradient Methods for Reinforcement Learning with Function Approximation*. NeurIPS 1999.
16. **Safe Off-Policy Multi-Step Trace Cutting (Retrace($\lambda$)):** Munos, R., Stepleton, T., Harutyunyan, A., & Bellemare, M. G. (2016). *Safe and Efficient Off-Policy Reinforcement Learning*. NeurIPS 2016 (`arXiv:1606.02647`).
17. **Occupancy Perturbation & Performance Difference Bounds:** Kakade, S., & Langford, J. (2002). *Approximately Optimal Approximate Reinforcement Learning*. ICML 2002; Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017). *Constrained Policy Optimization*. ICML 2017 (`arXiv:1705.10528`).
18. **Emphatic Off-Policy Policy Gradient (Excursion Semi-Gradient Analysis):** Imani, E., Graves, E., & White, M. (2018). *An Off-Policy Policy Gradient Theorem Using Emphatic Weightings*. NeurIPS 2018 (`arXiv:1811.09013`).
19. **Curse of Horizon (Off-Policy Density Ratios):** Liu, Q., Li, L., Tang, Z., & Zhou, D. (2018). *Breaking the Curse of Horizon: Infinite-Horizon Off-Policy Estimation*. NeurIPS 2018 (`arXiv:1810.12429`).
20. **Off-Policy Policy Gradient with State Distribution Correction (OPPOSD):** Liu, Y., Swaminathan, A., Agarwal, A., & Brunskill, E. (2019). *Off-Policy Policy Gradient with State Distribution Correction*. UAI 2019 (`arXiv:1904.08473`).
21. **Potential-Based Reward Shaping (Static & Dynamic):** Ng, A. Y., Harada, D., & Russell, S. (1999). *Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping*. ICML 1999; Devlin, S., & Kudenko, D. (2012). *Dynamic Potential-Based Reward Shaping*. AAMAS 2012.
22. **Bradley–Terry Model & MM Algorithm:** Bradley, R. A., & Terry, M. E. (1952). *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. Biometrika; Hunter, D. R. (2004). *MM Algorithms for Generalized Bradley–Terry Models*. Annals of Statistics, 32(1), 384–406.
