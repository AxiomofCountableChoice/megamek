# Bootstrapping Blueprint: Streamlined HIL, In-Memory PSI & Rust Heuristic Warm-Start (v2)

## Context & Objectives
To eliminate the cold-start sample inefficiency of pure RL in Classic BattleTech without plateauing at heuristic play—and without spending days collecting slow JVM trajectories from MegaMek—the v2 pipeline uses **Streamlined Hybrid Imitation Learning (HIL)** executed directly inside `rust-sim/`:

1. **Fast Rust Heuristic BC Warm-Start (Stage 0):** Generates tens of thousands of schema-exact IntroTech trajectories in minutes using `rust-sim/src/bot.rs` (a fast Princess-inspired IntroTech heuristic bot) to pre-train the v2 Residual HGT + 3-Slot Pointer Actor and $E=8$ Bootstrapped Critic Ensemble over the Canonical Weapon-Ordered Action Tree.
2. **In-Memory Perturbed State Initialization (`PSI`):** Instead of serializing and reloading MegaMek `.sav.gz` files from disk, `rust-sim` maintains an in-memory ring buffer of mid-game `GameState` snapshots (Rounds 4–12) cloned in microseconds via `GameState::clone()`, spawning a configurable fraction (`p_psi = 0.25`) of training episodes directly into high-heat close-range combat, armor breaches, and physical attacks.
3. **Annealed Supervised BC Anchor $\to$ Pure Model-Free RL Handover:** Co-trains Stage-1 Macro-Level FIFO V-Trace alongside an annealed $\lambda_{\text{BC}}(t)\mathcal{L}_{\text{BC}}$ anchor while the Critic Ensemble calibrates, decays $\lambda_{\text{BC}} \to 0$ cleanly (skipping the expert pass entirely once $\lambda_{\text{BC}} \le 10^{-5}$), and transitions to Stage-2 **Model-Free Elo Self-Play League** with pure win/loss rewards.

---

## 1. Why the GAIL Style Discriminator Remains Retired
As established in the v1 audit, adversarial GAIL style rewards $D_\psi$ are permanently excluded in favor of **Annealed $\mathcal{L}_{\text{BC}}$ + PSI** for three reasons:
1. **Zero representation-learning gradient:** Detached inputs (`stop_gradient`) prevent $D_\psi$ from shaping the HGT Encoder or Actor.
2. **State-occupancy leakage:** Conditioning on $z_{\text{global}}$ lets a discriminator distinguish agent vs. expert from accumulated board state rather than action quality.
3. **Asymptotic ceiling:** Penalizing deviations from heuristic play directly fights superhuman discovery once RL surpasses the heuristic bot.

---

## 2. In-Memory Perturbed State Initialization (PSI) in `rust-sim`
* **Snapshot Harvesting:** During both Stage-0 bot-vs-bot matches and live Stage-1/Stage-2 training rollouts, `VecBattleTechEnv` snapshots `GameState::clone()` at the end of Rounds 4, 8, and 12 into a bounded in-memory PSI pool (retaining each match's true starting `initial_bv1` and `initial_bv2` so $\Delta\text{BV}$ normalization remains invariant).
* **Zero-Overhead Reset:** With probability `p_psi` (default `0.25`), an environment reset clones a random snapshot from the PSI pool in microseconds (zero disk I/O, zero JVM startup, zero player-name remapping bugs).
* **Curriculum Compatibility:** PSI pools are stratified by match size (`1v1`, `2v2`, `4v4`), matching the active curriculum stage.

---

## 3. Canonical Teacher-Forcing $\mathcal{L}_{\text{BC}}$ & Configurable Annealing

Because the v2 Weapon-Phase Action Tree is a **strict 1-to-1 bijection** (Primary Target first $\to$ fixed canonical weapon slot order `{SKIP, PRIMARY, SEC_j}` with the `last_primary_capable_slot` guard), every expert firing declaration maps to a single unambiguous teacher-forcing target sequence $y^* = (a_0^*, \dots, a_{K-1}^*)$—eliminating the $M!$ label noise that previously split BC gradients across arbitrary weapon orderings.

### 3.1 Unified Stage-1 Objective
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{RL, V-Trace}} + \lambda_{\text{BC}}(t)\,\mathcal{L}_{\text{BC}}, \qquad \mathcal{L}_{\text{BC}} = -\frac{1}{|\mathcal{B}_{\text{exp}}|}\sum_{(g, y^*) \in \mathcal{B}_{\text{exp}}} \sum_{m=0}^{|y^*|-1} \log \pi_\theta(a_m^* \mid g, a_{<m}^*)$$

### 3.2 Configurable Annealing Schedule (`compute_annealed_weight`)
Used uniformly for $\lambda_{\text{BC}}(t)$, $\lambda_{\text{epistemic}}(t)$, and the Stage-1 $\to$ Stage-2 reward shaping weights $\beta_{\text{BV}}(t)$ and $\beta_{\text{TP}}(t)$:
* **Warmup (`step < warmup_steps`):** Hold constant at `initial` while the 8 Critic heads calibrate.
* **Decay (`warmup_steps <= step < warmup_steps + decay_steps`):** Smoothly decay to `final` via `"cosine"` (default), `"linear"`, or `"exponential"`.
* **Compute Short-Circuit:** Once $\lambda_{\text{BC}}(t) \le 10^{-5}$, the learner skips `expert_buffer` evaluation completely, dedicating 100% of RTX 5090 compute to pure off-policy V-Trace updates.

---

## 4. Real MegaMek Princess as Held-Out Benchmark (Not Training Bottleneck)
* **Why train against `rust-sim/src/bot.rs` first?** Running MegaMek Princess for every training episode caps throughput at ~5–15 env steps/sec. Training Stage 0/1 against the Rust heuristic bot runs at **5,000–30,000+ env steps/sec** on the same CPU, allowing rapid iteration and clean stationary-MDP diagnostics.
* **Real MegaMek Princess Validation:** Once the agent decisively beats the Rust heuristic bot (>65–80% win rate across IntroTech `1v1`/`2v2`/`4v4`) and passes Stage-2 Elo Self-Play League training, we evaluate checkpoints periodically in live headless MegaMek against real **MegaMek Princess** (`eval_princess_gauntlet.py`)—verifying genuine cross-engine transfer without ever overfitting to Princess's quirks during training.
