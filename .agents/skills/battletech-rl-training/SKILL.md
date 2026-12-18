---
name: battletech-rl-training
description: Empirical BattleTech Classic RL training recipes, hyperparameter guardrails, architecture sizing, and live headless MegaMek Princess validation runbook for this repository. Use when launching Stage 0 BC, Stage 1/2 IMPALA V-Trace RL, PoE distillation, or MegaMek Princess gauntlets.
---

# BattleTech Classic RL Training & Validation Runbook

This workspace skill encodes the empirically verified engineering practices and ablation lessons for training and validating `MegaMekAgent` (`schema/state_schema.json`, v`1.0`) in this repository.

## 1. Core Architectural & Simulator Principles
- **Trajectory Generation vs. Validation Split:** Generate **all** training trajectories (`1v1..5v5`) strictly inside `rust-sim/` (`VecBattleTechEnv`, with exact **$R_{180}$ odd-q board-orientation augmentation**). Reserve live headless MegaMek strictly for Layer 2–4 parity verification (`test_schema_parity.py`) and held-out Princess validation gauntlets (`eval_princess_gauntlet.py`).
- **Lean Symmetry-Preserving Model Sizing (`C_6` + `SE(2)` Geometric HGT + `AttentionPooledCritic`):**
  - Default production scale: `d=256, K=48, hgt_stages=(4,2), num_heads=4, num_val_queries=4` $= 14.84\text{M}$ parameters (`12.33M` Encoder, `1.98M` Actor, `0.53M` Critic).
  - Complete $\sigma$-algebra schema (`1.0`): `hex:16` (centered `[-1,1]`), `unit:89` (abs armor/IS + `committed_round_heat` + `hexes_moved_norm` + `arm_fired_la/ra`), `weapon:21` (8-dim location one-hot), `global_context:12` (`min(turn,300)/300`), `action:18` (`MOVE_PATH` `ends_prone`), plus $SE(2)$-invariant `edge_attr` on `LOSTarget` (7) and `LOSThreat`/`threatenedByLOS` (4).
  - Never revert to flattened `(K+1)*d` multi-head Critic ensembles or ad-hoc multi-checkpoint PoE ensembling; one reproducible pipeline must output one standalone checkpoint.
- **Binary Firing ActionTree (`DECLARE_FIRE`):**
  - Firing Phase branches as `SELECT_UNIT → {END_OR_HOLD_FIRE, DECLARE_FIRE} → valid non-empty TORSO_TWISTs → SELECT_PRIMARY_TARGET → canonical weapon slots` (`action.x: 18`, `global_context: 12`).
  - `DECLARE_FIRE` is emitted iff $\ge 1$ twist has $\ge 1$ ready weapon with `to_hit <= 12`, preventing Hold-Fire probability splitting across twists even at `beam_width=1`.

## 2. Empirical Training Recipes & Guardrails

### Stage 0 — Behavioral Cloning (`python-rl/train_bc.py`)
- **Pure Teacher-Forcing CE + Scalar MC Critic MSE (Coherent Single-Mode Teacher):** Use balanced `1v1..5v5` trajectories from `rust-sim` with **`--bot-profile princess`** (the single coherent `DEFAULT` policy) during Stage 0 BC — NOT `princess_varied`, because imitating contradictory unobserved personalities inflates irreducible Bayes entropy. Then switch to **`--bot-profile princess_varied`** (`3/8 DEFAULT` + `2/8 HARD_TACTICAL` + `3/8` specialists) for Stage 1/2 RL.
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
- **Zero PPO Surrogates, Zero TP:** All PPO code (`ppo_clip`, `target_kl`, multi-epoch V-Trace) has been removed. Every unroll is consumed **exactly once** under exact Espeholt V-Trace (`rho_bar=1.0, c_bar=1.0`), with strictly zero-sum Lanchester unit-destruction BV shaping (`--kill-weight 0.50 -> 0.0`, `--bv-weight 0.15 -> 0.0`) smoothly annealed to pure sparse win/loss over the long-horizon run (`~1.1M` env steps).
- **Critical Pure-IMPALA Guardrail — Always Use `--accum-chunks` + Full-Unroll Global Advantage Normalization:**
  - Never step sequentially across disjoint chunks of the same unroll without `--accum-chunks`: taking multiple unclipped AdamW steps on stale rollouts both multiplies effective LR per rollout and triggers **Jensen's inequality attenuation** on concave `rho_bar = min(1, exp(sum Δ_m))` against deeper multi-weapon alpha strikes (`hold` doubled `3.6% → 7.6%`, `wpn/fire` fell `3.11 → 2.54`).
  - Always use **`--num-envs 48 --unroll-len 32 --envs-per-step 8 --batch-size 128 --accum-chunks`** (`1,536` fresh turns = `1` exact on-policy AdamW step with `rho=1.000 / p10=0.980`, global `T*N` `(adv_mean, adv_std)`, and RTX 5090 at a cool `45–50°C` / `~55 W`).
  - Keep every shell invocation `< 240s` (`48` updates fast chunks / `40` updates 64-match milestone chunks), always passing **`--resume-optimizer`** across chunks so AdamW moments carry smoothly.
  - Monitor `||w||` (`weight_norm`), save both `_best` and `_latest` checkpoints, and let cosine cycles finish cleanly without premature early stopping.
- **Exact `d=256` LR & Shaping Schedule (`~1.11M` Stage 1 env steps):** Start with `--critic-warmup-updates 5`, `--lr 5e-5 -> 1e-4` (hold `bv=0.15, kill=0.50` through `~435k` steps), smoothly anneal `bv: 0.15 -> 0.0` & `kill: 0.50 -> 0.0` with `lr: 8e-5 -> 4.5e-5` (`435k -> 840k`), then polish at pure sparse `bv=0.0, kill=0.0` with `lr: 3.5e-5 -> 1.2e-5` (`840k -> 1.11M`), `--entropy-coef 0.0001 --critic-coef 1.0 --gamma 0.996 --trace-lambda 0.95 --normalize-adv --psi-prob 0.25`.
- Example command:
  ```bash
  python-rl/venv/bin/python3 python-rl/train_rl.py \
    --stage stage1 --preset extended --team-size 4 --team-sizes 1,2,2,3,3,4,4,5,5 \
    --bot-profile princess_varied --num-envs 48 --unroll-len 32 \
    --stage1-updates 40 --batch-size 128 --envs-per-step 8 --accum-chunks \
    --trace-lambda 0.95 --gamma 0.996 --normalize-adv --lr 8.0e-5 --const-lr \
    --resume-optimizer --entropy-coef 0.0001 --critic-coef 1.0 \
    --bv-weight 0.15 --bv-weight-final 0.15 --kill-weight 0.50 --kill-weight-final 0.50 \
    --psi-prob 0.25 --eval-every 40 --eval-matches 64 --eval-zero-shot-4v4 --eval-5v5 \
    --load python-rl/model_objects/bc_d256_latest.pt \
    --checkpoint python-rl/model_objects/rl_d256.pt
  ```

### Stage 2 — Pure Sparse Self-Play Elo League (`python-rl/train_rl.py --stage league`)
- Optimize pure sparse win/loss (`--bv-init 0.0 --bv-final 0.0 --kill-init 0.0 --kill-final 0.0`) under Pure 1-Pass Macro-Level IMPALA (`--num-envs 48 --unroll-len 32 --envs-per-step 8 --batch-size 128 --accum-chunks`, `18` updates/chunk `< 240s`, `lr: 3.0e-5 -> 1.2e-5`) against PFSP historical snapshots + `princess_varied` anchors (`--anchor-prob 0.40 --snapshot-every 6`). Empirically adds `+12.6 pp` on `4v4-DEF` Rust Bot (`56.2% → 68.8–70.3%`, `MainElo=1283–1303`) and `+10.0 pp` on live MegaMek 4v4+5v5 `hard4` Princess (`75.0% → 85.0%`, `5v5 87.5%`, Veteran `3/4` `62.5%`).

## 3. Live Headless MegaMek Validation Hygiene (`eval_princess_gauntlet.py`)
1. **Always rebuild MegaMek dist after Java changes:** `./gradlew :megamek:compileJava :megamek:installDist`.
2. **Authentic & Harder Princess Settings (`RLHeadlessRunner.java` + `PrincessOfflineTrainer.java`):** `autoFlee=false`, `forcedWithdrawal=false`, `destinationEdge=NONE`. Supports `--princess-suite hard4` (`DEFAULT`, `DEFAULT_HARD`, `HARD_UTILITY` [`experimental=true` `UtilityPathRanker` + `SwarmContext`], `AGGRESSIVE_SWARM`) and `--princess-suite varied6`, plus `--princess-skill 3/4` for Veteran anti-brittleness stress testing.
3. **Mirrored Lance Pairs (`1v1..5v5`) & Clean Official Boards:** Always evaluate even match counts with `--preset extended` on official `16x17` boards (`-board`) and report **95% Wilson CI**, per-profile WR (specifically calling out `DEFAULT` and `HARD_UTILITY`), surviving BV ratio, greedy `beam=1` Hold-Fire %, and `0` bridge errors.
4. **Always Use `--beam-width 1` (Default) Under Schema `1.0` (`DECLARE_FIRE`):** Greedy `beam=1` avoids beam search's length bias against deeper multi-weapon alpha strikes and runs ~20% faster.
5. **Zero Orphan JVMs:** After any gauntlet wave, confirm `pgrep -af megamek.MegaMek || true` returns empty.
6. **Command Templates (`<= 240s` wave):**
   ```bash
   # Primary Gate: 4v4 / 5v5 Harder Princess (Equal 4/5 Skills)
   python-rl/venv/bin/python3 python-rl/eval_princess_gauntlet.py \
     --checkpoint python-rl/model_objects/rl_d256.pt \
     --preset extended --team-size 4 --matches 12 --workers 6 \
     --device cuda --beam-width 1 --princess-suite hard4 --max-rounds 30 --timeout 220

   # Secondary Anti-Brittleness Stress Test: Veteran 3/4 Princess
   python-rl/venv/bin/python3 python-rl/eval_princess_gauntlet.py \
     --checkpoint python-rl/model_objects/rl_d256.pt \
     --preset extended --team-size 4 --matches 8 --workers 4 \
     --device cuda --beam-width 1 --princess-profile DEFAULT_HARD --princess-skill 3/4 \
     --max-rounds 30 --timeout 220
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
