---
name: battletech-rl-training
description: Empirical BattleTech Classic RL training recipes, hyperparameter guardrails, architecture sizing, and live headless MegaMek Princess validation runbook for this repository. Use when launching Stage 0 BC, Stage 1/2 IMPALA V-Trace RL, PoE distillation, or MegaMek Princess gauntlets.
---

# BattleTech Classic RL Training & Validation Runbook

This workspace skill encodes the empirically verified engineering practices and ablation lessons for training and validating `MegaMekAgent` (`schema/state_schema.json`, v`1.0`) in this repository.

## 1. Core Architectural & Simulator Principles
- **Trajectory Generation vs. Validation Split:** Generate **all** training trajectories (`1v1..4v4+`) strictly inside `rust-sim/` (`VecBattleTechEnv`). Reserve live headless MegaMek strictly for Layer 2–4 parity verification (`test_schema_parity.py`) and held-out Princess validation gauntlets (`eval_princess_gauntlet.py`).
- **Lean Model Sizing (`AttentionPooledCritic`):**
  - Default production scale: `d=256, K=48, hgt_stages=(4,2), num_heads=4, num_val_queries=4` $= 15.78\text{M}$ parameters (`13.27M` Encoder, `1.98M` Actor, `0.53M` Critic).
  - Never revert to flattened `(K+1)*d` multi-head Critic ensembles (bloats `d=256` to `41.15M` with `62.9%` Critic waste).
- **Binary Firing ActionTree (`DECLARE_FIRE`):**
  - Firing Phase branches as `SELECT_UNIT → {END_OR_HOLD_FIRE, DECLARE_FIRE} → valid non-empty TORSO_TWISTs → SELECT_PRIMARY_TARGET → canonical weapon slots` (`action.x: 17`, `global_context: 12`).
  - `DECLARE_FIRE` is emitted iff $\ge 1$ twist has $\ge 1$ ready weapon with `to_hit <= 12`, preventing Hold-Fire probability splitting across twists even at `beam_width=1`.

## 2. Empirical Training Recipes & Guardrails

### Stage 0 — Behavioral Cloning (`python-rl/train_bc.py`)
- **Pure Teacher-Forcing CE + Scalar MC Critic MSE (Coherent Single-Mode Teacher):** Use balanced `1v1..4v4` trajectories from `rust-sim` with **`--bot-profile princess`** (the single coherent `DEFAULT` policy) during Stage 0 BC — NOT `princess_varied`, because imitating 6 mutually contradictory unobserved personalities (`BERSERK` vs. `CAUTIOUS_SNIPER`) inflates irreducible Bayes entropy. Then switch to **`--bot-profile princess_varied`** (`3/8 DEFAULT` + 5 specialist modes) for Stage 1/2 RL so RL learns one coherent counter-policy against all 6 opponents!
- **Avoid `--winners-only` on Large Scale Mixes:** Filtering only winning-side demos shrinks effective diversity and overfits early game trajectories; prefer multi-chunk fresh datasets (`50k–60k` samples/chunk, `batch_size=128` on RTX 5090 at `~650 g/s`, `lr=6e-4 -> 2e-4`).
- Example command:
  ```bash
  python-rl/venv/bin/python3 python-rl/train_bc.py \
    --preset extended --team-sizes 1,2,2,3,3,4,4 --bot-profile princess \
    --samples 55000 --num-envs 64 --epochs 3 --batch-size 128 --lr 6e-4 \
    --hidden-dim 256 --num-latent-queries 48 --hgt-stages 4,2 \
    --checkpoint python-rl/model_objects/bc_d256.pt
  ```

### Stage 1 — Stationary MDP RL (`python-rl/train_rl.py --stage stage1`)
- **Zero-TP Annealed Lanchester Rewards:** Never use artificial Tertiary Penalties (TP). Use strictly zero-sum Lanchester unit-destruction BV shaping (`--kill-weight 0.60`, `--bv-weight 0.10`) so removing crippled enemies from the board yields immediate focus-fire credit in 100+ turn multi-Mech matches.
- **Pure 1-Pass IMPALA vs. Sync Multi-Epoch Clipping:**
  - Async multi-worker IMPALA (`impala_master.py`) or single-pass `rust-sim` (`--vtrace-epochs 1`) MUST keep `--ppo-clip 0.0` (exact Espeholt contraction).
  - When reusing a synchronous `rust-sim` batch for `--vtrace-epochs 2..3` (higher sample efficiency per rollout), enable `--ppo-clip 0.15 --target-kl 0.025 --accum-chunks`.
- **Multi-Chunk Continuity & Grokking Hygiene:**
  - Keep every shell invocation `< 240s` (well under the 300s timeout rule).
  - Always pass **`--resume-optimizer`** when continuing across chunks so AdamW second moments carry smoothly without an Update-1 KL shock.
  - Monitor `||w||` (`weight_norm`), save both `_best` and `_latest` checkpoints, and let cosine cycles finish cleanly without premature early stopping.
- **Critical `d=256` LR & Entropy Guardrail:** Fine-tuning a `d=256` HGT+Perceiver out of BC requires conservative LR (`lr = 3.5e-5..5.0e-5`, NEVER `>= 1.5e-4` which destabilizes BC representations) and low entropy (`--entropy-coef 0.0001`, `--critic-coef 1.0`, `--gamma 0.996`, `--trace-lambda 0.94`, `--num-envs 96`, `--unroll-len 12`, `--envs-per-step 24`, `--batch-size 96`) so entropy sharpens cleanly below `H < 0.8`.
- Example command:
  ```bash
  python-rl/venv/bin/python3 python-rl/train_rl.py \
    --stage stage1 --preset extended --team-sizes 1,2,2,3,3,4,4 \
    --bot-profile princess_varied --num-envs 96 --unroll-len 12 \
    --stage1-updates 32 --batch-size 96 --envs-per-step 24 \
    --vtrace-epochs 3 --ppo-clip 0.15 --target-kl 0.025 --trace-lambda 0.94 \
    --gamma 0.996 --normalize-adv --lr 4.5e-5 --entropy-coef 0.0001 --critic-coef 1.0 \
    --bv-weight 0.20 --kill-weight 0.50 --psi-prob 0.25 \
    --eval-every 16 --eval-matches 64 \
    --load python-rl/model_objects/bc_d256.pt \
    --checkpoint python-rl/model_objects/rl_d256_s1.pt
  ```

### Stage 2 — Self-Play Elo League (`python-rl/train_rl.py --stage league`)
- **Anneal Both Shaping Terms to Pure Sparse Win/Loss:** Linearly anneal `--bv-init 0.10 --bv-final 0.0` AND `--kill-init 0.40 --kill-final 0.0` while sampling PFSP historical snapshots + `princess_varied` anchors (`--anchor-prob 0.50`).
- **No Unpaired GRPO / No 2-Sample ExIt:** Both underperformed Macro-Level V-Trace + Lanchester shaping due to extreme 100-turn variance and high-cost search overhead; do not reintroduce.

### Optional — PoE Online DAgger Soft-Target KL Distillation (`python-rl/distill_policy.py`)
- Only needed if consolidating multiple diverse checkpoints/specialists into one fast standalone model:
  ```bash
  python-rl/venv/bin/python3 python-rl/distill_policy.py \
    --teachers ckpt1.pt,ckpt2.pt,ckpt3.pt --student-init ckpt1.pt \
    --out python-rl/model_objects/distilled_d256.pt \
    --team-sizes 1,2,2,3,3,4,4 --rounds 12 --steps-per-round 48 --dagger-prob 0.35
  ```

## 3. Live Headless MegaMek Validation Hygiene (`eval_princess_gauntlet.py`)
1. **Always rebuild MegaMek dist after Java changes:** `./gradlew :megamek:compileJava :megamek:installDist`.
2. **Authentic Princess Settings (Already Enforced in `RLHeadlessRunner.java`):** `autoFlee=false`, `forcedWithdrawal=false`, `destinationEdge=NONE` on all 6 profiles (`DEFAULT`, `RUTHLESS`, `BERSERK`, `CAUTIOUS_SNIPER`, `COHESIVE_LANCE`, `PIRATE`).
3. **Mirrored Lance Pairs & Clean Official Boards:** Always evaluate even match counts with `--preset extended --vary-princess` (or targeted `--princess-profile DEFAULT`) on official `16x17` boards (`-board`) and report **95% Wilson CI**, per-profile WR (specifically calling out `DEFAULT`), surviving BV ratio, `beam=1` vs. `beam=3` Hold-Fire %, and `0` bridge errors.
4. **Prefer `--beam-width 1` Under Schema `1.0` (`DECLARE_FIRE`):** Because `DECLARE_FIRE` resolves `HOLD_FIRE` vs. firing cleanly at depth 2 with zero empty twists, greedy `beam=1` no longer collapses to Hold-Fire (`0.33%` vs. `36.8%` pre-`DECLARE_FIRE`), avoids beam search's unnormalized trajectory-length log-prob bias against deeper multi-weapon alpha strikes (`3.76×` vs. `2.77×` BV ratio on paired 12-match Wave 1), and runs ~20% faster (`p50=27.8 ms` CPU / `53 ms` CUDA).
5. **Zero Orphan JVMs:** After any gauntlet wave, confirm `pgrep -af megamek.MegaMek || true` returns empty.
6. **Command Template (`<= 240s` wave):**
   ```bash
   python-rl/venv/bin/python3 python-rl/eval_princess_gauntlet.py \
     --checkpoint python-rl/model_objects/rl_d256_league.pt \
     --preset extended --team-size 4 --matches 12 --workers 6 \
     --device cuda --beam-width 1 --vary-princess --max-rounds 30 --timeout 220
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
