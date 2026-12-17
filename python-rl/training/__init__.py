"""
Modular training package for the BattleTech Classic HGT + Perceiver + Pointer Actor-Critic.
"""

from training.bc import (
    BCSample,
    MegaMekBCDataset,
    generate_rust_bot_bc_dataset,
    run_bc_epoch,
    run_encoder_ablation,
    train_bc_from_megamek,
)
from training.common import (
    MM_DATA_DIR,
    PYTHON_RL_DIR,
    REPO_ROOT,
    compute_annealed_weight,
    compute_weight_norm,
    default_training_assets,
    evaluate_vs_rust_bot,
    export_policy_vs_bot_replay,
    load_checkpoint,
    parse_stages,
    parse_team_sizes,
    save_checkpoint_atomic,
)
from training.distill import distill_poe_student
from training.ensemble import (
    EnsembleMegaMekAgent,
    act_batch_poe,
    segmented_log_softmax,
)
from training.rl_loops import (
    EloLeague,
    LeagueMember,
    train_stage1_vs_bot,
    train_stage2_league,
)
from training.vtrace import compute_macro_vtrace

__all__ = [
    "BCSample",
    "EloLeague",
    "EnsembleMegaMekAgent",
    "LeagueMember",
    "MM_DATA_DIR",
    "MegaMekBCDataset",
    "PYTHON_RL_DIR",
    "REPO_ROOT",
    "act_batch_poe",
    "compute_annealed_weight",
    "compute_macro_vtrace",
    "compute_weight_norm",
    "default_training_assets",
    "distill_poe_student",
    "evaluate_vs_rust_bot",
    "export_policy_vs_bot_replay",
    "generate_rust_bot_bc_dataset",
    "load_checkpoint",
    "parse_stages",
    "parse_team_sizes",
    "run_bc_epoch",
    "run_encoder_ablation",
    "save_checkpoint_atomic",
    "segmented_log_softmax",
    "train_bc_from_megamek",
    "train_stage1_vs_bot",
    "train_stage2_league",
]
