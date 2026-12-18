"""
Modular training package for the BattleTech Classic HGT + Perceiver + Pointer Actor-Critic.
"""

from training.backends import (
    HARD_PRINCESS_PROFILES,
    MEGAMEK_BIN,
    MEGAMEK_DIR,
    PRINCESS_PROFILES,
    BatchedEnvBackend,
    BatchStepResult,
    EpisodeOutcome,
    MatchSpec,
    MegaMekSocketBackend,
    RustSimBackend,
    allocate_port_pair,
    build_match_schedule,
    terminate_proc_group,
)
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
from training.impala_engine import (
    AsyncActorPool,
    ImpalaActorWorker,
    ImpalaEngine,
    ModelReplicaSync,
    OpponentAssignment,
    RolloutChunk,
)
from training.league import (
    EloLeague,
    LeagueMember,
    NashLeagueCoordinator,
    PayoffMatrix,
    solve_symmetric_nash,
)
from training.rl_loops import (
    train_stage1_vs_bot,
    train_stage2_league,
)
from training.vtrace import compute_macro_vtrace

__all__ = [
    "AsyncActorPool",
    "BCSample",
    "BatchStepResult",
    "BatchedEnvBackend",
    "EloLeague",
    "EnsembleMegaMekAgent",
    "EpisodeOutcome",
    "HARD_PRINCESS_PROFILES",
    "ImpalaActorWorker",
    "ImpalaEngine",
    "LeagueMember",
    "MEGAMEK_BIN",
    "MEGAMEK_DIR",
    "MM_DATA_DIR",
    "MatchSpec",
    "MegaMekBCDataset",
    "MegaMekSocketBackend",
    "ModelReplicaSync",
    "NashLeagueCoordinator",
    "OpponentAssignment",
    "PRINCESS_PROFILES",
    "PYTHON_RL_DIR",
    "PayoffMatrix",
    "REPO_ROOT",
    "RolloutChunk",
    "RustSimBackend",
    "act_batch_poe",
    "allocate_port_pair",
    "build_match_schedule",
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
    "solve_symmetric_nash",
    "terminate_proc_group",
    "train_bc_from_megamek",
    "train_stage1_vs_bot",
    "train_stage2_league",
]
