"""
Centralized Typed Hyperparameter Configuration for BattleTech Classic RL (`tomllib`, stdlib-only).

Provides a single readable, strictly validated source of truth for all model, environment,
V-Trace, batching (`M_eff = chunks_per_update * num_envs * unroll_length`), optimizer,
Behavioral Cloning, AlphaStar League v2, and GPU thermal guard hyperparameters.

Usage:
    python-rl/venv/bin/python3 python-rl/train_bc.py --config python-rl/configs/stage0_bc.toml
    python-rl/venv/bin/python3 python-rl/train_rl.py --config python-rl/configs/stage2_league_v2.toml
    # Any explicit CLI flag cleanly overrides the corresponding TOML value (e.g. `--device cpu`).
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
import tomllib
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

T = TypeVar("T")


@dataclass
class ModelConfig:
    hidden_dim: int = 256
    num_latent_queries: int = 48
    hgt_stages: str = "4,2"
    num_heads: int = 4
    num_val_queries: int = 4
    use_move_unit_cross_attn: bool = True


@dataclass
class EnvConfig:
    backend: str = "rust"
    preset: str = "combined_arms"
    map_size: str = "mixed"
    map_pool: str = "full_plus_random"
    unit_pool: str = "core32"
    stitch_prob: float = 0.5
    team_size: int = 4
    team_sizes: Optional[str] = "2,3,4,5"
    max_rounds: int = 30
    max_rounds_2sheet: Optional[int] = None
    use_deployment: bool = True
    force_mix: str = "combined_arms"
    skill_diversity: bool = True
    paired_mirror_train: bool = True
    bot_profile: str = "princess_varied"
    psi_prob: Optional[float] = None
    asymmetric_prob: float = 0.0
    freeform_bv_prob: float = 0.0
    center_control_weight: float = 0.0


@dataclass
class VTraceConfig:
    gamma: float = 1.0
    trace_lambda: float = 0.95
    clip_rho_threshold: float = 1.0
    clip_c_threshold: float = 1.0
    critic_coef: float = 1.0
    entropy_coef: float = 0.0002
    entropy_coef_final: Optional[float] = 0.0001
    exploiter_entropy_coef: Optional[float] = None
    kl_coef: float = 0.008
    exploiter_kl_coef: Optional[float] = 0.002
    ref_ema_alpha: float = 0.08
    exploiter_ref_ema_alpha: float = 0.15
    normalize_adv: bool = True
    rollout_temp: float = 1.0
    bv_weight: float = 0.0
    bv_weight_final: Optional[float] = 0.0
    kill_weight: float = 0.0
    kill_weight_final: Optional[float] = 0.0
    bv_init: float = 0.0
    bv_final: float = 0.0
    kill_init: float = 0.0
    kill_final: float = 0.0


@dataclass
class BatchConfig:
    unroll_len: int = 32
    num_envs: int = 96
    chunks_per_update: int = 2
    envs_per_step: int = 4
    batch_size: int = 128
    accum_chunks: bool = True
    grad_checkpoint: bool = False
    max_lag: int = 1
    num_actors: int = 1

    @property
    def m_eff(self) -> int:
        return int(self.chunks_per_update) * int(self.num_envs) * int(self.unroll_len)


@dataclass
class OptimConfig:
    lr: float = 1.0e-4
    exploiter_lr: Optional[float] = 1.2e-4
    critic_lr_mult: float = 2.5
    input_proj_lr_mult: float = 1.0
    max_grad_norm: float = 1.0
    weight_decay: float = 1.0e-4
    const_lr: bool = False
    resume_optimizer: bool = False
    critic_warmup_updates: int = 0


@dataclass
class BCConfig:
    source: str = "rust"
    samples: int = 60000
    epochs: int = 5
    bot_temp: float = 0.05
    critic_weight: float = 0.25
    winners_only: bool = False
    lam_bc_init: float = 0.0
    bc_samples: int = 0
    bc_warmup_updates: int = 0
    bc_decay_updates: int = 60


@dataclass
class LeagueConfig:
    stage: str = "league"
    stage1_updates: int = 100
    league_updates: int = 120
    league_mode: str = "nash"
    league_roles: Optional[str] = "main,main_exploiter,league_exploiter"
    role_weights: str = "main=2,main_exploiter=1,league_exploiter=1"
    mirror_prob: float = 0.15
    anchor_prob: float = 0.25
    nash_br_prob: float = 0.0
    pfsp_p_exp: float = 2.0
    pfsp_min_weight: float = 0.10
    bootstrap_anchor_eval_matches: int = 0
    exploiter_focus_prob: float = 0.15
    exploiter_mirror_prob: float = 0.15
    exploiter_pbrs_warmup_updates: int = 15
    exploiter_pbrs_bv: float = 0.08
    exploiter_pbrs_kill: float = 0.25
    use_archetype_anchors: bool = True
    include_legacy_anchor: bool = False
    snapshot_every: int = 12
    min_exploiter_updates: int = 24
    max_exploiter_updates: int = 60
    rolling_window: int = 64
    main_exploiter_threshold: float = 0.60
    league_exploiter_threshold: float = 0.65
    exploiter_div_h2_coef: float = 0.0
    exploiter_div_rff_coef: float = 0.0
    exploiter_div_anneal_frac: float = 0.65
    exploiter_meta_mode: str = "off"
    exploiter_meta_gamma: float = 0.85
    exploiter_meta_ucb_beta: float = 1.5
    plr_replay_prob: float = 0.0
    plr_capacity: int = 2048
    plr_staleness_coef: float = 0.25
    online_payoff_decay: float = 0.98
    eval_every: int = 20
    eval_matches: int = 96
    tournament_matches: int = 32
    crossplay_matches: int = 32
    tournament_top_k: int = 5
    eval_zero_shot_4v4: bool = False
    eval_5v5: bool = True


@dataclass
class PathsConfig:
    load: Optional[str] = None
    warm_start_from: Optional[str] = None
    exploiter_prior: Optional[str] = None
    checkpoint: Optional[str] = None
    league_dir: Optional[str] = None
    render_dashboard: Optional[str] = None
    log_dir: Optional[str] = None


@dataclass
class ThermalConfig:
    max_gpu_temp: int = 54
    device: str = "auto"
    seed: int = 42


@dataclass
class TrainingConfig:
    name: str = "default"
    description: str = ""
    model: ModelConfig = field(default_factory=ModelConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    vtrace: VTraceConfig = field(default_factory=VTraceConfig)
    batch: BatchConfig = field(default_factory=BatchConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    bc: BCConfig = field(default_factory=BCConfig)
    league: LeagueConfig = field(default_factory=LeagueConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)

    def to_flat_cli_dict(self, path_keys: Tuple[str, ...] = ("load", "warm_start_from", "exploiter_prior", "checkpoint", "league_dir", "render_dashboard", "log_dir")) -> Dict[str, Any]:
        """Flatten all sections into argparse destination keys for `parser.set_defaults`."""
        flat: Dict[str, Any] = {}
        for sec_name in ("model", "env", "vtrace", "batch", "optim", "bc", "league", "paths", "thermal"):
            sec = getattr(self, sec_name)
            for f in fields(sec):
                val = getattr(sec, f.name)
                if f.name in path_keys and isinstance(val, str) and val.strip():
                    val = Path(val)
                flat[f.name] = val
        return flat

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def summary_str(self) -> str:
        return (
            f"Config[{self.name}] M_eff={self.batch.m_eff} "
            f"({self.batch.chunks_per_update}x{self.batch.num_envs}x{self.batch.unroll_len}, "
            f"slice={self.batch.envs_per_step}) | "
            f"gamma={self.vtrace.gamma} lam={self.vtrace.trace_lambda} "
            f"clips=({self.vtrace.clip_rho_threshold},{self.vtrace.clip_c_threshold}) | "
            f"lr={self.optim.lr} crit_mult={self.optim.critic_lr_mult} kl={self.vtrace.kl_coef} | "
            f"maps={self.env.map_pool}/{self.env.map_size}(stitch={self.env.stitch_prob}) "
            f"units={self.env.unit_pool} | "
            f"rnds={self.env.max_rounds}/{self.env.max_rounds_2sheet or max(self.env.max_rounds, 45)} "
            f"asym={self.env.asymmetric_prob:.2f} ff={self.env.freeform_bv_prob:.2f} cc_w={self.env.center_control_weight:.2f} | "
            f"plr={self.league.plr_replay_prob:.2f}(cap={self.league.plr_capacity},stale={self.league.plr_staleness_coef:.2f}) gckpt={self.batch.grad_checkpoint} | "
            f"nash_br={self.league.nash_br_prob:.2f} pfsp=({self.league.pfsp_p_exp:.1f},{self.league.pfsp_min_weight:.2f}) boot={self.league.bootstrap_anchor_eval_matches} | "
            f"div=({self.league.exploiter_div_h2_coef:.3f},{self.league.exploiter_div_rff_coef:.4f}) "
            f"meta={self.league.exploiter_meta_mode}(g={self.league.exploiter_meta_gamma:.2f},b={self.league.exploiter_meta_ucb_beta:.1f}) | "
            f"max_gpu={self.thermal.max_gpu_temp}C"
        )


_SECTION_TYPES: Dict[str, Type[Any]] = {
    "model": ModelConfig,
    "env": EnvConfig,
    "vtrace": VTraceConfig,
    "batch": BatchConfig,
    "optim": OptimConfig,
    "bc": BCConfig,
    "league": LeagueConfig,
    "paths": PathsConfig,
    "thermal": ThermalConfig,
}


def _populate_dataclass(cls: Type[T], raw: Dict[str, Any], section_label: str) -> T:
    valid_names = {f.name for f in fields(cls)}
    unknown = sorted(set(raw.keys()) - valid_names)
    if unknown:
        raise ValueError(
            f"Unknown config key(s) in [{section_label}]: {unknown}. "
            f"Valid keys: {sorted(valid_names)}"
        )
    return cls(**raw)


def load_training_config(path: Path | str) -> TrainingConfig:
    """Strictly parse and validate a TOML training configuration file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Training config file not found: {p}")
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid TOML root in {p}")

    valid_top = {"name", "description"} | set(_SECTION_TYPES.keys())
    unknown_top = sorted(set(raw.keys()) - valid_top)
    if unknown_top:
        raise ValueError(
            f"Unknown top-level section(s) in {p}: {unknown_top}. "
            f"Valid sections: {sorted(valid_top)}"
        )

    kwargs: Dict[str, Any] = {
        "name": str(raw.get("name", p.stem)),
        "description": str(raw.get("description", "")),
    }
    for sec_name, sec_cls in _SECTION_TYPES.items():
        sec_raw = raw.get(sec_name)
        if sec_raw is None:
            kwargs[sec_name] = sec_cls()
        elif isinstance(sec_raw, dict):
            kwargs[sec_name] = _populate_dataclass(sec_cls, sec_raw, sec_name)
        else:
            raise ValueError(f"Section [{sec_name}] in {p} must be a TOML table")
    return TrainingConfig(**kwargs)


def apply_config_to_parser(
    parser: argparse.ArgumentParser,
    config_path: Optional[Path | str],
) -> Optional[TrainingConfig]:
    """
    Load `config_path` (if provided) and apply all matching fields onto `parser.set_defaults`
    so explicit CLI flags still cleanly override TOML defaults.
    """
    if not config_path:
        return None
    cfg = load_training_config(config_path)
    valid_dests = {a.dest for a in parser._actions}
    flat = cfg.to_flat_cli_dict()
    applicable = {k: v for k, v in flat.items() if k in valid_dests and v is not None}
    parser.set_defaults(**applicable)
    return cfg


def resolve_device(device_spec: str) -> torch.device:
    """Resolve `auto | cpu | cuda` cleanly without initializing CUDA when `cpu` is requested."""
    import torch

    spec = str(device_spec or "auto").lower().strip()
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda, but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
