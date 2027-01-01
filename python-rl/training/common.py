"""
Shared utilities for BattleTech RL training, checkpointing, annealing schedules,
weight-norm diagnostics, Rust-bot evaluation, and replay export.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

PYTHON_RL_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PYTHON_RL_DIR.parent
MM_DATA_DIR = REPO_ROOT.parent / "mm-data" / "data"
if str(PYTHON_RL_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_RL_DIR))

from models.agent import MegaMekAgent
from rust_env_adapter import collate_rust_obs_batch


GENERATED_MAPS_DIR = PYTHON_RL_DIR / "generated_maps"

_CORE_1SHEET_REL = [
    "AGoAC Maps/16x17 Grassland 3.board",
    "AGoAC Maps/16x17 Desert 2.board",
    "Deserts/16x17 Mines 1.board",
    "Deserts/16x17 Mines 2.board",
    "GrassLands/16x17 Grasslands Lakes.board",
]
_CORE_2SHEET_REL = [
    "Grasslands BattleMats/32x17 Grasslands A BattleMat.board",
    "Grasslands BattleMats/32x17 Desert BattleMat.board",
    "Grasslands BattleMats/32x17 Grasslands D BattleMat.board",
    "Grasslands BattleMats/32x17 Alpine BattleMat.board",
    "Grasslands BattleMats/32x17 Savannah BattleMat.board",
]
_CANONICAL_2SHEET_HELDOUT_REL = [
    "Grasslands BattleMats/32x17 Grasslands C BattleMat.board",
    "Savannah BattleMats/32x17 Box Canyon.board",
]


def discover_clean_board_corpus(
    include_generated: bool = False,
    generated_dir: Optional[Path] = None,
) -> Dict[str, List[str]]:
    """
    Scan official `../mm-data/data/boards` using Rust's exact `Board::from_file().is_clean_v1`
    validator (cached to `generated_maps/clean_corpus_cache.json` for <5ms startup) and return
    strictly disjoint train & held-out splits:
      - `train_16`:   351 clean official 16x17 boards (+ optional procedural 16x17 maps -> ~500)
      - `heldout_16`: 60 strictly reserved unseen official 16x17 boards (~15%, full-span stratified)
      - `train_32`:   17 clean official 32x17 boards (+ optional procedural 32x17 maps -> ~165)
      - `heldout_32`: 12 strictly reserved unseen official 32x17 boards (~41%, always starting with
                      `32x17 Grasslands C BattleMat.board` and `32x17 Box Canyon.board`)
    """
    import rust_sim  # type: ignore

    boards_root = MM_DATA_DIR / "boards"
    gen_root = GENERATED_MAPS_DIR if generated_dir is None else Path(generated_dir)
    cache_path = GENERATED_MAPS_DIR / "clean_corpus_cache.json"

    official_16: List[str] = []
    official_32: List[str] = []
    loaded_cache = False
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("boards_root") == str(boards_root.resolve())
                and isinstance(payload.get("official_16"), list)
                and isinstance(payload.get("official_32"), list)
                and len(payload["official_16"]) > 0
            ):
                official_16 = [str(p) for p in payload["official_16"] if Path(p).is_file()]
                official_32 = [str(p) for p in payload["official_32"] if Path(p).is_file()]
                loaded_cache = len(official_16) > 0
        except Exception:
            loaded_cache = False

    if not loaded_cache and boards_root.is_dir():
        for p in sorted(boards_root.rglob("*.board")):
            try:
                w, h, clean = rust_sim.inspect_clean_board(str(p))
            except Exception:
                continue
            if not clean:
                continue
            if (w, h) == (16, 17):
                official_16.append(str(p))
            elif (w, h) == (32, 17):
                official_32.append(str(p))
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "boards_root": str(boards_root.resolve()),
                        "official_16": official_16,
                        "official_32": official_32,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    core16_set = {str((boards_root / rel).resolve()) for rel in _CORE_1SHEET_REL}
    core32_set = {str((boards_root / rel).resolve()) for rel in _CORE_2SHEET_REL}
    canon_ho32_paths = [
        str((boards_root / rel).resolve())
        for rel in _CANONICAL_2SHEET_HELDOUT_REL
        if (boards_root / rel).is_file()
    ]
    canon_ho32_set = set(canon_ho32_paths)

    def _stratified_indices(n_total: int, k_pick: int) -> List[int]:
        if k_pick <= 0 or n_total <= 0:
            return []
        if k_pick >= n_total:
            return list(range(n_total))
        if k_pick == 1:
            return [0]
        return [int(round(i * (n_total - 1) / (k_pick - 1))) for i in range(k_pick)]

    # Deterministic 60-map unseen 16x17 held-out set (~15%, full-span stratified, disjoint from core10 & train_16)
    non_core_16 = [p for p in official_16 if str(Path(p).resolve()) not in core16_set]
    heldout_16: List[str] = []
    heldout_16_set: set[str] = set()
    for idx in _stratified_indices(len(non_core_16), 60):
        rp = str(Path(non_core_16[idx]).resolve())
        if rp not in heldout_16_set:
            heldout_16.append(non_core_16[idx])
            heldout_16_set.add(rp)
    train_16 = [p for p in official_16 if str(Path(p).resolve()) not in heldout_16_set]

    # Deterministic 12-map unseen 32x17 held-out set (~41%, always starts with Grasslands C & Box Canyon)
    heldout_32: List[str] = list(canon_ho32_paths)
    heldout_32_set: set[str] = set(canon_ho32_set)
    non_core_32 = [
        p
        for p in official_32
        if str(Path(p).resolve()) not in core32_set and str(Path(p).resolve()) not in heldout_32_set
    ]
    need_32 = max(0, 12 - len(heldout_32))
    for idx in _stratified_indices(len(non_core_32), need_32):
        rp = str(Path(non_core_32[idx]).resolve())
        if rp not in heldout_32_set:
            heldout_32.append(non_core_32[idx])
            heldout_32_set.add(rp)
    train_32 = [p for p in official_32 if str(Path(p).resolve()) not in heldout_32_set]

    if include_generated and gen_root.is_dir():
        for p in sorted(gen_root.rglob("*.board")):
            try:
                w, h, clean = rust_sim.inspect_clean_board(str(p))
            except Exception:
                continue
            if not clean:
                continue
            if (w, h) == (16, 17):
                train_16.append(str(p))
            elif (w, h) == (32, 17):
                train_32.append(str(p))

    return {
        "train_16": train_16,
        "heldout_16": heldout_16,
        "train_32": train_32,
        "heldout_32": heldout_32,
    }


_CORE32_COMBINED_ARMS_REL: Tuple[str, ...] = (
    # 12 Biped BattleMechs
    "meks/3039u/Hunchback HBK-4G.mtf",
    "meks/3039u/Centurion CN9-A.mtf",
    "meks/3039u/Wolverine WVR-6R.mtf",
    "meks/3039u/Shadow Hawk SHD-2H.mtf",
    "meks/3039u/Awesome AWS-8Q.mtf",
    "meks/3039u/Catapult CPLT-C1.mtf",
    "meks/3039u/Jenner JR7-D.mtf",
    "meks/3039u/Warhammer WHM-6R.mtf",
    "meks/3039u/Atlas AS7-D.mtf",
    "meks/3039u/Thunderbolt TDR-5S.mtf",
    "meks/3039u/Griffin GRF-1N.mtf",
    "meks/3039u/Panther PNT-9R.mtf",
    # 2 Quad BattleMechs
    "meks/3039u/Goliath GOL-1H.mtf",
    "meks/3039u/Scorpion SCP-1N.mtf",
    # 12 Ground Combat Vehicles (Tracked / Wheeled / Hover, Turreted & Turretless)
    "vehicles/3039u/Manticore Heavy Tank.blk",
    "vehicles/3039u/Demolisher Heavy Tank (Mk. II).blk",
    "vehicles/3039u/Bulldog Medium Tank.blk",
    "vehicles/3039u/Scorpion Light Tank.blk",
    "vehicles/3039u/Schrek PPC Carrier.blk",
    "vehicles/3039u/LRM Carrier.blk",
    "vehicles/3039u/SRM Carrier.blk",
    "vehicles/3039u/Hetzer Wheeled Assault Gun.blk",
    "vehicles/3039u/Vedette Medium Tank.blk",
    "vehicles/3039u/Striker Light Tank.blk",
    "vehicles/3039u/Pegasus Scout Hover Tank.blk",
    "vehicles/3039u/Saladin Assault Hover Tank.blk",
    # 6 Conventional Ranged Infantry Platoons (Foot / Motorized / Jump)
    "infantry/TW/IS Platoons/Foot Platoon (Rifle).blk",
    "infantry/TW/IS Platoons/Foot Platoon (Laser).blk",
    "infantry/TW/IS Platoons/Motorized Platoon (SRM).blk",
    "infantry/TW/IS Platoons/Motorized Platoon (MG).blk",
    "infantry/TW/IS Platoons/Jump Platoon (Laser).blk",
    "infantry/TW/IS Platoons/Jump Platoon (SRM).blk",
)

# 3 strictly non-core Infantry Platoons (1 per movement mode) held out so `full_3025_heldout`
# supports full 3-arm Combined-Arms & all 6 Asymmetric archetypes with 100% unseen units.
_HELDOUT_INFANTRY_REL: Tuple[str, ...] = (
    "infantry/TW/IS Platoons/Foot Platoon (Flamer).blk",
    "infantry/TW/IS Platoons/Motorized Platoon (LRM).blk",
    "infantry/TW/IS Platoons/Jump Platoon (Rifle).blk",
)


def discover_clean_unit_corpus() -> Dict[str, Any]:
    """
    Scan official IntroTech 3025/3039 unit files (`../mm-data/data/mekfiles/{meks/3039u,
    vehicles/3039u, infantry/TW/IS Platoons}`) through Rust's exact `inspect_clean_unit`
    validator (cached to `generated_maps/clean_unit_corpus_cache.json` for <5ms startup)
    and return strictly disjoint train & chassis-family held-out splits:
      - `train`:   ~271 clean armed units (contains all 32 `core32` units + their entire
                   chassis families so zero held-out variant shares a Mek/Vehicle chassis
                   with `core32` or `train`)
      - `heldout`: ~55 strictly unseen units (~15% of non-core Mek & Tracked/Wheeled/Hover
                   Vehicle chassis families stratified by class & BV, plus 3 unseen Infantry
                   platoons covering Foot/Motorized/Jump)
      - `all`:     all 326 clean armed IntroTech 3025/3039 units
      - `meta`:    per-path `{class_tag, chassis, bv, num_weapons}` metadata dict
    """
    import rust_sim  # type: ignore

    mekfiles_root = MM_DATA_DIR / "mekfiles"
    cache_path = GENERATED_MAPS_DIR / "clean_unit_corpus_cache.json"

    records: List[Dict[str, Any]] = []
    loaded_cache = False
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                payload.get("mekfiles_root") == str(mekfiles_root.resolve())
                and isinstance(payload.get("records"), list)
                and len(payload["records"]) > 0
            ):
                recs = [r for r in payload["records"] if Path(r["path"]).is_file()]
                if len(recs) == len(payload["records"]):
                    records = recs
                    loaded_cache = True
        except Exception:
            loaded_cache = False

    if not loaded_cache and mekfiles_root.is_dir():
        scan_dirs = [
            (mekfiles_root / "meks" / "3039u", "*.mtf"),
            (mekfiles_root / "vehicles" / "3039u", "*.blk"),
            (mekfiles_root / "infantry" / "TW" / "IS Platoons", "*.blk"),
        ]
        for root_dir, pattern in scan_dirs:
            if not root_dir.is_dir():
                continue
            for p in sorted(root_dir.glob(pattern)):
                try:
                    class_tag, chassis, bv, num_weapons, is_clean = rust_sim.inspect_clean_unit(str(p))
                except Exception:
                    continue
                if not is_clean:
                    continue
                records.append(
                    {
                        "path": str(p.resolve()),
                        "class_tag": str(class_tag),
                        "chassis": str(chassis),
                        "bv": int(bv),
                        "num_weapons": int(num_weapons),
                    }
                )
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "mekfiles_root": str(mekfiles_root.resolve()),
                        "records": records,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    core32_paths = {
        str((mekfiles_root / rel).resolve())
        for rel in _CORE32_COMBINED_ARMS_REL
        if (mekfiles_root / rel).is_file()
    }
    heldout_inf_paths = {
        str((mekfiles_root / rel).resolve())
        for rel in _HELDOUT_INFANTRY_REL
        if (mekfiles_root / rel).is_file()
    }

    # Identify Mek & Vehicle chassis families touched by core32 so they remain strictly in train
    core32_families: set[Tuple[str, str]] = set()
    for r in records:
        if r["path"] in core32_paths and r["class_tag"] != "infantry":
            fam_cat = "mek" if r["class_tag"] in ("biped_mek", "quad_mek") else r["class_tag"]
            core32_families.add((fam_cat, r["chassis"].strip().lower()))

    # Group non-core Mek & Vehicle records by (strat_bucket, chassis_lower)
    fam_groups: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "mek": {},
        "tracked_veh": {},
        "wheeled_veh": {},
        "hover_veh": {},
    }
    for r in records:
        ct = r["class_tag"]
        if ct == "infantry":
            continue
        fam_cat = "mek" if ct in ("biped_mek", "quad_mek") else ct
        if fam_cat not in fam_groups:
            continue
        ch_key = r["chassis"].strip().lower()
        if (fam_cat, ch_key) in core32_families:
            continue
        fam_groups[fam_cat].setdefault(ch_key, []).append(r)

    def _stratified_pick(items: List[Tuple[float, str]], frac: float = 0.17, min_pick: int = 1) -> set[str]:
        if not items:
            return set()
        items_sorted = sorted(items, key=lambda x: (x[0], x[1]))
        n_tot = len(items_sorted)
        k_pick = max(min_pick, int(round(n_tot * frac)))
        k_pick = min(k_pick, max(1, n_tot - 1)) if n_tot > 1 else 0
        if k_pick <= 0:
            return set()
        if k_pick == 1:
            idxs = [n_tot // 2]
        else:
            idxs = [int(round(i * (n_tot - 1) / (k_pick - 1))) for i in range(k_pick)]
        return {items_sorted[idx][1] for idx in idxs}

    heldout_families: set[Tuple[str, str]] = set()
    for fam_cat, fdict in fam_groups.items():
        fam_bvs = [
            (sum(x["bv"] for x in recs) / max(len(recs), 1), ch_key)
            for ch_key, recs in fdict.items()
        ]
        # ~18% of non-core chassis families (~15% of total corpus across Meks + all 3 Vehicle modes)
        picked = _stratified_pick(fam_bvs, frac=0.18, min_pick=2 if fam_cat == "mek" else 1)
        for ch_key in picked:
            heldout_families.add((fam_cat, ch_key))

    train_paths: List[str] = []
    heldout_paths: List[str] = []
    meta: Dict[str, Dict[str, Any]] = {}
    for r in records:
        p = r["path"]
        meta[p] = {
            "class_tag": r["class_tag"],
            "chassis": r["chassis"],
            "bv": r["bv"],
            "num_weapons": r["num_weapons"],
        }
        ct = r["class_tag"]
        if ct == "infantry":
            if p in heldout_inf_paths:
                heldout_paths.append(p)
            else:
                train_paths.append(p)
        else:
            fam_cat = "mek" if ct in ("biped_mek", "quad_mek") else ct
            ch_key = r["chassis"].strip().lower()
            if (fam_cat, ch_key) in heldout_families:
                heldout_paths.append(p)
            else:
                train_paths.append(p)

    return {
        "train": train_paths,
        "heldout": heldout_paths,
        "all": [r["path"] for r in records],
        "meta": meta,
    }


def default_training_assets(
    preset: str = "standard",
    map_size: str = "1sheet",
    map_pool: str = "core10",
    unit_pool: str = "core32",
) -> Tuple[List[str], List[str]]:
    """
    Return official IntroTech boards & TRO 3025/3039 units.
      - `map_size`: `1sheet`, `2sheet`, `1sheet_heldout`, `2sheet_heldout`, `mixed`, or `mixed_heldout`.
      - `map_pool`: `core10`, `full_corpus`, or `full_plus_random`.
      - `unit_pool`:
          * `core32` (default): canonical hand-picked preset roster (bit-exact legacy continuity).
          * `full_3025`: ~271 clean armed IntroTech 3025/3039 train units across ~100 chassis families.
          * `full_3025_heldout`: ~55 strictly unseen held-out chassis variants (0% Mek/Vehicle chassis
            overlap with `full_3025` or `core32`, plus 3 unseen Infantry platoons).
          * `full_3025_all`: all 326 clean armed IntroTech 3025/3039 units.
    """
    boards_root = MM_DATA_DIR / "boards"
    pool = str(map_pool or "core10").lower()
    ms = str(map_size or "1sheet").lower()

    if pool in ("full_corpus", "full_plus_random") or ms in ("1sheet_heldout", "mixed_heldout"):
        corpus = discover_clean_board_corpus(include_generated=(pool == "full_plus_random"))
        boards_1sheet = [Path(p) for p in corpus["train_16"]]
        boards_1sheet_heldout = [Path(p) for p in corpus["heldout_16"]]
        boards_2sheet = [Path(p) for p in corpus["train_32"]]
        boards_2sheet_heldout = [Path(p) for p in corpus["heldout_32"]]
    elif pool == "core10":
        boards_1sheet = [boards_root / rel for rel in _CORE_1SHEET_REL]
        boards_1sheet_heldout = []
        boards_2sheet = [boards_root / rel for rel in _CORE_2SHEET_REL]
        boards_2sheet_heldout = [boards_root / rel for rel in _CANONICAL_2SHEET_HELDOUT_REL]
    else:
        raise ValueError(
            f"Unknown map_pool='{map_pool}'; expected 'core10', 'full_corpus', or 'full_plus_random'"
        )

    if ms == "1sheet":
        boards = list(boards_1sheet)
    elif ms == "1sheet_heldout":
        boards = list(boards_1sheet_heldout)
    elif ms == "2sheet":
        boards = list(boards_2sheet)
    elif ms == "2sheet_heldout":
        boards = list(boards_2sheet_heldout)
    elif ms == "mixed":
        boards = list(boards_1sheet) + list(boards_2sheet)
    elif ms == "mixed_heldout":
        boards = list(boards_1sheet_heldout) + list(boards_2sheet_heldout)
    else:
        raise ValueError(
            f"Unknown map_size='{map_size}'; expected '1sheet', '1sheet_heldout', '2sheet', '2sheet_heldout', 'mixed', or 'mixed_heldout'"
        )
    upool = str(unit_pool or "core32").lower()
    if upool in ("full_3025", "full_3025_heldout", "full_3025_all"):
        ucorpus = discover_clean_unit_corpus()
        if upool == "full_3025":
            unit_list = ucorpus["train"]
        elif upool == "full_3025_heldout":
            unit_list = ucorpus["heldout"]
        else:
            unit_list = ucorpus["all"]
        return [str(p) for p in boards], list(unit_list)
    if upool != "core32":
        raise ValueError(
            f"Unknown unit_pool='{unit_pool}'; expected 'core32', 'full_3025', 'full_3025_heldout', or 'full_3025_all'"
        )

    base = MM_DATA_DIR / "mekfiles" / "meks" / "3039u"
    veh = MM_DATA_DIR / "mekfiles" / "vehicles" / "3039u"
    inf = MM_DATA_DIR / "mekfiles" / "infantry" / "TW" / "IS Platoons"
    if preset == "fast":
        units = [
            base / "Hunchback HBK-4G.mtf",
            base / "Centurion CN9-A.mtf",
            base / "Wolverine WVR-6R.mtf",
            base / "Shadow Hawk SHD-2H.mtf",
        ]
        if ms == "1sheet":
            boards = boards[:3]
    elif preset == "extended":
        units = [
            base / "Hunchback HBK-4G.mtf",
            base / "Centurion CN9-A.mtf",
            base / "Wolverine WVR-6R.mtf",
            base / "Shadow Hawk SHD-2H.mtf",
            base / "Awesome AWS-8Q.mtf",
            base / "Catapult CPLT-C1.mtf",
            base / "Jenner JR7-D.mtf",
            base / "Warhammer WHM-6R.mtf",
            base / "Atlas AS7-D.mtf",
            base / "Thunderbolt TDR-5S.mtf",
            base / "Griffin GRF-1N.mtf",
            base / "Panther PNT-9R.mtf",
        ]
    elif preset == "combined_arms":
        units = [
            # 12 Biped BattleMechs
            base / "Hunchback HBK-4G.mtf",
            base / "Centurion CN9-A.mtf",
            base / "Wolverine WVR-6R.mtf",
            base / "Shadow Hawk SHD-2H.mtf",
            base / "Awesome AWS-8Q.mtf",
            base / "Catapult CPLT-C1.mtf",
            base / "Jenner JR7-D.mtf",
            base / "Warhammer WHM-6R.mtf",
            base / "Atlas AS7-D.mtf",
            base / "Thunderbolt TDR-5S.mtf",
            base / "Griffin GRF-1N.mtf",
            base / "Panther PNT-9R.mtf",
            # 2 Quad BattleMechs
            base / "Goliath GOL-1H.mtf",
            base / "Scorpion SCP-1N.mtf",
            # 12 Ground Combat Vehicles (Tracked / Wheeled / Hover, Turreted & Turretless)
            veh / "Manticore Heavy Tank.blk",
            veh / "Demolisher Heavy Tank (Mk. II).blk",
            veh / "Bulldog Medium Tank.blk",
            veh / "Scorpion Light Tank.blk",
            veh / "Schrek PPC Carrier.blk",
            veh / "LRM Carrier.blk",
            veh / "SRM Carrier.blk",
            veh / "Hetzer Wheeled Assault Gun.blk",
            veh / "Vedette Medium Tank.blk",
            veh / "Striker Light Tank.blk",
            veh / "Pegasus Scout Hover Tank.blk",
            veh / "Saladin Assault Hover Tank.blk",
            # 6 Conventional Ranged Infantry Platoons (Foot / Motorized / Jump)
            inf / "Foot Platoon (Rifle).blk",
            inf / "Foot Platoon (Laser).blk",
            inf / "Motorized Platoon (SRM).blk",
            inf / "Motorized Platoon (MG).blk",
            inf / "Jump Platoon (Laser).blk",
            inf / "Jump Platoon (SRM).blk",
        ]
    else:
        units = [
            base / "Hunchback HBK-4G.mtf",
            base / "Centurion CN9-A.mtf",
            base / "Wolverine WVR-6R.mtf",
            base / "Shadow Hawk SHD-2H.mtf",
            base / "Awesome AWS-8Q.mtf",
            base / "Catapult CPLT-C1.mtf",
            base / "Jenner JR7-D.mtf",
            base / "Warhammer WHM-6R.mtf",
        ]
    return [str(p) for p in boards], [str(p) for p in units]


def parse_stages(s: str) -> Tuple[int, ...]:
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def parse_team_sizes(s: Optional[str]) -> Optional[List[int]]:
    if not s:
        return None
    vals = [int(x.strip()) for x in s.split(",") if x.strip()]
    return vals if vals else None


def compute_annealed_weight(
    step: int,
    initial: float,
    final: float = 0.0,
    warmup_steps: int = 0,
    decay_steps: int = 5000,
    schedule: str = "cosine",
) -> float:
    """Scalar annealing schedule (`cosine`, `linear`, or `exponential`) with warmup."""
    if step < warmup_steps:
        return float(initial)
    if decay_steps <= 0 or step >= warmup_steps + decay_steps:
        return float(final)
    progress = min(1.0, max(0.0, (step - warmup_steps) / float(decay_steps)))
    if schedule == "linear":
        return float(initial + (final - initial) * progress)
    if schedule == "exponential":
        if initial <= 0.0:
            return float(final)
        ratio = max(final, 1e-6) / initial
        val = initial * (ratio ** progress)
        return float(final if progress >= 1.0 else val)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(final + (initial - final) * cosine)


@torch.no_grad()
def compute_weight_norm(model: nn.Module) -> float:
    """Global L2 norm of all trainable parameters (monitors weight decay & grokking dynamics)."""
    sq_sum = 0.0
    for p in model.parameters():
        sq_sum += float(p.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum)


def query_gpu_thermals() -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """Query `(core_temp_c, mem_temp_c_or_None, power_w_or_None)` via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,temperature.memory,power.draw",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            text=True,
        ).strip()
        if not out:
            return None, None, None
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        core = int(float(parts[0])) if len(parts) >= 1 and parts[0] not in ("", "N/A", "[N/A]") else None
        mem = int(float(parts[1])) if len(parts) >= 2 and parts[1] not in ("", "N/A", "[N/A]") else None
        pwr = float(parts[2]) if len(parts) >= 3 and parts[2] not in ("", "N/A", "[N/A]") else None
        return core, mem, pwr
    except Exception:
        return None, None, None


def enforce_gpu_thermal_guard(
    max_core_temp_c: int = 54,
    resume_core_temp_c: Optional[int] = None,
    max_mem_temp_c: int = 58,
    verbose: bool = True,
) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """
    Active hardware-safety thermal governor keeping BOTH GPU core and GDDR7 memory strictly < 60°C.
    Because NVIDIA consumer Linux drivers hide GDDR7 memory junction (`N/A`), the default 54°C core
    ceiling leaves +6°C headroom for memory junction, pausing cleanly to cool to <= 49°C whenever hit.
    """
    if max_core_temp_c <= 0 or not torch.cuda.is_available():
        return None, None, None
    resume_c = (max_core_temp_c - 5) if resume_core_temp_c is None else int(resume_core_temp_c)
    core, mem, pwr = query_gpu_thermals()
    over_core = core is not None and core >= max_core_temp_c
    over_mem = mem is not None and mem >= max_mem_temp_c
    if not (over_core or over_mem):
        return core, mem, pwr

    torch.cuda.synchronize()
    if verbose:
        mem_s = f"{mem}°C" if mem is not None else "N/A"
        pwr_s = f"{pwr:.1f}W" if pwr is not None else "?"
        print(
            f"  [ThermalGuard] GPU core={core}°C mem={mem_s} ({pwr_s}) hit safety limit "
            f"({max_core_temp_c}°C core / {max_mem_temp_c}°C mem) — cooling to <= {resume_c}°C...",
            flush=True,
        )
    waited = 0
    while waited < 120:
        time.sleep(3.0)
        waited += 3
        core, mem, pwr = query_gpu_thermals()
        core_ok = core is None or core <= resume_c
        mem_ok = mem is None or mem <= (max_mem_temp_c - 4)
        if core_ok and mem_ok:
            break
    if verbose:
        print(f"  [ThermalGuard] Cooled to GPU core={core}°C after {waited}s — resuming.", flush=True)
    return core, mem, pwr


def save_checkpoint_atomic(
    path: Path,
    agent: MegaMekAgent,
    optimizer: Optional[torch.optim.Optimizer] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically write a canonical schema `1.0` MegaMekAgent checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw_ea = getattr(agent.encoder, "edge_attr_dims", None)
    ea_serialized = (
        {"__".join(et): int(dim) for et, dim in raw_ea.items()} if raw_ea is not None else None
    )
    payload = {
        "schema_version": agent.schema_version,
        "feature_dims": dict(agent.encoder.feature_dims),
        "edge_attr_dims": ea_serialized,
        "context_dim": agent.encoder.context_dim,
        "action_feature_dim": agent.action_feature_dim,
        "hidden_dim": agent.hidden_dim,
        "hgt_stages": agent.encoder.hgt_stages,
        "num_latent_queries": agent.encoder.num_latent_queries,
        "num_heads": getattr(agent.encoder, "num_heads", 4),
        "num_val_queries": agent.num_val_queries,
        "relation_degree_norm": bool(getattr(agent.encoder, "relation_degree_norm", True)),
        "use_move_unit_cross_attn": bool(getattr(agent.actor_pointer, "use_move_unit_cross_attn", False)),
        "model_state_dict": agent.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _deserialize_edge_attr_dims(raw: Any) -> Optional[Dict[Tuple[str, str, str], int]]:
    if not raw or not isinstance(raw, dict):
        return None
    out: Dict[Tuple[str, str, str], int] = {}
    for k, v in raw.items():
        if isinstance(k, tuple) and len(k) == 3:
            out[(str(k[0]), str(k[1]), str(k[2]))] = int(v)
        elif isinstance(k, str) and "__" in k:
            parts = k.split("__")
            if len(parts) == 3:
                out[(parts[0], parts[1], parts[2])] = int(v)
    return out or None


def load_checkpoint(path: Path, device: torch.device) -> Tuple[MegaMekAgent, Dict[str, Any]]:
    """Load a canonical schema `1.0` MegaMekAgent checkpoint cleanly."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    ea_dims = _deserialize_edge_attr_dims(ckpt.get("edge_attr_dims"))
    sd = ckpt.get("model_state_dict") or {}
    if ea_dims is None:
        # Auto-infer edge_attr_dims from saved HGT edge_att_proj weights (handles legacy 4/6-dim checkpoints)
        inferred: Dict[Tuple[str, str, str], int] = {}
        for k, t in sd.items():
            if ".edge_att_proj." in k and k.endswith(".weight") and t.ndim == 2:
                et_key = k.split(".edge_att_proj.", 1)[1].rsplit(".weight", 1)[0]
                parts = et_key.split("__")
                if len(parts) == 3:
                    inferred[(parts[0], parts[1], parts[2])] = int(t.shape[1])
        if inferred:
            ea_dims = inferred
    if "relation_degree_norm" in ckpt:
        rel_deg_norm = bool(ckpt["relation_degree_norm"])
    else:
        rel_deg_norm = any(".hex_adj_bias" in k for k in sd.keys())
    if "action_feature_dim" in ckpt:
        act_feat_dim = int(ckpt["action_feature_dim"])
    elif "actor_pointer.action_mlp.0.weight" in sd:
        h_dim = int(ckpt.get("hidden_dim", 128))
        act_feat_dim = int(sd["actor_pointer.action_mlp.0.weight"].shape[1]) - 3 * h_dim
    else:
        act_feat_dim = 18
    if "use_move_unit_cross_attn" in ckpt:
        use_mv_ca = bool(ckpt["use_move_unit_cross_attn"])
    else:
        use_mv_ca = any("move_unit_cross_attn." in k for k in sd.keys())
    agent = MegaMekAgent(
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
        action_feature_dim=act_feat_dim,
        num_latent_queries=int(ckpt.get("num_latent_queries", 32)),
        hgt_stages=tuple(ckpt.get("hgt_stages", (4, 2))),
        num_heads=int(ckpt.get("num_heads", 4)),
        num_val_queries=int(ckpt.get("num_val_queries", 4)),
        feature_dims=ckpt.get("feature_dims"),
        edge_attr_dims=ea_dims,
        context_dim=ckpt.get("context_dim"),
        schema_version=str(ckpt.get("schema_version", "1.0")),
        relation_degree_norm=rel_deg_norm,
        use_move_unit_cross_attn=use_mv_ca,
    ).to(device)
    agent.load_state_dict(ckpt["model_state_dict"])
    return agent, ckpt


def warm_start_expand_checkpoint(
    src_path: Path,
    device: torch.device,
    target_feature_dims: Optional[Dict[str, int]] = None,
    target_edge_attr_dims: Optional[Dict[Tuple[str, str, str], int]] = None,
    target_action_feature_dim: Optional[int] = None,
) -> Tuple[MegaMekAgent, Dict[str, Any]]:
    """
    Curriculum warm-start loader expanding only input projection dims (node projections
    `encoder.node_proj.*`, HGT edge-attribute projections `edge_att_proj` /
    `edge_msg_proj`, and/or `actor_pointer.action_mlp.0.weight` trailing action cols)
    while copying all remaining encoder/Perceiver/decoder/critic weights verbatim.
    New input `Linear` columns are strictly zero-initialized and new `LayerNorm`
    entries are identity-initialized (`weight=1, bias=0`) for exact identity policy transfer
    at step 0.
    """
    from models.encoder import DEFAULT_EDGE_ATTR_DIMS, DEFAULT_FEATURE_DIMS
    from state_parser import StateParser

    ckpt = torch.load(src_path, map_location=device, weights_only=False)
    dst_dims = dict(DEFAULT_FEATURE_DIMS if target_feature_dims is None else target_feature_dims)
    dst_ea_dims = dict(
        DEFAULT_EDGE_ATTR_DIMS if target_edge_attr_dims is None else target_edge_attr_dims
    )
    dst_act_dim = (
        int(StateParser.ACTION_FEAT_DIM)
        if target_action_feature_dim is None
        else int(target_action_feature_dim)
    )
    src_sd = ckpt["model_state_dict"]
    if "relation_degree_norm" in ckpt:
        rel_deg_norm = bool(ckpt["relation_degree_norm"])
    else:
        rel_deg_norm = any(".hex_adj_bias" in k for k in src_sd.keys())
    if "use_move_unit_cross_attn" in ckpt:
        use_mv_ca = bool(ckpt["use_move_unit_cross_attn"])
    else:
        use_mv_ca = any("move_unit_cross_attn." in k for k in src_sd.keys())
    agent = MegaMekAgent(
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        action_feature_dim=dst_act_dim,
        num_latent_queries=int(ckpt.get("num_latent_queries", 48)),
        hgt_stages=tuple(ckpt.get("hgt_stages", (4, 2))),
        num_heads=int(ckpt.get("num_heads", 4)),
        num_val_queries=int(ckpt.get("num_val_queries", 4)),
        feature_dims=dst_dims,
        edge_attr_dims=dst_ea_dims,
        context_dim=ckpt.get("context_dim"),
        schema_version=str(ckpt.get("schema_version", "1.0")),
        relation_degree_norm=rel_deg_norm,
        use_move_unit_cross_attn=use_mv_ca,
    ).to(device)

    dst_sd = agent.state_dict()
    expanded_keys: List[str] = []

    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            raise KeyError(f"Warm-start checkpoint missing expected key '{k}'")
        src_t = src_sd[k].to(device=dst_t.device, dtype=dst_t.dtype)
        if src_t.shape == dst_t.shape:
            dst_sd[k] = src_t
            continue
        is_node_proj = k.startswith("encoder.node_proj.")
        is_edge_proj = (
            k.startswith("encoder.hgt_stage_modules.")
            and (".edge_att_proj." in k or ".edge_msg_proj." in k)
            and k.endswith(".weight")
        )
        is_act_proj = (k == "actor_pointer.action_mlp.0.weight")
        if (is_node_proj or is_edge_proj or is_act_proj) and src_t.ndim == dst_t.ndim:
            if is_node_proj and src_t.ndim == 1 and dst_t.shape[0] > src_t.shape[0]:
                new_t = torch.ones_like(dst_t) if k.endswith(".weight") else torch.zeros_like(dst_t)
                new_t[: src_t.shape[0]] = src_t
                dst_sd[k] = new_t
                expanded_keys.append(f"{k}: {tuple(src_t.shape)} -> {tuple(dst_t.shape)}")
                continue
            if (
                src_t.ndim == 2
                and src_t.shape[0] == dst_t.shape[0]
                and dst_t.shape[1] > src_t.shape[1]
            ):
                new_t = torch.zeros_like(dst_t)
                new_t[:, : src_t.shape[1]] = src_t
                dst_sd[k] = new_t
                expanded_keys.append(f"{k}: {tuple(src_t.shape)} -> {tuple(dst_t.shape)}")
                continue
        raise RuntimeError(
            f"Incompatible shape on warm-start key '{k}': src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}"
        )

    agent.load_state_dict(dst_sd)
    print(
        f"Warm-start expanded {src_path.name} -> feature_dims={dst_dims}, "
        f"edge_attr_dims={{LOSThreat:{dst_ea_dims.get(('unit', 'LOSThreat', 'hex'))}}}, "
        f"action_dim={dst_act_dim} ({len(expanded_keys)} expanded tensors)",
        flush=True,
    )
    return agent, ckpt


@torch.no_grad()
def evaluate_vs_rust_bot(
    agent: MegaMekAgent,
    board_paths: Sequence[str],
    mech_paths: Sequence[str],
    num_matches: int = 32,
    team_size: int = 1,
    team_sizes: Optional[Sequence[int]] = None,
    device: torch.device = torch.device("cuda"),
    deterministic: bool = True,
    bot_temperature: float = 0.0,
    bot_profile: str = "princess",
    seed: int = 7777,
    max_rounds: int = 30,
    use_deployment: bool = False,
    force_mix: str = "uniform",
    skill_diversity: bool = False,
    paired_mirror: bool = True,
    stitch_prob: float = 0.0,
    asymmetric_prob: float = 0.0,
    freeform_bv_prob: float = 0.0,
) -> Dict[str, float]:
    """
    Evaluate `agent` against the native Rust tactical heuristic bot over `num_matches`
    full skirmishes (paired side-swapped CRN when `paired_mirror=True` for zero roster/skill skew).
    """
    import rust_sim  # type: ignore

    was_training = agent.training
    agent.eval()

    num_envs = min(num_matches, 64)
    vec = rust_sim.VecBattleTechEnv(
        num_envs,
        list(board_paths),
        list(mech_paths),
        team_size=team_size,
        seed=seed,
        max_rounds=max_rounds,
        team_sizes=list(team_sizes) if team_sizes else None,
        use_deployment=bool(use_deployment),
        force_mix=str(force_mix),
        skill_diversity=bool(skill_diversity),
        paired_mirror=bool(paired_mirror),
        stitch_prob=float(stitch_prob),
        asymmetric_prob=float(asymmetric_prob),
        freeform_bv_prob=float(freeform_bv_prob),
    )
    vec.set_bot_profile(bot_profile)
    vec.set_shaping_weights(0.0, 0.0)
    policy_sides = [i % 2 for i in range(num_envs)]
    obs_list = vec.reset_vs_bot(policy_sides, bot_temperature)

    wins = 0
    losses = 0
    draws = 0
    completed = 0
    total_steps = 0

    use_amp = device.type == "cuda"
    while completed < num_matches:
        wave_target = min(num_envs, num_matches - completed)
        wave_done = [i >= wave_target for i in range(num_envs)]
        while not all(wave_done):
            batch = collate_rust_obs_batch(obs_list, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                paths, _lps, _vp = agent.act_batch(batch, deterministic=deterministic)
            obs_list, _rews, dones, winners = vec.step_batch_vs_bot(
                paths, policy_sides, bot_temperature
            )
            total_steps += num_envs
            for i in range(wave_target):
                if not wave_done[i] and bool(dones[i]):
                    wave_done[i] = True
                    completed += 1
                    w = winners[i]
                    if w is None or int(w) not in (0, 1):
                        draws += 1
                    elif int(w) == policy_sides[i]:
                        wins += 1
                    else:
                        losses += 1
        if completed < num_matches:
            obs_list = vec.reset_vs_bot(policy_sides, bot_temperature)

    agent.train(was_training)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "matches": float(completed),
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "win_rate": wins / max(completed, 1),
        "score_rate": (wins + 0.5 * draws) / max(completed, 1),
        "eval_steps": float(total_steps),
    }


@torch.no_grad()
def export_policy_vs_bot_replay(
    agent: MegaMekAgent,
    board_path: str,
    team0_mtfs: Sequence[str],
    team1_mtfs: Sequence[str],
    out_html: Path,
    device: torch.device,
    seed: int = 2026,
    max_rounds: int = 20,
    use_deployment: bool = False,
) -> Dict[str, Any]:
    """Play one full recorded match (P0 = trained agent, P1 = Rust bot) & render HTML replay."""
    import rust_sim  # type: ignore

    val_dir = str(PYTHON_RL_DIR / "validations")
    if val_dir not in sys.path:
        sys.path.insert(0, val_dir)
    from render_game_state import generate_rust_replay_html

    was_training = agent.training
    agent.eval()
    env = rust_sim.BattleTechEnv(
        board_path,
        list(team0_mtfs),
        list(team1_mtfs),
        seed=seed,
        max_rounds=max_rounds,
        record_replay=True,
        use_deployment=bool(use_deployment),
    )
    obs = env.obs()
    done = False
    steps = 0
    while not done and steps < 400:
        if int(obs["active_player"]) == 0:
            batch = collate_rust_obs_batch([obs], device=device)
            paths, _, _ = agent.act_batch(batch, deterministic=True)
            path = paths[0]
        else:
            path = env.bot_action_path(0.0)
        obs, _rew, done, _info = env.step_action_path(path)
        steps += 1

    agent.train(was_training)
    replay_data = json.loads(env.export_replay_json())
    out_html.parent.mkdir(parents=True, exist_ok=True)
    generate_rust_replay_html(replay_data, out_html)
    return {
        "frames": len(replay_data["frames"]),
        "steps": steps,
        "winner": replay_data.get("winner"),
        "rounds": replay_data.get("rounds"),
        "html_path": str(out_html),
    }
