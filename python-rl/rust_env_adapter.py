"""
Zero-copy / fast batch collation adapter bridging `rust_sim` NumPy observations
directly into PyTorch Geometric `HeteroData` batches conforming to `schema/state_schema.json`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch_geometric.data import HeteroData

from models.encoder import DEFAULT_EDGE_ATTR_DIMS, DEFAULT_METADATA

# Precomputed mapping from Rust's `src__rel__dst` edge keys to PyG 3-tuples
EDGE_KEY_TO_TUPLE = {f"{s}__{r}__{d}": (s, r, d) for (s, r, d) in DEFAULT_METADATA[1]}
EDGE_TUPLES = list(DEFAULT_METADATA[1])
EDGE_KEYS = [f"{s}__{r}__{d}" for (s, r, d) in EDGE_TUPLES]
EDGE_ATTR_KEYS = {f"{s}__{r}__{d}": ((s, r, d), dim) for (s, r, d), dim in DEFAULT_EDGE_ATTR_DIMS.items()}


def obs_to_heterodata(
    obs: Dict[str, Any],
    y_sequence: Optional[Sequence[int]] = None,
    device: Optional[torch.device | str] = None,
) -> HeteroData:
    """Convert a single `rust_sim` observation dict into a PyG `HeteroData` graph."""
    data = HeteroData()
    data["hex"].x = torch.from_numpy(np.ascontiguousarray(obs["hex_x"], dtype=np.float32))
    data["unit"].x = torch.from_numpy(np.ascontiguousarray(obs["unit_x"], dtype=np.float32))
    data["weapon"].x = torch.from_numpy(np.ascontiguousarray(obs["weapon_x"], dtype=np.float32))
    data.global_context = torch.from_numpy(
        np.ascontiguousarray(obs["global_context"], dtype=np.float32)
    ).unsqueeze(0)

    edges = obs["edges"]
    edge_attrs = obs.get("edge_attr") or {}
    for key, etuple in zip(EDGE_KEYS, EDGE_TUPLES):
        arr = edges.get(key)
        if arr is not None and arr.size > 0:
            data[etuple].edge_index = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int64))
        else:
            data[etuple].edge_index = torch.empty((2, 0), dtype=torch.long)
        if key in EDGE_ATTR_KEYS:
            _, d_e = EDGE_ATTR_KEYS[key]
            ea = edge_attrs.get(key)
            if ea is not None and ea.size > 0:
                data[etuple].edge_attr = torch.from_numpy(np.ascontiguousarray(ea, dtype=np.float32))
            else:
                data[etuple].edge_attr = torch.empty((0, d_e), dtype=torch.float32)

    data["action"].x = torch.from_numpy(np.ascontiguousarray(obs["action_x"], dtype=np.float32))
    num_a = data["action"].x.size(0)
    data["action"].action_type_id = torch.from_numpy(
        np.ascontiguousarray(obs["action_type"], dtype=np.int64)
    )
    data["action"].parent_idx = torch.from_numpy(
        np.ascontiguousarray(obs["parent_idx"], dtype=np.int64)
    )
    data["action"].next_parent_idx = torch.from_numpy(
        np.ascontiguousarray(obs["next_parent"], dtype=np.int64)
    )
    data["action"].source_unit_idx = torch.from_numpy(
        np.ascontiguousarray(obs["source_unit_idx"], dtype=np.int64)
    )
    data["action"].target_node_idx = torch.from_numpy(
        np.ascontiguousarray(obs["target_node_idx"], dtype=np.int64)
    )
    data["action"].target_node_kind = torch.from_numpy(
        np.ascontiguousarray(obs["target_node_kind"], dtype=np.int64)
    )
    data["action"].target_weapon_idx = torch.from_numpy(
        np.ascontiguousarray(obs["target_weapon_idx"], dtype=np.int64)
    )
    data["action"].weapon_heat_delta = torch.from_numpy(
        np.ascontiguousarray(obs["weapon_heat_delta"], dtype=np.float32)
    )
    data["action"].is_last_primary_slot = torch.from_numpy(
        np.ascontiguousarray(obs["is_last_primary_slot"], dtype=np.bool_)
    )
    data["action"].hits_primary_target = torch.from_numpy(
        np.ascontiguousarray(obs["hits_primary_target"], dtype=np.bool_)
    )

    if y_sequence is not None:
        seq = list(y_sequence)
        data.y_sequence = torch.tensor(seq, dtype=torch.long)
        data.y_len = torch.tensor([len(seq)], dtype=torch.long)

    if device is not None:
        data = data.to(device)
    return data


def collate_rust_obs_batch(
    obs_list: Sequence[Dict[str, Any]],
    y_sequences: Optional[Sequence[Sequence[int]]] = None,
    device: Optional[torch.device | str] = None,
) -> HeteroData:
    """
    Fast flat batch collator for a sequence of `N` `rust_sim` observation dicts.

    Produces a single batched `HeteroData` with exact PyG `.batch` and `.ptr` attributes
    and offset `edge_index` tensors — ~10x faster than `Batch.from_data_list` because it
    avoids constructing `N` intermediate Python `HeteroData` objects.
    """
    n = len(obs_list)
    if n == 0:
        raise ValueError("obs_list must be non-empty")

    batch = HeteroData()

    # 1. Node feature concatenation + ptr / batch vectors
    node_counts = {"hex": [], "unit": [], "weapon": [], "action": []}
    for obs in obs_list:
        node_counts["hex"].append(obs["hex_x"].shape[0])
        node_counts["unit"].append(obs["unit_x"].shape[0])
        node_counts["weapon"].append(obs["weapon_x"].shape[0])
        node_counts["action"].append(obs["action_x"].shape[0])

    ptrs: Dict[str, np.ndarray] = {}
    for nt, counts in node_counts.items():
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        ptrs[nt] = ptr
        batch[nt].ptr = torch.from_numpy(ptr)
        batch[nt].batch = torch.from_numpy(
            np.repeat(np.arange(n, dtype=np.int64), counts)
        )

    batch["hex"].x = torch.from_numpy(
        np.concatenate([obs["hex_x"] for obs in obs_list], axis=0).astype(np.float32, copy=False)
    )
    batch["unit"].x = torch.from_numpy(
        np.concatenate([obs["unit_x"] for obs in obs_list], axis=0).astype(np.float32, copy=False)
    )
    batch["weapon"].x = torch.from_numpy(
        np.concatenate([obs["weapon_x"] for obs in obs_list], axis=0).astype(np.float32, copy=False)
    )
    batch.global_context = torch.from_numpy(
        np.stack([obs["global_context"] for obs in obs_list], axis=0).astype(np.float32, copy=False)
    )

    # 2. Offset & concatenate all 28 bidirectional HGT edges (+ SE(2) edge_attr where present)
    for key, (src_t, rel, dst_t) in zip(EDGE_KEYS, EDGE_TUPLES):
        src_ptr = ptrs[src_t]
        dst_ptr = ptrs[dst_t]
        src_parts = []
        dst_parts = []
        has_attr = key in EDGE_ATTR_KEYS
        attr_parts = [] if has_attr else None
        for i, obs in enumerate(obs_list):
            arr = obs["edges"].get(key)
            if arr is not None and arr.shape[1] > 0:
                src_parts.append(arr[0] + src_ptr[i])
                dst_parts.append(arr[1] + dst_ptr[i])
                if has_attr:
                    ea_map = obs.get("edge_attr") or {}
                    ea = ea_map.get(key)
                    if ea is not None and ea.shape[0] == arr.shape[1]:
                        attr_parts.append(ea)
                    else:
                        attr_parts.append(np.zeros((arr.shape[1], EDGE_ATTR_KEYS[key][1]), dtype=np.float32))
        if src_parts:
            ei = np.stack(
                [np.concatenate(src_parts, axis=0), np.concatenate(dst_parts, axis=0)],
                axis=0,
            ).astype(np.int64, copy=False)
            batch[(src_t, rel, dst_t)].edge_index = torch.from_numpy(ei)
            if has_attr:
                batch[(src_t, rel, dst_t)].edge_attr = torch.from_numpy(
                    np.concatenate(attr_parts, axis=0).astype(np.float32, copy=False)
                )
        else:
            batch[(src_t, rel, dst_t)].edge_index = torch.empty((2, 0), dtype=torch.long)
            if has_attr:
                batch[(src_t, rel, dst_t)].edge_attr = torch.empty(
                    (0, EDGE_ATTR_KEYS[key][1]), dtype=torch.float32
                )

    # 3. Concatenate ActionTree tensors (indices remain graph-local; actor adds ptr[batch])
    total_a = int(ptrs["action"][-1])
    if total_a > 0:
        batch["action"].x = torch.from_numpy(
            np.concatenate([obs["action_x"] for obs in obs_list], axis=0).astype(
                np.float32, copy=False
            )
        )
        batch["action"].action_type_id = torch.from_numpy(
            np.concatenate([obs["action_type"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].parent_idx = torch.from_numpy(
            np.concatenate([obs["parent_idx"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].next_parent_idx = torch.from_numpy(
            np.concatenate([obs["next_parent"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].source_unit_idx = torch.from_numpy(
            np.concatenate([obs["source_unit_idx"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].target_node_idx = torch.from_numpy(
            np.concatenate([obs["target_node_idx"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].target_node_kind = torch.from_numpy(
            np.concatenate([obs["target_node_kind"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].target_weapon_idx = torch.from_numpy(
            np.concatenate([obs["target_weapon_idx"] for obs in obs_list], axis=0).astype(
                np.int64, copy=False
            )
        )
        batch["action"].weapon_heat_delta = torch.from_numpy(
            np.concatenate([obs["weapon_heat_delta"] for obs in obs_list], axis=0).astype(
                np.float32, copy=False
            )
        )
        batch["action"].is_last_primary_slot = torch.from_numpy(
            np.concatenate([obs["is_last_primary_slot"] for obs in obs_list], axis=0).astype(
                np.bool_, copy=False
            )
        )
        batch["action"].hits_primary_target = torch.from_numpy(
            np.concatenate([obs["hits_primary_target"] for obs in obs_list], axis=0).astype(
                np.bool_, copy=False
            )
        )
    else:
        batch["action"].x = torch.empty((0, 18), dtype=torch.float32)
        for attr in (
            "action_type_id",
            "parent_idx",
            "next_parent_idx",
            "source_unit_idx",
            "target_node_idx",
            "target_node_kind",
            "target_weapon_idx",
        ):
            setattr(batch["action"], attr, torch.empty((0,), dtype=torch.long))
        batch["action"].weapon_heat_delta = torch.empty((0,), dtype=torch.float32)
        batch["action"].is_last_primary_slot = torch.empty((0,), dtype=torch.bool)
        batch["action"].hits_primary_target = torch.empty((0,), dtype=torch.bool)

    if y_sequences is not None:
        flat_y: List[int] = []
        lens: List[int] = []
        seqs_per_b: List[List[int]] = []
        for seq in y_sequences:
            s = list(seq)
            seqs_per_b.append(s)
            flat_y.extend(s)
            lens.append(len(s))
        batch.y_sequence = torch.tensor(flat_y, dtype=torch.long)
        batch.y_len = torch.tensor(lens, dtype=torch.long)

        # Precompute flat ActionTree evaluation plan directly on CPU (outside GPU lock),
        # eliminating GPU -> CPU -> GPU topology ping-pong in `MegaMekAgent.evaluate_actions`.
        max_len = max(lens) if lens else 0
        if total_a > 0 and max_len > 0:
            act_ptr = ptrs["action"]
            hist_len = max_len - 1
            if hist_len > 0:
                hist_global_np = np.zeros((n, hist_len), dtype=np.int64)
                heat_np = np.zeros((n, hist_len, 2), dtype=np.float32)
                tgt_kpm_np = np.ones((n, max_len), dtype=np.bool_)
                tgt_kpm_np[:, 0] = False
                for b, seq_b in enumerate(seqs_per_b):
                    yl = len(seq_b)
                    if yl <= 1:
                        continue
                    a_start = int(act_ptr[b])
                    obs_b = obs_list[b]
                    for k in range(yl - 1):
                        hist_global_np[b, k] = a_start + seq_b[k]
                    tgt_kpm_np[b, 1:yl] = False

                    whd_b = obs_b["weapon_heat_delta"]
                    sui_b = obs_b["source_unit_idx"]
                    ux_b = obs_b["unit_x"]
                    uh_norm, cap_norm = 0.0, 0.0
                    src_u = int(sui_b[seq_b[0]])
                    if 0 <= src_u < ux_b.shape[0] and ux_b.shape[1] >= 9:
                        uh_norm = float(ux_b[src_u, 7])
                        cap_norm = float(ux_b[src_u, 8])
                    committed = 0.0
                    for k in range(yl - 1):
                        committed += float(whd_b[seq_b[k]])
                        c_norm = committed / 30.0
                        heat_np[b, k, 0] = c_norm
                        heat_np[b, k, 1] = uh_norm + c_norm - cap_norm
                batch.eval_hist_global = torch.from_numpy(hist_global_np)
                batch.eval_heat_feats = torch.from_numpy(heat_np)
                batch.eval_tgt_kpm = torch.from_numpy(tgt_kpm_np)

            step_b_list: List[int] = []
            step_k_list: List[int] = []
            target_pos_list: List[int] = []
            cand_global_parts: List[np.ndarray] = []
            cand_step_parts: List[np.ndarray] = []
            rand_corr_np = np.zeros(n, dtype=np.float32)
            steps_np = np.zeros(n, dtype=np.float32)
            cand_cursor = 0

            for b, seq_b in enumerate(seqs_per_b):
                if not seq_b:
                    continue
                obs_b = obs_list[b]
                a_start = int(act_ptr[b])
                p_b = obs_b["parent_idx"]
                np_b = obs_b["next_parent"]
                lps_b = obs_b["is_last_primary_slot"]
                hpt_b = obs_b["hits_primary_target"]
                n_a = p_b.shape[0]
                if n_a == 0:
                    continue

                shots_on_primary = 0
                prev_idx = -1
                for k, target_idx in enumerate(seq_b):
                    if k == 0:
                        cands = np.flatnonzero(p_b == -1)
                    else:
                        if prev_idx < 0 or prev_idx >= n_a:
                            break
                        active_parent = int(np_b[prev_idx])
                        if active_parent == -2:
                            break
                        cands = np.flatnonzero(p_b == active_parent)
                        if cands.size > 0 and shots_on_primary == 0:
                            keep = ~(lps_b[cands] & (~hpt_b[cands]))
                            cands = cands[keep]
                    if cands.size == 0:
                        break
                    matches = np.flatnonzero(cands == target_idx)
                    if matches.size == 0:
                        break
                    rel_idx = int(matches[0])
                    step_id = len(step_b_list)
                    n_c = int(cands.size)

                    step_b_list.append(b)
                    step_k_list.append(k)
                    target_pos_list.append(cand_cursor + rel_idx)
                    cand_global_parts.append(cands.astype(np.int64, copy=False) + a_start)
                    cand_step_parts.append(np.full(n_c, step_id, dtype=np.int64))
                    rand_corr_np[b] += 1.0 / n_c
                    steps_np[b] += 1.0
                    cand_cursor += n_c

                    if bool(hpt_b[target_idx]):
                        shots_on_primary += 1
                    prev_idx = target_idx

            if step_b_list:
                batch.eval_max_len = int(max_len)
                batch.eval_step_b = torch.tensor(step_b_list, dtype=torch.long)
                batch.eval_step_k = torch.tensor(step_k_list, dtype=torch.long)
                batch.eval_target_pos = torch.tensor(target_pos_list, dtype=torch.long)
                batch.eval_cand_global = torch.from_numpy(np.concatenate(cand_global_parts))
                batch.eval_cand_step = torch.from_numpy(np.concatenate(cand_step_parts))
                batch.eval_steps_per_b = torch.from_numpy(steps_np)
                batch.eval_rand_corr_per_b = torch.from_numpy(rand_corr_np)

    if device is not None:
        batch = batch.to(device, non_blocking=True)
    return batch
