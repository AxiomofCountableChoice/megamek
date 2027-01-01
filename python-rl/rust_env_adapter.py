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
_EDGE_SPECS = tuple(
    (
        f"{s}__{r}__{d}",
        (s, r, d),
        s,
        d,
        int(DEFAULT_EDGE_ATTR_DIMS.get((s, r, d), 0)),
    )
    for (s, r, d) in EDGE_TUPLES
)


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

    # 1. Node feature pre-allocated contiguous buffers + ptr / batch vectors
    hex_counts = np.empty(n, dtype=np.int64)
    unit_counts = np.empty(n, dtype=np.int64)
    weap_counts = np.empty(n, dtype=np.int64)
    act_counts = np.empty(n, dtype=np.int64)
    for i, obs in enumerate(obs_list):
        hex_counts[i] = obs["hex_x"].shape[0]
        unit_counts[i] = obs["unit_x"].shape[0]
        weap_counts[i] = obs["weapon_x"].shape[0]
        act_counts[i] = obs["action_x"].shape[0]

    ptrs: Dict[str, np.ndarray] = {}
    ar_n = np.arange(n, dtype=np.int64)
    for nt, counts in (
        ("hex", hex_counts),
        ("unit", unit_counts),
        ("weapon", weap_counts),
        ("action", act_counts),
    ):
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        ptrs[nt] = ptr
        batch[nt].ptr = torch.from_numpy(ptr)
        batch[nt].batch = torch.from_numpy(np.repeat(ar_n, counts))

    hex_ptr = ptrs["hex"]
    unit_ptr = ptrs["unit"]
    weap_ptr = ptrs["weapon"]
    act_ptr = ptrs["action"]
    tot_h = int(hex_ptr[-1])
    tot_u = int(unit_ptr[-1])
    tot_w = int(weap_ptr[-1])
    total_a = int(act_ptr[-1])

    hex_dim = int(obs_list[0]["hex_x"].shape[1])
    unit_dim = int(obs_list[0]["unit_x"].shape[1])
    weap_dim = int(obs_list[0]["weapon_x"].shape[1])
    gctx_dim = int(obs_list[0]["global_context"].shape[0])

    hex_x_out = np.empty((tot_h, hex_dim), dtype=np.float32)
    unit_x_out = np.empty((tot_u, unit_dim), dtype=np.float32)
    weap_x_out = np.empty((tot_w, weap_dim), dtype=np.float32)
    gctx_out = np.empty((n, gctx_dim), dtype=np.float32)
    for i, obs in enumerate(obs_list):
        if hex_ptr[i + 1] > hex_ptr[i]:
            hex_x_out[hex_ptr[i] : hex_ptr[i + 1]] = obs["hex_x"]
        if unit_ptr[i + 1] > unit_ptr[i]:
            unit_x_out[unit_ptr[i] : unit_ptr[i + 1]] = obs["unit_x"]
        if weap_ptr[i + 1] > weap_ptr[i]:
            weap_x_out[weap_ptr[i] : weap_ptr[i + 1]] = obs["weapon_x"]
        gctx_out[i] = obs["global_context"]

    batch["hex"].x = torch.from_numpy(hex_x_out)
    batch["unit"].x = torch.from_numpy(unit_x_out)
    batch["weapon"].x = torch.from_numpy(weap_x_out)
    batch.global_context = torch.from_numpy(gctx_out)

    # 2. Pre-allocated zero-temp-alloc offset fills for all 28 bidirectional HGT edges (+ SE(2) edge_attr)
    obs_edges = [obs["edges"] for obs in obs_list]
    obs_edge_attrs = [obs.get("edge_attr") for obs in obs_list]
    for key, etuple, src_t, dst_t, attr_dim in _EDGE_SPECS:
        src_ptr = ptrs[src_t]
        dst_ptr = ptrs[dst_t]
        total_e = 0
        arrs: List[Optional[np.ndarray]] = [None] * n
        for i in range(n):
            arr = obs_edges[i].get(key)
            if arr is not None and arr.shape[1] > 0:
                arrs[i] = arr
                total_e += int(arr.shape[1])

        if total_e > 0:
            ei = np.empty((2, total_e), dtype=np.int64)
            ei0, ei1 = ei[0], ei[1]
            ea_out = np.empty((total_e, attr_dim), dtype=np.float32) if attr_dim > 0 else None
            cur = 0
            for i in range(n):
                arr = arrs[i]
                if arr is None:
                    continue
                m = int(arr.shape[1])
                nxt = cur + m
                s_off = int(src_ptr[i])
                d_off = int(dst_ptr[i])
                if s_off == 0:
                    ei0[cur:nxt] = arr[0]
                else:
                    np.add(arr[0], s_off, out=ei0[cur:nxt])
                if d_off == 0:
                    ei1[cur:nxt] = arr[1]
                else:
                    np.add(arr[1], d_off, out=ei1[cur:nxt])
                if ea_out is not None:
                    ea_map = obs_edge_attrs[i]
                    ea = ea_map.get(key) if ea_map is not None else None
                    if ea is not None and ea.shape[0] == m:
                        ea_out[cur:nxt] = ea
                    else:
                        ea_out[cur:nxt] = 0.0
                cur = nxt
            batch[etuple].edge_index = torch.from_numpy(ei)
            if ea_out is not None:
                batch[etuple].edge_attr = torch.from_numpy(ea_out)
        else:
            batch[etuple].edge_index = torch.empty((2, 0), dtype=torch.long)
            if attr_dim > 0:
                batch[etuple].edge_attr = torch.empty((0, attr_dim), dtype=torch.float32)

    # 3. Pre-allocated contiguous ActionTree tensors (indices remain graph-local; actor adds ptr[batch])
    if total_a > 0:
        act_dim = int(obs_list[0]["action_x"].shape[1])
        act_x_out = np.empty((total_a, act_dim), dtype=np.float32)
        act_type_out = np.empty(total_a, dtype=np.int64)
        p_idx_out = np.empty(total_a, dtype=np.int64)
        np_idx_out = np.empty(total_a, dtype=np.int64)
        sui_out = np.empty(total_a, dtype=np.int64)
        tni_out = np.empty(total_a, dtype=np.int64)
        tnk_out = np.empty(total_a, dtype=np.int64)
        twi_out = np.empty(total_a, dtype=np.int64)
        whd_out = np.empty(total_a, dtype=np.float32)
        lps_out = np.empty(total_a, dtype=np.bool_)
        hpt_out = np.empty(total_a, dtype=np.bool_)
        for i, obs in enumerate(obs_list):
            s = int(act_ptr[i])
            e = int(act_ptr[i + 1])
            if e <= s:
                continue
            act_x_out[s:e] = obs["action_x"]
            act_type_out[s:e] = obs["action_type"]
            p_idx_out[s:e] = obs["parent_idx"]
            np_idx_out[s:e] = obs["next_parent"]
            sui_out[s:e] = obs["source_unit_idx"]
            tni_out[s:e] = obs["target_node_idx"]
            tnk_out[s:e] = obs["target_node_kind"]
            twi_out[s:e] = obs["target_weapon_idx"]
            whd_out[s:e] = obs["weapon_heat_delta"]
            lps_out[s:e] = obs["is_last_primary_slot"]
            hpt_out[s:e] = obs["hits_primary_target"]

        batch["action"].x = torch.from_numpy(act_x_out)
        batch["action"].action_type_id = torch.from_numpy(act_type_out)
        batch["action"].parent_idx = torch.from_numpy(p_idx_out)
        batch["action"].next_parent_idx = torch.from_numpy(np_idx_out)
        batch["action"].source_unit_idx = torch.from_numpy(sui_out)
        batch["action"].target_node_idx = torch.from_numpy(tni_out)
        batch["action"].target_node_kind = torch.from_numpy(tnk_out)
        batch["action"].target_weapon_idx = torch.from_numpy(twi_out)
        batch["action"].weapon_heat_delta = torch.from_numpy(whd_out)
        batch["action"].is_last_primary_slot = torch.from_numpy(lps_out)
        batch["action"].hits_primary_target = torch.from_numpy(hpt_out)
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
