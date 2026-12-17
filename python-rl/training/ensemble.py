"""
Product-of-Experts (PoE) Ensemble inference & batched GPU rollout helpers.

Shared cleanly by both online policy distillation (`training/distill.py`) and live
MegaMek Princess evaluation (`eval_princess_gauntlet.py`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from models.agent import MegaMekAgent


def segmented_log_softmax(vals: torch.Tensor, seg_ids: torch.Tensor, num_segs: int) -> torch.Tensor:
    """Numerically stable float32 segmented `log_softmax` over flat candidate segments."""
    max_v = torch.full((num_segs,), -1e9, device=vals.device, dtype=torch.float32)
    max_v = max_v.scatter_reduce(0, seg_ids, vals, reduce="amax", include_self=False)
    shifted = vals - max_v[seg_ids]
    exp_v = shifted.exp()
    sum_v = torch.zeros((num_segs,), device=vals.device, dtype=torch.float32)
    sum_v = sum_v.scatter_add(0, seg_ids, exp_v)
    return shifted - sum_v[seg_ids].clamp(min=1e-12).log()


@torch.no_grad()
def act_batch_poe(
    members: Sequence[MegaMekAgent],
    batch,
    temperature: float = 0.0,
    max_steps: int = 32,
) -> List[List[int]]:
    """
    High-throughput batched Product-of-Experts rollout sampling across `M` teacher checkpoints:
    averages per-step `log_softmax` over valid candidates at each ActionTree depth.
    """
    assert len(members) >= 1
    device = batch["hex"].x.device
    use_amp = device.type == "cuda"
    bsz = batch.global_context.size(0)
    act_store = batch["action"]
    total_a = act_store.x.size(0)

    p_all = act_store.parent_idx.detach().cpu().numpy()
    np_all = act_store.next_parent_idx.detach().cpu().numpy()
    lps_t = getattr(act_store, "is_last_primary_slot", None)
    lps_all = lps_t.detach().cpu().numpy() if lps_t is not None else None
    hpt_t = getattr(act_store, "hits_primary_target", None)
    hpt_all = hpt_t.detach().cpu().numpy() if hpt_t is not None else None
    whd_t = getattr(act_store, "weapon_heat_delta", None)
    whd_all = whd_t.detach().cpu().numpy() if whd_t is not None else None
    sui_t = getattr(act_store, "source_unit_idx", None)
    sui_all = sui_t.detach().cpu().numpy() if sui_t is not None else None
    has_heat = whd_all is not None

    ux = batch["unit"].x
    unit_heat_np = (
        ux[:, 7:9].detach().cpu().numpy()
        if (has_heat and ux.size(0) > 0 and ux.size(1) >= 9)
        else None
    )
    act_ptr = MegaMekAgent._extract_ptr_cpu(act_store, bsz, total_a)
    unit_ptr = MegaMekAgent._extract_ptr_cpu(batch["unit"], bsz, ux.size(0))

    mems, e_acts, scales = [], [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        for ag in members:
            mem, xd = ag.encoder(batch)
            ea = ag.actor_pointer.compute_action_embeddings(xd, batch)
            mems.append(mem)
            e_acts.append(ea)
            scales.append(1.0 / math.sqrt(ag.hidden_dim))

    unit_base_heat = [(0.0, 0.0) for _ in range(bsz)]
    committed_heat = [0.0 for _ in range(bsz)]
    paths: List[List[int]] = [[] for _ in range(bsz)]
    active_envs = [b for b in range(bsz) if int(act_ptr[b + 1]) > int(act_ptr[b])]
    hist_global_ids: List[List[int]] = [[] for _ in range(bsz)]
    heat_rows_list: List[List[Tuple[float, float]]] = [[] for _ in range(bsz)]
    inv_m = 1.0 / float(len(members))

    for k in range(max_steps):
        if not active_envs:
            break
        step_cands_list = []
        cand_global_parts = []
        cand_pos_parts = []
        bounds = []
        cur = 0
        valid_active = []
        for b in active_envs:
            a_s, a_e = int(act_ptr[b]), int(act_ptr[b + 1])
            cands = MegaMekAgent._valid_cands_cpu(
                p_all[a_s:a_e],
                np_all[a_s:a_e],
                lps_all[a_s:a_e] if lps_all is not None else None,
                hpt_all[a_s:a_e] if hpt_all is not None else None,
                paths[b],
            )
            if cands.size == 0:
                continue
            pos = len(valid_active)
            valid_active.append(b)
            step_cands_list.append((pos, b, cands))
            cand_global_parts.append(cands + a_s)
            cand_pos_parts.append(np.full(cands.size, pos, dtype=np.int64))
            bounds.append((cur, cur + int(cands.size)))
            cur += int(cands.size)
        if not valid_active:
            break

        active_idx_t = torch.tensor(valid_active, dtype=torch.long, device=device)
        cand_global_t = torch.from_numpy(np.concatenate(cand_global_parts)).to(device=device)
        cand_pos_t = torch.from_numpy(np.concatenate(cand_pos_parts)).to(device=device)
        hist_idx_t = (
            torch.tensor([hist_global_ids[b] for b in valid_active], dtype=torch.long, device=device)
            if k > 0
            else None
        )
        heat_t = (
            torch.tensor([heat_rows_list[b] for b in valid_active], dtype=torch.float32, device=device)
            if (k > 0 and has_heat)
            else None
        )

        avg_lps = np.zeros(cur, dtype=np.float64)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for ag, mem, ea, sc in zip(members, mems, e_acts, scales):
                ma = mem[active_idx_t]
                sk = (
                    ag.actor_pointer.decode_step(ma)
                    if k == 0
                    else ag.actor_pointer.decode_step(ma, ea[hist_idx_t], heat_t)
                )
                qa = torch.matmul(sk, ag.actor_pointer.W_pointer) * sc
                logits = (qa[cand_pos_t] * ea[cand_global_t]).sum(dim=-1).float().cpu().numpy()
                for _, (c_s, c_e) in zip(step_cands_list, bounds):
                    seg = logits[c_s:c_e]
                    mv = float(np.max(seg))
                    ex = np.exp(seg - mv)
                    avg_lps[c_s:c_e] += ((seg - mv) - math.log(max(float(np.sum(ex)), 1e-30))) * inv_m

        next_active = []
        for (_, b, cands), (c_s, c_e) in zip(step_cands_list, bounds):
            seg = avg_lps[c_s:c_e]
            if temperature > 1e-4 and len(cands) > 1:
                s_t = seg / temperature
                ex = np.exp(s_t - np.max(s_t))
                probs = ex / np.sum(ex)
                rel_idx = int(np.random.choice(len(cands), p=probs))
            else:
                rel_idx = int(np.argmax(seg))
            node_idx = int(cands[rel_idx])
            a_start = int(act_ptr[b])
            paths[b].append(node_idx)
            hist_global_ids[b].append(a_start + node_idx)
            if has_heat:
                if k == 0 and sui_all is not None and unit_heat_np is not None:
                    u_s, u_e = int(unit_ptr[b]), int(unit_ptr[b + 1])
                    su = int(sui_all[a_start + node_idx])
                    if 0 <= su < (u_e - u_s):
                        unit_base_heat[b] = (
                            float(unit_heat_np[u_s + su, 0]),
                            float(unit_heat_np[u_s + su, 1]),
                        )
                committed_heat[b] += float(whd_all[a_start + node_idx])
                cn = committed_heat[b] / 30.0
                uh, cp_ = unit_base_heat[b]
                heat_rows_list[b].append((cn, uh + cn - cp_))
            if int(np_all[a_start + node_idx]) != -2:
                next_active.append(b)
        active_envs = next_active
    return paths


class EnsembleMegaMekAgent:
    """
    Purely model-free Product-of-Experts wrapper over `M` independently trained `MegaMekAgent`
    checkpoints: averages per-step `log_softmax` across members inside length-normalized top-K
    beam search (zero simulator lookahead).
    """

    def __init__(self, members: Sequence[MegaMekAgent]):
        assert len(members) >= 1
        self.members = list(members)

    @torch.no_grad()
    def infer_step(
        self, g, deterministic: bool, beam_width: int
    ) -> Tuple[Dict[str, Any], float, float, float]:
        use_amp = g["hex"].x.device.type == "cuda"
        mems, e_acts, v_means = [], [], []
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            for ag in self.members:
                mem, x_dict = ag.encoder(g)
                vm_t = ag.compute_values(mem)
                v_means.append(float(vm_t.squeeze().item()))
                mems.append(mem)
                if "action" in g.node_types and g["action"].x is not None and g["action"].x.size(0) > 0:
                    e_acts.append(ag.actor_pointer.compute_action_embeddings(x_dict, g))

        v_mean = float(np.mean(v_means))
        v_std = float(np.std(v_means)) if len(v_means) > 1 else 0.0

        if not e_acts:
            return {"selected_entity_id": -1, "selected_path_index": -1}, v_mean, v_std, 0.0

        inv_m = 1.0 / float(len(self.members))
        next_parent_idx = g["action"].next_parent_idx

        def _score_ens(seq):
            cands0 = None
            lp_sum_t = None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                for ag, mem, ea in zip(self.members, mems, e_acts):
                    cands, _logits, lps = ag._score_step(mem, ea, g, seq)
                    if cands.numel() == 0:
                        return cands, lps
                    if cands0 is None:
                        cands0 = cands
                        lp_sum_t = lps.float()
                    else:
                        lp_sum_t = lp_sum_t + lps.float()
            poe_lps = torch.log_softmax(lp_sum_t * inv_m, dim=-1)
            return cands0, poe_lps

        if not deterministic:
            seq, total_lp = [], 0.0
            for _ in range(32):
                cands, poe_lps = _score_ens(seq)
                if cands.numel() == 0:
                    break
                rel_idx = int(torch.distributions.Categorical(logits=poe_lps).sample().item())
                seq.append(int(cands[rel_idx].item()))
                total_lp += float(poe_lps[rel_idx].item())
            return self.members[0]._decode_trajectory(g, seq), v_mean, v_std, total_lp

        beams = [(0.0, [], False)]
        for _ in range(32):
            if all(done for _, _, done in beams):
                break
            next_beams = []
            for lp_sum, seq, done in beams:
                if done:
                    next_beams.append((lp_sum, seq, True))
                    continue
                cands, poe_lps = _score_ens(seq)
                if cands.numel() == 0:
                    next_beams.append((lp_sum, seq, True))
                    continue
                top_k = min(beam_width, cands.numel())
                top_lps, top_rel = torch.topk(poe_lps, k=top_k)
                for lp_val, rel_idx in zip(top_lps.tolist(), top_rel.tolist()):
                    node_idx = int(cands[rel_idx].item())
                    is_term = int(next_parent_idx[node_idx].item()) == -2
                    next_beams.append((lp_sum + lp_val, seq + [node_idx], is_term))
            beams = sorted(
                next_beams,
                key=lambda b: b[0] / max(1, len(b[1])),
                reverse=True,
            )[:beam_width]

        best_lp, best_seq, _ = beams[0]
        return self.members[0]._decode_trajectory(g, best_seq), v_mean, v_std, float(best_lp)
