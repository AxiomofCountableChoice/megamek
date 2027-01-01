import math
import numpy as np
import torch
import torch.nn as nn

from models.actor import ActionConditionedPointer
from models.encoder import MegaMekHGTEncoder
from state_parser import StateParser


class AttentionPooledCritic(nn.Module):
    """
    Lean scalar Value Critic over shared Perceiver latent memory `M_t: (B, K+1, d)`:
      1. `Q_val` (`num_val_queries=4` learned queries) cross-attends into `M_t` (Pre-Norm + residual).
      2. Concatenates pooled query slots `(B, 4*d)` -> `Linear(4*d, d) -> LayerNorm -> GELU -> Linear(d, 1)`.
    Parameter count is O(d^2) (~0.53M at d=256) and invariant to latent memory length `K`.
    """

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, num_val_queries: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_val_queries = num_val_queries
        self.val_queries = nn.Parameter(torch.randn(1, num_val_queries, hidden_dim) * 0.02)
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=num_heads, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(num_val_queries * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        bsz = memory.size(0)
        q = self.val_queries.expand(bsz, -1, -1)
        kv = self.kv_norm(memory)
        attn_out, _ = self.cross_attn(self.q_norm(q), kv, kv, need_weights=False)
        pooled = (q + attn_out).reshape(bsz, -1)
        return self.head(pooled)


class MegaMekAgent(nn.Module):
    """
    Canonical Actor-Critic Architecture defined in ARCHITECTURE.md §2:
      - Multi-Stage Pre-Norm Residual HGT + Interstitial Full-Board Perceiver Read-Process-Write
        Encoder producing shared `(K+1)`-token latent memory `M_t` and enriched node embeddings `x_dict`.
      - Single lean `AttentionPooledCritic` (4 learned value queries cross-attending `M_t` -> scalar `V(s)`).
      - 3-Slot ActionMLP + 2-Layer Causal `nn.TransformerDecoder` Pointer Actor over `M_t`,
        operating over the Canonical Weapon-Ordered Action Tree (`action.x: 18`, binary
        `HOLD_FIRE` vs `DECLARE_FIRE`, `last_primary_capable_slot` 1-to-1 bijection guard,
        and dynamic committed heat injection).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        action_feature_dim: int | None = None,
        num_latent_queries: int = 32,
        hgt_stages: tuple[int, ...] = (4, 2),
        num_heads: int = 4,
        num_process_layers: int = 2,
        num_decoder_layers: int = 2,
        num_val_queries: int = 4,
        feature_dims=None,
        edge_attr_dims=None,
        context_dim: int | None = None,
        schema_version: str = "1.0",
        relation_degree_norm: bool = True,
        use_move_unit_cross_attn: bool = True,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_val_queries = num_val_queries
        self.schema_version = schema_version

        self.action_feature_dim = int(action_feature_dim) if action_feature_dim is not None else 18

        self.encoder = MegaMekHGTEncoder(
            hidden_dim=hidden_dim,
            feature_dims=feature_dims,
            edge_attr_dims=edge_attr_dims,
            context_dim=context_dim,
            num_latent_queries=num_latent_queries,
            hgt_stages=hgt_stages,
            num_heads=num_heads,
            num_process_layers=num_process_layers,
            schema_version=schema_version,
            relation_degree_norm=relation_degree_norm,
            grad_checkpoint=grad_checkpoint,
        )

        # 1. Single Attention-Pooled Scalar Critic over shared Perceiver memory M_t
        self.critic = AttentionPooledCritic(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_val_queries=num_val_queries,
        )

        # 2. Latent-Memory Autoregressive Pointer Actor (3-slot ActionMLP + Move-Unit Cross-Attn + 2-layer TransformerDecoder)
        self.actor_pointer = ActionConditionedPointer(
            hidden_dim=hidden_dim,
            action_feature_dim=self.action_feature_dim,
            num_heads=num_heads,
            num_decoder_layers=num_decoder_layers,
            use_move_unit_cross_attn=use_move_unit_cross_attn,
        )

    def set_grad_checkpoint(self, enabled: bool) -> None:
        """Toggle per-HGT-layer gradient checkpointing without altering weights or inference."""
        self.encoder.grad_checkpoint = bool(enabled)

    def compute_values(self, memory: torch.Tensor) -> torch.Tensor:
        """Evaluate scalar Critic head over shared latent memory `M_t: (B, K+1, d)` -> `(B, 1)`."""
        return self.critic(memory)

    @staticmethod
    def _get_valid_step_mask(
        parent_idx: torch.Tensor,
        next_parent_idx: torch.Tensor,
        chosen_seq_indices,
        is_last_primary_slot: torch.Tensor | None = None,
        hits_primary_target: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Phase-agnostic topological mask computation over the Canonical Action Tree:
          - Enforces `parent_idx == active_parent` (`-1` at root, `-2` at terminal leaf).
          - Enforces `last_primary_capable_slot` 1-to-1 bijection guard: if zero shots have
            fired at the primary target upon reaching `is_last_primary_slot`, masks out
            `WEAPON_SKIP` and secondary targets (`~hits_primary_target`).
        """
        num_actions = parent_idx.size(0)
        device = parent_idx.device
        if num_actions == 0:
            return torch.zeros(0, dtype=torch.bool, device=device)

        if not chosen_seq_indices:
            return parent_idx == -1

        last_idx = int(chosen_seq_indices[-1])
        if last_idx < 0 or last_idx >= num_actions:
            return torch.zeros(num_actions, dtype=torch.bool, device=device)

        active_parent = int(next_parent_idx[last_idx].item())
        if active_parent == -2:
            return torch.zeros(num_actions, dtype=torch.bool, device=device)

        valid_mask = (parent_idx == active_parent).clone()
        if not valid_mask.any():
            return valid_mask

        # Canonical Weapon-Ordered 1-to-1 Bijection Guard
        if is_last_primary_slot is not None and hits_primary_target is not None:
            shots_on_primary = 0
            for idx in chosen_seq_indices:
                if bool(hits_primary_target[int(idx)].item()):
                    shots_on_primary += 1
            if shots_on_primary == 0:
                valid_mask = valid_mask & ~(is_last_primary_slot & (~hits_primary_target))

        return valid_mask

    @staticmethod
    def _compute_history_heat_feats(
        seq_indices,
        weapon_heat_delta: torch.Tensor | None,
        source_unit_idx: torch.Tensor | None,
        unit_x_graph: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | None:
        """
        Compute exact 2-dim dynamic committed heat covariates for each chosen prefix step:
          `[committed_heat / 30.0, unit_heat_norm + committed_heat / 30.0 - heat_cap_norm]`
        Returns `(len(seq_indices), 2)` tensor on `device`, or `None` if `weapon_heat_delta` is absent.
        """
        if weapon_heat_delta is None or not seq_indices:
            return None

        unit_heat_norm = 0.0
        unit_cap_norm = 0.0
        if (
            source_unit_idx is not None
            and unit_x_graph is not None
            and unit_x_graph.size(0) > 0
            and unit_x_graph.size(1) >= 9
        ):
            src_u = int(source_unit_idx[int(seq_indices[0])].item())
            if 0 <= src_u < unit_x_graph.size(0):
                # schema/state_schema.json unit feature indices 7 (heat/30) and 8 (heat_capacity/30)
                unit_heat_norm = float(unit_x_graph[src_u, 7].item())
                unit_cap_norm = float(unit_x_graph[src_u, 8].item())

        rows = []
        committed = 0.0
        for idx in seq_indices:
            committed += float(weapon_heat_delta[int(idx)].item())
            c_norm = committed / 30.0
            rows.append((c_norm, unit_heat_norm + c_norm - unit_cap_norm))
        return torch.tensor(rows, dtype=torch.float32, device=device)

    @staticmethod
    def _graph_slice_bounds(store, b: int, total_n: int):
        if hasattr(store, "ptr") and store.ptr is not None and store.ptr.numel() > b + 1:
            return int(store.ptr[b].item()), int(store.ptr[b + 1].item())
        if hasattr(store, "batch") and store.batch is not None:
            idx = torch.where(store.batch == b)[0]
            if idx.numel() == 0:
                return 0, 0
            return int(idx[0].item()), int(idx[-1].item()) + 1
        return 0, total_n

    def _score_step(
        self,
        memory: torch.Tensor,
        e_actions: torch.Tensor,
        hetero_data,
        seq_indices,
        parent_idx=None,
        next_parent_idx=None,
        is_last_primary_slot=None,
        hits_primary_target=None,
        weapon_heat_delta=None,
        source_unit_idx=None,
        unit_x_graph=None,
    ):
        """
        Single-step autoregressive pointer scoring primitive (used by `get_action`, beam search,
        and UI recursive tree scoring). Matches parallel `evaluate_actions` to `< 1e-6`.
        """
        act_store = hetero_data["action"]
        p_idx = parent_idx if parent_idx is not None else act_store.parent_idx
        np_idx = next_parent_idx if next_parent_idx is not None else act_store.next_parent_idx
        lps = (
            is_last_primary_slot
            if is_last_primary_slot is not None
            else getattr(act_store, "is_last_primary_slot", None)
        )
        hpt = (
            hits_primary_target
            if hits_primary_target is not None
            else getattr(act_store, "hits_primary_target", None)
        )
        whd = (
            weapon_heat_delta
            if weapon_heat_delta is not None
            else getattr(act_store, "weapon_heat_delta", None)
        )
        sui = (
            source_unit_idx
            if source_unit_idx is not None
            else getattr(act_store, "source_unit_idx", None)
        )
        ux = unit_x_graph if unit_x_graph is not None else hetero_data["unit"].x

        valid_mask = self._get_valid_step_mask(p_idx, np_idx, seq_indices, lps, hpt)
        if not valid_mask.any():
            empty = torch.empty((0,), device=memory.device)
            return empty.long(), empty, empty

        if seq_indices:
            idx_t = torch.tensor(seq_indices, dtype=torch.long, device=memory.device)
            hist = e_actions[idx_t].unsqueeze(0)
            heat = self._compute_history_heat_feats(seq_indices, whd, sui, ux, memory.device)
            heat_b = heat.unsqueeze(0) if heat is not None else None
        else:
            hist = None
            heat_b = None

        s_k = self.actor_pointer.decode_step(memory, hist, heat_b)  # (1, d)
        cand_indices = torch.where(valid_mask)[0]
        logits = self.actor_pointer.score_candidates(s_k, e_actions[cand_indices])
        log_probs = torch.log_softmax(logits, dim=-1)
        return cand_indices, logits, log_probs

    @staticmethod
    def _valid_cands_cpu(
        p_b: np.ndarray,
        np_b: np.ndarray,
        lps_b: np.ndarray | None,
        hpt_b: np.ndarray | None,
        chosen_prefix: list[int],
    ) -> np.ndarray:
        """Pure-CPU NumPy exact mirror of `_get_valid_step_mask` (zero CUDA syncs)."""
        n_a = p_b.shape[0]
        if n_a == 0:
            return np.empty(0, dtype=np.int64)
        if not chosen_prefix:
            return np.flatnonzero(p_b == -1)

        last_idx = chosen_prefix[-1]
        if last_idx < 0 or last_idx >= n_a:
            return np.empty(0, dtype=np.int64)

        active_parent = int(np_b[last_idx])
        if active_parent == -2:
            return np.empty(0, dtype=np.int64)

        cands = np.flatnonzero(p_b == active_parent)
        if cands.size == 0:
            return cands

        # Canonical Weapon-Ordered 1-to-1 Bijection Guard
        if lps_b is not None and hpt_b is not None:
            shots_on_primary = 0
            for idx in chosen_prefix:
                if bool(hpt_b[idx]):
                    shots_on_primary += 1
            if shots_on_primary == 0:
                keep = ~(lps_b[cands] & (~hpt_b[cands]))
                cands = cands[keep]

        return cands

    @staticmethod
    def _extract_ptr_cpu(store, batch_size: int, total_n: int) -> np.ndarray:
        if hasattr(store, "ptr") and store.ptr is not None and store.ptr.numel() >= batch_size + 1:
            return store.ptr.detach().cpu().numpy().astype(np.int64, copy=False)
        if hasattr(store, "batch") and store.batch is not None and store.batch.numel() == total_n:
            b_np = store.batch.detach().cpu().numpy()
            counts = np.bincount(b_np, minlength=batch_size)
            ptr = np.zeros(batch_size + 1, dtype=np.int64)
            np.cumsum(counts, out=ptr[1:])
            return ptr
        ptr = np.zeros(batch_size + 1, dtype=np.int64)
        ptr[1:] = total_n
        return ptr

    def evaluate_actions(
        self,
        batch,
        return_random_baseline: bool = False,
        return_per_step_log_probs: bool = False,
        return_top3: bool = False,
        return_cand_log_probs: bool = False,
        mu_step_log_probs=None,
        entropy_clip_rho: float | None = None,
        ref_cand_log_probs: torch.Tensor | None = None,
        div_ref_cand_log_probs: torch.Tensor | None = None,
    ):
        """
        Fully vectorized Parallel Teacher-Forcing evaluation over a batched `HeteroData`:
          1. Encodes all `B` graphs in ONE GPU pass -> `(memory[B, K+1, d], x_dict)`.
          2. Computes scalar Critic value predictions & 3-slot ActionMLP embeddings in ONE pass.
          3. Runs the 2-layer causal `nn.TransformerDecoder` ONCE in parallel for all `(B, max_len)` steps.
          4. Scores ALL valid masked candidates across ALL `(b, k)` steps in ONE fused bilinear
             dot-product + ONE segmented `log_softmax` using precomputed CPU candidate buffers from
             `collate_rust_obs_batch` (zero GPU->CPU->GPU ping-pong!).
          5. Computes Exact Unclipped Prefix Radon–Nikodym Macro-Action Entropy (ARCHITECTURE.md §3.3):
               `h_{b,m} = rho_{<m} * (H_m + (log pi(a_{<m}) - sg[log pi(a_{<m})]) * sg[H_m])`
             preserving exact non-negative forward nats while propagating both pathwise `grad H_m`
             and the score-function downstream subtree-entropy gradient `H_{>k}` without `1.0`
             clipping bias (optional `entropy_clip_rho` tail cap if explicitly requested).
        Returns:
          `(pi_log_prob_total, entropy_total, v_pred, correct_total, steps_total, *[optional])`.
        """
        memory, x_dict = self.encoder(batch)

        v_pred = self.compute_values(memory).squeeze(-1)  # (B,)

        batch_size = memory.size(0)
        device = memory.device
        pi_log_prob_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        entropy_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        kl_ref_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        div_h2_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        correct_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        top3_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        steps_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        random_correct_total = torch.zeros(batch_size, device=device, dtype=torch.float32)
        per_step_lps = [[] for _ in range(batch_size)]

        y_seq_concat = getattr(batch, "y_sequence", None)
        y_lens = getattr(batch, "y_len", None)

        cand_lp_bundle = (
            torch.empty(0, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            0,
        )

        def _pack_ret():
            ret = [
                pi_log_prob_total,
                entropy_total,
                v_pred,
                correct_total,
                steps_total,
            ]
            if return_random_baseline:
                ret.append(random_correct_total)
            if return_per_step_log_probs:
                ret.append(per_step_lps)
            if return_top3:
                ret.append(top3_total)
            if return_cand_log_probs:
                ret.append(cand_lp_bundle)
            if ref_cand_log_probs is not None:
                ret.append(kl_ref_total)
            if div_ref_cand_log_probs is not None:
                ret.append(div_h2_total)
            return tuple(ret)

        if y_seq_concat is None or y_seq_concat.size(0) == 0:
            return _pack_ret()

        e_actions_batched = self.actor_pointer.compute_action_embeddings(x_dict, batch)
        total_a = e_actions_batched.size(0)
        if total_a == 0:
            return _pack_ret()

        # Fast path: consume CPU-precomputed flat ActionTree plan directly on GPU (zero GPU->CPU syncs!)
        precomputed_cand_global = getattr(batch, "eval_cand_global", None)
        if precomputed_cand_global is not None and precomputed_cand_global.numel() > 0:
            max_len = int(getattr(batch, "eval_max_len", 1))
            step_b_t = batch.eval_step_b.to(device=device, non_blocking=True)
            step_k_t = batch.eval_step_k.to(device=device, non_blocking=True)
            target_pos_t = batch.eval_target_pos.to(device=device, non_blocking=True)
            cand_global_t = precomputed_cand_global.to(device=device, non_blocking=True)
            cand_step_t = batch.eval_cand_step.to(device=device, non_blocking=True)
            steps_total = batch.eval_steps_per_b.to(device=device, non_blocking=True)
            random_correct_total = batch.eval_rand_corr_per_b.to(device=device, non_blocking=True)
            num_steps_tot = int(step_b_t.size(0))

            if max_len > 1:
                hist_idx_t = batch.eval_hist_global.to(device=device, non_blocking=True)
                hist_padded = e_actions_batched[hist_idx_t]
                heat_t = batch.eval_heat_feats.to(device=device, non_blocking=True)
                tgt_kpm_t = batch.eval_tgt_kpm.to(device=device, non_blocking=True)
                all_states = self.actor_pointer.decode_all_steps(
                    memory=memory,
                    history_embeddings=hist_padded,
                    heat_feats=heat_t,
                    tgt_key_padding_mask=tgt_kpm_t,
                )
            else:
                all_states = self.actor_pointer.decode_all_steps(memory=memory)
        else:
            # Fallback path for single graphs or `Batch.from_data_list` without precomputed plan
            act_store = batch["action"]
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

            unit_x_all = batch["unit"].x
            total_u = unit_x_all.size(0)
            unit_heat_np = (
                unit_x_all[:, 7:9].detach().cpu().numpy()
                if (has_heat and total_u > 0 and unit_x_all.size(1) >= 9)
                else None
            )

            act_ptr = self._extract_ptr_cpu(act_store, batch_size, total_a)
            unit_ptr = self._extract_ptr_cpu(batch["unit"], batch_size, total_u)
            y_seq_np = y_seq_concat.detach().cpu().numpy()
            if y_lens is not None:
                y_lens_np = y_lens.detach().cpu().numpy()
            else:
                y_lens_np = np.array([y_seq_np.shape[0]] + [0] * (batch_size - 1), dtype=np.int64)

            seqs_per_b: list[list[int]] = []
            y_off = 0
            for b in range(batch_size):
                yl = int(y_lens_np[b])
                seqs_per_b.append(y_seq_np[y_off : y_off + yl].tolist() if yl > 0 else [])
                y_off += yl

            max_len = max((len(s) for s in seqs_per_b), default=0)
            if max_len == 0:
                return _pack_ret()

            hist_len = max_len - 1
            if hist_len > 0:
                hist_global_np = np.zeros((batch_size, hist_len), dtype=np.int64)
                heat_np = np.zeros((batch_size, hist_len, 2), dtype=np.float32) if has_heat else None
                tgt_kpm_np = np.ones((batch_size, max_len), dtype=np.bool_)
                tgt_kpm_np[:, 0] = False

                for b, seq_b in enumerate(seqs_per_b):
                    yl = len(seq_b)
                    if yl <= 1:
                        continue
                    a_start = int(act_ptr[b])
                    for k in range(yl - 1):
                        hist_global_np[b, k] = a_start + seq_b[k]
                    tgt_kpm_np[b, 1:yl] = False

                    if has_heat:
                        uh_norm, cap_norm = 0.0, 0.0
                        if sui_all is not None and unit_heat_np is not None:
                            u_start, u_end = int(unit_ptr[b]), int(unit_ptr[b + 1])
                            src_u = int(sui_all[a_start + seq_b[0]])
                            if 0 <= src_u < (u_end - u_start):
                                uh_norm = float(unit_heat_np[u_start + src_u, 0])
                                cap_norm = float(unit_heat_np[u_start + src_u, 1])
                        committed = 0.0
                        for k in range(yl - 1):
                            committed += float(whd_all[a_start + seq_b[k]])
                            c_norm = committed / 30.0
                            heat_np[b, k, 0] = c_norm
                            heat_np[b, k, 1] = uh_norm + c_norm - cap_norm

                hist_idx_t = torch.from_numpy(hist_global_np).to(device=device, non_blocking=True)
                hist_padded = e_actions_batched[hist_idx_t]
                heat_t = (
                    torch.from_numpy(heat_np).to(device=device, non_blocking=True)
                    if heat_np is not None
                    else None
                )
                tgt_kpm_t = torch.from_numpy(tgt_kpm_np).to(device=device, non_blocking=True)

                all_states = self.actor_pointer.decode_all_steps(
                    memory=memory,
                    history_embeddings=hist_padded,
                    heat_feats=heat_t,
                    tgt_key_padding_mask=tgt_kpm_t,
                )
            else:
                all_states = self.actor_pointer.decode_all_steps(memory=memory)

            step_b_list: list[int] = []
            step_k_list: list[int] = []
            target_cand_pos_list: list[int] = []
            cand_global_parts: list[np.ndarray] = []
            cand_step_parts: list[np.ndarray] = []
            rand_corr_np = np.zeros(batch_size, dtype=np.float32)
            steps_np = np.zeros(batch_size, dtype=np.float32)

            cand_cursor = 0
            for b, seq_b in enumerate(seqs_per_b):
                if not seq_b:
                    continue
                a_start, a_end = int(act_ptr[b]), int(act_ptr[b + 1])
                p_b = p_all[a_start:a_end]
                np_b = np_all[a_start:a_end]
                lps_b = lps_all[a_start:a_end] if lps_all is not None else None
                hpt_b = hpt_all[a_start:a_end] if hpt_all is not None else None

                chosen_prefix: list[int] = []
                for k, target_idx in enumerate(seq_b):
                    cands = self._valid_cands_cpu(p_b, np_b, lps_b, hpt_b, chosen_prefix)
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
                    target_cand_pos_list.append(cand_cursor + rel_idx)
                    cand_global_parts.append(cands + a_start)
                    cand_step_parts.append(np.full(n_c, step_id, dtype=np.int64))

                    rand_corr_np[b] += 1.0 / n_c
                    steps_np[b] += 1.0
                    cand_cursor += n_c
                    chosen_prefix.append(target_idx)

            num_steps_tot = len(step_b_list)
            if num_steps_tot == 0:
                return _pack_ret()

            step_b_t = torch.tensor(step_b_list, dtype=torch.long, device=device)
            step_k_t = torch.tensor(step_k_list, dtype=torch.long, device=device)
            target_pos_t = torch.tensor(target_cand_pos_list, dtype=torch.long, device=device)
            cand_global_t = torch.from_numpy(np.concatenate(cand_global_parts)).to(
                device=device, non_blocking=True
            )
            cand_step_t = torch.from_numpy(np.concatenate(cand_step_parts)).to(
                device=device, non_blocking=True
            )
            steps_total = torch.from_numpy(steps_np).to(device=device, non_blocking=True)
            random_correct_total = torch.from_numpy(rand_corr_np).to(device=device, non_blocking=True)

        # Single fused GPU float32 bilinear scoring + exact float32 segmented log_softmax
        step_states = all_states[step_b_t, step_k_t].float()  # (S_tot, d)
        step_q = torch.matmul(step_states, self.actor_pointer.W_pointer.float()) / math.sqrt(self.hidden_dim)
        all_logits = (step_q[cand_step_t] * e_actions_batched[cand_global_t].float()).sum(dim=-1)

        # Numerically stable segmented log_softmax over `cand_step_t` (0..S_tot-1)
        max_l = torch.full((num_steps_tot,), -1e9, device=device, dtype=torch.float32)
        max_l = max_l.scatter_reduce(0, cand_step_t, all_logits, reduce="amax", include_self=False)
        shifted = all_logits - max_l[cand_step_t]
        exp_l = shifted.exp()
        sum_exp = torch.zeros((num_steps_tot,), device=device, dtype=torch.float32)
        sum_exp = sum_exp.scatter_add(0, cand_step_t, exp_l)
        denom = sum_exp[cand_step_t].clamp(min=1e-12)
        log_probs = shifted - denom.log()
        probs = exp_l / denom
        if return_cand_log_probs:
            cand_lp_bundle = (log_probs, cand_step_t, num_steps_tot)

        step_target_lp = log_probs[target_pos_t]
        pi_log_prob_total = pi_log_prob_total.scatter_add(0, step_b_t, step_target_lp)

        # Per-step conditional entropy H_m(theta; g_b, a_{b,<m})
        step_entropy = torch.zeros((num_steps_tot,), device=device, dtype=torch.float32)
        step_entropy = step_entropy.scatter_add(0, cand_step_t, -(probs * log_probs))

        # Exact exclusive prefix log pi(a_{b,<m} | g_b) via out-of-place 2D cumsum
        step_lp_2d = torch.zeros((batch_size, max_len), device=device, dtype=torch.float32).index_put(
            (step_b_t, step_k_t), step_target_lp
        )
        if max_len > 1:
            pi_prefix_2d = torch.cat(
                [
                    torch.zeros((batch_size, 1), device=device, dtype=torch.float32),
                    torch.cumsum(step_lp_2d[:, :-1], dim=1),
                ],
                dim=1,
            )
        else:
            pi_prefix_2d = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)
        pi_prefix_lp = pi_prefix_2d[step_b_t, step_k_t]

        # Exact Prefix Radon–Nikodym ratio rho_{<m} = pi(a_{<m}) / mu(a_{<m})
        # Unclipped by default under max_lag <= 1 for zero bias on variable-depth ActionTrees.
        if mu_step_log_probs is not None:
            with torch.no_grad():
                mu_pref_2d_np = np.zeros((batch_size, max_len), dtype=np.float32)
                has_mu_2d_np = np.zeros((batch_size, max_len), dtype=np.bool_)
                for b in range(min(batch_size, len(mu_step_log_probs))):
                    mu_b = mu_step_log_probs[b]
                    if mu_b is None or len(mu_b) == 0:
                        continue
                    acc = 0.0
                    lim = min(max_len, len(mu_b))
                    for k in range(lim):
                        mu_pref_2d_np[b, k] = acc
                        has_mu_2d_np[b, k] = True
                        acc += float(mu_b[k])
                mu_pref_2d = torch.from_numpy(mu_pref_2d_np).to(device=device, non_blocking=True)
                has_mu_2d = torch.from_numpy(has_mu_2d_np).to(device=device, non_blocking=True)
                mu_prefix_t = mu_pref_2d[step_b_t, step_k_t]
                has_mu_pref_t = has_mu_2d[step_b_t, step_k_t]
                log_rho_prefix = torch.where(
                    has_mu_pref_t,
                    torch.clamp(pi_prefix_lp.detach() - mu_prefix_t, -20.0, 20.0),
                    torch.zeros_like(pi_prefix_lp),
                )
                rho_prefix = torch.exp(log_rho_prefix)
                if entropy_clip_rho is not None and math.isfinite(entropy_clip_rho):
                    rho_bar_prefix = torch.clamp(rho_prefix, max=float(entropy_clip_rho))
                else:
                    rho_bar_prefix = rho_prefix
        else:
            rho_bar_prefix = torch.ones_like(step_entropy)

        # Forward value: rho_{<m} * H_m >= 0; Backward grad: rho_{<m} * (grad H_m + grad log pi(a_{<m}) * H_m)
        step_entropy_rn = rho_bar_prefix * (
            step_entropy + (pi_prefix_lp - pi_prefix_lp.detach()) * step_entropy.detach()
        )
        entropy_total = entropy_total.scatter_add(0, step_b_t, step_entropy_rn)

        # Exact Prefix Radon–Nikodym ActionTree Reverse KL D_KL(pi_theta || pi_ref) (MDPO / R-NaD):
        #   Forward:  sum_m rho_{<m} * D_KL(p_m || q_m) >= 0
        #   Backward: sum_m rho_{<m} * (grad D_KL(p_m || q_m) + grad log pi(a_{<m}) * D_KL(p_m || q_m))
        # Vanishes identically (value = 0 and gradient = 0) at any fixed point theta == theta_ref!
        if ref_cand_log_probs is not None:
            step_kl = torch.zeros((num_steps_tot,), device=device, dtype=torch.float32)
            step_kl = step_kl.scatter_add(
                0, cand_step_t, probs * (log_probs - ref_cand_log_probs.detach().float())
            )
            step_kl_rn = rho_bar_prefix * (
                step_kl + (pi_prefix_lp - pi_prefix_lp.detach()) * step_kl.detach()
            )
            kl_ref_total = kl_ref_total.scatter_add(0, step_b_t, step_kl_rn)

        # Exact Prefix Radon–Nikodym Bounded ActionTree Squared Hellinger Distance H^2(pi_theta, pi_div_ref):
        #   H^2(p_m, q_m) = 1 - sum_zeta exp(0.5 * (log p_zeta + log q_zeta)) in [0, 1]
        # Normalized by ActionTree depth M(a_b) so 3-step Movement and 10-step Firing share [0, 1].
        if div_ref_cand_log_probs is not None:
            bhatt = torch.zeros((num_steps_tot,), device=device, dtype=torch.float32)
            bhatt = bhatt.scatter_add(
                0,
                cand_step_t,
                torch.exp(0.5 * (log_probs + div_ref_cand_log_probs.detach().float())),
            )
            step_h2 = (1.0 - bhatt).clamp(min=0.0, max=1.0)
            step_h2_rn = rho_bar_prefix * (
                step_h2 + (pi_prefix_lp - pi_prefix_lp.detach()) * step_h2.detach()
            )
            div_h2_total = div_h2_total.scatter_add(0, step_b_t, step_h2_rn)
            div_h2_total = div_h2_total / steps_total.clamp(min=1.0)

        if return_per_step_log_probs:
            sb_cpu = step_b_t.detach().cpu().tolist()
            for s_id, b_idx in enumerate(sb_cpu):
                per_step_lps[b_idx].append(step_target_lp[s_id])

        # Pure-GPU Top-1 (and optional Top-3) accuracy (zero GPU->CPU sync!)
        with torch.no_grad():
            target_logit_per_cand = all_logits[target_pos_t][cand_step_t]
            cand_pos_arange = torch.arange(all_logits.size(0), device=device, dtype=torch.long)
            target_pos_per_cand = target_pos_t[cand_step_t]
            # Exact argmax tie-breaking: count candidates strictly higher, or tied with smaller index
            better_mask = (
                (all_logits > target_logit_per_cand)
                | ((all_logits == target_logit_per_cand) & (cand_pos_arange < target_pos_per_cand))
            ).to(torch.int32)
            num_better = torch.zeros((num_steps_tot,), device=device, dtype=torch.int32).scatter_add(
                0, cand_step_t, better_mask
            )
            correct_total = correct_total.scatter_add(0, step_b_t, (num_better == 0).float())
            if return_top3:
                top3_total = top3_total.scatter_add(0, step_b_t, (num_better < 3).float())

        return _pack_ret()

    @torch.no_grad()
    def act_batch(
        self,
        batch,
        deterministic: bool = False,
        temperature: float = 1.0,
        max_steps: int = 32,
        return_step_log_probs: bool = False,
    ):
        """
        High-throughput batched GPU rollout sampling for `VecBattleTechEnv`:
          - Encodes all `B` graphs in ONE forward pass.
          - At each tree depth `k`, runs ONE batched `nn.TransformerDecoder` call and ONE fused
            segmented bilinear scoring call across all active envs (zero per-env CUDA syncs).
        Returns:
          `paths: list[list[int]]`, `log_probs: Tensor[B]`, `v_pred: Tensor[B]`
          (plus `step_log_probs: list[list[float]]` when `return_step_log_probs=True`).
        """
        memory, x_dict = self.encoder(batch)
        v_pred = self.compute_values(memory).squeeze(-1)

        batch_size = memory.size(0)
        device = memory.device
        e_actions_batched = self.actor_pointer.compute_action_embeddings(x_dict, batch)
        total_a = e_actions_batched.size(0)

        act_store = batch["action"]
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

        unit_x_all = batch["unit"].x
        total_u = unit_x_all.size(0)
        unit_heat_np = (
            unit_x_all[:, 7:9].detach().cpu().numpy()
            if (has_heat and total_u > 0 and unit_x_all.size(1) >= 9)
            else None
        )
        act_ptr = self._extract_ptr_cpu(act_store, batch_size, total_a)
        unit_ptr = self._extract_ptr_cpu(batch["unit"], batch_size, total_u)

        unit_base_heat = [(0.0, 0.0) for _ in range(batch_size)]
        committed_heat = [0.0 for _ in range(batch_size)]

        paths: list[list[int]] = [[] for _ in range(batch_size)]
        step_lps: list[list[float]] = [[] for _ in range(batch_size)]
        total_lps_np = np.zeros(batch_size, dtype=np.float32)
        active_envs = [b for b in range(batch_size) if int(act_ptr[b + 1]) > int(act_ptr[b])]

        hist_global_ids: list[list[int]] = [[] for _ in range(batch_size)]
        heat_rows_list: list[list[tuple[float, float]]] = [[] for _ in range(batch_size)]
        scale = 1.0 / math.sqrt(self.hidden_dim)
        inv_temp = 1.0 / max(temperature, 1e-4)

        for k in range(max_steps):
            if not active_envs:
                break

            # Precompute valid candidates on CPU for every active env at depth k
            step_cands_list: list[tuple[int, int, np.ndarray]] = []  # (pos, b, local_cands)
            cand_global_parts: list[np.ndarray] = []
            cand_pos_parts: list[np.ndarray] = []
            bounds: list[tuple[int, int]] = []
            cur = 0
            valid_active_envs: list[int] = []

            for b in active_envs:
                a_s, a_e = int(act_ptr[b]), int(act_ptr[b + 1])
                cands = self._valid_cands_cpu(
                    p_all[a_s:a_e],
                    np_all[a_s:a_e],
                    lps_all[a_s:a_e] if lps_all is not None else None,
                    hpt_all[a_s:a_e] if hpt_all is not None else None,
                    paths[b],
                )
                if cands.size == 0:
                    continue
                pos = len(valid_active_envs)
                valid_active_envs.append(b)
                step_cands_list.append((pos, b, cands))
                cand_global_parts.append(cands + a_s)
                cand_pos_parts.append(np.full(cands.size, pos, dtype=np.int64))
                bounds.append((cur, cur + int(cands.size)))
                cur += int(cands.size)

            if not valid_active_envs:
                break

            active_idx_t = torch.tensor(valid_active_envs, dtype=torch.long, device=device)
            mem_active = memory[active_idx_t]

            if k == 0:
                s_k_active = self.actor_pointer.decode_step(mem_active)
            else:
                hist_idx_t = torch.tensor(
                    [hist_global_ids[b] for b in valid_active_envs],
                    dtype=torch.long,
                    device=device,
                )
                hist_t = e_actions_batched[hist_idx_t]
                heat_t = (
                    torch.tensor(
                        [heat_rows_list[b] for b in valid_active_envs],
                        dtype=torch.float32,
                        device=device,
                    )
                    if has_heat
                    else None
                )
                s_k_active = self.actor_pointer.decode_step(mem_active, hist_t, heat_t)

            # ONE fused bilinear scoring pass across ALL active envs' candidates -> ONE CPU transfer
            cand_global_t = torch.from_numpy(np.concatenate(cand_global_parts)).to(
                device=device, non_blocking=True
            )
            cand_pos_t = torch.from_numpy(np.concatenate(cand_pos_parts)).to(
                device=device, non_blocking=True
            )
            q_active = torch.matmul(s_k_active.float(), self.actor_pointer.W_pointer.float()) * scale
            all_logits = (q_active[cand_pos_t] * e_actions_batched[cand_global_t].float()).sum(dim=-1)
            logits_cpu = all_logits.cpu().numpy()

            next_active: list[int] = []
            for (pos, b, cands), (c_s, c_e) in zip(step_cands_list, bounds):
                seg = logits_cpu[c_s:c_e]
                if not deterministic and temperature != 1.0:
                    seg = seg * inv_temp
                # Stable log-softmax in float64 for clean categorical probabilities
                m_val = float(np.max(seg))
                shifted = seg - m_val
                exps = np.exp(shifted)
                sum_exps = float(np.sum(exps))
                lps = shifted - math.log(max(sum_exps, 1e-30))

                if deterministic:
                    rel_idx = int(np.argmax(seg))
                else:
                    probs = exps / sum_exps
                    probs = probs / probs.sum()
                    rel_idx = int(np.random.choice(len(cands), p=probs))

                node_idx = int(cands[rel_idx])
                a_start = int(act_ptr[b])
                step_lp_val = float(lps[rel_idx])
                paths[b].append(node_idx)
                step_lps[b].append(step_lp_val)
                total_lps_np[b] += step_lp_val
                hist_global_ids[b].append(a_start + node_idx)

                if has_heat:
                    if k == 0 and sui_all is not None and unit_heat_np is not None:
                        u_start, u_end = int(unit_ptr[b]), int(unit_ptr[b + 1])
                        src_u = int(sui_all[a_start + node_idx])
                        if 0 <= src_u < (u_end - u_start):
                            unit_base_heat[b] = (
                                float(unit_heat_np[u_start + src_u, 0]),
                                float(unit_heat_np[u_start + src_u, 1]),
                            )
                    committed_heat[b] += float(whd_all[a_start + node_idx])
                    c_norm = committed_heat[b] / 30.0
                    uh_norm, cap_norm = unit_base_heat[b]
                    heat_rows_list[b].append((c_norm, uh_norm + c_norm - cap_norm))

                if int(np_all[a_start + node_idx]) != -2:
                    next_active.append(b)

            active_envs = next_active

        total_lps = torch.from_numpy(total_lps_np).to(device=device)
        if return_step_log_probs:
            return paths, total_lps, v_pred, step_lps
        return paths, total_lps, v_pred

    def _sample_agnostic_trajectory(
        self,
        memory: torch.Tensor,
        e_actions: torch.Tensor,
        hetero_data,
        deterministic: bool = False,
        beam_width: int = 3,
        max_steps: int = 32,
        return_step_log_probs: bool = False,
    ):
        """
        Single-graph autoregressive sampling (`deterministic=False`) or top-K Beam Search
        (`deterministic=True`) over the Canonical Action Tree.
        """
        if not deterministic:
            seq, step_lps, total_log_prob = [], [], 0.0
            for _ in range(max_steps):
                cands, logits, log_probs = self._score_step(memory, e_actions, hetero_data, seq)
                if cands.numel() == 0:
                    break
                rel_idx = int(torch.distributions.Categorical(logits=logits).sample().item())
                lp_val = float(log_probs[rel_idx].item())
                seq.append(int(cands[rel_idx].item()))
                step_lps.append(lp_val)
                total_log_prob += lp_val
            if return_step_log_probs:
                return seq, total_log_prob, step_lps
            return seq, total_log_prob

        next_parent_idx = hetero_data["action"].next_parent_idx
        beams = [(0.0, [], [], False)]
        for _ in range(max_steps):
            if all(done for _, _, _, done in beams):
                break
            next_beams = []
            for lp_sum, seq, slps, done in beams:
                if done:
                    next_beams.append((lp_sum, seq, slps, True))
                    continue
                cands, _, log_probs = self._score_step(memory, e_actions, hetero_data, seq)
                if cands.numel() == 0:
                    next_beams.append((lp_sum, seq, slps, True))
                    continue
                top_k = min(beam_width, cands.numel())
                top_lps, top_rel = torch.topk(log_probs, k=top_k)
                for lp_val, rel_idx in zip(top_lps.tolist(), top_rel.tolist()):
                    node_idx = int(cands[rel_idx].item())
                    is_terminal = int(next_parent_idx[node_idx].item()) == -2
                    next_beams.append((lp_sum + lp_val, seq + [node_idx], slps + [lp_val], is_terminal))
            # Length-normalized beam ranking prevents short terminal branches (e.g., depth-2
            # Hold-Fire) from beating deeper multi-weapon firing trajectories (depth 6-12),
            # while remaining strictly equivalent to unnormalized sum on equal-depth Movement/Physical trees.
            beams = sorted(
                next_beams,
                key=lambda b: b[0] / max(1, len(b[1])),
                reverse=True,
            )[:beam_width]

        best_lp, best_seq, best_slps, _ = beams[0]
        if return_step_log_probs:
            return best_seq, best_lp, best_slps
        return best_seq, best_lp

    @staticmethod
    def _decode_trajectory(hetero_data, chosen_seq_indices):
        """
        Decodes a sequence of chosen ActionTree node indices into a MegaMek `RLActionResponse`
        dict (when `raw_meta` is attached by `StateParser`), or returns `action_path` directly for
        `rust_sim`. Emits primary-target weapon attacks FIRST before secondary-target attacks so
        MegaMek `Compute.getSecondaryTargetMod` locks the exact intended primary target at +0.
        """
        act_store = hetero_data["action"]
        if not hasattr(act_store, "raw_meta") or act_store.raw_meta is None:
            return {"action_path": list(chosen_seq_indices)}

        # global_context[0, 2] is normalized phase_id / 3.0 -> {0.0=Deploy, 1/3=Move, 2/3=Fire, 1.0=Phys}
        phase_type = int(round(float(hetero_data.global_context[0, 2].item()) * 3.0))
        if not chosen_seq_indices or act_store.x.size(0) == 0:
            if phase_type == 2:
                return {"selected_entity_id": -1, "twist": 0, "attacks": []}
            if phase_type == 3:
                return {"selected_entity_id": -1, "attack": None}
            return {"selected_entity_id": -1, "selected_path_index": -1}

        action_types = act_store.action_type_id
        source_units = act_store.source_unit_idx
        raw_meta = act_store.raw_meta
        hits_prim = getattr(act_store, "hits_primary_target", None)

        first_idx = int(chosen_seq_indices[0])
        selected_entity_id = int(source_units[first_idx].item())
        selected_entity_game_id = (
            int(raw_meta[first_idx, 4].item())
            if raw_meta.size(1) >= 5 and int(raw_meta[first_idx, 4].item()) >= 0
            else None
        )

        if phase_type in (0, 1):
            selected_path_index = -1
            for idx in chosen_seq_indices:
                if int(action_types[idx].item()) == StateParser.ACTION_MOVE_PATH:
                    selected_path_index = int(raw_meta[idx, 0].item())
                    break
            resp = {
                "selected_entity_id": selected_entity_id,
                "selected_path_index": selected_path_index,
            }
            if selected_entity_game_id is not None:
                resp["selected_entity_game_id"] = selected_entity_game_id
            return resp

        if phase_type == 2:
            twist = 0
            primary_attacks = []
            secondary_attacks = []
            for idx in chosen_seq_indices:
                act_type = int(action_types[idx].item())
                if act_type == StateParser.ACTION_TORSO_TWIST:
                    twist = int(raw_meta[idx, 1].item())
                elif act_type == StateParser.ACTION_WEAPON_ASSIGN_TARGET:
                    atk = {
                        "target_id": int(raw_meta[idx, 2].item()),
                        "weapon_id": int(raw_meta[idx, 3].item()),
                    }
                    if raw_meta.size(1) >= 6 and int(raw_meta[idx, 5].item()) >= 0:
                        atk["target_game_id"] = int(raw_meta[idx, 5].item())
                    is_p = bool(hits_prim[idx].item()) if hits_prim is not None else True
                    if is_p:
                        primary_attacks.append(atk)
                    else:
                        secondary_attacks.append(atk)
            resp = {
                "selected_entity_id": selected_entity_id,
                "twist": twist,
                "attacks": primary_attacks + secondary_attacks,
            }
            if selected_entity_game_id is not None:
                resp["selected_entity_game_id"] = selected_entity_game_id
            return resp

        if phase_type == 3:
            attack = None
            for idx in chosen_seq_indices:
                act_type = int(action_types[idx].item())
                if act_type == StateParser.ACTION_PHYSICAL_ATTACK:
                    attack = {
                        "target_id": int(raw_meta[idx, 2].item()),
                        "action_type": int(raw_meta[idx, 3].item()),
                    }
                    if raw_meta.size(1) >= 6 and int(raw_meta[idx, 5].item()) >= 0:
                        attack["target_game_id"] = int(raw_meta[idx, 5].item())
                    break
            resp = {
                "selected_entity_id": selected_entity_id,
                "attack": attack,
            }
            if selected_entity_game_id is not None:
                resp["selected_entity_game_id"] = selected_entity_game_id
            return resp

        return {"selected_entity_id": selected_entity_id, "selected_path_index": -1}

    @torch.no_grad()
    def _score_tree_recursive(self, hetero_data, chosen_seq=None, max_depth: int = 5):
        """Recursively scores reachable nodes in the Action Tree (depth-bounded for UI debugger)."""
        if (
            hetero_data is None
            or "action" not in hetero_data.node_types
            or hetero_data["action"].x is None
            or hetero_data["action"].x.size(0) == 0
        ):
            return {}, {}

        memory, x_dict = self.encoder(hetero_data)
        e_actions = self.actor_pointer.compute_action_embeddings(x_dict, hetero_data)
        next_parent_idx = hetero_data["action"].next_parent_idx

        cond_probs = {}
        joint_probs = {}

        def _traverse(seq, prefix_prob=1.0, depth=0):
            if depth >= max_depth:
                return
            cands, _, log_probs = self._score_step(memory, e_actions, hetero_data, seq)
            for node_idx, c_prob in zip(cands.tolist(), log_probs.exp().tolist()):
                j_prob = prefix_prob * c_prob
                cond_probs[node_idx] = c_prob
                joint_probs[node_idx] = j_prob
                np_val = int(next_parent_idx[node_idx].item())
                if np_val != -2 and (np_val == node_idx or depth + 1 < max_depth):
                    _traverse(seq + [node_idx], j_prob, depth + 1)

        _traverse(list(chosen_seq) if chosen_seq else [], 1.0, 0)
        return cond_probs, joint_probs

    @classmethod
    def _annotate_mask_recursive(cls, obj, cond_probs, joint_probs):
        if isinstance(obj, dict):
            if "node_idx" in obj:
                n_idx = obj["node_idx"]
                is_joint_node = ("unit_node_idx" in obj) or ("tier0_node_idx" in obj)
                obj["prob"] = (
                    joint_probs.get(n_idx, 0.0) if is_joint_node else cond_probs.get(n_idx, 0.0)
                )
                obj["cond_prob"] = cond_probs.get(n_idx, 0.0)
            if "unit_node_idx" in obj:
                obj["unit_prob"] = joint_probs.get(obj["unit_node_idx"], 0.0)
            if "tier0_node_idx" in obj:
                obj["hex_prob"] = cond_probs.get(obj["tier0_node_idx"], 0.0)
                obj["facing_prob"] = cond_probs.get(obj.get("node_idx", -1), 0.0)
            if "end_node_idx" in obj:
                obj["end_prob"] = cond_probs.get(obj["end_node_idx"], 0.0)
            if "declare_node_idx" in obj:
                obj["declare_prob"] = cond_probs.get(obj["declare_node_idx"], 0.0)
            for v in obj.values():
                cls._annotate_mask_recursive(v, cond_probs, joint_probs)
        elif isinstance(obj, list):
            for item in obj:
                cls._annotate_mask_recursive(item, cond_probs, joint_probs)

    def compute_ui_action_probabilities(self, hetero_data, mask_tree):
        cond_probs, joint_probs = self._score_tree_recursive(hetero_data, chosen_seq=[])
        if not cond_probs:
            return []
        self._annotate_mask_recursive(mask_tree, cond_probs, joint_probs)
        if isinstance(mask_tree, dict) and "valid_paths" in mask_tree:
            return [p.get("prob", 0.0) for p in mask_tree["valid_paths"]]
        return {str(k): v for k, v in cond_probs.items()}

    def score_partial_weapon_trajectory(self, state_graph, mask_tree, hetero_data, partial_action):
        target_graph = state_graph if hasattr(state_graph, "node_types") else hetero_data
        chosen_seq = (
            list(partial_action.get("chosen_seq", [])) if isinstance(partial_action, dict) else []
        )

        if not chosen_seq and isinstance(partial_action, dict) and isinstance(mask_tree, dict):
            req_unit = partial_action.get(
                "selected_entity_id", partial_action.get("selected_entity_index")
            )
            req_twist = partial_action.get("twist")
            twist_dict = next(
                (
                    tw
                    for tw in mask_tree.get("valid_twists", [])
                    if (req_unit is None or tw.get("source_entity_index") == int(req_unit))
                    and (req_twist is None or int(tw.get("twist", 0)) == int(req_twist))
                ),
                None,
            )
            if twist_dict is not None and "unit_node_idx" in twist_dict and "node_idx" in twist_dict:
                if "declare_node_idx" in twist_dict and int(twist_dict["declare_node_idx"]) >= 0:
                    chosen_seq = [
                        twist_dict["unit_node_idx"],
                        twist_dict["declare_node_idx"],
                        twist_dict["node_idx"],
                    ]
                else:
                    chosen_seq = [twist_dict["unit_node_idx"], twist_dict["node_idx"]]
                atks = partial_action.get("attacks", [])
                if atks:
                    prim_t = int(atks[0].get("target_id", atks[0].get("target_entity_index", -1)))
                    t_dict = next(
                        (
                            tg
                            for tg in twist_dict.get("valid_targets", [])
                            if int(tg.get("target_entity_index", -1)) == prim_t
                        ),
                        None,
                    )
                    if t_dict is not None and "node_idx" in t_dict:
                        chosen_seq.append(int(t_dict["node_idx"]))
                        atk_by_wid = {
                            int(a.get("weapon_id", -1)): int(
                                a.get("target_id", a.get("target_entity_index", -1))
                            )
                            for a in atks
                            if isinstance(a, dict)
                        }
                        act_store = target_graph["action"]
                        p_idx = act_store.parent_idx
                        np_idx = act_store.next_parent_idx
                        at_id = act_store.action_type_id
                        rm = getattr(act_store, "raw_meta", None)
                        cur_parent = int(np_idx[chosen_seq[-1]].item())
                        remaining = dict(atk_by_wid)
                        while cur_parent >= 0 and remaining and rm is not None:
                            slot_nodes = (p_idx == cur_parent).nonzero(as_tuple=True)[0].tolist()
                            if not slot_nodes:
                                break
                            slot_wid = int(rm[slot_nodes[0], 3].item())
                            picked = None
                            if slot_wid in remaining:
                                want_t = remaining.pop(slot_wid)
                                for sn in slot_nodes:
                                    if (
                                        int(at_id[sn].item()) == StateParser.ACTION_WEAPON_ASSIGN_TARGET
                                        and int(rm[sn, 2].item()) == want_t
                                    ):
                                        picked = sn
                                        break
                            if picked is None:
                                for sn in slot_nodes:
                                    if int(at_id[sn].item()) == StateParser.ACTION_WEAPON_SKIP:
                                        picked = sn
                                        break
                            if picked is None:
                                break
                            chosen_seq.append(int(picked))
                            cur_parent = int(np_idx[picked].item())

        cond_probs, _ = self._score_tree_recursive(target_graph, chosen_seq=chosen_seq)
        return {str(k): v for k, v in cond_probs.items()}

    def get_action(
        self,
        hetero_data,
        mask_tree=None,
        deterministic: bool = False,
        beam_width: int = 3,
        return_step_log_probs: bool = False,
    ):
        """
        Single-graph inference / sampling entrypoint.
        Returns: `(response_dict, v_pred, probs, mu_log_prob)` (plus `mu_step_log_probs` if requested).
        """
        memory, x_dict = self.encoder(hetero_data)
        v_pred = self.compute_values(memory)

        if (
            "action" not in hetero_data.node_types
            or hetero_data["action"].x is None
            or hetero_data["action"].x.size(0) == 0
        ):
            empty_resp = {"selected_entity_id": -1, "selected_path_index": -1}
            if return_step_log_probs:
                return empty_resp, v_pred, torch.empty((0,)), 0.0, []
            return empty_resp, v_pred, torch.empty((0,)), 0.0

        e_actions = self.actor_pointer.compute_action_embeddings(x_dict, hetero_data)
        sample_out = self._sample_agnostic_trajectory(
            memory,
            e_actions,
            hetero_data,
            deterministic=deterministic,
            beam_width=beam_width,
            return_step_log_probs=return_step_log_probs,
        )
        if return_step_log_probs:
            chosen_seq_indices, mu_log_prob, mu_step_log_probs = sample_out
        else:
            chosen_seq_indices, mu_log_prob = sample_out
            mu_step_log_probs = []
        response_dict = self._decode_trajectory(hetero_data, chosen_seq_indices)
        probs = torch.empty((0,), device=memory.device)
        if return_step_log_probs:
            return response_dict, v_pred, probs, mu_log_prob, mu_step_log_probs
        return response_dict, v_pred, probs, mu_log_prob
