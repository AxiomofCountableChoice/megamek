import math
import torch
import torch.nn as nn

_SQRT3 = math.sqrt(3.0)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class MoveCandidateUnitCrossAttention(nn.Module):
    """
    Entity-Preserving Edge-Conditioned Cross-Attention for Movement & Deployment Candidates
    (Bitter-Lesson Relational Actor, ARCHITECTURE.md §2.2).

    Replaces pooled hand-crafted enemy rollups in `action.x` with learned per-unit relational
    attention: every `MOVE_HEX` (at_id=1) and `MOVE_PATH` (at_id=2) candidate node `a`
    belonging to source unit `u` at hypothetical destination hex `h_a` (and optional final
    facing `f_a`) cross-attends over every live deployed unit `j != u` (both enemies and
    allies) using contextualized HGT+Perceiver embeddings `H_unit[j]` conditioned on exact
    11-dim SE(2)/R_180-invariant pairwise geometry `r_{a,j}` computed directly on GPU:
      0:  d(h_a, pos_j) / 24.0                (exact odd-q hex distance, clamped [0, 2])
      1:  (a_abs_elev - j_abs_elev) / 10.0    (surface elev for Hover/Infantry, seabed submerged)
      2:  can_see_eff                         (H1 vs H2 geometric LOS to enemy j; 0 if ally)
      3:  can_see_h1                          (Height-1/Hover surface LOS to enemy j; 0 if ally)
      4:  los_mod_eff                         ((los_mod / 4.0) * can_see_eff)
      5:  pcover_eff                          (has_partial_cover * (~is_h1))
      6:  sin(theta(h_a -> j) - f_a) * is_mp  (exact IdealHex relative bearing from candidate)
      7:  cos(theta(h_a -> j) - f_a) * is_mp  (exact IdealHex relative cosine from candidate)
      8:  sin(theta(j -> h_a) - f_j)          (exact IdealHex relative bearing from unit j)
      9:  cos(theta(j -> h_a) - f_j)          (exact IdealHex relative cosine from unit j)
      10: is_mp                               (1.0 for MOVE_PATH, 0.0 for MOVE_HEX)
    """

    REL_DIM = 11

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        rel_emb_dim: int = 32,
        chunk_size: int = 8192,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.rel_emb_dim = rel_emb_dim
        self.chunk_size = int(chunk_size)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_norm = nn.LayerNorm(hidden_dim)
        self.k_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.rel_mlp = nn.Sequential(
            nn.Linear(self.REL_DIM, max(rel_emb_dim * 2, 64)),
            nn.LayerNorm(max(rel_emb_dim * 2, 64)),
            nn.GELU(),
            nn.Linear(max(rel_emb_dim * 2, 64), rel_emb_dim),
        )
        # Factored head-wise edge projections (avoids materializing (M, U, H, d_h) edge tensors)
        self.W_rK = nn.Parameter(torch.empty(num_heads, self.head_dim, rel_emb_dim))
        self.W_rQ = nn.Parameter(torch.empty(num_heads, self.head_dim, rel_emb_dim))
        self.W_rV = nn.Parameter(torch.empty(num_heads, rel_emb_dim, self.head_dim))
        nn.init.xavier_uniform_(self.W_rK)
        nn.init.xavier_uniform_(self.W_rQ)
        nn.init.xavier_uniform_(self.W_rV)

        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        # Bounded-scale output LayerNorm matching decoder `out_norm` (ARCHITECTURE.md §1.1 / §2.2):
        # prevents cross-entropy BC from inflating ||e_a|| and causing bfloat16 logit cancellation.
        self.out_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def _coords_distance_gpu(
        ax: torch.Tensor, ay: torch.Tensor, bx: torch.Tensor, by: torch.Tensor
    ) -> torch.Tensor:
        """Exact GPU-vectorized MegaMek `Coords.distance` / `rust-sim::board::coords_distance`."""
        xd = (ax - bx).abs()
        a_odd = (ax & 1) != 0
        b_odd = (bx & 1) != 0
        yo = torch.div(xd, 2, rounding_mode="trunc") + ((~a_odd) & b_odd).long()
        y_min = ay - yo
        y_max = y_min + xd
        ym = torch.clamp(y_min - by, min=0) + torch.clamp(by - y_max, min=0)
        return xd + ym

    def forward(
        self,
        e_actions: torch.Tensor,
        node_embeddings_dict: dict,
        hetero_data,
    ) -> torch.Tensor:
        act_store = hetero_data["action"]
        at_id = getattr(act_store, "action_type_id", None)
        if at_id is None or e_actions.size(0) == 0:
            return e_actions
        if "unit" not in hetero_data.node_types or hetero_data["unit"].x is None:
            return e_actions
        total_U = int(hetero_data["unit"].x.size(0))
        if total_U == 0:
            return e_actions

        mv_mask = (at_id == 1) | (at_id == 2)
        if not bool(mv_mask.any().item()):
            return e_actions

        device = e_actions.device
        out_dtype = e_actions.dtype
        d = self.hidden_dim
        H = self.num_heads
        d_h = self.head_dim

        # Execute geometric cross-attention in float32 for exact R_180 & bfloat16 rho_t stability
        with torch.amp.autocast(device_type=device.type, enabled=False):
            e_act_f32 = e_actions.float()
            mv_idx = torch.nonzero(mv_mask, as_tuple=False).view(-1)
            unit_store = hetero_data["unit"]
            hex_store = hetero_data["hex"]
            total_H = int(hex_store.x.size(0)) if hex_store.x is not None else 0

            gc = hetero_data.global_context
            if gc.dim() == 1:
                gc = gc.unsqueeze(0)
            B = int(gc.size(0))

            u_ptr = (
                unit_store.ptr.long()
                if (hasattr(unit_store, "ptr") and unit_store.ptr is not None)
                else torch.tensor([0, total_U], device=device, dtype=torch.long)
            )
            u_batch = (
                unit_store.batch.long()
                if (hasattr(unit_store, "batch") and unit_store.batch is not None)
                else torch.zeros(total_U, device=device, dtype=torch.long)
            )
            h_ptr = (
                hex_store.ptr.long()
                if (hasattr(hex_store, "ptr") and hex_store.ptr is not None)
                else torch.tensor([0, total_H], device=device, dtype=torch.long)
            )
            act_b = (
                act_store.batch.long()
                if (hasattr(act_store, "batch") and act_store.batch is not None)
                else torch.zeros(e_act_f32.size(0), device=device, dtype=torch.long)
            )

            u_counts = u_ptr[1:] - u_ptr[:-1]
            U_max = int(u_counts.max().item())
            if U_max == 0:
                return e_actions
            h_counts = h_ptr[1:] - h_ptr[:-1]
            H_max = max(int(h_counts.max().item()), 1)

            u_loc_all = torch.arange(total_U, device=device, dtype=torch.long) - u_ptr[u_batch]

            # Differentiable dense unit embeddings (B, U_max, d) -> K, V, K_rQ
            H_unit = node_embeddings_dict["unit"].float()
            H_u_dense = torch.zeros((B, U_max, d), device=device, dtype=torch.float32).index_put(
                (u_batch, u_loc_all), H_unit
            )
            H_u_norm = self.k_norm(H_u_dense)
            K = self.k_proj(H_u_norm).view(B, U_max, H, d_h)
            V = self.v_proj(H_u_norm).view(B, U_max, H, d_h)
            K_rQ = torch.einsum("buhd,hde->buhe", K, self.W_rQ)

            # Detached pure-physics board/unit/LOS lookup tables (zero autograd overhead)
            with torch.no_grad():
                board_w = torch.round(gc[:, 10].float() * 32.0).long().clamp(min=1)
                board_h = torch.round(gc[:, 11].float() * 34.0).long().clamp(min=1)

                ux_raw = unit_store.x.float()
                hx_raw = hex_store.x.float() if total_H > 0 else torch.zeros((1, 16), device=device)
                max_h_glob = max(total_H - 1, 0)

                w_u = (board_w[u_batch] - 1).clamp(min=1).float()
                h_u = (board_h[u_batch] - 1).clamp(min=1).float()
                ux_int = torch.minimum(
                    torch.round((ux_raw[:, 1] + 1.0) * 0.5 * w_u).long().clamp(min=0),
                    board_w[u_batch] - 1,
                )
                uy_int = torch.minimum(
                    torch.round((ux_raw[:, 2] + 1.0) * 0.5 * h_u).long().clamp(min=0),
                    board_h[u_batch] - 1,
                )

                u_dep = (
                    (ux_raw[:, 99] > 0.5)
                    if ux_raw.size(1) > 99
                    else torch.ones(total_U, device=device, dtype=torch.bool)
                )
                u_alive_dep = (ux_raw[:, 20] < 0.5) & u_dep
                u_is_enemy = ux_raw[:, 0] < 0.5

                u_hidx_loc = (uy_int * board_w[u_batch] + ux_int).clamp(min=0)
                u_hidx_glob = (h_ptr[u_batch] + u_hidx_loc).clamp(0, max_h_glob)
                u_terr_elev = hx_raw[u_hidx_glob, 4]
                u_water_d = hx_raw[u_hidx_glob, 7] * 4.0
                u_is_surf = ux_raw[:, 33] > 0.5
                if ux_raw.size(1) > 93:
                    u_is_surf = u_is_surf | (ux_raw[:, 93] > 0.5)
                u_abs_elev = u_terr_elev - (u_water_d * 0.1) * (~u_is_surf).float()

                u_x_d = torch.zeros((B, U_max), device=device, dtype=torch.long)
                u_y_d = torch.zeros((B, U_max), device=device, dtype=torch.long)
                u_elev_d = torch.zeros((B, U_max), device=device, dtype=torch.float32)
                u_sinf_d = torch.zeros((B, U_max), device=device, dtype=torch.float32)
                u_cosf_d = torch.ones((B, U_max), device=device, dtype=torch.float32)
                u_valid_d = torch.zeros((B, U_max), device=device, dtype=torch.bool)
                u_enemy_d = torch.zeros((B, U_max), device=device, dtype=torch.bool)

                u_x_d[u_batch, u_loc_all] = ux_int
                u_y_d[u_batch, u_loc_all] = uy_int
                u_elev_d[u_batch, u_loc_all] = u_abs_elev
                u_sinf_d[u_batch, u_loc_all] = ux_raw[:, 3]
                u_cosf_d[u_batch, u_loc_all] = ux_raw[:, 4]
                u_valid_d[u_batch, u_loc_all] = u_alive_dep
                u_enemy_d[u_batch, u_loc_all] = u_is_enemy

                # Dense LOSThreat + partialCover lookup: [can_see_h2, can_see_h1, los_mod/4, has_pcover]
                los_table = torch.zeros((B, U_max, H_max, 4), device=device, dtype=torch.float32)
                if ("unit", "LOSThreat", "hex") in hetero_data.edge_types:
                    lt_store = hetero_data["unit", "LOSThreat", "hex"]
                    lt_ei = lt_store.edge_index
                    if lt_ei is not None and lt_ei.numel() > 0:
                        ug = lt_ei[0].long()
                        hg = lt_ei[1].long()
                        eb = u_batch[ug]
                        ul = (ug - u_ptr[eb]).clamp(0, U_max - 1)
                        hl = (hg - h_ptr[eb]).clamp(0, H_max - 1)
                        lt_ea = getattr(lt_store, "edge_attr", None)
                        if lt_ea is not None and lt_ea.size(0) == lt_ei.size(1):
                            ea_f = lt_ea.float()
                            los_table[eb, ul, hl, 2] = ea_f[:, 2]
                            if ea_f.size(1) >= 6:
                                los_table[eb, ul, hl, 0] = ea_f[:, 4]
                                los_table[eb, ul, hl, 1] = ea_f[:, 5]
                            else:
                                los_table[eb, ul, hl, 0] = 1.0
                                los_table[eb, ul, hl, 1] = 1.0
                        else:
                            los_table[eb, ul, hl, 0] = 1.0
                            los_table[eb, ul, hl, 1] = 1.0
                if ("unit", "partialCover", "hex") in hetero_data.edge_types:
                    pc_ei = hetero_data["unit", "partialCover", "hex"].edge_index
                    if pc_ei is not None and pc_ei.numel() > 0:
                        pug = pc_ei[0].long()
                        phg = pc_ei[1].long()
                        pb = u_batch[pug]
                        pul = (pug - u_ptr[pb]).clamp(0, U_max - 1)
                        phl = (phg - h_ptr[pb]).clamp(0, H_max - 1)
                        los_table[pb, pul, phl, 3] = 1.0

                j_arange = torch.arange(U_max, device=device, dtype=torch.long).unsqueeze(0)

            out_parts = []
            M_tot = int(mv_idx.size(0))
            act_x_all = act_store.x.float()
            src_u_all = act_store.source_unit_idx.long()
            tgt_h_all = act_store.target_node_idx.long()

            for s in range(0, M_tot, self.chunk_size):
                sl_idx = mv_idx[s : s + self.chunk_size]
                M = int(sl_idx.size(0))
                b_m = act_b[sl_idx]

                with torch.no_grad():
                    raw_src = src_u_all[sl_idx]
                    src_u_loc = raw_src.clamp(0, U_max - 1)
                    src_u_glob = (u_ptr[b_m] + src_u_loc).clamp(0, total_U - 1)
                    h_loc = tgt_h_all[sl_idx].clamp(0, H_max - 1)
                    h_glob = (h_ptr[b_m] + h_loc).clamp(0, max_h_glob)
                    is_mp = at_id[sl_idx] == 2
                    is_mp_f = is_mp.float().unsqueeze(1)

                    w_m = board_w[b_m]
                    hx_m = (h_loc % w_m).unsqueeze(1)
                    hy_m = (h_loc // w_m).unsqueeze(1)
                    ux_j = u_x_d[b_m]
                    uy_j = u_y_d[b_m]

                    dist = self._coords_distance_gpu(hx_m, hy_m, ux_j, uy_j).float()
                    d_zero = dist == 0.0

                    # Exact MegaMek IdealHex direction vector (sin_aj, cos_aj) from h_m -> u_j
                    vx = (ux_j - hx_m).float() * _SQRT3
                    vy = -((uy_j - hy_m).float() * 2.0 + ((ux_j & 1) - (hx_m & 1)).float())
                    norm = torch.hypot(vx, vy).clamp(min=1e-6)
                    sin_aj = vx / norm
                    cos_aj = vy / norm

                    # Candidate-frame relative angle (MOVE_PATH only; zeroed on MOVE_HEX)
                    sin_fa = act_x_all[sl_idx, 12].unsqueeze(1)
                    cos_fa = act_x_all[sl_idx, 13].unsqueeze(1)
                    sin_rel_aj = (
                        torch.where(d_zero, torch.zeros_like(sin_aj), sin_aj * cos_fa - cos_aj * sin_fa)
                        * is_mp_f
                    )
                    cos_rel_aj = (
                        torch.where(d_zero, torch.ones_like(cos_aj), cos_aj * cos_fa + sin_aj * sin_fa)
                        * is_mp_f
                    )

                    # Unit j's hull-facing relative angle to candidate hex h_m
                    sin_fj = u_sinf_d[b_m]
                    cos_fj = u_cosf_d[b_m]
                    sin_ja = -sin_aj
                    cos_ja = -cos_aj
                    sin_rel_ja = torch.where(
                        d_zero, torch.zeros_like(sin_ja), sin_ja * cos_fj - cos_ja * sin_fj
                    )
                    cos_rel_ja = torch.where(
                        d_zero, torch.ones_like(cos_ja), cos_ja * cos_fj + sin_ja * sin_fj
                    )

                    # Elevation difference (a_abs_elev - j_abs_elev) / 10.0
                    a_terr_elev = hx_raw[h_glob, 4]
                    a_water_d = hx_raw[h_glob, 7] * 4.0
                    a_is_surf = ux_raw[src_u_glob, 33] > 0.5
                    if ux_raw.size(1) > 93:
                        a_is_surf = a_is_surf | (ux_raw[src_u_glob, 93] > 0.5)
                    a_abs_elev = (a_terr_elev - (a_water_d * 0.1) * (~a_is_surf).float()).unsqueeze(1)
                    delev = a_abs_elev - u_elev_d[b_m]

                    # Exact Height-1 / Height-2 LOS & Partial Cover lookup
                    cand_los = los_table[b_m, :, h_loc]  # (M, U_max, 4)
                    u_veh_or_inf = (ux_raw[src_u_glob, 32] > 0.5) | (ux_raw[src_u_glob, 33] > 0.5)
                    ends_prone = is_mp & (act_x_all[sl_idx, 17] > 0.5)
                    is_h1 = (u_veh_or_inf | ends_prone).unsqueeze(1)
                    same_hex_enemy = d_zero & u_enemy_d[b_m]

                    los_h2 = torch.where(same_hex_enemy, torch.ones_like(dist), cand_los[:, :, 0])
                    los_h1 = torch.where(same_hex_enemy, torch.ones_like(dist), cand_los[:, :, 1])
                    can_see_eff = torch.where(is_h1, los_h1, los_h2)
                    los_mod_eff = (
                        torch.where(same_hex_enemy, torch.zeros_like(dist), cand_los[:, :, 2])
                        * can_see_eff
                    )
                    pcover_eff = (
                        torch.where(same_hex_enemy, torch.zeros_like(dist), cand_los[:, :, 3])
                        * (~is_h1).float()
                    )

                    r_aj = torch.stack(
                        [
                            (dist / 24.0).clamp(0.0, 2.0),
                            delev,
                            can_see_eff,
                            los_h1,
                            los_mod_eff,
                            pcover_eff,
                            sin_rel_aj,
                            cos_rel_aj,
                            sin_rel_ja,
                            cos_rel_ja,
                            is_mp_f.expand(-1, U_max),
                        ],
                        dim=-1,
                    )

                    key_valid = u_valid_d[b_m] & (j_arange != raw_src.unsqueeze(1))
                    has_any_key = key_valid.any(dim=1)
                    safe_mask = key_valid.clone()
                    safe_mask[~has_any_key, 0] = True

                e_sl = e_act_f32[sl_idx]
                Q = self.q_proj(self.q_norm(e_sl)).view(M, H, d_h)
                r_emb = self.rel_mlp(r_aj)  # (M, U_max, d_r)

                K_m = K[b_m]
                V_m = V[b_m]
                K_rQ_m = K_rQ[b_m]

                Q_rK = torch.einsum("mhd,hde->mhe", Q, self.W_rK)
                s_qk = torch.einsum("mhd,muhd->muh", Q, K_m)
                s_qr = torch.einsum("mhe,mue->muh", Q_rK, r_emb)
                s_kr = torch.einsum("muhe,mue->muh", K_rQ_m, r_emb)
                scores = (s_qk + s_qr + s_kr) * self.scale
                scores = scores.masked_fill(~safe_mask.unsqueeze(-1), -1e9)

                attn = torch.softmax(scores, dim=1)
                attn = attn * key_valid.float().unsqueeze(-1)

                z_v = torch.einsum("muh,muhd->mhd", attn, V_m)
                r_agg = torch.einsum("muh,mue->mhe", attn, r_emb)
                z_r = torch.einsum("mhe,hed->mhd", r_agg, self.W_rV)
                attn_out = self.out_proj((z_v + z_r).reshape(M, d)) * has_any_key.float().unsqueeze(-1)

                e_mid = e_sl + attn_out
                e_new = self.out_norm(e_mid + self.ffn(self.ffn_norm(e_mid)))
                out_parts.append(e_new)

            mv_out = torch.cat(out_parts, dim=0) if len(out_parts) > 1 else out_parts[0]
            out = e_act_f32.clone()
            out[mv_idx] = mv_out
        return out.to(out_dtype)


class ActionConditionedPointer(nn.Module):
    """
    Autoregressive Latent-Memory Pointer Actor (ARCHITECTURE.md §2.2):
      1. 3-Slot ActionMLP: e_{a_k} = ActionMLP(H_sourceUnit (+) H_targetNode (+) H_weapon (+) x_{a_k})
         binding source unit, target hex/unit, and weapon simultaneously without overwrite
         (unused slots with index < 0 are zero-masked) over pure atomic 18-dim `x_{a_k}`.
      2. Entity-Preserving `MoveCandidateUnitCrossAttention`: enriches every `MOVE_HEX` and
         `MOVE_PATH` candidate embedding via learned edge-conditioned cross-attention over
         all live deployed units conditioned on exact SE(2)/R_180-invariant pairwise geometry.
      3. Dynamic Committed Heat Token: projects `[committed_heat/30, (unit_heat + committed_heat - heat_cap)/30]`
         and adds it to prior action tokens in the causal decoder sequence.
      4. 2-layer causal `nn.TransformerDecoder` cross-attending directly over the fixed-size
         Perceiver latent memory M_t = [Z_latent; z_ctx] (zero memory padding masks,
         single parallel GPU pass for all K teacher-forcing steps).
      5. Scaled Bilinear Pointer Scoring: Logits(zeta) = (1 / sqrt(d)) * s_k^T W_pointer e_zeta.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        action_feature_dim: int = 18,
        num_heads: int = 4,
        num_decoder_layers: int = 2,
        use_move_unit_cross_attn: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_feature_dim = action_feature_dim
        self.use_move_unit_cross_attn = bool(use_move_unit_cross_attn)

        # 1. 3-Slot ActionMLP: H_sourceUnit (d) + H_targetNode (d) + H_weapon (d) + x_action (18)
        input_dim = hidden_dim * 3 + action_feature_dim
        self.action_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 1b. Entity-Preserving Movement/Deployment Candidate <-> Live Unit Cross-Attention
        self.move_unit_cross_attn = (
            MoveCandidateUnitCrossAttention(hidden_dim=hidden_dim, num_heads=num_heads)
            if self.use_move_unit_cross_attn
            else None
        )

        # 2. Dynamic Committed Heat Token Projection (2-dim -> d)
        self.heat_proj = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # 3. Learned <START> token + 2-Layer Pre-Norm Causal TransformerDecoder over M_t (33 tokens)
        self.start_token = nn.Parameter(torch.empty(1, 1, hidden_dim))
        nn.init.normal_(self.start_token, std=0.02)
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=128)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Scaled Bilinear Pointer Projection
        self.W_pointer = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.W_pointer)

    def compute_action_embeddings(self, node_embeddings_dict, hetero_data) -> torch.Tensor:
        """
        Computes `e_{a_k}` for every node in `hetero_data['action']` via 3-slot node binding:
          - Slot 1 (`H_source_unit`): `source_unit_idx` -> `unit`
          - Slot 2 (`H_target_node`): v2 (`target_node_idx` + `target_node_kind`: 1=hex, 2=unit)
          - Slot 3 (`H_weapon`): `target_weapon_idx` -> `weapon`
        Unused slots (`idx < 0`) remain zero vectors. When `use_move_unit_cross_attn=True`,
        refines `MOVE_HEX` and `MOVE_PATH` embeddings via `MoveCandidateUnitCrossAttention`.
        """
        device = node_embeddings_dict["hex"].device
        if (
            "action" not in hetero_data.node_types
            or hetero_data["action"].x is None
            or hetero_data["action"].x.size(0) == 0
        ):
            return torch.empty((0, self.hidden_dim), device=device)

        act_store = hetero_data["action"]
        action_features = act_store.x  # (num_actions, action_feature_dim)
        num_actions = action_features.size(0)
        act_batch = (
            act_store.batch
            if hasattr(act_store, "batch") and act_store.batch is not None
            else None
        )

        dtype = node_embeddings_dict["hex"].dtype
        H_source_unit = torch.zeros((num_actions, self.hidden_dim), device=device, dtype=dtype)
        H_target_node = torch.zeros((num_actions, self.hidden_dim), device=device, dtype=dtype)
        H_weapon = torch.zeros((num_actions, self.hidden_dim), device=device, dtype=dtype)

        def _gather_into(node_type: str, idx: torch.Tensor, mask: torch.Tensor, dest: torch.Tensor):
            max_idx = node_embeddings_dict[node_type].size(0) - 1
            if not mask.any() or max_idx < 0:
                return
            node_store = hetero_data[node_type]
            if (
                act_batch is not None
                and hasattr(node_store, "ptr")
                and node_store.ptr is not None
            ):
                batch_offset = node_store.ptr[act_batch[mask]]
            else:
                batch_offset = 0
            valid_idx = torch.clamp(idx[mask].long() + batch_offset, 0, max_idx)
            dest[mask] = node_embeddings_dict[node_type][valid_idx].to(dtype)

        # Slot 1: Source Unit
        if hasattr(act_store, "source_unit_idx") and act_store.source_unit_idx is not None:
            idx = act_store.source_unit_idx
            _gather_into("unit", idx, idx >= 0, H_source_unit)

        # Slot 2: Target Node (Hex or Unit via unified v2.1 target_node_idx + target_node_kind)
        if (
            hasattr(act_store, "target_node_idx")
            and act_store.target_node_idx is not None
            and hasattr(act_store, "target_node_kind")
            and act_store.target_node_kind is not None
        ):
            t_idx = act_store.target_node_idx
            t_kind = act_store.target_node_kind
            _gather_into("hex", t_idx, (t_idx >= 0) & (t_kind == 1), H_target_node)
            _gather_into("unit", t_idx, (t_idx >= 0) & (t_kind == 2), H_target_node)

        # Slot 3: Weapon (never overwrites Slot 2!)
        if hasattr(act_store, "target_weapon_idx") and act_store.target_weapon_idx is not None:
            w_idx = act_store.target_weapon_idx
            _gather_into("weapon", w_idx, w_idx >= 0, H_weapon)

        fused = torch.cat([H_source_unit, H_target_node, H_weapon, action_features.to(dtype)], dim=-1)
        e_actions = self.action_mlp(fused)
        if self.move_unit_cross_attn is not None:
            e_actions = self.move_unit_cross_attn(e_actions, node_embeddings_dict, hetero_data)
        return e_actions

    def decode_all_steps(
        self,
        memory: torch.Tensor,
        history_embeddings: torch.Tensor | None = None,
        heat_feats: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parallel causal decoding over fixed 33-token latent memory `M_t`:
          - `memory`: `(B, M, d)`
          - `history_embeddings`: optional `(B, L, d)` chosen action embeddings `[e_{a_0}, ..., e_{a_{L-1}}]`
          - `heat_feats`: optional `(B, L, 2)` dynamic committed heat covariates aligned with history
          - `tgt_key_padding_mask`: optional `(B, 1 + L)` bool mask (`True` = pad)
        Returns:
          - `states`: `(B, 1 + L, d)` where `states[:, k, :]` is decoder state `s_k` ready to score
            candidates at step `k` (so `states[:, 0, :]` scores `SELECT_UNIT` at step 0).
        """
        batch_size = memory.size(0)
        start = self.start_token.expand(batch_size, 1, -1)

        if history_embeddings is None or history_embeddings.size(1) == 0:
            tgt = start
        else:
            hist = history_embeddings
            if heat_feats is not None:
                hist = hist + self.heat_proj(heat_feats)
            tgt = torch.cat([start, hist], dim=1)

        seq_len = tgt.size(1)
        tgt = self.pos_encoder(tgt)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=memory.device),
            diagonal=1,
        )
        decoded = self.transformer_decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            tgt_is_causal=True,
        )
        return self.out_norm(decoded)

    def decode_step(
        self,
        memory: torch.Tensor,
        history_embeddings: torch.Tensor | None = None,
        heat_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-step autoregressive helper returning `s_k` of shape `(B, d)`."""
        states = self.decode_all_steps(
            memory=memory,
            history_embeddings=history_embeddings,
            heat_feats=heat_feats,
        )
        return states[:, -1, :]

    def score_candidates(self, s_k: torch.Tensor, e_cands: torch.Tensor) -> torch.Tensor:
        """
        Fast scaled bilinear pointer scoring (computed in float32 for exact log-prob stability):
          - `s_k`: `(1, d)` or `(N, d)`
          - `e_cands`: `(N, d)`
        Returns `logits` of shape `(N,)`.
        """
        if e_cands.size(0) == 0:
            return torch.empty((0,), device=s_k.device, dtype=torch.float32)
        q = torch.matmul(s_k.float(), self.W_pointer.float())  # (1, d) or (N, d)
        return torch.sum(q * e_cands.float(), dim=-1) / math.sqrt(self.hidden_dim)

    def score_batch_candidates(self, s_k: torch.Tensor, e_cands: torch.Tensor) -> torch.Tensor:
        """
        Vectorized batched bilinear scoring (computed in float32 for exact log-prob stability):
          - `s_k`: `(B, d)`
          - `e_cands`: `(B, C, d)`
        Returns `logits` of shape `(B, C)`.
        """
        q = torch.matmul(s_k.float(), self.W_pointer.float())  # (B, d)
        return torch.bmm(e_cands.float(), q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.hidden_dim)
