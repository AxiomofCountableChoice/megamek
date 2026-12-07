import math
import torch
import torch.nn as nn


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


class ActionConditionedPointer(nn.Module):
    """
    v2 Autoregressive Latent-Memory Pointer Actor (ARCHITECTURE.md §2.2):
      1. 3-Slot ActionMLP: e_{a_k} = ActionMLP(H_sourceUnit (+) H_targetNode (+) H_weapon (+) x_{a_k})
         binding source unit, target hex/unit, and weapon simultaneously without overwrite
         (unused slots with index < 0 are zero-masked).
      2. Dynamic Committed Heat Token: projects `[committed_heat/30, (unit_heat + committed_heat - heat_cap)/30]`
         and adds it to prior action tokens in the causal decoder sequence.
      3. True 2-layer causal `nn.TransformerDecoder` cross-attending directly over the fixed-size
         33-token Perceiver latent memory M_t = [Z_latent; z_ctx] (zero memory padding masks,
         single parallel GPU pass for all K teacher-forcing steps).
      4. Scaled Bilinear Pointer Scoring: Logits(zeta) = (1 / sqrt(d)) * s_k^T W_pointer e_zeta.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        action_feature_dim: int = 16,
        num_heads: int = 4,
        num_decoder_layers: int = 2,
        latent_dim: int | None = None,  # kept for backward-compat kwargs
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_feature_dim = action_feature_dim

        # 1. 3-Slot ActionMLP: H_sourceUnit (d) + H_targetNode (d) + H_weapon (d) + x_action (16)
        input_dim = hidden_dim * 3 + action_feature_dim
        self.action_mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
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
            or v1 (`target_hex_idx` / `target_unit_idx`)
          - Slot 3 (`H_weapon`): `target_weapon_idx` -> `weapon`
        Unused slots (`idx < 0`) remain zero vectors.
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

        # Slot 2: Target Node (Hex or Unit) — supports both v2 unified & v1 split attributes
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
        else:
            if hasattr(act_store, "target_hex_idx") and act_store.target_hex_idx is not None:
                h_idx = act_store.target_hex_idx
                _gather_into("hex", h_idx, h_idx >= 0, H_target_node)
            if hasattr(act_store, "target_unit_idx") and act_store.target_unit_idx is not None:
                u_idx = act_store.target_unit_idx
                _gather_into("unit", u_idx, u_idx >= 0, H_target_node)

        # Slot 3: Weapon (never overwrites Slot 2!)
        if hasattr(act_store, "target_weapon_idx") and act_store.target_weapon_idx is not None:
            w_idx = act_store.target_weapon_idx
            _gather_into("weapon", w_idx, w_idx >= 0, H_weapon)

        fused = torch.cat([H_source_unit, H_target_node, H_weapon, action_features.to(dtype)], dim=-1)
        return self.action_mlp(fused)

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
        Fast scaled bilinear pointer scoring:
          - `s_k`: `(1, d)` or `(N, d)`
          - `e_cands`: `(N, d)`
        Returns `logits` of shape `(N,)`.
        """
        if e_cands.size(0) == 0:
            return torch.empty((0,), device=s_k.device, dtype=s_k.dtype)
        q = torch.matmul(s_k, self.W_pointer)  # (1, d) or (N, d)
        return torch.sum(q * e_cands, dim=-1) / math.sqrt(self.hidden_dim)

    def score_batch_candidates(self, s_k: torch.Tensor, e_cands: torch.Tensor) -> torch.Tensor:
        """
        Vectorized batched bilinear scoring:
          - `s_k`: `(B, d)`
          - `e_cands`: `(B, C, d)`
        Returns `logits` of shape `(B, C)`.
        """
        q = torch.matmul(s_k, self.W_pointer)  # (B, d)
        return torch.bmm(e_cands, q.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.hidden_dim)
