import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as _ckpt
from torch_geometric.utils import to_dense_batch

# Canonical 28 bidirectional HGT edge types matching schema/state_schema.json
DEFAULT_METADATA = (
    ["hex", "unit", "weapon"],
    [
        ("hex", "hexAdj_0", "hex"),
        ("hex", "hexAdj_1", "hex"),
        ("hex", "hexAdj_2", "hex"),
        ("hex", "hexAdj_3", "hex"),
        ("hex", "hexAdj_4", "hex"),
        ("hex", "hexAdj_5", "hex"),
        ("unit", "occupies", "hex"),
        ("hex", "occupied_by", "unit"),
        ("weapon", "equips", "unit"),
        ("unit", "equipped_with", "weapon"),
        ("weapon", "targeted", "unit"),
        ("unit", "moveTypeTMM_0", "hex"),
        ("unit", "moveTypeTMM_1", "hex"),
        ("unit", "moveTypeTMM_2", "hex"),
        ("unit", "moveTypeTMM_3", "hex"),
        ("unit", "moveTypeTMM_4", "hex"),
        ("hex", "reachableTMM_0", "unit"),
        ("hex", "reachableTMM_1", "unit"),
        ("hex", "reachableTMM_2", "unit"),
        ("hex", "reachableTMM_3", "unit"),
        ("hex", "reachableTMM_4", "unit"),
        ("unit", "movementThreat", "hex"),
        ("hex", "threatenedByMove", "unit"),
        ("unit", "LOSThreat", "hex"),
        ("hex", "threatenedByLOS", "unit"),
        ("unit", "LOSTarget", "unit"),
        ("unit", "partialCover", "hex"),
        ("hex", "providesCoverAgainst", "unit"),
    ],
)

DEFAULT_FEATURE_DIMS = {"hex": 16, "unit": 100, "weapon": 23}
DEFAULT_CONTEXT_DIM = 12
DEFAULT_EDGE_ATTR_DIMS = {
    ("unit", "LOSTarget", "unit"): 7,
    ("unit", "LOSThreat", "hex"): 7,
    ("hex", "threatenedByLOS", "unit"): 7,
}


class ResidualHGTLayer(nn.Module):
    """
    Symmetry-Preserving Pre-Norm Residual Heterogeneous Graph Transformer layer (ARCHITECTURE.md §2.1):
      - Per-node-type Pre-Norm + K/Q/V projection (computed once per node type).
      - Fused R_180-Equivariant Shared-Base Hex Adjacency: `hexAdj_0..5` share ONE hex-lattice kernel
        (`hex_adj_att`, `hex_adj_msg`, `hex_adj_pri`) plus an exact R_180-invariant double-angle
        hex-axis embedding `[cos(2*(d%3)*pi/3), sin(2*(d%3)*pi/3)]` executed in ONE fused batched
        tensor pass across all 6 hex directions (eliminating 30 redundant kernel launches/forward).
      - SE(2)-Invariant Edge-Attribute Conditioning: `LOSTarget` (7-dim) and
        `LOSThreat`/`threatenedByLOS` (4-dim) inject exact relative distance, elevation delta,
        LOS modifier, firing-arc, and target-aspect geometry into attention & messages.
      - Exact per-destination segmented softmax across all incoming edge types + `W_{A-tau}` + residual.
    """

    def __init__(
        self,
        hidden_dim: int,
        metadata,
        heads: int = 4,
        edge_attr_dims=None,
        relation_degree_norm: bool = True,
    ):
        super().__init__()
        self.node_types = list(metadata[0])
        self.edge_types = list(metadata[1])
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads
        assert self.head_dim * heads == hidden_dim, "hidden_dim must be divisible by heads"
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.edge_attr_dims = dict(DEFAULT_EDGE_ATTR_DIMS if edge_attr_dims is None else edge_attr_dims)
        self.relation_degree_norm = bool(relation_degree_norm)

        self.norms = nn.ModuleDict({nt: nn.LayerNorm(hidden_dim) for nt in self.node_types})
        self.kqv_lin = nn.ModuleDict(
            {nt: nn.Linear(hidden_dim, hidden_dim * 3) for nt in self.node_types}
        )
        self.out_lin = nn.ModuleDict({nt: nn.Linear(hidden_dim, hidden_dim) for nt in self.node_types})

        # C_6 shared-base hex adjacency kernel + smooth 2D compass direction projection
        self.hex_adj_att = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
        self.hex_adj_msg = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
        self.hex_adj_pri = nn.Parameter(torch.ones(heads))
        nn.init.xavier_uniform_(self.hex_adj_att)
        nn.init.xavier_uniform_(self.hex_adj_msg)
        if self.relation_degree_norm:
            self.hex_adj_bias = nn.Parameter(torch.zeros(heads))
        self.hex_dir_att_proj = nn.Linear(2, heads, bias=False)
        self.hex_dir_msg_proj = nn.Linear(2, hidden_dim, bias=False)
        nn.init.zeros_(self.hex_dir_att_proj.weight)
        nn.init.zeros_(self.hex_dir_msg_proj.weight)
        # R_180-invariant double-angle hex-axis basis: (d + 3) mod 6 maps identically to d % 3,
        # preserving all 3 hex corridor axes (N-S, NE-SW, NW-SE) with exact bit-for-bit R_180 symmetry!
        hex_dirs = torch.tensor(
            [
                [math.cos(2.0 * (d % 3) * math.pi / 3.0), math.sin(2.0 * (d % 3) * math.pi / 3.0)]
                for d in range(6)
            ],
            dtype=torch.float32,
        )
        self.register_buffer("hex_dir_vecs", hex_dirs)

        self.rel_att = nn.ParameterDict()
        self.rel_msg = nn.ParameterDict()
        self.rel_pri = nn.ParameterDict()
        self.rel_bias = nn.ParameterDict()
        self.edge_att_proj = nn.ModuleDict()
        self.edge_msg_proj = nn.ModuleDict()

        for et in self.edge_types:
            key = "__".join(et)
            if et[0] == "hex" and et[2] == "hex" and et[1].startswith("hexAdj_"):
                continue
            wa = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
            wm = nn.Parameter(torch.empty(heads, self.head_dim, self.head_dim))
            nn.init.xavier_uniform_(wa)
            nn.init.xavier_uniform_(wm)
            self.rel_att[key] = wa
            self.rel_msg[key] = wm
            self.rel_pri[key] = nn.Parameter(torch.ones(heads))
            if self.relation_degree_norm:
                self.rel_bias[key] = nn.Parameter(torch.zeros(heads))
            if et in self.edge_attr_dims:
                d_e = int(self.edge_attr_dims[et])
                ea_att = nn.Linear(d_e, heads)
                ea_msg = nn.Linear(d_e, hidden_dim)
                nn.init.zeros_(ea_att.bias)
                nn.init.zeros_(ea_msg.bias)
                self.edge_att_proj[key] = ea_att
                self.edge_msg_proj[key] = ea_msg

    @staticmethod
    def fuse_hex_adj_edges(edge_index_dict):
        """Pack all present `hexAdj_0..5` edge lists into ONE `(src, dst, dir_idx)` triple."""
        src_parts = []
        dst_parts = []
        dir_parts = []
        for d in range(6):
            ei = edge_index_dict.get(("hex", f"hexAdj_{d}", "hex"))
            if ei is not None and ei.numel() > 0:
                src_parts.append(ei[0])
                dst_parts.append(ei[1])
                dir_parts.append(torch.full((ei.size(1),), d, dtype=torch.long, device=ei.device))
        if not src_parts:
            return None
        return (
            torch.cat(src_parts, dim=0),
            torch.cat(dst_parts, dim=0),
            torch.cat(dir_parts, dim=0),
        )

    def forward(self, x_dict, edge_index_dict, edge_attr_dict=None, fused_hex_adj=None):
        H, D = self.heads, self.head_dim
        k_d, q_d, v_d = {}, {}, {}
        for nt in self.node_types:
            h = x_dict[nt]
            if h.size(0) > 0:
                kqv = self.kqv_lin[nt](self.norms[nt](h)).view(-1, 3, H, D)
                k_d[nt], q_d[nt], v_d[nt] = kqv[:, 0], kqv[:, 1], kqv[:, 2]
            else:
                empty = h.new_empty((0, H, D))
                k_d[nt] = q_d[nt] = v_d[nt] = empty

        # Compute edge-specific attention scores & messages only over present edges
        dst_buckets = {nt: ([], [], []) for nt in self.node_types}

        # 1. Single fused batched pass over ALL hexAdj_0..5 edges
        hex_pack = fused_hex_adj if fused_hex_adj is not None else self.fuse_hex_adj_edges(edge_index_dict)
        if hex_pack is not None and k_d["hex"].size(0) > 0:
            h_src, h_dst, h_dir = hex_pack
            k_e = k_d["hex"][h_src]  # (E_hex, H, D)
            q_e = q_d["hex"][h_dst]
            v_e = v_d["hex"][h_src]
            dir_vecs_t = self.hex_dir_vecs.to(dtype=k_e.dtype)
            att_bias_6 = self.hex_dir_att_proj(dir_vecs_t)  # (6, H)
            msg_bias_6 = self.hex_dir_msg_proj(dir_vecs_t).view(6, H, D)  # (6, H, D)
            kw = torch.einsum("ehd,hdk->ehk", k_e, self.hex_adj_att)
            score = (kw * q_e).sum(dim=-1) * self.hex_adj_pri * self.scale + att_bias_6[h_dir]
            if self.relation_degree_norm:
                n_hex = k_d["hex"].size(0)
                deg_h = torch.zeros((n_hex,), device=h_dst.device, dtype=torch.float32)
                deg_h.scatter_add_(0, h_dst, torch.ones((h_dst.size(0),), device=h_dst.device, dtype=torch.float32))
                log_deg_h = deg_h.clamp(min=1.0).log()[h_dst].unsqueeze(-1).to(score.dtype)
                score = score + self.hex_adj_bias - log_deg_h
            msg = torch.einsum("ehd,hdk->ehk", v_e, self.hex_adj_msg) + msg_bias_6[h_dir]
            dst_buckets["hex"][0].append(h_dst)
            dst_buckets["hex"][1].append(score)
            dst_buckets["hex"][2].append(msg)

        # 2. Remaining typed heterogeneous edges
        for et in self.edge_types:
            src_t, rel_name, dst_t = et
            if src_t == "hex" and dst_t == "hex" and rel_name.startswith("hexAdj_"):
                continue
            ei = edge_index_dict.get(et)
            if ei is None or ei.numel() == 0:
                continue
            if k_d[src_t].size(0) == 0 or q_d[dst_t].size(0) == 0:
                continue
            src_idx, dst_idx = ei[0], ei[1]
            k_e = k_d[src_t][src_idx]  # (E, H, D)
            q_e = q_d[dst_t][dst_idx]  # (E, H, D)
            v_e = v_d[src_t][src_idx]  # (E, H, D)

            key = "__".join(et)
            kw = torch.einsum("ehd,hdk->ehk", k_e, self.rel_att[key])
            score = (kw * q_e).sum(dim=-1) * self.rel_pri[key] * self.scale  # (E, H)
            msg = torch.einsum("ehd,hdk->ehk", v_e, self.rel_msg[key])  # (E, H, D)
            if edge_attr_dict is not None and key in self.edge_att_proj:
                ea = edge_attr_dict.get(et)
                if ea is not None and ea.size(0) == src_idx.size(0):
                    ea_t = ea.to(dtype=k_e.dtype)
                    score = score + self.edge_att_proj[key](ea_t)
                    msg = msg + self.edge_msg_proj[key](ea_t).view(-1, H, D)
            if self.relation_degree_norm:
                n_dst = q_d[dst_t].size(0)
                deg_r = torch.zeros((n_dst,), device=dst_idx.device, dtype=torch.float32)
                deg_r.scatter_add_(0, dst_idx, torch.ones((dst_idx.size(0),), device=dst_idx.device, dtype=torch.float32))
                log_deg_r = deg_r.clamp(min=1.0).log()[dst_idx].unsqueeze(-1).to(score.dtype)
                score = score + self.rel_bias[key] - log_deg_r

            dst_buckets[dst_t][0].append(dst_idx)
            dst_buckets[dst_t][1].append(score)
            dst_buckets[dst_t][2].append(msg)

        res = {}
        for nt in self.node_types:
            h_prev = x_dict[nt]
            n = h_prev.size(0)
            idx_list, sc_list, msg_list = dst_buckets[nt]
            if n == 0 or not idx_list:
                res[nt] = h_prev
                continue

            dst_all = torch.cat(idx_list, dim=0)  # (E_tot,)
            sc_all = torch.cat(sc_list, dim=0).float()  # (E_tot, H)
            msg_all = torch.cat(msg_list, dim=0)  # (E_tot, H, D)

            dst_h = dst_all.unsqueeze(-1).expand(-1, H)
            max_s = torch.full((n, H), -1e9, device=h_prev.device, dtype=torch.float32)
            max_s = max_s.scatter_reduce(0, dst_h, sc_all, reduce="amax", include_self=False)
            exp_s = (sc_all - max_s[dst_all]).exp()
            sum_s = torch.zeros((n, H), device=h_prev.device, dtype=torch.float32)
            sum_s = sum_s.scatter_add(0, dst_h, exp_s)
            attn = (exp_s / sum_s[dst_all].clamp(min=1e-12)).to(msg_all.dtype)

            weighted = msg_all * attn.unsqueeze(-1)
            agg = torch.zeros((n, H, D), device=h_prev.device, dtype=msg_all.dtype)
            agg = agg.scatter_add(0, dst_all.view(-1, 1, 1).expand(-1, H, D), weighted)
            delta = F.gelu(self.out_lin[nt](agg.reshape(n, H * D)))
            res[nt] = h_prev + delta
        return res


class LatentSelfAttnBlock(nn.Module):
    """Pre-Norm Transformer block operating over the compact K x d Perceiver latents."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, ffn_mult: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * ffn_mult),
            nn.GELU(),
            nn.Linear(hidden_dim * ffn_mult, hidden_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = self.norm1(z)
        attn_out, _ = self.attn(z_norm, z_norm, z_norm, need_weights=False)
        z = z + attn_out
        z = z + self.ffn(self.norm2(z))
        return z


class PerceiverRPWBlock(nn.Module):
    """
    Full-Board Perceiver Read-Process-Write block (ARCHITECTURE.md §2.1):
      - Read: K learnable latent queries attend across ALL board nodes (hex U unit U weapon)
              in linear O(K * N_all) time.
      - Process: `num_process_layers` dense K x K latent self-attention blocks.
      - Write (optional, interstitial blocks): gated residual cross-attention broadcasting
              global tactical context back into the exact original hex/unit/weapon nodes
              without modifying graph topology or edges.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_latent_queries: int = 32,
        num_heads: int = 4,
        num_process_layers: int = 2,
        write_back: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_latent_queries = num_latent_queries
        self.write_back = write_back

        self.latent_queries = nn.Parameter(torch.empty(num_latent_queries, hidden_dim))
        nn.init.normal_(self.latent_queries, std=0.02)

        # Read cross-attention (Q=latents, KV=H_all)
        self.read_q_norm = nn.LayerNorm(hidden_dim)
        self.read_kv_norm = nn.LayerNorm(hidden_dim)
        self.read_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.read_ffn_norm = nn.LayerNorm(hidden_dim)
        self.read_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # Process self-attention stack over K latents
        self.process_blocks = nn.ModuleList(
            [LatentSelfAttnBlock(hidden_dim, num_heads=num_heads) for _ in range(num_process_layers)]
        )

        if write_back:
            self.write_q_norm = nn.LayerNorm(hidden_dim)
            self.write_kv_norm = nn.LayerNorm(hidden_dim)
            self.write_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim, num_heads=num_heads, batch_first=True
            )
            # Per-node-type learnable residual gates initialized small for smooth early gradient flow
            self.write_gate = nn.ParameterDict(
                {
                    "hex": nn.Parameter(torch.tensor(0.1)),
                    "unit": nn.Parameter(torch.tensor(0.1)),
                    "weapon": nn.Parameter(torch.tensor(0.1)),
                }
            )

    def forward(
        self,
        x_dict,
        node_type_emb: nn.ParameterDict,
        batch_vecs,
        batch_size: int,
    ):
        device = x_dict["hex"].device

        # Vectorized pack of ALL board nodes (hex U unit U weapon) via to_dense_batch
        dense_parts = []
        valid_masks = []
        type_slices = {}
        offset = 0

        for nt in ("hex", "unit", "weapon"):
            h = x_dict[nt]
            if h.size(0) > 0:
                h_typed = h + node_type_emb[nt]
                dense_h, mask_h = to_dense_batch(
                    h_typed, batch=batch_vecs[nt], batch_size=batch_size
                )
            else:
                dense_h = torch.zeros((batch_size, 0, self.hidden_dim), device=device, dtype=h.dtype)
                mask_h = torch.zeros((batch_size, 0), device=device, dtype=torch.bool)
            n_max = dense_h.size(1)
            type_slices[nt] = (offset, offset + n_max, mask_h)
            offset += n_max
            dense_parts.append(dense_h)
            valid_masks.append(mask_h)

        H_all = torch.cat(dense_parts, dim=1)  # (B, N_all, d)
        valid_all = torch.cat(valid_masks, dim=1)  # (B, N_all)

        if H_all.size(1) == 0:
            H_all = torch.zeros((batch_size, 1, self.hidden_dim), device=device)
            kpm = torch.zeros((batch_size, 1), device=device, dtype=torch.bool)
        else:
            kpm = ~valid_all
            # Guard against any completely empty graph in batch so softmax never produces NaN
            all_masked = kpm.all(dim=1)
            if all_masked.any():
                kpm = kpm.clone()
                kpm[all_masked, 0] = False

        # 1. Read: latents query ALL board nodes
        q_base = self.latent_queries.unsqueeze(0).expand(batch_size, -1, -1)
        kv_norm = self.read_kv_norm(H_all)
        z_delta, _ = self.read_attn(
            query=self.read_q_norm(q_base),
            key=kv_norm,
            value=kv_norm,
            key_padding_mask=kpm,
            need_weights=False,
        )
        z = q_base + z_delta
        z = z + self.read_ffn(self.read_ffn_norm(z))

        # 2. Process: global K x K latent self-attention
        for blk in self.process_blocks:
            z = blk(z)

        if not self.write_back or offset == 0:
            return z, x_dict

        # 3. Write: broadcast global latents back to every hex, unit, and weapon node
        z_kv = self.write_kv_norm(z)
        write_all, _ = self.write_attn(
            query=self.write_q_norm(H_all),
            key=z_kv,
            value=z_kv,
            need_weights=False,
        )

        new_x_dict = {}
        for nt in ("hex", "unit", "weapon"):
            start, end, mask_nt = type_slices[nt]
            if x_dict[nt].size(0) > 0 and end > start:
                delta_flat = write_all[:, start:end, :][mask_nt]
                gate = torch.tanh(self.write_gate[nt])
                new_x_dict[nt] = x_dict[nt] + gate * delta_flat
            else:
                new_x_dict[nt] = x_dict[nt]

        return z, new_x_dict


class MegaMekHGTEncoder(nn.Module):
    """
    v2 Multi-Stage Pre-Norm Residual HGT + Interstitial Full-Board Perceiver Read-Process-Write
    Encoder defined in ARCHITECTURE.md §2.1.

    Parameters
    ----------
    hidden_dim : int
        Shared node and latent dimensionality `d` (default 128).
    metadata : tuple
        PyG HeteroData `(node_types, edge_types)` (default 28 bidirectional v2 edges).
    feature_dims : dict | None
        Input feature dims per node type. Defaults to canonical `1.0` schema (`hex:16, unit:89, weapon:21`).
    context_dim : int | None
        Global context feature dim. Defaults to v2.1 schema (`14`).
    num_latent_queries : int
        Number of Perceiver latent queries `K` (default 32).
    hgt_stages : tuple[int, ...]
        Number of Pre-Norm Residual HGTConv layers per stage, interleaved with full-board
        Perceiver Read-Process-Write blocks (default `(4, 2)`; ablatable with `(2, 2)`, `(2, 2, 2)`).
    num_heads : int
        Attention heads for HGT and Perceiver blocks (default 4).
    num_process_layers : int
        Latent self-attention depth inside each Perceiver block (default 2).
    schema_version : str
        Schema version tag (default `"2.1"`).
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        metadata=DEFAULT_METADATA,
        feature_dims=None,
        edge_attr_dims=None,
        context_dim: int | None = None,
        num_latent_queries: int = 32,
        hgt_stages: tuple[int, ...] | None = None,
        num_layers: int | None = None,
        num_heads: int = 4,
        num_process_layers: int = 2,
        schema_version: str = "1.0",
        relation_degree_norm: bool = True,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.metadata = metadata
        self.num_latent_queries = num_latent_queries
        self.num_heads = num_heads
        self.schema_version = schema_version
        self.relation_degree_norm = bool(relation_degree_norm)
        self.grad_checkpoint = bool(grad_checkpoint)

        if feature_dims is None:
            feature_dims = dict(DEFAULT_FEATURE_DIMS)
        if context_dim is None:
            context_dim = DEFAULT_CONTEXT_DIM
        self.feature_dims = dict(feature_dims)
        self.edge_attr_dims = dict(
            DEFAULT_EDGE_ATTR_DIMS if edge_attr_dims is None else edge_attr_dims
        )
        self.context_dim = int(context_dim)

        if hgt_stages is None:
            if num_layers is not None:
                # Backward-compatible split if caller passes scalar num_layers
                pre = max(1, num_layers - 1) if num_layers >= 2 else 1
                post = num_layers - pre
                hgt_stages = (pre, post) if post > 0 else (pre,)
            else:
                hgt_stages = (4, 2)
        self.hgt_stages = tuple(int(s) for s in hgt_stages)
        self.num_layers = sum(self.hgt_stages)

        # 1. Normalized Node Projections: LayerNorm -> Linear per node type
        self.node_proj = nn.ModuleDict(
            {
                nt: nn.Sequential(
                    nn.LayerNorm(self.feature_dims[nt]),
                    nn.Linear(self.feature_dims[nt], hidden_dim),
                )
                for nt in ("hex", "unit", "weapon")
            }
        )

        # Learned node-type embeddings added before forming H_all for Perceiver attention
        self.node_type_emb = nn.ParameterDict(
            {
                nt: nn.Parameter(torch.empty(1, hidden_dim))
                for nt in ("hex", "unit", "weapon")
            }
        )
        for p in self.node_type_emb.values():
            nn.init.normal_(p, std=0.02)

        # 2. Multi-stage Pre-Norm Residual HGTConv layers + interstitial Perceiver RPW blocks
        self.hgt_stage_modules = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ResidualHGTLayer(
                            hidden_dim,
                            metadata=metadata,
                            heads=num_heads,
                            edge_attr_dims=self.edge_attr_dims,
                            relation_degree_norm=self.relation_degree_norm,
                        )
                        for _ in range(n_l)
                    ]
                )
                for n_l in self.hgt_stages
            ]
        )
        self.interstitial_perceivers = nn.ModuleList(
            [
                PerceiverRPWBlock(
                    hidden_dim=hidden_dim,
                    num_latent_queries=num_latent_queries,
                    num_heads=num_heads,
                    num_process_layers=num_process_layers,
                    write_back=True,
                )
                for _ in range(max(0, len(self.hgt_stages) - 1))
            ]
        )

        # 3. Final Perceiver Read (+ latent refinement) over enriched H_all
        self.final_perceiver = PerceiverRPWBlock(
            hidden_dim=hidden_dim,
            num_latent_queries=num_latent_queries,
            num_heads=num_heads,
            num_process_layers=1,
            write_back=False,
        )

        # 4. Global Context MLP (p_t -> z_ctx)
        self.context_mlp = nn.Sequential(
            nn.LayerNorm(self.context_dim),
            nn.Linear(self.context_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Fixed shared latent memory has K + 1 tokens (e.g., 49 tokens for K=48)
        self.memory_tokens = num_latent_queries + 1

    def _get_batch_vectors(self, hetero_data, x_dict, device):
        batch_vecs = {}
        for nt in ("hex", "unit", "weapon"):
            n = x_dict[nt].size(0)
            if (
                nt in hetero_data.node_types
                and hasattr(hetero_data[nt], "batch")
                and hetero_data[nt].batch is not None
                and hetero_data[nt].batch.size(0) == n
            ):
                batch_vecs[nt] = hetero_data[nt].batch
            else:
                batch_vecs[nt] = torch.zeros(n, dtype=torch.long, device=device)
        return batch_vecs

    def forward(self, hetero_data):
        """
        Forward pass producing:
          - `memory`: (B, K + 1, d) fixed-size shared latent memory M_t = [Z_latent; z_ctx]
            consumed by both `AttentionPooledCritic` and `ActionConditionedPointer`.
          - `x_dict`: dict[str, Tensor] Perceiver-enriched node embeddings (`hex`, `unit`, `weapon`).
        """
        device = hetero_data["hex"].x.device

        # 1. Normalized Node Projections
        x_dict = {}
        for nt in self.metadata[0]:
            if (
                nt in hetero_data.node_types
                and hetero_data[nt].x is not None
                and hetero_data[nt].x.size(0) > 0
            ):
                x_dict[nt] = self.node_proj[nt](hetero_data[nt].x)
            else:
                x_dict[nt] = torch.empty((0, self.hidden_dim), device=device)

        edge_index_dict = {
            et: hetero_data.edge_index_dict[et]
            for et in self.metadata[1]
            if et in hetero_data.edge_index_dict and hetero_data.edge_index_dict[et].numel() > 0
        }
        edge_attr_dict = {}
        for et in DEFAULT_EDGE_ATTR_DIMS:
            if et in edge_index_dict and et in hetero_data.edge_types:
                ea = getattr(hetero_data[et], "edge_attr", None)
                if ea is not None and ea.numel() > 0:
                    edge_attr_dict[et] = ea

        ctx = hetero_data.global_context
        if ctx.dim() == 1:
            ctx = ctx.view(-1, self.context_dim)
        batch_size = ctx.size(0)
        batch_vecs = self._get_batch_vectors(hetero_data, x_dict, device)

        # 2. Multi-stage Residual HGT interleaved with Full-Board Perceiver Read-Process-Write
        # Fuse all 6 hexAdj_0..5 edge lists ONCE per forward pass instead of 6x per HGT layer!
        fused_hex_adj = ResidualHGTLayer.fuse_hex_adj_edges(edge_index_dict)
        use_ckpt = bool(self.grad_checkpoint and self.training and torch.is_grad_enabled())
        for stage_idx, stage_layers in enumerate(self.hgt_stage_modules):
            for layer in stage_layers:
                if use_ckpt:
                    def _run_hgt(h_hex, h_unit, h_weap, _layer=layer):
                        out = _layer(
                            {"hex": h_hex, "unit": h_unit, "weapon": h_weap},
                            edge_index_dict,
                            edge_attr_dict,
                            fused_hex_adj=fused_hex_adj,
                        )
                        return out["hex"], out["unit"], out["weapon"]

                    o_hex, o_unit, o_weap = _ckpt.checkpoint(
                        _run_hgt,
                        x_dict["hex"],
                        x_dict["unit"],
                        x_dict["weapon"],
                        use_reentrant=False,
                    )
                    x_dict = {"hex": o_hex, "unit": o_unit, "weapon": o_weap}
                else:
                    x_dict = layer(
                        x_dict,
                        edge_index_dict,
                        edge_attr_dict,
                        fused_hex_adj=fused_hex_adj,
                    )
            if stage_idx < len(self.interstitial_perceivers):
                _, x_dict = self.interstitial_perceivers[stage_idx](
                    x_dict, self.node_type_emb, batch_vecs, batch_size
                )

        # 3. Final Full-Board Perceiver Read -> Z_latent: (B, K, d)
        z_latent, _ = self.final_perceiver(x_dict, self.node_type_emb, batch_vecs, batch_size)

        # 4. Context Projection & Fusion
        z_ctx = self.context_mlp(ctx)  # (B, d)
        memory = torch.cat([z_latent, z_ctx.unsqueeze(1)], dim=1)  # (B, K+1, d)

        return memory, x_dict
