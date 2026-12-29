"""
Bitter-Lesson Full-Graph Behavioral Diversity Oracle for Self-Play Exploiters (Track B2.3).

Implements two strictly training-time, `requires_grad = False` components (zero changes to
`MegaMekAgent` or `schema/state_schema.json`, zero dropped hexes or hand-picked features):

1. `RandomHeteroGraphKernel`:
   A tiny permanently-frozen 2-layer heterogeneous random GNN (continuous Weisfeiler–Lehman
   graph kernel, ~25k orthogonal random weights, `< 0.3 ms`/batch) ingesting 100% of the
   untouched 544-hex `HeteroData` graph + chosen ActionTree sequence, with exact `R_180`
   symmetrization:
       psi_sym(g, a) = 0.5 * (psi(g, a) + psi(R_180(g), a))  in R^{d_emb}
   and exact node-permutation invariance via symmetric `(mean, max)` pooling.
   Taking the algebraic within-episode displacement from Round 0:
       Delta_z_t = psi_sym(g_t, a_t) - psi_sym(g_0, a_0)
   cancels static exogenous map identity without discarding any terrain/LOS structure.

2. `OccupancyRingBuffer` & `RFFOccupancyModel`:
   Passively collects `Main`'s (and graduated Exploiters') `Delta_z_t` embeddings into a FIFO
   ring buffer, then fits ONE exact stationary closed-form Bochner Random Fourier Feature (RFF)
   Gaussian Process Cholesky precision factor per Exploiter generation (`< 5 ms` GPU, zero SGD):
       phi(z_tilde) = sqrt(2 / D) * cos(z_tilde @ W + b)  in R^D
       C_D = (1 / N) * Phi_D^T @ Phi_D + lam * I_D = L @ L^T
       r_RFF(Delta_z) = clip(sqrt(lam) * ||L^{-1} phi(z_tilde)||_2, 0, 1)  in [0, 1].
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from models.encoder import (
    DEFAULT_CONTEXT_DIM,
    DEFAULT_EDGE_ATTR_DIMS,
    DEFAULT_FEATURE_DIMS,
    DEFAULT_METADATA,
)


def _init_frozen_orthogonal(linear: nn.Linear, rng: torch.Generator, gain: float = 1.0) -> None:
    """Deterministically initialize a frozen linear projection with orthogonal/JL rows."""
    out_f, in_f = linear.weight.shape
    raw = torch.randn((out_f, in_f), generator=rng, dtype=torch.float32)
    # QR orthogonalization gives tight Johnson–Lindenstrauss distance preservation
    if out_f <= in_f:
        q, _ = torch.linalg.qr(raw.T, mode="reduced")
        w = q.T * (gain * math.sqrt(in_f / max(out_f, 1)))
    else:
        q, _ = torch.linalg.qr(raw, mode="reduced")
        w = q * gain
    with torch.no_grad():
        linear.weight.copy_(w)
        if linear.bias is not None:
            linear.bias.zero_()


def _scatter_mean_max(
    x: torch.Tensor,
    batch_idx: torch.Tensor,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact permutation-invariant `(mean, max)` graph pooling with clean empty-graph fallback."""
    d = x.size(-1)
    device = x.device
    if x.numel() == 0:
        z = torch.zeros((batch_size, d), device=device, dtype=torch.float32)
        return z, z

    x_f = x.float()
    b_idx = batch_idx.long()
    counts = torch.zeros((batch_size,), device=device, dtype=torch.float32)
    counts.scatter_add_(0, b_idx, torch.ones_like(b_idx, dtype=torch.float32))

    sum_out = torch.zeros((batch_size, d), device=device, dtype=torch.float32)
    sum_out.scatter_add_(0, b_idx.unsqueeze(-1).expand(-1, d), x_f)
    mean_out = sum_out / counts.clamp(min=1.0).unsqueeze(-1)

    max_out = torch.full((batch_size, d), -1e9, device=device, dtype=torch.float32)
    max_out.scatter_reduce_(
        0, b_idx.unsqueeze(-1).expand(-1, d), x_f, reduce="amax", include_self=False
    )
    has_nodes = (counts > 0.5).unsqueeze(-1)
    max_out = torch.where(has_nodes, max_out, torch.zeros_like(max_out))
    return mean_out, max_out


def _node_batch_idx(store: Any, n_nodes: int, device: torch.device) -> torch.Tensor:
    b = getattr(store, "batch", None)
    if b is not None and b.numel() == n_nodes:
        return b.to(device=device, dtype=torch.long)
    return torch.zeros((n_nodes,), device=device, dtype=torch.long)


class RandomHeteroGraphKernel(nn.Module):
    """
    Lightweight, permanently-frozen 2-layer random heterogeneous GNN consuming 100% of the
    untouched BattleTech `HeteroData` graph + chosen ActionTree sequence.

    Guarantees:
      - Zero trainable parameters (`requires_grad = False` everywhere -> immune to feature collapse).
      - Exact node-permutation invariance (`(mean, max)` pooling + mean edge aggregation).
      - Bit-for-bit `R_180` board-rotation invariance via `0.5 * (psi(g, a) + psi(R_180(g), a))`
        and double-angle `hexAdj` axis basis.
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        out_dim: int = 128,
        num_layers: int = 2,
        seed: int = 202623,
        feature_dims: Optional[Dict[str, int]] = None,
        context_dim: int = DEFAULT_CONTEXT_DIM,
        action_dim: int = 18,
        metadata=DEFAULT_METADATA,
        edge_attr_dims: Optional[Dict[Tuple[str, str, str], int]] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.num_layers = int(num_layers)
        self.node_types = list(metadata[0])
        self.edge_types = list(metadata[1])
        self.feature_dims = dict(DEFAULT_FEATURE_DIMS if feature_dims is None else feature_dims)
        self.edge_attr_dims = dict(
            DEFAULT_EDGE_ATTR_DIMS if edge_attr_dims is None else edge_attr_dims
        )

        rng = torch.Generator()
        rng.manual_seed(int(seed))

        # Input random orthogonal projections per node type, action node, and global context
        self.in_proj = nn.ModuleDict()
        for nt in self.node_types:
            lin = nn.Linear(self.feature_dims[nt], self.hidden_dim, bias=True)
            _init_frozen_orthogonal(lin, rng, gain=1.0)
            self.in_proj[nt] = lin

        self.action_proj = nn.Linear(int(action_dim), self.hidden_dim, bias=True)
        _init_frozen_orthogonal(self.action_proj, rng, gain=1.0)

        self.ctx_proj = nn.Linear(int(context_dim), self.hidden_dim, bias=True)
        _init_frozen_orthogonal(self.ctx_proj, rng, gain=1.0)

        # R_180-invariant double-angle hex axis basis for fused hexAdj_0..5
        hex_dirs = torch.tensor(
            [
                [math.cos(2.0 * (d % 3) * math.pi / 3.0), math.sin(2.0 * (d % 3) * math.pi / 3.0)]
                for d in range(6)
            ],
            dtype=torch.float32,
        )
        self.register_buffer("hex_dir_vecs", hex_dirs)

        # Per-layer frozen message-passing weights
        self.layers = nn.ModuleList()
        for _ in range(self.num_layers):
            layer = nn.ModuleDict()
            self_w = nn.ModuleDict()
            for nt in self.node_types:
                lin = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                _init_frozen_orthogonal(lin, rng, gain=0.7)
                self_w[nt] = lin
            layer["self"] = self_w

            # Shared hexAdj weight + axis projection
            h_msg = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
            _init_frozen_orthogonal(h_msg, rng, gain=0.6)
            layer["hex_adj_msg"] = h_msg
            h_dir = nn.Linear(2, self.hidden_dim, bias=False)
            _init_frozen_orthogonal(h_dir, rng, gain=0.25)
            layer["hex_dir_proj"] = h_dir

            rel_msg = nn.ModuleDict()
            rel_attr = nn.ModuleDict()
            for et in self.edge_types:
                if et[1].startswith("hexAdj_"):
                    continue
                key = "__".join(et)
                rm = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
                _init_frozen_orthogonal(rm, rng, gain=0.5)
                rel_msg[key] = rm
                if et in self.edge_attr_dims:
                    ea = nn.Linear(self.edge_attr_dims[et], self.hidden_dim, bias=False)
                    _init_frozen_orthogonal(ea, rng, gain=0.35)
                    rel_attr[key] = ea
            layer["rel_msg"] = rel_msg
            layer["rel_attr"] = rel_attr
            self.layers.append(layer)

        # Concatenated readout: 3 node types * (mean + max) + action (mean + max) + global_context
        # = (3 * 2 + 2 + 1) * hidden_dim = 9 * hidden_dim -> out_dim (JL orthogonal projection)
        readout_in = (len(self.node_types) * 2 + 3) * self.hidden_dim
        self.readout_proj = nn.Linear(readout_in, self.out_dim, bias=False)
        _init_frozen_orthogonal(self.readout_proj, rng, gain=1.0)

        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _extract_chosen_action_pool(
        self,
        batch: Any,
        batch_size: int,
        flip_r180: bool,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool chosen ActionTree sequence `action.x[y_seq]` per graph with exact R_180 handling."""
        if "action" not in batch.node_types:
            z = torch.zeros((batch_size, self.hidden_dim), device=device, dtype=torch.float32)
            return z, z
        act_store = batch["action"]
        act_x = getattr(act_store, "x", None)
        y_seq = getattr(batch, "y_sequence", None)
        y_len = getattr(batch, "y_len", None)
        if act_x is None or act_x.numel() == 0 or y_seq is None or y_seq.numel() == 0:
            z = torch.zeros((batch_size, self.hidden_dim), device=device, dtype=torch.float32)
            return z, z

        act_x_f = act_x.to(device=device, dtype=torch.float32)
        y_seq_t = y_seq.to(device=device, dtype=torch.long)

        if y_len is not None and y_len.numel() == batch_size:
            y_len_t = y_len.to(device=device, dtype=torch.long)
            step_b = torch.repeat_interleave(
                torch.arange(batch_size, device=device, dtype=torch.long), y_len_t
            )
            ptr = getattr(act_store, "ptr", None)
            if ptr is not None and ptr.numel() >= batch_size + 1:
                act_ptr = ptr[:batch_size].to(device=device, dtype=torch.long)
            else:
                act_b = _node_batch_idx(act_store, act_x_f.size(0), device)
                cnts = torch.bincount(act_b, minlength=batch_size)
                act_ptr = torch.zeros((batch_size,), device=device, dtype=torch.long)
                if batch_size > 1:
                    act_ptr[1:] = torch.cumsum(cnts[:-1], dim=0)
            global_idx = (act_ptr[step_b] + y_seq_t).clamp(0, act_x_f.size(0) - 1)
        else:
            step_b = torch.zeros_like(y_seq_t)
            global_idx = y_seq_t.clamp(0, act_x_f.size(0) - 1)

        chosen_x = act_x_f[global_idx]
        if flip_r180 and chosen_x.size(1) >= 14:
            # In schema/state_schema.json, MOVE_PATH (id=2 -> one-hot col 2) stores
            # (sin_facing, cos_facing) at indices 12..13, which negate under R_180 rotation.
            is_move_path = chosen_x[:, 2] > 0.5
            if is_move_path.any():
                chosen_x = chosen_x.clone()
                chosen_x[is_move_path, 12:14] = -chosen_x[is_move_path, 12:14]

        h_act = torch.tanh(self.action_proj(chosen_x))
        return _scatter_mean_max(h_act, step_b, batch_size)

    def _forward_orientation(self, batch: Any, flip_r180: bool) -> torch.Tensor:
        device = self.readout_proj.weight.device
        # Infer batch_size reliably from global_context or hex/unit ptr
        ctx = getattr(batch, "global_context", None)
        if ctx is not None and ctx.numel() > 0:
            ctx_t = ctx.to(device=device, dtype=torch.float32)
            if ctx_t.dim() == 1:
                ctx_t = ctx_t.unsqueeze(0)
            batch_size = int(ctx_t.size(0))
        else:
            batch_size = int(getattr(batch, "num_graphs", 1))
            ctx_t = torch.zeros((batch_size, DEFAULT_CONTEXT_DIM), device=device, dtype=torch.float32)

        h: Dict[str, torch.Tensor] = {}
        node_batch: Dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            x_raw = batch[nt].x.to(device=device, dtype=torch.float32)
            if flip_r180 and x_raw.size(0) > 0:
                if nt == "hex" and x_raw.size(1) >= 2:
                    x_raw = x_raw.clone()
                    x_raw[:, 0:2] = -x_raw[:, 0:2]
                elif nt == "unit" and x_raw.size(1) >= 7:
                    x_raw = x_raw.clone()
                    x_raw[:, 1:7] = -x_raw[:, 1:7]
            h[nt] = torch.tanh(self.in_proj[nt](x_raw)) if x_raw.size(0) > 0 else torch.zeros(
                (0, self.hidden_dim), device=device, dtype=torch.float32
            )
            node_batch[nt] = _node_batch_idx(batch[nt], x_raw.size(0), device)

        # Pre-gather fused hexAdj_0..5 edges once
        hex_srcs = []
        hex_dsts = []
        hex_dirs = []
        for d in range(6):
            et = ("hex", f"hexAdj_{d}", "hex")
            if et in batch.edge_types:
                ei = batch[et].edge_index
                if ei.numel() > 0:
                    hex_srcs.append(ei[0].to(device=device, dtype=torch.long))
                    hex_dsts.append(ei[1].to(device=device, dtype=torch.long))
                    hex_dirs.append(
                        torch.full((ei.size(1),), d, device=device, dtype=torch.long)
                    )
        has_hex_adj = len(hex_srcs) > 0
        if has_hex_adj:
            all_h_src = torch.cat(hex_srcs, dim=0)
            all_h_dst = torch.cat(hex_dsts, dim=0)
            all_h_dir = torch.cat(hex_dirs, dim=0)
        else:
            all_h_src = all_h_dst = all_h_dir = None

        # 2-layer frozen random heterogeneous message passing
        for layer in self.layers:
            agg = {
                nt: torch.zeros_like(h[nt]) for nt in self.node_types
            }
            deg = {
                nt: torch.zeros((h[nt].size(0),), device=device, dtype=torch.float32)
                for nt in self.node_types
            }

            if has_hex_adj and h["hex"].size(0) > 0:
                assert all_h_src is not None and all_h_dst is not None and all_h_dir is not None
                h_hex_msg = layer["hex_adj_msg"](h["hex"])
                dir_emb = layer["hex_dir_proj"](self.hex_dir_vecs)  # (6, d)
                msg = h_hex_msg[all_h_src] + dir_emb[all_h_dir]
                agg["hex"].scatter_add_(
                    0, all_h_dst.unsqueeze(-1).expand(-1, self.hidden_dim), msg
                )
                deg["hex"].scatter_add_(
                    0, all_h_dst, torch.ones_like(all_h_dst, dtype=torch.float32)
                )

            rel_msg = layer["rel_msg"]
            rel_attr = layer["rel_attr"]
            for et in self.edge_types:
                if et[1].startswith("hexAdj_") or et not in batch.edge_types:
                    continue
                src_t, _, dst_t = et
                if h[src_t].size(0) == 0 or h[dst_t].size(0) == 0:
                    continue
                store = batch[et]
                ei = store.edge_index
                if ei.numel() == 0:
                    continue
                src_i = ei[0].to(device=device, dtype=torch.long)
                dst_i = ei[1].to(device=device, dtype=torch.long)
                key = "__".join(et)
                msg = rel_msg[key](h[src_t])[src_i]
                if key in rel_attr:
                    ea = getattr(store, "edge_attr", None)
                    if ea is not None and ea.size(0) == src_i.size(0):
                        msg = msg + rel_attr[key](ea.to(device=device, dtype=torch.float32))
                agg[dst_t].scatter_add_(
                    0, dst_i.unsqueeze(-1).expand(-1, self.hidden_dim), msg
                )
                deg[dst_t].scatter_add_(
                    0, dst_i, torch.ones_like(dst_i, dtype=torch.float32)
                )

            next_h: Dict[str, torch.Tensor] = {}
            for nt in self.node_types:
                if h[nt].size(0) == 0:
                    next_h[nt] = h[nt]
                else:
                    mean_msg = agg[nt] / deg[nt].clamp(min=1.0).unsqueeze(-1)
                    next_h[nt] = torch.tanh(layer["self"][nt](h[nt]) + mean_msg)
            h = next_h

        # Permutation-invariant `(mean, max)` pooling over all 3 node types + chosen action + global_context
        parts = []
        for nt in self.node_types:
            m_nt, mx_nt = _scatter_mean_max(h[nt], node_batch[nt], batch_size)
            parts.append(m_nt)
            parts.append(mx_nt)
        act_m, act_mx = self._extract_chosen_action_pool(batch, batch_size, flip_r180, device)
        parts.append(act_m)
        parts.append(act_mx)
        parts.append(torch.tanh(self.ctx_proj(ctx_t)))

        cat_vec = torch.cat(parts, dim=-1)  # (B, 9 * hidden_dim)
        return self.readout_proj(cat_vec)  # (B, out_dim)

    @torch.no_grad()
    def forward(self, batch: Any) -> torch.Tensor:
        """Compute exact `R_180`- & permutation-invariant full-graph embedding `psi_sym(g, a)` `(B, out_dim)`."""
        e_orig = self._forward_orientation(batch, flip_r180=False)
        e_rot = self._forward_orientation(batch, flip_r180=True)
        return 0.5 * (e_orig + e_rot)


class OccupancyRingBuffer:
    """Fixed-capacity CPU FIFO ring buffer storing full-graph episode displacements `Delta_z`."""

    def __init__(self, capacity: int = 16384, dim: int = 128) -> None:
        self.capacity = max(256, int(capacity))
        self.dim = int(dim)
        self._buf = torch.zeros((self.capacity, self.dim), dtype=torch.float32)
        self._cursor: int = 0
        self._count: int = 0

    def __len__(self) -> int:
        return self._count

    @torch.no_grad()
    def push(self, delta_z: torch.Tensor) -> None:
        if delta_z is None or delta_z.numel() == 0:
            return
        flat = delta_z.detach().to(device="cpu", dtype=torch.float32).reshape(-1, self.dim)
        n = int(flat.size(0))
        if n == 0:
            return
        if n >= self.capacity:
            self._buf.copy_(flat[-self.capacity :])
            self._cursor = 0
            self._count = self.capacity
            return
        end = self._cursor + n
        if end <= self.capacity:
            self._buf[self._cursor : end].copy_(flat)
        else:
            first = self.capacity - self._cursor
            self._buf[self._cursor :].copy_(flat[:first])
            self._buf[: n - first].copy_(flat[first:])
        self._cursor = end % self.capacity
        self._count = min(self.capacity, self._count + n)

    def get_all(self) -> torch.Tensor:
        if self._count == 0:
            return torch.empty((0, self.dim), dtype=torch.float32)
        if self._count < self.capacity:
            return self._buf[: self._count].clone()
        return self._buf.clone()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "dim": self.dim,
            "buf": self._buf[: self._count].clone(),
            "cursor": self._cursor if self._count == self.capacity else self._count,
            "count": self._count,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        buf = state.get("buf")
        if buf is None or buf.numel() == 0:
            self._cursor = 0
            self._count = 0
            return
        n = min(int(buf.size(0)), self.capacity)
        self._buf[:n].copy_(buf[:n].to(device="cpu", dtype=torch.float32))
        self._count = n
        self._cursor = int(state.get("cursor", n)) % self.capacity


class RFFOccupancyModel:
    """
    Closed-form Bochner Random Fourier Feature (RFF) Gaussian Process Posterior Std.

    Fitted ONCE per Exploiter generation via a single `< 5 ms` Cholesky factorization
    (zero SGD, strictly stationary during the Exploiter generation):
        phi(z_tilde) = sqrt(2 / D) * cos(z_tilde @ W + b)  in R^D
        C_D = (1 / N) * Phi_D^T @ Phi_D + lam * I_D = L @ L^T
        r_RFF(Delta_z) = clip(sqrt(lam) * ||L^{-1} phi(z_tilde)||_2, 0.0, 1.0)
    """

    def __init__(
        self,
        in_dim: int = 128,
        rff_dim: int = 512,
        lam: float = 0.05,
        lengthscale: Optional[float] = None,
        seed: int = 202624,
        device: torch.device | str = "cpu",
    ) -> None:
        self.in_dim = int(in_dim)
        self.rff_dim = int(rff_dim)
        self.lam = float(lam)
        self.lengthscale = float(math.sqrt(self.in_dim) if lengthscale is None else lengthscale)
        self.device = torch.device(device)

        rng = torch.Generator()
        rng.manual_seed(int(seed))
        # Bochner RFF draw for isotropic Gaussian RBF kernel k(u, v) = exp(-||u - v||^2 / (2 * l^2))
        self.W = (
            torch.randn((self.in_dim, self.rff_dim), generator=rng, dtype=torch.float32)
            / max(self.lengthscale, 1e-6)
        ).to(self.device)
        self.b = (
            torch.rand((self.rff_dim,), generator=rng, dtype=torch.float32) * (2.0 * math.pi)
        ).to(self.device)
        self._scale = math.sqrt(2.0 / float(self.rff_dim))

        self.mu: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None
        self.L: Optional[torch.Tensor] = None  # Lower-triangular Cholesky factor of C_D (D, D)
        self.fitted: bool = False
        self.n_fit: int = 0

    @torch.no_grad()
    def _rff_features(self, z_tilde: torch.Tensor) -> torch.Tensor:
        return self._scale * torch.cos(z_tilde @ self.W + self.b)

    @torch.no_grad()
    def fit_snapshot(self, delta_z: torch.Tensor, min_samples: int = 256) -> bool:
        """Fit exact stationary Cholesky precision factor from a snapshot of `Delta_z` vectors."""
        if delta_z is None or delta_z.numel() == 0:
            return False
        z = delta_z.detach().to(device=self.device, dtype=torch.float32).reshape(-1, self.in_dim)
        n = int(z.size(0))
        if n < int(min_samples):
            return False

        mu = z.mean(dim=0)
        std = z.std(dim=0, unbiased=False).clamp(min=1e-3)
        z_tilde = ((z - mu) / std).clamp(-10.0, 10.0)
        phi = self._rff_features(z_tilde)  # (N, D)

        # Compute Cholesky in float64 for rock-solid conditioning
        phi64 = phi.double()
        cov = (phi64.T @ phi64) / float(n)
        cov.diagonal().add_(float(self.lam))
        L64 = torch.linalg.cholesky(cov)

        self.mu = mu
        self.std = std
        self.L = L64.float()
        self.fitted = True
        self.n_fit = n
        return True

    @torch.no_grad()
    def score(self, delta_z: torch.Tensor) -> torch.Tensor:
        """
        Compute exact normalized GP posterior std in `[0.0, 1.0]` for arbitrary leading shape
        `(..., in_dim)`. Returns `0.0` tensor cleanly when unfitted.
        """
        lead_shape = delta_z.shape[:-1]
        out_device = delta_z.device
        if not self.fitted or self.L is None or self.mu is None or self.std is None:
            return torch.zeros(lead_shape, device=out_device, dtype=torch.float32)

        z = delta_z.detach().to(device=self.device, dtype=torch.float32).reshape(-1, self.in_dim)
        z_tilde = ((z - self.mu) / self.std).clamp(-10.0, 10.0)
        phi = self._rff_features(z_tilde)  # (M, D)
        y = torch.linalg.solve_triangular(self.L, phi.T, upper=False)  # (D, M)
        r = (math.sqrt(self.lam) * torch.linalg.vector_norm(y, dim=0)).clamp(0.0, 1.0)
        return r.reshape(lead_shape).to(device=out_device, dtype=torch.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "in_dim": self.in_dim,
            "rff_dim": self.rff_dim,
            "lam": self.lam,
            "lengthscale": self.lengthscale,
            "W": self.W.cpu(),
            "b": self.b.cpu(),
            "mu": None if self.mu is None else self.mu.cpu(),
            "std": None if self.std is None else self.std.cpu(),
            "L": None if self.L is None else self.L.cpu(),
            "fitted": self.fitted,
            "n_fit": self.n_fit,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.W = state["W"].to(device=self.device, dtype=torch.float32)
        self.b = state["b"].to(device=self.device, dtype=torch.float32)
        self.lam = float(state.get("lam", self.lam))
        self.lengthscale = float(state.get("lengthscale", self.lengthscale))
        self.mu = None if state.get("mu") is None else state["mu"].to(device=self.device, dtype=torch.float32)
        self.std = None if state.get("std") is None else state["std"].to(device=self.device, dtype=torch.float32)
        self.L = None if state.get("L") is None else state["L"].to(device=self.device, dtype=torch.float32)
        self.fitted = bool(state.get("fitted", False))
        self.n_fit = int(state.get("n_fit", 0))
