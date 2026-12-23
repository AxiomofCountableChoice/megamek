"""
Canonical StateParser translating MegaMek `RLDataPipeline` / `RLTensorBuilder` MessagePack
payloads directly into PyTorch Geometric `HeteroData` graphs matching `schema/state_schema.json`
and `rust-sim/src/action_tree.rs` bit-for-bit (`torch.allclose(..., atol=1e-6)`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch_geometric.data import HeteroData


class StateParser:
    """
    Converts MegaMek `TOPOLOGY` + step delta payloads into PyG `HeteroData` graphs with:
      - `hex.x` `(N_hex, 16)`, `unit.x` `(N_unit, 100)`, `weapon.x` `(N_weapon, 23)`
      - `global_context` `(1, 12)`
      - All 28 canonically sorted bidirectional HGT edge types
      - Canonical Weapon-Ordered ActionTree on `HeteroData['action']` (`action.x: 18`,
        with binary `HOLD_FIRE` vs. `DECLARE_FIRE` branching in Firing Phase, 3-slot node
        bindings, `last_primary_capable_slot` + TW p. 109 bijection guard, dynamic
        `weapon_heat_delta`, and `raw_meta` for live MegaMek decoding).
    """

    SCHEMA_VERSION = "1.0"
    HEX_FEAT_DIM = 16
    UNIT_FEAT_DIM = 100
    WEAPON_FEAT_DIM = 23
    GLOBAL_CTX_DIM = 12
    ACTION_FEAT_DIM = 21
    LOS_TARGET_ATTR_DIM = 7
    LOS_THREAT_ATTR_DIM = 7

    # Canonical Sub-Action Type IDs (0..10) matching schema/state_schema.json
    ACTION_SELECT_UNIT = 0
    ACTION_MOVE_HEX = 1
    ACTION_MOVE_PATH = 2
    ACTION_TORSO_TWIST = 3
    ACTION_SELECT_PRIMARY_TARGET = 4
    ACTION_WEAPON_ASSIGN_TARGET = 5
    ACTION_WEAPON_SKIP = 6
    ACTION_SELECT_PHYSICAL_TARGET = 7
    ACTION_PHYSICAL_ATTACK = 8
    ACTION_END_OR_HOLD_FIRE = 9
    ACTION_DECLARE_FIRE = 10

    # Exact 2d6 cumulative probability table P(2d6 >= N) for target numbers 2..12
    _TWO_D6_PROBS = {
        2: 36.0 / 36.0,
        3: 35.0 / 36.0,
        4: 33.0 / 36.0,
        5: 30.0 / 36.0,
        6: 26.0 / 36.0,
        7: 21.0 / 36.0,
        8: 15.0 / 36.0,
        9: 10.0 / 36.0,
        10: 6.0 / 36.0,
        11: 3.0 / 36.0,
        12: 1.0 / 36.0,
    }

    # Exact MegaMek / rust-sim Compute.clusterHitsTable for rack sizes 1..=20 & 2d6 rolls 2..=12
    _CLUSTER_TABLE = (
        (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),      # 1
        (1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2),      # 2
        (1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3),      # 3
        (1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4),      # 4
        (1, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5),      # 5
        (2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6),      # 6
        (2, 2, 3, 4, 4, 4, 4, 6, 6, 7, 7),      # 7
        (2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8),      # 8
        (3, 3, 4, 5, 5, 5, 5, 7, 7, 9, 9),      # 9
        (3, 3, 4, 6, 6, 6, 6, 8, 8, 10, 10),    # 10
        (4, 4, 5, 7, 7, 7, 7, 9, 9, 11, 11),    # 11
        (4, 4, 5, 8, 8, 8, 8, 10, 10, 12, 12),  # 12
        (4, 4, 5, 8, 8, 8, 8, 11, 11, 13, 13),  # 13
        (5, 5, 6, 9, 9, 9, 9, 11, 11, 14, 14),  # 14
        (5, 5, 6, 9, 9, 9, 9, 12, 12, 15, 15),  # 15
        (5, 5, 7, 10, 10, 10, 10, 13, 13, 16, 16),  # 16
        (5, 5, 7, 10, 10, 10, 10, 14, 14, 17, 17),  # 17
        (6, 6, 8, 11, 11, 11, 11, 14, 14, 18, 18),  # 18
        (6, 6, 8, 11, 11, 11, 11, 15, 15, 19, 19),  # 19
        (6, 6, 9, 12, 12, 12, 12, 16, 16, 20, 20),  # 20
        (7, 7, 9, 13, 13, 13, 13, 17, 17, 21, 21),  # 21
        (7, 7, 9, 14, 14, 14, 14, 18, 18, 22, 22),  # 22
        (7, 7, 10, 15, 15, 15, 15, 19, 19, 23, 23), # 23
        (8, 8, 10, 16, 16, 16, 16, 20, 20, 24, 24), # 24
        (8, 8, 10, 16, 16, 16, 16, 21, 21, 25, 25), # 25
        (9, 9, 11, 17, 17, 17, 17, 21, 21, 26, 26), # 26
        (9, 9, 11, 17, 17, 17, 17, 22, 22, 27, 27), # 27
        (9, 9, 11, 17, 17, 17, 17, 23, 23, 28, 28), # 28
        (10, 10, 12, 18, 18, 18, 18, 23, 23, 29, 29), # 29
        (10, 10, 12, 18, 18, 18, 18, 24, 24, 30, 30), # 30
    )
    _TWO_D6_WEIGHTS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)

    def __init__(self, ablate_ephemeral: bool = False):
        self.ablate_ephemeral = ablate_ephemeral
        self.static_hex_features: Optional[torch.Tensor] = None
        self.static_hex_adjacency_edges: Optional[torch.Tensor] = None
        self.board_width: int = 0
        self.board_height: int = 0
        self.feature_dims: Dict[str, int] = {
            "hex": self.HEX_FEAT_DIM,
            "unit": self.UNIT_FEAT_DIM,
            "weapon": self.WEAPON_FEAT_DIM,
            "global_context": self.GLOBAL_CTX_DIM,
            "action": self.ACTION_FEAT_DIM,
        }

    @classmethod
    def to_hit_probability(cls, target_roll: float) -> float:
        n = int(round(float(target_roll)))
        if n <= 2:
            return 1.0
        if n > 12:
            return 0.0
        return cls._TWO_D6_PROBS.get(n, 0.0)

    @classmethod
    def expected_cluster_hits(cls, rack_size: int) -> float:
        r = int(rack_size)
        if r <= 0:
            return 0.0
        if r > 30:
            return float(r)
        row = cls._CLUSTER_TABLE[r - 1]
        return sum(w * h for w, h in zip(cls._TWO_D6_WEIGHTS, row)) / 36.0

    @classmethod
    def expected_weapon_damage(cls, w_mask: Dict[str, Any], to_hit: int) -> float:
        p = cls.to_hit_probability(to_hit)
        if bool(w_mask.get("is_infantry_weapon", False)):
            shooters = int(w_mask.get("infantry_shooters", 0))
            if shooters <= 0:
                return 0.0
            dpt = float(w_mask.get("infantry_dmg_per_trooper", 0.0))
            return p * cls.expected_cluster_hits(shooters) * dpt
        if bool(w_mask.get("is_cluster", False)):
            rack = int(w_mask.get("rack_size", 1))
            exp_hits = cls.expected_cluster_hits(rack)
            if bool(w_mask.get("is_srm", False)):
                dmg_on_hit = exp_hits * 2.0
            else:
                dmg_on_hit = exp_hits
        else:
            dmg_on_hit = float(w_mask.get("base_damage", 0.0))
        return p * dmg_on_hit

    @staticmethod
    def coords_distance(x1: int, y1: int, x2: int, y2: int) -> int:
        """Exact MegaMek `Coords.distance` / `rust-sim::board::coords_distance`."""
        xd = abs(x1 - x2)
        a_odd = (x1 & 1) != 0
        b_odd = (x2 & 1) != 0
        yo = (xd // 2) + (1 if (not a_odd and b_odd) else 0)
        y_min = y1 - yo
        y_max = y_min + xd
        if y2 < y_min:
            ym = y_min - y2
        elif y2 > y_max:
            ym = y2 - y_max
        else:
            ym = 0
        return xd + ym

    @staticmethod
    def coords_radian(x1: int, y1: int, x2: int, y2: int) -> float:
        """Exact MegaMek `Coords.radian` / `rust-sim::board::coords_radian`."""
        x_const = 0.5773502691896257  # tan(pi / 6)
        cx1 = x1 * x_const * 3.0 + x_const * 2.0
        cy1 = y1 * 2.0 + (1.0 if (x1 & 1) != 0 else 0.0) + 1.0
        cx2 = x2 * x_const * 3.0 + x_const * 2.0
        cy2 = y2 * 2.0 + (1.0 if (x2 & 1) != 0 else 0.0) + 1.0
        if cy1 == cy2:
            return (math.pi * 0.5) if cx1 < cx2 else (math.pi * 1.5)
        r = math.atan((cx2 - cx1) / (cy1 - cy2))
        if cy1 < cy2:
            r = math.fmod(r + math.pi, math.pi * 2.0)
        if r < 0.0:
            r += math.pi * 2.0
        return r

    @classmethod
    def coords_degree(cls, x1: int, y1: int, x2: int, y2: int) -> int:
        """Exact MegaMek `Coords.degree` / `rust-sim::board::coords_degree`."""
        if x1 == x2 and y1 == y2:
            return 0
        deg = (180.0 / math.pi) * cls.coords_radian(x1, y1, x2, y2)
        return int(math.floor(deg + 0.5))

    @staticmethod
    def _sort_edge_pairs(pairs: List[List[int]] | List[Tuple[int, int]]) -> torch.Tensor:
        if not pairs:
            return torch.empty((2, 0), dtype=torch.long)
        sp = sorted((int(a), int(b)) for a, b in pairs)
        return torch.tensor(sp, dtype=torch.long).T.contiguous()

    @staticmethod
    def _sort_reversed_edge_index(edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.empty((2, 0), dtype=torch.long)
        src = edge_index[1].tolist()
        dst = edge_index[0].tolist()
        sp = sorted(zip(src, dst))
        return torch.tensor(sp, dtype=torch.long).T.contiguous()

    @staticmethod
    def _sort_edge_pairs_with_attr(
        pairs: List[List[int]] | List[Tuple[int, int]],
        attrs: Optional[List[List[float]]],
        attr_dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not pairs:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0, attr_dim), dtype=torch.float32),
            )
        if attrs is not None and len(attrs) == len(pairs):
            combined = sorted(
                ((int(a), int(b), [float(v) for v in row[:attr_dim]]) for (a, b), row in zip(pairs, attrs)),
                key=lambda t: (t[0], t[1]),
            )
            ei = torch.tensor([(t[0], t[1]) for t in combined], dtype=torch.long).T.contiguous()
            ea = torch.tensor([t[2] for t in combined], dtype=torch.float32)
            return ei, ea
        sp = sorted((int(a), int(b)) for a, b in pairs)
        ei = torch.tensor(sp, dtype=torch.long).T.contiguous()
        ea = torch.zeros((len(sp), attr_dim), dtype=torch.float32)
        return ei, ea

    @staticmethod
    def _sort_reversed_edge_index_with_attr(
        edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attr_dim = edge_attr.size(1) if edge_attr.dim() == 2 else 0
        if edge_index.numel() == 0:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0, attr_dim), dtype=torch.float32),
            )
        src = edge_index[1].tolist()
        dst = edge_index[0].tolist()
        order = sorted(range(len(src)), key=lambda i: (src[i], dst[i]))
        rev_ei = torch.tensor([(src[i], dst[i]) for i in order], dtype=torch.long).T.contiguous()
        rev_ea = edge_attr[order].contiguous()
        return rev_ei, rev_ea

    @classmethod
    def _make_action_feature(
        cls,
        action_type_id: int,
        f0: float = 0.0,
        f1: float = 0.0,
        f2: float = 0.0,
        f3: float = 0.0,
        f4: float = 0.0,
        f5: float = 0.0,
        f6: float = 0.0,
        f7: float = 0.0,
        f8: float = 0.0,
        f9: float = 0.0,
    ) -> List[float]:
        vec = [0.0] * cls.ACTION_FEAT_DIM
        if 0 <= action_type_id < 11:
            vec[action_type_id] = 1.0
        vec[11] = float(f0)
        vec[12] = float(f1)
        vec[13] = float(f2)
        vec[14] = float(f3)
        vec[15] = float(f4)
        vec[16] = float(f5)
        vec[17] = float(f6)
        vec[18] = float(f7)
        vec[19] = float(f8)
        vec[20] = float(f9)
        return vec

    def handle_topology(self, payload: Dict[str, Any]) -> None:
        self.board_width = int(payload.get("width", 0))
        self.board_height = int(payload.get("height", 0))
        if "feature_dims" in payload and isinstance(payload["feature_dims"], dict):
            self.feature_dims.update(payload["feature_dims"])
        nodes = payload.get("hex_nodes") or []
        edges = payload.get("hex_edges") or []
        if nodes:
            t = torch.tensor(nodes, dtype=torch.float32)
            if t.size(1) < self.HEX_FEAT_DIM:
                pad = torch.zeros((t.size(0), self.HEX_FEAT_DIM - t.size(1)), dtype=torch.float32)
                t = torch.cat([t, pad], dim=1)
            self.static_hex_features = t[:, : self.HEX_FEAT_DIM].contiguous()
        else:
            self.static_hex_features = torch.empty((0, self.HEX_FEAT_DIM), dtype=torch.float32)
        if edges:
            self.static_hex_adjacency_edges = torch.tensor(edges, dtype=torch.long)
        else:
            self.static_hex_adjacency_edges = torch.empty((0, 3), dtype=torch.long)

    def parse_to_heterodata(self, payload: Dict[str, Any]) -> Tuple[HeteroData, Dict[str, Any]]:
        context = str(payload.get("context", "UNKNOWN"))
        raw_state = payload.get("state") or {}
        mask_raw = payload.get("mask")
        mask = mask_raw if isinstance(mask_raw, dict) else {}

        data = HeteroData()
        data.context = context

        if context.startswith("DEPLOYMENT"):
            phase_id = 0
        elif context.startswith("MOVEMENT"):
            phase_id = 1
        elif context.startswith("WEAPON"):
            phase_id = 2
        elif context.startswith("PHYSICAL"):
            phase_id = 3
        else:
            phase_id = 3
        phase_norm = phase_id / 3.0

        # 1. Global context (12 dims) + raw rewards metadata
        rewards_dict = (payload.get("rewards") or {}) if payload else {}
        bv1 = float(rewards_dict.get("bv1", 0.0))
        bv2 = float(rewards_dict.get("bv2", 0.0))
        alive_bv1 = float(rewards_dict.get("alive_bv1", bv1))
        alive_bv2 = float(rewards_dict.get("alive_bv2", bv2))
        init_bv1 = float(rewards_dict.get("initial_bv1", 0.0))
        init_bv2 = float(rewards_dict.get("initial_bv2", 0.0))
        vp1 = float(rewards_dict.get("vp1", 0.0))
        vp2 = float(rewards_dict.get("vp2", 0.0))
        cur_pid = float(raw_state.get("current_player_id", 0))

        raw_gc = raw_state.get("global_context")
        if raw_gc is not None and len(raw_gc) == self.GLOBAL_CTX_DIM:
            data.global_context = torch.tensor([raw_gc], dtype=torch.float32)
        else:
            turn = float(raw_state.get("turn_number", 0))
            round_num = float(raw_state.get("round_number", 1))
            my_act = float(raw_state.get("my_activations_left", 0))
            en_act = float(raw_state.get("enemy_activations_left", 0))
            tot_ibv = (init_bv1 + init_bv2) if (init_bv1 + init_bv2) > 0.0 else max(bv1 + bv2, 1.0)
            w_val = float(self.board_width or 16)
            h_val = float(self.board_height or 17)
            data.global_context = torch.tensor(
                [[
                    min(turn, 300.0) / 300.0,
                    round_num / 30.0,
                    phase_norm,
                    1.0 if raw_state.get("is_initiative_winner", False) else 0.0,
                    my_act / 12.0,
                    en_act / 12.0,
                    bv1 / tot_ibv,
                    bv2 / tot_ibv,
                    0.0,
                    0.0,
                    w_val / 32.0,
                    h_val / 34.0,
                ]],
                dtype=torch.float32,
            )

        data.raw_rewards = torch.tensor(
            [[bv1, bv2, alive_bv1, alive_bv2, init_bv1, init_bv2, vp1, vp2, cur_pid]],
            dtype=torch.float32,
        )

        # 2. Hex nodes & 6 directional adjacency edges
        if self.static_hex_features is not None:
            data["hex"].x = self.static_hex_features.clone()
        else:
            data["hex"].x = torch.empty((0, self.HEX_FEAT_DIM), dtype=torch.float32)

        if self.static_hex_adjacency_edges is not None and self.static_hex_adjacency_edges.numel() > 0:
            edge_arr = self.static_hex_adjacency_edges
            for dir_idx in range(6):
                dir_mask = edge_arr[:, 2] == dir_idx
                data["hex", f"hexAdj_{dir_idx}", "hex"].edge_index = (
                    edge_arr[dir_mask, :2].T.contiguous()
                )
        else:
            for dir_idx in range(6):
                data["hex", f"hexAdj_{dir_idx}", "hex"].edge_index = torch.empty(
                    (2, 0), dtype=torch.long
                )

        # 3. Unit nodes (89 dims)
        raw_entities = raw_state.get("entities") or []
        entity_id_map = [int(x) for x in (raw_state.get("entity_id_map") or [])]
        if raw_entities:
            ut = torch.tensor(raw_entities, dtype=torch.float32)
            if ut.size(1) < self.UNIT_FEAT_DIM:
                pad = torch.zeros((ut.size(0), self.UNIT_FEAT_DIM - ut.size(1)), dtype=torch.float32)
                ut = torch.cat([ut, pad], dim=1)
            data["unit"].x = ut[:, : self.UNIT_FEAT_DIM].contiguous()
        else:
            data["unit"].x = torch.empty((0, self.UNIT_FEAT_DIM), dtype=torch.float32)

        # 4. Weapon nodes (14 dims) & equips / targeted edges
        raw_weapons = raw_state.get("weapons") or []
        if raw_weapons:
            wt = torch.tensor(raw_weapons, dtype=torch.float32)
            if wt.size(1) < self.WEAPON_FEAT_DIM:
                pad = torch.zeros((wt.size(0), self.WEAPON_FEAT_DIM - wt.size(1)), dtype=torch.float32)
                wt = torch.cat([wt, pad], dim=1)
            data["weapon"].x = wt[:, : self.WEAPON_FEAT_DIM].contiguous()
        else:
            data["weapon"].x = torch.empty((0, self.WEAPON_FEAT_DIM), dtype=torch.float32)

        equips_ei = self._sort_edge_pairs(raw_state.get("equips_edges") or [])
        data["weapon", "equips", "unit"].edge_index = equips_ei
        data["unit", "equipped_with", "weapon"].edge_index = self._sort_reversed_edge_index(equips_ei)

        data["weapon", "targeted", "unit"].edge_index = self._sort_edge_pairs(
            raw_state.get("declared_attack_edges") or []
        )

        # 5. Occupies <-> occupied_by
        occ_raw = raw_state.get("occupies_edges")
        if occ_raw is not None:
            occ_ei = self._sort_edge_pairs(occ_raw)
        else:
            # Derive from unit normalized coords for alive units
            w_denom = max(self.board_width - 1, 1)
            h_denom = max(self.board_height - 1, 1)
            pairs = []
            for ui, ent in enumerate(raw_entities):
                if len(ent) > 20 and ent[20] > 0.5:
                    continue
                if self.board_width > 0 and self.board_height > 0:
                    ux = int(round(((float(ent[1]) + 1.0) * 0.5) * w_denom))
                    uy = int(round(((float(ent[2]) + 1.0) * 0.5) * h_denom))
                    if 0 <= ux < self.board_width and 0 <= uy < self.board_height:
                        pairs.append((ui, uy * self.board_width + ux))
            occ_ei = self._sort_edge_pairs(pairs)
        data["unit", "occupies", "hex"].edge_index = occ_ei
        data["hex", "occupied_by", "unit"].edge_index = self._sort_reversed_edge_index(occ_ei)

        # 6. Dynamic LOS / Cover / Threat / TMM Reachability Edges (+ canonically sorted reverse edges)
        def add_ephemeral(key: str, src: str, dst: str, fwd_rel: str, rev_rel: Optional[str]) -> None:
            if self.ablate_ephemeral:
                data[src, fwd_rel, dst].edge_index = torch.empty((2, 0), dtype=torch.long)
                if rev_rel is not None:
                    data[dst, rev_rel, src].edge_index = torch.empty((2, 0), dtype=torch.long)
                return
            ei = self._sort_edge_pairs(raw_state.get(key) or [])
            data[src, fwd_rel, dst].edge_index = ei
            if rev_rel is not None:
                data[dst, rev_rel, src].edge_index = self._sort_reversed_edge_index(ei)

        def add_ephemeral_with_attr(
            key: str,
            attr_key: str,
            attr_dim: int,
            src: str,
            dst: str,
            fwd_rel: str,
            rev_rel: Optional[str],
        ) -> None:
            if self.ablate_ephemeral:
                data[src, fwd_rel, dst].edge_index = torch.empty((2, 0), dtype=torch.long)
                data[src, fwd_rel, dst].edge_attr = torch.empty((0, attr_dim), dtype=torch.float32)
                if rev_rel is not None:
                    data[dst, rev_rel, src].edge_index = torch.empty((2, 0), dtype=torch.long)
                    data[dst, rev_rel, src].edge_attr = torch.empty((0, attr_dim), dtype=torch.float32)
                return
            ei, ea = self._sort_edge_pairs_with_attr(
                raw_state.get(key) or [], raw_state.get(attr_key), attr_dim
            )
            data[src, fwd_rel, dst].edge_index = ei
            data[src, fwd_rel, dst].edge_attr = ea
            if rev_rel is not None:
                rev_ei, rev_ea = self._sort_reversed_edge_index_with_attr(ei, ea)
                data[dst, rev_rel, src].edge_index = rev_ei
                data[dst, rev_rel, src].edge_attr = rev_ea

        add_ephemeral_with_attr(
            "los_target_edges", "los_target_edge_attr", self.LOS_TARGET_ATTR_DIM, "unit", "unit", "LOSTarget", None
        )
        add_ephemeral_with_attr(
            "los_threat_edges",
            "los_threat_edge_attr",
            self.LOS_THREAT_ATTR_DIM,
            "unit",
            "hex",
            "LOSThreat",
            "threatenedByLOS",
        )
        add_ephemeral("partial_cover_edges", "unit", "hex", "partialCover", "providesCoverAgainst")
        add_ephemeral("movement_threat_edges", "unit", "hex", "movementThreat", "threatenedByMove")
        for b in range(5):
            add_ephemeral(
                f"move_type_tmm_{b}_edges",
                "unit",
                "hex",
                f"moveTypeTMM_{b}",
                f"reachableTMM_{b}",
            )

        # 7. Canonical Weapon-Ordered ActionTree (`action.x: 18`, 3-slot bindings, bijection guard)
        self._build_action_tree(
            data=data,
            context=context,
            phase_norm=phase_norm,
            mask=mask,
            target_action=payload.get("target_action") or mask.get("target_action") or {},
            entity_id_map=entity_id_map,
        )
        return data, mask

    def _build_action_tree(
        self,
        data: HeteroData,
        context: str,
        phase_norm: float,
        mask: Dict[str, Any],
        target_action: Any,
        entity_id_map: List[int],
    ) -> None:
        if not isinstance(target_action, dict):
            target_action = {}

        action_x: List[List[float]] = []
        action_type_id: List[int] = []
        parent_idx: List[int] = []
        next_parent_idx: List[int] = []
        source_unit_idx: List[int] = []
        target_node_idx: List[int] = []
        target_node_kind: List[int] = []
        target_weapon_idx: List[int] = []
        weapon_heat_delta: List[float] = []
        primary_target_unit_idx: List[int] = []
        is_last_primary_slot: List[bool] = []
        hits_primary_target: List[bool] = []
        # raw_meta: [path_idx, twist, target_v2_idx, weapon_gid_or_phys_type, src_game_id, tgt_game_id]
        raw_meta: List[List[int]] = []
        true_seq: List[int] = []

        def game_id_of(v2_ui: int) -> int:
            if 0 <= v2_ui < len(entity_id_map):
                return entity_id_map[v2_ui]
            return -1

        def push_node(
            atype: int,
            cont: Tuple[float, ...],
            par: int,
            nxt: int,
            src_u: int,
            tgt_node: int,
            tgt_kind: int,
            tgt_w: int,
            heat_d: float,
            prim_u: int,
            is_last_p: bool,
            hits_p: bool,
            meta: Tuple[int, int, int, int, int, int],
        ) -> int:
            idx = len(action_x)
            resolved_nxt = idx if nxt == -999 else nxt
            action_x.append(self._make_action_feature(atype, *cont))
            action_type_id.append(atype)
            parent_idx.append(par)
            next_parent_idx.append(resolved_nxt)
            source_unit_idx.append(src_u)
            target_node_idx.append(tgt_node)
            target_node_kind.append(tgt_kind)
            target_weapon_idx.append(tgt_w)
            weapon_heat_delta.append(float(heat_d))
            primary_target_unit_idx.append(prim_u)
            is_last_primary_slot.append(bool(is_last_p))
            hits_primary_target.append(bool(hits_p))
            raw_meta.append(list(meta))
            return idx

        selectable_units = sorted({int(u) for u in (mask.get("selectable_entities") or []) if int(u) >= 0})
        unit_x = data["unit"].x
        hex_x = data["hex"].x
        w = max(self.board_width, 1)
        h = max(self.board_height, 1)
        w_denom = max(w - 1, 1)
        h_denom = max(h - 1, 1)
        next_group_id = 1_000_000

        if context.startswith("MOVEMENT") or context.startswith("DEPLOYMENT"):
            is_deploy = context.startswith("DEPLOYMENT")
            valid_paths = mask.get("valid_paths") or []
            paths_by_src: Dict[int, List[Dict[str, Any]]] = {}
            for pm in valid_paths:
                su = int(pm.get("source_entity_index", -1))
                if su >= 0:
                    paths_by_src.setdefault(su, []).append(pm)
            if not selectable_units:
                selectable_units = sorted(paths_by_src.keys())

            chosen_path_idx = target_action.get("selected_path_index", -1)
            chosen_path_idx = -1 if chosen_path_idx is None else int(chosen_path_idx)

            # Precompute per-unit max ready weapon range & LOSThreat lookup for exact
            # SE(2)-invariant MOVE_HEX / MOVE_PATH pure-physics geometry (matching action_tree.rs)
            num_units_t = unit_x.size(0)
            unit_max_r = [0] * num_units_t
            wx_t = data["weapon"].x
            equips_ei = data["weapon", "equips", "unit"].edge_index
            if equips_ei.numel() > 0 and wx_t.size(0) > 0:
                eq_src = equips_ei[0].tolist()
                eq_dst = equips_ei[1].tolist()
                for wi_e, ui_e in zip(eq_src, eq_dst):
                    if 0 <= ui_e < num_units_t and float(wx_t[wi_e, 5].item()) > 0.5:
                        lr_v = int(round(float(wx_t[wi_e, 3].item()) * 24.0))
                        if lr_v > unit_max_r[ui_e]:
                            unit_max_r[ui_e] = lr_v

            los_threat_lookup: Dict[Tuple[int, int], Tuple[bool, bool, bool]] = {}
            lt_store = data["unit", "LOSThreat", "hex"]
            if lt_store.edge_index.numel() > 0 and hasattr(lt_store, "edge_attr") and lt_store.edge_attr.size(0) > 0:
                lt_s = lt_store.edge_index[0].tolist()
                lt_d = lt_store.edge_index[1].tolist()
                lt_a = lt_store.edge_attr.tolist()
                for s_i, d_i, row_a in zip(lt_s, lt_d, lt_a):
                    los_threat_lookup[(int(s_i), int(d_i))] = (
                        row_a[4] > 0.5,
                        row_a[5] > 0.5,
                        row_a[6] > 0.5,
                    )

            alive_enemies: List[Tuple[int, int, int, int]] = []
            for ei_u in range(num_units_t):
                if (
                    float(unit_x[ei_u, 0].item()) < 0.5
                    and float(unit_x[ei_u, 20].item()) < 0.5
                    and float(unit_x[ei_u, 99].item()) > 0.5
                ):
                    ex_u = int(round(((float(unit_x[ei_u, 1].item()) + 1.0) * 0.5) * w_denom))
                    ey_u = int(round(((float(unit_x[ei_u, 2].item()) + 1.0) * 0.5) * h_denom))
                    alive_enemies.append((ei_u, ex_u, ey_u, unit_max_r[ei_u]))
            n_en_f = float(max(len(alive_enemies), 1))
            pi_over_3 = math.pi / 3.0

            for ui in selectable_units:
                sgid = game_id_of(ui)
                u_node = push_node(
                    self.ACTION_SELECT_UNIT,
                    (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                    -1,
                    -999,
                    ui,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    False,
                    False,
                    (-1, 0, -1, -1, sgid, -1),
                )
                mvs = paths_by_src.get(ui, [])
                if not mvs:
                    push_node(
                        self.ACTION_END_OR_HOLD_FIRE,
                        (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                        u_node,
                        -2,
                        ui,
                        -1,
                        0,
                        -1,
                        0.0,
                        -1,
                        False,
                        False,
                        (-1, 0, -1, -1, sgid, -1),
                    )
                    continue

                ux = int(round(((float(unit_x[ui, 1].item()) + 1.0) * 0.5) * w_denom)) if ui < num_units_t else 0
                uy = int(round(((float(unit_x[ui, 2].item()) + 1.0) * 0.5) * h_denom)) if ui < num_units_t else 0
                u_max_r = unit_max_r[ui] if ui < num_units_t else 0
                is_biped = bool(ui < num_units_t and float(unit_x[ui, 31].item()) > 0.5)
                is_vehicle = bool(ui < num_units_t and float(unit_x[ui, 32].item()) > 0.5)
                is_infantry = bool(ui < num_units_t and float(unit_x[ui, 33].item()) > 0.5)
                sec_locked = bool(ui < num_units_t and float(unit_x[ui, 57].item()) > 0.5)

                by_hex: Dict[int, List[Dict[str, Any]]] = {}
                for pm in mvs:
                    hidx = int(pm.get("dest_index", -1))
                    if hidx >= 0:
                        by_hex.setdefault(hidx, []).append(pm)

                for hidx in sorted(by_hex.keys()):
                    dx = hidx % w
                    dy = hidx // w
                    dist = 0.0 if is_deploy else (self.coords_distance(ux, uy, dx, dy) / 15.0)
                    hmvs = sorted(
                        by_hex[hidx],
                        key=lambda m: (
                            int(m.get("move_mode", 0)),
                            int(m.get("dest_facing", 0)) % 6,
                            bool(m.get("ends_prone", False)),
                            int(m.get("mp_used", 0)),
                        ),
                    )
                    best_tmm = max(int(m.get("tmm", 0)) for m in hmvs) / 5.0

                    if hidx < hex_x.size(0):
                        dest_elev = float(hex_x[hidx, 4].item())
                        has_woods = 1.0 if (hex_x[hidx, 5].item() > 0.5 or hex_x[hidx, 6].item() > 0.5) else 0.0
                        water_d = int(round(float(hex_x[hidx, 7].item()) * 4.0))
                        has_water = 1.0 if water_d > 0 else 0.0
                        cover_flag = 1.0 if (has_woods > 0.5 or water_d == 1) else 0.0
                    else:
                        dest_elev = has_woods = has_water = cover_flag = 0.0

                    is_h1_hex = is_vehicle or is_infantry or all(bool(m.get("ends_prone", False)) for m in hmvs)
                    min_ed = 1_000_000
                    nearest_epos: Optional[Tuple[int, int]] = None
                    n_los = 0
                    n_u_in_r = 0
                    n_e_in_r = 0
                    for ei_u, ex_u, ey_u, e_max_r in alive_enemies:
                        d_e = self.coords_distance(dx, dy, ex_u, ey_u)
                        if d_e < min_ed:
                            min_ed = d_e
                            nearest_epos = (ex_u, ey_u)
                        if d_e == 0:
                            can_see = True
                            e_ir = e_max_r > 0
                        else:
                            rec = los_threat_lookup.get((ei_u, hidx))
                            if rec is not None:
                                can_see = rec[1] if is_h1_hex else rec[0]
                                e_ir = rec[2]
                            else:
                                can_see = False
                                e_ir = False
                        if can_see:
                            n_los += 1
                            if u_max_r > 0 and d_e <= u_max_r:
                                n_u_in_r += 1
                            if e_ir:
                                n_e_in_r += 1
                    min_enemy_dist_norm = 0.0 if not alive_enemies else min(min_ed / 24.0, 2.0)
                    u_los_frac = 0.0 if not alive_enemies else (n_los / n_en_f)
                    u_in_r_frac = 0.0 if not alive_enemies else (n_u_in_r / n_en_f)
                    e_in_r_frac = 0.0 if not alive_enemies else (n_e_in_r / n_en_f)

                    mh_node = push_node(
                        self.ACTION_MOVE_HEX,
                        (
                            dist,
                            dest_elev,
                            has_woods,
                            has_water,
                            cover_flag,
                            best_tmm,
                            min_enemy_dist_norm,
                            u_los_frac,
                            u_in_r_frac,
                            e_in_r_frac,
                        ),
                        u_node,
                        -999,
                        ui,
                        hidx,
                        1,
                        -1,
                        0.0,
                        -1,
                        False,
                        False,
                        (-1, 0, hidx, -1, sgid, -1),
                    )
                    for pm in hmvs:
                        facing = int(pm.get("dest_facing", 0)) % 6
                        fr = facing * math.pi / 3.0
                        mp_used = float(pm.get("mp_used", 0)) / 15.0
                        mode = int(pm.get("move_mode", 0))
                        if mode == 0 and pm.get("move_mode") is None:
                            if pm.get("is_jump"):
                                mode = 3
                            elif pm.get("is_run"):
                                mode = 2
                            elif pm.get("is_walk") and int(pm.get("mp_used", 0)) > 0:
                                mode = 1
                        tmm_val = float(pm.get("tmm", 0)) / 5.0
                        psr_risk = 1.0 if bool(pm.get("psr_risk", False)) else 0.0
                        ep_bool = bool(pm.get("ends_prone", False))
                        ends_prone = 1.0 if ep_bool else 0.0
                        pidx = int(pm.get("path_index", -1))

                        is_h1_path = is_vehicle or is_infantry or ep_bool
                        n_arc_in_r = 0
                        n_rear_exp = 0
                        for ei_u, ex_u, ey_u, _ in alive_enemies:
                            d_e = self.coords_distance(dx, dy, ex_u, ey_u)
                            if d_e == 0:
                                can_see = True
                            else:
                                rec = los_threat_lookup.get((ei_u, hidx))
                                can_see = (rec[1] if is_h1_path else rec[0]) if rec is not None else False
                            if not can_see:
                                continue
                            if d_e == 0:
                                if u_max_r > 0:
                                    n_arc_in_r += 1
                                continue
                            fa = (self.coords_degree(dx, dy, ex_u, ey_u) - facing * 60) % 360
                            if is_infantry or (is_vehicle and not sec_locked):
                                in_arc = True
                            elif is_biped and (not ep_bool) and (not sec_locked):
                                in_arc = (fa <= 120) or (fa >= 240)
                            else:
                                in_arc = (fa <= 60) or (fa >= 300)
                            if u_max_r > 0 and d_e <= u_max_r and in_arc:
                                n_arc_in_r += 1
                            if (not is_infantry) and (150 < fa < 210):
                                n_rear_exp += 1
                        in_arc_in_r_frac = 0.0 if not alive_enemies else (n_arc_in_r / n_en_f)
                        rear_exp_frac = 0.0 if not alive_enemies else (n_rear_exp / n_en_f)
                        if nearest_epos is None:
                            cos_nearest = 0.0
                        elif nearest_epos == (dx, dy):
                            cos_nearest = 1.0
                        else:
                            cos_nearest = math.cos(
                                self.coords_radian(dx, dy, nearest_epos[0], nearest_epos[1]) - facing * pi_over_3
                            )

                        mp_node = push_node(
                            self.ACTION_MOVE_PATH,
                            (
                                mp_used,
                                math.sin(fr),
                                math.cos(fr),
                                mode / 3.0,
                                tmm_val,
                                psr_risk,
                                ends_prone,
                                in_arc_in_r_frac,
                                rear_exp_frac,
                                cos_nearest,
                            ),
                            mh_node,
                            -2,
                            ui,
                            hidx,
                            1,
                            -1,
                            0.0,
                            -1,
                            False,
                            False,
                            (pidx, facing, hidx, -1, sgid, -1),
                        )
                        pm["node_idx"] = mp_node
                        pm["tier0_node_idx"] = mh_node
                        pm["unit_node_idx"] = u_node
                        if pidx == chosen_path_idx and chosen_path_idx >= 0 and not true_seq:
                            true_seq = [u_node, mh_node, mp_node]

        elif context.startswith("WEAPON"):
            valid_twists = mask.get("valid_twists") or []
            twists_by_src: Dict[int, List[Dict[str, Any]]] = {}
            for tm in valid_twists:
                su = int(tm.get("source_entity_index", -1))
                if su >= 0:
                    twists_by_src.setdefault(su, []).append(tm)
            if not selectable_units:
                selectable_units = sorted(twists_by_src.keys())

            chosen_u = target_action.get("selected_entity_index", target_action.get("selected_entity_id", -1))
            chosen_u = -1 if chosen_u is None else int(chosen_u)
            chosen_tw = target_action.get("torso_twist", target_action.get("twist", 0))
            chosen_tw = 0 if chosen_tw is None else int(chosen_tw)
            chosen_atks = target_action.get("attacks") or []

            for ui in selectable_units:
                sgid = game_id_of(ui)
                u_node = push_node(
                    self.ACTION_SELECT_UNIT,
                    (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                    -1,
                    -999,
                    ui,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    False,
                    False,
                    (-1, 0, -1, -1, sgid, -1),
                )
                hold_node = push_node(
                    self.ACTION_END_OR_HOLD_FIRE,
                    (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                    u_node,
                    -2,
                    ui,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    False,
                    False,
                    (-1, 0, -1, -1, sgid, -1),
                )

                # Precompute valid twists in canonical twist order (-1, 0, +1)
                # Only twists with >= 1 enemy reachable at to_hit <= 12 are kept.
                tw_list = sorted(twists_by_src.get(ui, []), key=lambda t: int(t.get("twist", 0)))
                prepared_twists = []
                for tw_dict in tw_list:
                    tw = int(tw_dict.get("twist", 0))
                    raw_targets = sorted(
                        tw_dict.get("valid_targets") or [],
                        key=lambda tg: int(tg.get("target_entity_index", -1)),
                    )

                    primary_capable: List[Tuple[Dict[str, Any], List[Dict[str, Any]], float]] = []
                    usable_w_by_ord: Dict[int, Dict[str, Any]] = {}
                    tw_weapon_lookup: Dict[Tuple[int, int], Dict[str, Any]] = {}
                    target_by_idx: Dict[int, Dict[str, Any]] = {}

                    for tg in raw_targets:
                        ei = int(tg.get("target_entity_index", -1))
                        if ei < 0:
                            continue
                        valid_ws = [
                            w for w in (tg.get("valid_weapons") or [])
                            if int(w.get("to_hit", 99)) <= 12
                        ]
                        if not valid_ws:
                            continue
                        target_by_idx[ei] = tg
                        max_edmg = 0.0
                        for w_m in valid_ws:
                            w_ord = int(w_m.get("weapon_ord", w_m.get("weapon_id", 0)))
                            usable_w_by_ord.setdefault(w_ord, w_m)
                            tw_weapon_lookup[(ei, w_ord)] = w_m
                            max_edmg += self.expected_weapon_damage(w_m, int(w_m["to_hit"]))
                        primary_capable.append((tg, valid_ws, max_edmg))

                    if primary_capable:
                        prepared_twists.append(
                            (tw_dict, tw, primary_capable, usable_w_by_ord, tw_weapon_lookup, target_by_idx)
                        )

                bc_twist_nodes: Dict[
                    int,
                    Tuple[int, int, Dict[int, Tuple[int, bool, List[Tuple[int, Dict[int, int], int]]]]],
                ] = {}

                if prepared_twists:
                    # Emit single binary DECLARE_FIRE sibling under SELECT_UNIT iff >= 1 valid twist exists
                    declare_node = push_node(
                        self.ACTION_DECLARE_FIRE,
                        (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                        u_node,
                        -999,
                        ui,
                        -1,
                        0,
                        -1,
                        0.0,
                        -1,
                        False,
                        False,
                        (-1, 0, -1, -1, sgid, -1),
                    )
                else:
                    declare_node = -1

                for (
                    tw_dict,
                    tw,
                    primary_capable,
                    usable_w_by_ord,
                    tw_weapon_lookup,
                    target_by_idx,
                ) in prepared_twists:
                    tw_rad = float(tw) * math.pi / 3.0
                    tw_node = push_node(
                        self.ACTION_TORSO_TWIST,
                        (math.sin(tw_rad), math.cos(tw_rad), float(tw) / 3.0, 0.0, 0.0, 0.0, 0.0),
                        declare_node,
                        -999,
                        ui,
                        -1,
                        0,
                        -1,
                        0.0,
                        -1,
                        False,
                        False,
                        (-1, tw, -1, -1, sgid, -1),
                    )
                    tw_dict["node_idx"] = tw_node
                    tw_dict["declare_node_idx"] = declare_node
                    tw_dict["unit_node_idx"] = u_node
                    tw_dict["end_node_idx"] = hold_node

                    all_usable_ords = sorted(usable_w_by_ord.keys())
                    enemy_indices = sorted(target_by_idx.keys())
                    bc_prim_map: Dict[int, Tuple[int, bool, List[Tuple[int, Dict[int, int], int]]]] = {}

                    for p_tg, _p_ws, max_edmg in primary_capable:
                        p_ei = int(p_tg["target_entity_index"])
                        p_in_front = bool(p_tg.get("in_forward_arc", not bool(p_tg.get("is_rear_arc", False))))

                        # Build canonical weapon slots under primary target `p_ei`
                        # Enforcing TW p. 109 Forced Forward-Arc Primary Target rule!
                        slot_weapons: List[Tuple[int, List[Tuple[int, int, bool, Dict[str, Any]]]]] = []
                        for w_ord in all_usable_ords:
                            targets_for_w: List[Tuple[int, int, bool, Dict[str, Any]]] = []
                            for ei in enemy_indices:
                                w_m = tw_weapon_lookup.get((ei, w_ord))
                                if w_m is None:
                                    continue
                                is_sec = ei != p_ei
                                e_tg = target_by_idx[ei]
                                e_in_front = bool(e_tg.get("in_forward_arc", not bool(e_tg.get("is_rear_arc", False))))
                                if is_sec and (not p_in_front) and e_in_front:
                                    continue
                                tn = int(w_m.get("secondary_to_hit", int(w_m["to_hit"]) + (1 if e_in_front else 2))) if is_sec else int(w_m["to_hit"])
                                if tn <= 12:
                                    targets_for_w.append((ei, tn, is_sec, w_m))
                            if targets_for_w:
                                slot_weapons.append((w_ord, targets_for_w))

                        last_primary_slot = -1
                        for s_i, (_, tlist) in enumerate(slot_weapons):
                            if any(ei == p_ei for ei, _, _, _ in tlist):
                                last_primary_slot = s_i
                        if last_primary_slot < 0:
                            continue

                        num_slots = len(slot_weapons)
                        slot_groups = [next_group_id + s_i for s_i in range(num_slots)]
                        next_group_id += num_slots

                        n_prim_w = sum(
                            1 for _, tlist in slot_weapons if any(ei == p_ei for ei, _, _, _ in tlist)
                        )
                        dist_norm = float(p_tg.get("target_dist", 0)) / 24.0
                        p_armor = float(
                            p_tg.get(
                                "target_armor_ratio",
                                unit_x[p_ei, 9].item() if p_ei < unit_x.size(0) else 1.0,
                            )
                        )
                        pgid = int(p_tg.get("target_entity_id", game_id_of(p_ei)))

                        prim_node = push_node(
                            self.ACTION_SELECT_PRIMARY_TARGET,
                            (n_prim_w / 10.0, max_edmg / 40.0, dist_norm, p_armor, 0.0, 0.0),
                            tw_node,
                            slot_groups[0],
                            ui,
                            p_ei,
                            2,
                            -1,
                            0.0,
                            p_ei,
                            False,
                            False,
                            (-1, tw, p_ei, -1, sgid, pgid),
                        )
                        p_tg["node_idx"] = prim_node

                        bc_slots_info: List[Tuple[int, Dict[int, int], int]] = []
                        for s_i, (w_ord, targets_for_w) in enumerate(slot_weapons):
                            cur_g = slot_groups[s_i]
                            nxt_g = slot_groups[s_i + 1] if (s_i + 1) < num_slots else -2
                            is_last_p = (s_i == last_primary_slot)
                            w_base = usable_w_by_ord[w_ord]
                            w_gid = int(w_base["weapon_id"])
                            w_heat = float(w_base.get("weapon_heat", 0.0))
                            ammo_r = float(w_base.get("ammo_ratio", 1.0))

                            assign_by_tgt: Dict[int, int] = {}
                            for ei, tn, is_sec, w_m in targets_for_w:
                                e_tg = target_by_idx[ei]
                                p_hit = self.to_hit_probability(tn)
                                edmg = self.expected_weapon_damage(w_m, tn)
                                is_rear = 1.0 if bool(e_tg.get("is_rear_arc", not bool(e_tg.get("in_forward_arc", True)))) else 0.0
                                egid = int(e_tg.get("target_entity_id", game_id_of(ei)))
                                wn = push_node(
                                    self.ACTION_WEAPON_ASSIGN_TARGET,
                                    (
                                        p_hit,
                                        0.0 if is_sec else 1.0,
                                        edmg / 20.0,
                                        w_heat / 15.0,
                                        ammo_r,
                                        is_rear,
                                    ),
                                    cur_g,
                                    nxt_g,
                                    ui,
                                    ei,
                                    2,
                                    w_gid,
                                    w_heat,
                                    p_ei,
                                    is_last_p,
                                    not is_sec,
                                    (-1, tw, ei, w_gid, sgid, egid),
                                )
                                assign_by_tgt[ei] = wn
                                if not is_sec:
                                    w_m["node_idx"] = wn

                            skip_node = push_node(
                                self.ACTION_WEAPON_SKIP,
                                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                cur_g,
                                nxt_g,
                                ui,
                                -1,
                                0,
                                w_gid,
                                0.0,
                                p_ei,
                                is_last_p,
                                False,
                                (-1, tw, -1, w_gid, sgid, -1),
                            )
                            bc_slots_info.append((w_gid, assign_by_tgt, skip_node))

                        bc_prim_map[p_ei] = (prim_node, p_in_front, bc_slots_info)
                    bc_twist_nodes[tw] = (declare_node, tw_node, bc_prim_map)

                # Reconstruct canonical teacher-forcing y_sequence for WEAPON_BC if matching unit
                if target_action and (ui == chosen_u or (chosen_u == -1 and len(selectable_units) == 1)):
                    if not chosen_atks:
                        true_seq = [u_node, hold_node]
                    elif chosen_tw in bc_twist_nodes:
                        dec_node, tw_node, bc_prim_map = bc_twist_nodes[chosen_tw]
                        # Determine TW p. 109 primary target: first forward-arc attacked target, else first attacked target
                        atk_by_wid: Dict[int, int] = {}
                        ordered_tgts: List[int] = []
                        for att in chosen_atks:
                            if not isinstance(att, dict):
                                continue
                            t_i = int(att.get("target_entity_index", att.get("target_id", -1)))
                            w_id = int(att.get("weapon_id", -1))
                            if t_i >= 0 and w_id >= 0 and w_id not in atk_by_wid:
                                atk_by_wid[w_id] = t_i
                                ordered_tgts.append(t_i)
                        prim_t = -1
                        for t_i in ordered_tgts:
                            if t_i in bc_prim_map and bc_prim_map[t_i][1]:
                                prim_t = t_i
                                break
                        if prim_t < 0:
                            for t_i in ordered_tgts:
                                if t_i in bc_prim_map:
                                    prim_t = t_i
                                    break
                        if prim_t >= 0:
                            prim_node, _, bc_slots_info = bc_prim_map[prim_t]
                            seq = [u_node, dec_node, tw_node, prim_node]
                            for w_gid, assign_by_tgt, skip_node in bc_slots_info:
                                want_t = atk_by_wid.get(w_gid, -1)
                                if want_t in assign_by_tgt:
                                    seq.append(assign_by_tgt[want_t])
                                else:
                                    seq.append(skip_node)
                            true_seq = seq
                        else:
                            true_seq = [u_node, hold_node]

        elif context.startswith("PHYSICAL"):
            valid_targets = mask.get("valid_targets") or []
            tgts_by_src: Dict[int, List[Dict[str, Any]]] = {}
            for tm in valid_targets:
                su = int(tm.get("source_entity_index", -1))
                if su >= 0:
                    tgts_by_src.setdefault(su, []).append(tm)
            if not selectable_units:
                selectable_units = sorted(tgts_by_src.keys())

            chosen_u = target_action.get("selected_entity_index", target_action.get("selected_entity_id", -1))
            chosen_u = -1 if chosen_u is None else int(chosen_u)
            chosen_tgt = -1
            chosen_ptype = -1
            if isinstance(target_action.get("attack"), dict):
                att = target_action["attack"]
                chosen_tgt = int(att.get("target_id", att.get("target_entity_index", -1)))
                chosen_ptype = int(att.get("action_type", att.get("physical_action_type", -1)))
            elif isinstance(target_action.get("attacks"), list) and target_action["attacks"]:
                att = target_action["attacks"][0]
                if isinstance(att, dict):
                    chosen_tgt = int(att.get("target_entity_index", att.get("target_id", -1)))
                    chosen_ptype = int(att.get("physical_action_type", att.get("action_type", -1)))

            for ui in selectable_units:
                sgid = game_id_of(ui)
                u_node = push_node(
                    self.ACTION_SELECT_UNIT,
                    (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                    -1,
                    -999,
                    ui,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    False,
                    False,
                    (-1, 0, -1, -1, sgid, -1),
                )
                pass_node = push_node(
                    self.ACTION_END_OR_HOLD_FIRE,
                    (phase_norm, 0.0, 0.0, 0.0, 0.0, 0.0),
                    u_node,
                    -2,
                    ui,
                    -1,
                    0,
                    -1,
                    0.0,
                    -1,
                    False,
                    False,
                    (-1, 0, -1, -1, sgid, -1),
                )

                tgt_lookup: Dict[int, Tuple[int, Dict[int, int]]] = {}
                for tm in sorted(tgts_by_src.get(ui, []), key=lambda t: int(t.get("target_entity_index", -1))):
                    ei = int(tm.get("target_entity_index", -1))
                    atks = [a for a in (tm.get("valid_attacks") or []) if int(a.get("to_hit", 99)) <= 12]
                    if ei < 0 or not atks:
                        continue
                    armor_r = float(
                        tm.get(
                            "target_armor_ratio",
                            unit_x[ei, 9].item() if ei < unit_x.size(0) else 1.0,
                        )
                    )
                    is_prone = 1.0 if bool(tm.get("target_is_prone", False)) else 0.0
                    egid = int(tm.get("target_entity_id", game_id_of(ei)))
                    pt_node = push_node(
                        self.ACTION_SELECT_PHYSICAL_TARGET,
                        (armor_r, is_prone, 0.0, 0.0, 0.0, 0.0),
                        u_node,
                        -999,
                        ui,
                        ei,
                        2,
                        -1,
                        0.0,
                        -1,
                        False,
                        False,
                        (-1, 0, ei, -1, sgid, egid),
                    )
                    tm["node_idx"] = pt_node
                    p_map: Dict[int, int] = {}
                    for am in atks:
                        po_type = int(am.get("action_type", -1))
                        kind_idx = am.get("atk_kind_idx")
                        if kind_idx is None:
                            nm = str(am.get("name", "")).upper()
                            if "PUNCH" in nm:
                                kind_idx = 0
                            elif "KICK" in nm:
                                kind_idx = 2
                            else:
                                kind_idx = 4
                        kind_idx = int(kind_idx)
                        if kind_idx in (0, 1):
                            atk_type_norm = 0.0
                            default_psr = False
                        elif kind_idx in (2, 3):
                            atk_type_norm = 1.0 / 3.0
                            default_psr = True
                        else:
                            atk_type_norm = 2.0 / 3.0
                            default_psr = False

                        p_hit = self.to_hit_probability(int(am["to_hit"]))
                        base_dmg = float(am.get("base_damage", 0.0))
                        edmg = p_hit * base_dmg
                        self_psr = 1.0 if bool(am.get("self_psr_risk", default_psr)) else 0.0

                        pa_node = push_node(
                            self.ACTION_PHYSICAL_ATTACK,
                            (p_hit, atk_type_norm, edmg / 20.0, self_psr, 0.0, 0.0),
                            pt_node,
                            -2,
                            ui,
                            ei,
                            2,
                            -1,
                            0.0,
                            -1,
                            False,
                            False,
                            (-1, 0, ei, po_type, sgid, egid),
                        )
                        am["node_idx"] = pa_node
                        p_map[po_type] = pa_node
                    tgt_lookup[ei] = (pt_node, p_map)

                if target_action and (ui == chosen_u or (chosen_u == -1 and len(selectable_units) == 1)):
                    if chosen_tgt in tgt_lookup and chosen_ptype in tgt_lookup[chosen_tgt][1]:
                        pt_node, p_map = tgt_lookup[chosen_tgt]
                        true_seq = [u_node, pt_node, p_map[chosen_ptype]]
                    else:
                        true_seq = [u_node, pass_node]

        # Populate ActionTree tensors on HeteroData['action']
        if action_x:
            data["action"].x = torch.tensor(action_x, dtype=torch.float32)
            data["action"].action_type_id = torch.tensor(action_type_id, dtype=torch.long)
            data["action"].parent_idx = torch.tensor(parent_idx, dtype=torch.long)
            data["action"].next_parent_idx = torch.tensor(next_parent_idx, dtype=torch.long)
            data["action"].source_unit_idx = torch.tensor(source_unit_idx, dtype=torch.long)
            data["action"].target_node_idx = torch.tensor(target_node_idx, dtype=torch.long)
            data["action"].target_node_kind = torch.tensor(target_node_kind, dtype=torch.long)
            data["action"].target_weapon_idx = torch.tensor(target_weapon_idx, dtype=torch.long)
            data["action"].weapon_heat_delta = torch.tensor(weapon_heat_delta, dtype=torch.float32)
            data["action"].primary_target_unit_idx = torch.tensor(primary_target_unit_idx, dtype=torch.long)
            data["action"].is_last_primary_slot = torch.tensor(is_last_primary_slot, dtype=torch.bool)
            data["action"].hits_primary_target = torch.tensor(hits_primary_target, dtype=torch.bool)
            data["action"].raw_meta = torch.tensor(raw_meta, dtype=torch.long)
            if true_seq and target_action:
                data.y_sequence = torch.tensor(true_seq, dtype=torch.long)
            else:
                data.y_sequence = torch.empty((0,), dtype=torch.long)
            data.y_len = torch.tensor([data.y_sequence.size(0)], dtype=torch.long)
        else:
            data["action"].x = torch.empty((0, self.ACTION_FEAT_DIM), dtype=torch.float32)
            for attr in (
                "action_type_id",
                "parent_idx",
                "next_parent_idx",
                "source_unit_idx",
                "target_node_idx",
                "target_node_kind",
                "target_weapon_idx",
                "primary_target_unit_idx",
            ):
                setattr(data["action"], attr, torch.empty((0,), dtype=torch.long))
            data["action"].weapon_heat_delta = torch.empty((0,), dtype=torch.float32)
            data["action"].is_last_primary_slot = torch.empty((0,), dtype=torch.bool)
            data["action"].hits_primary_target = torch.empty((0,), dtype=torch.bool)
            data["action"].raw_meta = torch.empty((0, 6), dtype=torch.long)
            data.y_sequence = torch.empty((0,), dtype=torch.long)
            data.y_len = torch.tensor([0], dtype=torch.long)
