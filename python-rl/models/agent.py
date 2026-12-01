import torch
import torch.nn as nn
from models.encoder import MegaMekHGTEncoder
from models.actor import ActionConditionedPointer
from state_parser import StateParser


class MegaMekAgent(nn.Module):
    """
    Main IMPALA Actor-Critic Module defined in ARCHITECTURE.md (Sections 3c & 3d).
    Contains:
      - The HGT + Perceiver Spatial Encoder.
      - The Value Ensemble (E=8 by default for Epistemic Exploration).
      - The Autoregressive Pointer Decoder (Action head) operating over the
        Unified Hierarchical Action Tree on HeteroData['action'].
    """

    def __init__(self, hidden_dim=128, ensemble_size=8, action_feature_dim=12):
        super().__init__()
        num_latent_queries = 32
        self.encoder = MegaMekHGTEncoder(
            hidden_dim=hidden_dim, num_latent_queries=num_latent_queries, num_layers=4
        )

        # 1. Epistemic Value Ensemble (Critic)
        # Branching from z (dim = (num_latent_queries * hidden_dim) + hidden_dim)
        latent_dim = (num_latent_queries * hidden_dim) + hidden_dim

        self.ensembles = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )
            for _ in range(ensemble_size)
        ])

        # 2. Autoregressive Transformer Decoder (Teacher Forcing & Action Scoring)
        self.actor_pointer = ActionConditionedPointer(
            hidden_dim=hidden_dim,
            action_feature_dim=action_feature_dim,
            latent_dim=latent_dim,
        )

    def compute_values(self, z, return_all=False):
        """
        Computes the V-Trace Value Ensembles (Section 2c).
        """
        v_preds = torch.stack([critic(z) for critic in self.ensembles], dim=-1)
        # v_preds shape: [batch, 1, E]
        v_mean = v_preds.mean(dim=-1)
        v_var = v_preds.var(dim=-1, unbiased=False)
        if return_all:
            return v_mean, v_var, v_preds.squeeze(1)
        return v_mean, v_var

    @staticmethod
    def _get_valid_step_mask(parent_idx, next_parent_idx, exclusivity_group, chosen_seq_indices):
        """
        Phase-agnostic topological mask computation over the Unified Hierarchical Action Tree.
        Returns a boolean tensor of shape (num_actions,) indicating which action nodes are
        valid candidates at step k = len(chosen_seq_indices).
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
            # Terminal leaf reached
            return torch.zeros(num_actions, dtype=torch.bool, device=device)

        valid_mask = (parent_idx == active_parent).clone()
        if not valid_mask.any():
            return valid_mask

        used_groups = set()
        for idx in chosen_seq_indices:
            eg = int(exclusivity_group[int(idx)].item())
            if eg >= 0:
                used_groups.add(eg)

        if used_groups:
            candidate_indices = torch.where(valid_mask)[0].tolist()
            for c in candidate_indices:
                eg_c = int(exclusivity_group[c].item())
                if eg_c >= 0 and eg_c in used_groups:
                    valid_mask[c] = False
                elif int(next_parent_idx[c].item()) == c:
                    # Internal branch node (e.g. SELECT_TARGET): prune if all children are exhausted
                    child_mask = parent_idx == c
                    if child_mask.any():
                        child_egs = exclusivity_group[child_mask].tolist()
                        if all(eg >= 0 and eg in used_groups for eg in child_egs):
                            valid_mask[c] = False

        return valid_mask

    def _score_step(
        self,
        z,
        e_actions,
        hetero_data,
        x_dict,
        seq_indices,
        batch_idx=None,
        parent_idx=None,
        next_parent_idx=None,
        exclusivity_group=None,
    ):
        """
        Core single-step pointer scoring primitive shared across rollout sampling,
        beam search, teacher-forced batch evaluation, and UI probability tree traversal.
        Returns (cand_indices, logits, log_probs) for all valid next action nodes given `seq_indices`.
        """
        action_store = hetero_data["action"]
        p_idx = parent_idx if parent_idx is not None else action_store.parent_idx
        np_idx = next_parent_idx if next_parent_idx is not None else action_store.next_parent_idx
        eg_idx = exclusivity_group if exclusivity_group is not None else action_store.exclusivity_group

        valid_mask = self._get_valid_step_mask(p_idx, np_idx, eg_idx, seq_indices)
        if not valid_mask.any():
            empty = torch.empty((0,), device=z.device)
            return empty.long(), empty, empty

        hist = None if not seq_indices else e_actions[seq_indices].unsqueeze(0)
        s_k = self.actor_pointer.decode_sequence(z, hist)
        cand_indices = torch.where(valid_mask)[0]
        if isinstance(batch_idx, int):
            cand_batch = torch.full((cand_indices.size(0),), batch_idx, dtype=torch.long, device=z.device)
        elif batch_idx is not None:
            cand_batch = batch_idx[cand_indices]
        else:
            cand_batch = None

        logits = self.actor_pointer.score_actions(
            s_k, e_actions[cand_indices], cand_batch, x_dict, hetero_data
        )
        log_probs = torch.log_softmax(logits, dim=-1)
        return cand_indices, logits, log_probs

    def evaluate_actions(self, batch, return_random_baseline=False):
        """
        Evaluates a HeteroData batch containing teacher-forcing y_sequence target actions.
        Uses the exact same _score_step tree traversal as get_action().
        """
        z, x_dict = self.encoder(batch)

        v_preds = torch.stack([critic(z) for critic in self.ensembles], dim=-1).squeeze(1)  # [B, E]
        v_mean = v_preds.mean(dim=-1)  # [B]
        v_variance = v_preds.var(dim=-1, unbiased=False)  # [B]

        batch_size = z.size(0)
        pi_log_prob_total = torch.zeros(batch_size, device=z.device)
        entropy_total = torch.zeros(batch_size, device=z.device)
        correct_total = torch.zeros(batch_size, device=z.device)
        steps_total = torch.zeros(batch_size, device=z.device)
        random_correct_total = torch.zeros(batch_size, device=z.device)

        y_seq_concat = getattr(batch, "y_sequence", None)
        y_lens = getattr(batch, "y_len", None)

        if y_seq_concat is None or y_seq_concat.size(0) == 0:
            ret = [pi_log_prob_total, entropy_total, v_mean, v_variance, v_preds, correct_total, steps_total]
            if return_random_baseline:
                ret.append(random_correct_total)
            return tuple(ret)

        e_actions_batched = self.actor_pointer.compute_action_embeddings(x_dict, batch)
        if e_actions_batched.size(0) == 0:
            ret = [pi_log_prob_total, entropy_total, v_mean, v_variance, v_preds, correct_total, steps_total]
            if return_random_baseline:
                ret.append(random_correct_total)
            return tuple(ret)

        action_batch_idx = (
            batch["action"].batch
            if hasattr(batch["action"], "batch") and batch["action"].batch is not None
            else torch.zeros(e_actions_batched.size(0), dtype=torch.long, device=z.device)
        )
        parent_idx_concat = batch["action"].parent_idx
        next_parent_idx_concat = batch["action"].next_parent_idx
        exclusivity_group_concat = batch["action"].exclusivity_group

        y_offset = 0
        for b in range(batch_size):
            y_len = (
                int(y_lens[b].item())
                if y_lens is not None
                else (y_seq_concat.size(0) if y_seq_concat.dim() > 0 else 0)
            )
            if y_len == 0:
                continue

            y_seq = y_seq_concat[y_offset : y_offset + y_len]
            y_offset += y_len

            mask_b = action_batch_idx == b
            e_actions = e_actions_batched[mask_b]
            parent_idx = parent_idx_concat[mask_b]
            next_parent_idx = next_parent_idx_concat[mask_b]
            exclusivity_group = exclusivity_group_concat[mask_b]

            chosen_seq_indices = []
            for k in range(y_len):
                target_idx = int(y_seq[k].item())
                cands, logits, log_probs = self._score_step(
                    z[b : b + 1],
                    e_actions,
                    batch,
                    x_dict,
                    chosen_seq_indices,
                    batch_idx=b,
                    parent_idx=parent_idx,
                    next_parent_idx=next_parent_idx,
                    exclusivity_group=exclusivity_group,
                )
                if cands.numel() == 0:
                    break

                relative_target = (cands == target_idx).nonzero(as_tuple=True)[0]
                if relative_target.numel() == 0:
                    break

                rel_idx = int(relative_target.item())
                probs = log_probs.exp()
                random_correct_total[b] += 1.0 / cands.numel()
                pi_log_prob_total[b] += log_probs[rel_idx]
                entropy_total[b] += -(probs * log_probs).sum()

                if int(logits.argmax().item()) == rel_idx:
                    correct_total[b] += 1
                steps_total[b] += 1
                chosen_seq_indices.append(target_idx)

        ret = [pi_log_prob_total, entropy_total, v_mean, v_variance, v_preds, correct_total, steps_total]
        if return_random_baseline:
            ret.append(random_correct_total)
        return tuple(ret)

    def _sample_agnostic_trajectory(
        self, z, e_actions, batch_idx, hetero_data, x_dict, deterministic=False, beam_width=3, max_steps=32
    ):
        """
        Phase-agnostically generates an action sequence over the Unified Hierarchical Action Tree:
          - When `deterministic=False`: samples autoregressively from Categorical(logits) at each step.
          - When `deterministic=True`: runs top-`beam_width` beam search starting from a single root beam.
        """
        if not deterministic:
            seq, total_log_prob = [], 0.0
            for _ in range(max_steps):
                cands, logits, log_probs = self._score_step(z, e_actions, hetero_data, x_dict, seq, batch_idx)
                if cands.numel() == 0:
                    break
                rel_idx = int(torch.distributions.Categorical(logits=logits).sample().item())
                seq.append(int(cands[rel_idx].item()))
                total_log_prob += float(log_probs[rel_idx].item())
            return seq, total_log_prob

        # Deterministic Beam Search: each beam is (log_prob_sum, seq_indices, is_done)
        next_parent_idx = hetero_data["action"].next_parent_idx
        beams = [(0.0, [], False)]
        for _ in range(max_steps):
            if all(done for _, _, done in beams):
                break
            next_beams = []
            for lp_sum, seq, done in beams:
                if done:
                    next_beams.append((lp_sum, seq, True))
                    continue
                cands, _, log_probs = self._score_step(z, e_actions, hetero_data, x_dict, seq, batch_idx)
                if cands.numel() == 0:
                    next_beams.append((lp_sum, seq, True))
                    continue
                top_k = min(beam_width, cands.numel())
                top_lps, top_rel = torch.topk(log_probs, k=top_k)
                for lp_val, rel_idx in zip(top_lps.tolist(), top_rel.tolist()):
                    node_idx = int(cands[rel_idx].item())
                    is_terminal = int(next_parent_idx[node_idx].item()) == -2
                    next_beams.append((lp_sum + lp_val, seq + [node_idx], is_terminal))
            beams = sorted(next_beams, key=lambda b: b[0], reverse=True)[:beam_width]

        best_lp, best_seq, _ = beams[0]
        return best_seq, best_lp

    @staticmethod
    def _decode_trajectory(hetero_data, chosen_seq_indices):
        """
        Decodes a sequence of chosen action node indices into the MegaMek RLActionResponse dict.
        """
        phase_type = int(round(float(hetero_data.global_context[0, 2].item())))
        if not chosen_seq_indices or hetero_data["action"].x.size(0) == 0:
            if phase_type == 1:
                return {"selected_entity_id": -1, "twist": 0, "attacks": []}
            if phase_type == 2:
                return {"selected_entity_id": -1, "attack": None}
            return {"selected_entity_id": -1, "selected_path_index": -1}

        action_store = hetero_data["action"]
        action_types = action_store.action_type_id
        source_units = action_store.source_unit_idx
        raw_meta = action_store.raw_meta

        selected_entity_id = int(source_units[chosen_seq_indices[0]].item())

        if phase_type == 0:  # MOVEMENT or DEPLOYMENT
            selected_path_index = -1
            for idx in chosen_seq_indices:
                if int(action_types[idx].item()) == StateParser.ACTION_MOVE_PATH:
                    selected_path_index = int(raw_meta[idx, 0].item())
                    break
            return {
                "selected_entity_id": selected_entity_id,
                "selected_path_index": selected_path_index,
            }

        if phase_type == 1:  # WEAPON
            twist = 0
            attacks = []
            for idx in chosen_seq_indices:
                act_type = int(action_types[idx].item())
                if act_type == StateParser.ACTION_TORSO_TWIST:
                    twist = int(raw_meta[idx, 1].item())
                elif act_type == StateParser.ACTION_FIRE_WEAPON:
                    attacks.append({
                        "target_id": int(raw_meta[idx, 2].item()),
                        "weapon_id": int(raw_meta[idx, 3].item()),
                    })
            return {
                "selected_entity_id": selected_entity_id,
                "twist": twist,
                "attacks": attacks,
            }

        if phase_type == 2:  # PHYSICAL
            attack = None
            for idx in chosen_seq_indices:
                act_type = int(action_types[idx].item())
                if act_type == StateParser.ACTION_PHYSICAL_ATTACK:
                    attack = {
                        "target_id": int(raw_meta[idx, 2].item()),
                        "action_type": int(raw_meta[idx, 3].item()),
                    }
                    break
            return {
                "selected_entity_id": selected_entity_id,
                "attack": attack,
            }

        return {"selected_entity_id": selected_entity_id, "selected_path_index": -1}

    @torch.no_grad()
    def _score_tree_recursive(self, hetero_data, chosen_seq=None):
        """
        Phase-agnostically scores the Unified Hierarchical Action Tree via recursive descent
        starting from `chosen_seq` (default `[]`).

        Returns:
            cond_probs: dict[int, float] mapping each reachable `node_idx` to P(node_idx | parent_seq)
            joint_probs: dict[int, float] mapping each reachable `node_idx` to P(seq_to_node_idx | chosen_seq)
        """
        if (
            hetero_data is None
            or "action" not in hetero_data.node_types
            or hetero_data["action"].x is None
            or hetero_data["action"].x.size(0) == 0
        ):
            return {}, {}

        z, x_dict = self.encoder(hetero_data)
        e_actions = self.actor_pointer.compute_action_embeddings(x_dict, hetero_data)
        next_parent_idx = hetero_data["action"].next_parent_idx

        cond_probs = {}
        joint_probs = {}

        def _traverse(seq, prefix_prob=1.0):
            cands, _, log_probs = self._score_step(z, e_actions, hetero_data, x_dict, seq)
            for node_idx, c_prob in zip(cands.tolist(), log_probs.exp().tolist()):
                j_prob = prefix_prob * c_prob
                cond_probs[node_idx] = c_prob
                joint_probs[node_idx] = j_prob

                # Recurse into structural tree children whenever `node_idx` is its own next parent
                # (SELECT_UNIT, MOVE_HEX, TORSO_TWIST, SELECT_TARGET). Terminal leaves (-2) and
                # cyclic multi-weapon loop-backs (FIRE_WEAPON -> twist_node_idx) stop automatically.
                if int(next_parent_idx[node_idx].item()) == node_idx:
                    _traverse(seq + [node_idx], j_prob)

        _traverse(list(chosen_seq) if chosen_seq else [])
        return cond_probs, joint_probs

    @classmethod
    def _annotate_mask_recursive(cls, obj, cond_probs, joint_probs):
        """
        Recursively walks `mask_tree` and populates probability fields on any dictionary
        that was tagged with `node_idx` by `StateParser.parse_to_heterodata`.
        """
        if isinstance(obj, dict):
            if "node_idx" in obj:
                n_idx = obj["node_idx"]
                is_joint_node = ("unit_node_idx" in obj) or ("tier0_node_idx" in obj)
                obj["prob"] = joint_probs.get(n_idx, 0.0) if is_joint_node else cond_probs.get(n_idx, 0.0)
                obj["cond_prob"] = cond_probs.get(n_idx, 0.0)
            if "unit_node_idx" in obj:
                obj["unit_prob"] = joint_probs.get(obj["unit_node_idx"], 0.0)
            if "tier0_node_idx" in obj:
                obj["hex_prob"] = cond_probs.get(obj["tier0_node_idx"], 0.0)
                obj["facing_prob"] = cond_probs.get(obj.get("node_idx", -1), 0.0)
            if "end_node_idx" in obj:
                obj["end_prob"] = cond_probs.get(obj["end_node_idx"], 0.0)
            for v in obj.values():
                cls._annotate_mask_recursive(v, cond_probs, joint_probs)
        elif isinstance(obj, list):
            for item in obj:
                cls._annotate_mask_recursive(item, cond_probs, joint_probs)

    def compute_ui_action_probabilities(self, hetero_data, mask_tree):
        """
        Recursively scores the Unified Action Tree and annotates `mask_tree` in-place.
        """
        cond_probs, joint_probs = self._score_tree_recursive(hetero_data, chosen_seq=[])
        if not cond_probs:
            return []
        self._annotate_mask_recursive(mask_tree, cond_probs, joint_probs)
        if isinstance(mask_tree, dict) and "valid_paths" in mask_tree:
            return [p.get("prob", 0.0) for p in mask_tree["valid_paths"]]
        return {str(k): v for k, v in cond_probs.items()}

    def score_partial_weapon_trajectory(self, state_graph, mask_tree, hetero_data, partial_action):
        """
        Resolves a partial action prefix `chosen_seq` and delegates to `_score_tree_recursive`
        to compute conditional probabilities for all valid next steps and their immediate children.
        """
        target_graph = state_graph if hasattr(state_graph, "node_types") else hetero_data
        chosen_seq = list(partial_action.get("chosen_seq", [])) if isinstance(partial_action, dict) else []

        if not chosen_seq and isinstance(partial_action, dict) and isinstance(mask_tree, dict):
            req_unit = partial_action.get("selected_entity_id", partial_action.get("selected_entity_index"))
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
                chosen_seq = [twist_dict["unit_node_idx"], twist_dict["node_idx"]]
                for att in partial_action.get("attacks", []):
                    t_id = int(att.get("target_id", -1))
                    w_id = int(att.get("weapon_id", -1))
                    t_dict = next(
                        (tg for tg in twist_dict.get("valid_targets", []) if int(tg.get("target_entity_index", -1)) == t_id),
                        None,
                    )
                    w_dict = (
                        next((wp for wp in t_dict.get("valid_weapons", []) if int(wp.get("weapon_id", -1)) == w_id), None)
                        if t_dict
                        else None
                    )
                    if t_dict and w_dict and "node_idx" in t_dict and "node_idx" in w_dict:
                        chosen_seq.extend([t_dict["node_idx"], w_dict["node_idx"]])

        cond_probs, _ = self._score_tree_recursive(target_graph, chosen_seq=chosen_seq)
        return {str(k): v for k, v in cond_probs.items()}

    def get_action(self, hetero_data, mask_tree, deterministic=False, beam_width=3):
        """
        Forward pass of the agent for inference/sampling.
        Supports deterministic (beam search) and stochastic (categorical) action selection.
        Returns: response_dict, v_mean, probs, mu_log_prob
        """
        z, x_dict = self.encoder(hetero_data)
        v_mean, _ = self.compute_values(z)

        if (
            "action" not in hetero_data.node_types
            or hetero_data["action"].x is None
            or hetero_data["action"].x.size(0) == 0
        ):
            return {"selected_entity_id": -1, "selected_path_index": -1}, v_mean, torch.empty((0,)), 0.0

        e_actions = self.actor_pointer.compute_action_embeddings(x_dict, hetero_data)
        batch_idx = (
            hetero_data["action"].batch
            if hasattr(hetero_data["action"], "batch") and getattr(hetero_data["action"], "batch") is not None
            else None
        )

        chosen_seq_indices, mu_log_prob = self._sample_agnostic_trajectory(
            z, e_actions, batch_idx, hetero_data, x_dict, deterministic=deterministic, beam_width=beam_width
        )

        response_dict = self._decode_trajectory(hetero_data, chosen_seq_indices)
        probs = torch.empty((0,), device=z.device)
        return response_dict, v_mean, probs, mu_log_prob
