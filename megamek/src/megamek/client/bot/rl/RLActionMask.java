/*
 * Copyright (c) 2024 - The MegaMek Team. All Rights Reserved.
 *
 * This file is part of MegaMek.
 *
 * MegaMek is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * MegaMek is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with MegaMek. If not, see <http://www.gnu.org/licenses/>.
 */
package megamek.client.bot.rl;

import java.util.List;
public class RLActionMask {
    public Integer active_entity; // We can keep active_entity if needed, but remove active_entity_index
    public List<Integer> selectable_entities;
    public List<RLPathMask> valid_paths;
    public List<RLTargetMask> valid_targets; // Restored for Physical Phase
    public List<RLTwistMask> valid_twists; // Added for Weapon Phase Option C
    public RLTargetAction target_action;   // Added for Behavioral Cloning

    public static class RLTwistMask {
        public Integer source_entity_index;
        public Integer twist;
        public List<RLTargetMask> valid_targets;
    }

    public static class RLPathMask {
        public Integer source_entity_index;
        public Integer path_index;
        public Integer dest_index;
        public Integer dest_x;
        public Integer dest_y;
        public Integer dest_facing;
        public Integer mp_used;
        public Integer hexes_moved;
        public Integer move_mode;
        public Integer tmm;
        public Boolean ends_prone;
        public Boolean psr_risk;
        public Boolean is_walk;
        public Boolean is_run;
        public Boolean is_jump;
        public Boolean has_masc;
        public Boolean has_supercharger;
    }

    public static class RLTargetMask {
        public Integer source_entity_index;
        public Integer target_entity_index;
        public Integer target_entity_id;
        public Integer target_dist;
        public Float target_armor_ratio;
        public Boolean target_is_prone;
        public Boolean in_forward_arc;
        public Boolean is_rear_arc;
        public List<RLWeaponMask> valid_weapons;
        public List<RLPhysicalMask> valid_attacks;
    }

    public static class RLWeaponMask {
        public Integer weapon_id;
        public Integer weapon_ord;
        public String weapon_name;
        public Integer to_hit;
        public Integer secondary_to_hit;
        public Float weapon_heat;
        public Float ammo_ratio;
        public Float base_damage;
        public Boolean is_cluster;
        public Boolean is_lrm;
        public Boolean is_srm;
        public Integer rack_size;
        public Boolean is_infantry_weapon;
        public Integer infantry_shooters;
        public Float infantry_dmg_per_trooper;
    }

    public static class RLPhysicalMask {
        public Integer action_type;
        public Integer atk_kind_idx;
        public String name;
        public Integer to_hit;
        public Float base_damage;
        public Boolean self_psr_risk;
    }

    // --- Behavioral Cloning Trajectory Classes ---
    public static class RLTargetAction {
        public Integer selected_entity_index;
        public Integer torso_twist;
        public List<RLAttack> attacks;
    }

    public static class RLAttack {
        public Integer target_entity_index;
        public Integer weapon_id;
        public Integer physical_action_type;
    }
}
