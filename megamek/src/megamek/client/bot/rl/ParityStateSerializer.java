/*
 * Copyright (c) 2026 - The MegaMek RL Integration Team. All Rights Reserved.
 *
 * This file is part of MegaMek.
 */
package megamek.client.bot.rl;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Vector;

import megamek.common.CriticalSlot;
import megamek.common.TargetRollModifier;
import megamek.common.ToHitData;
import megamek.common.actions.ChargeAttackAction;
import megamek.common.actions.ClubAttackAction;
import megamek.common.actions.DfaAttackAction;
import megamek.common.actions.EntityAction;
import megamek.common.actions.FlipArmsAction;
import megamek.common.actions.KickAttackAction;
import megamek.common.actions.PunchAttackAction;
import megamek.common.actions.PushAttackAction;
import megamek.common.actions.TorsoTwistAction;
import megamek.common.actions.WeaponAttackAction;
import megamek.common.board.Coords;
import megamek.common.enums.AimingMode;
import megamek.common.enums.MoveStepType;
import megamek.common.equipment.AmmoMounted;
import megamek.common.equipment.WeaponMounted;
import megamek.common.game.Game;
import megamek.common.moves.MovePath;
import megamek.common.moves.MoveStep;
import megamek.common.rolls.TargetRoll;
import megamek.common.units.Entity;
import megamek.common.units.Infantry;
import megamek.common.units.Mek;
import megamek.common.units.Tank;
import megamek.common.units.Targetable;
import megamek.common.weapons.attacks.InfantryAttack;

/**
 * Shared canonical JSON-friendly serialization helpers used by both
 * {@link RLParityOracle} and {@link GoldenTraceRecorder} so oracle checks and
 * golden traces speak the exact same state &amp; action vocabulary.
 */
public final class ParityStateSerializer {

    private ParityStateSerializer() {}

    public static Map<String, Object> serializeGameState(Game game) {
        Map<String, Object> state = new LinkedHashMap<>();
        state.put("round", game.getRoundCount());
        state.put("phase", game.getPhase() != null ? game.getPhase().name() : "UNKNOWN");

        List<Entity> sorted = new ArrayList<>();
        for (Entity e : game.getEntitiesVector()) {
            if (e != null) {
                sorted.add(e);
            }
        }
        sorted.sort(Comparator.comparingInt(Entity::getId));

        List<Map<String, Object>> entities = new ArrayList<>(sorted.size());
        for (Entity e : sorted) {
            entities.add(serializeEntity(e));
        }
        state.put("entities", entities);
        return state;
    }

    public static Map<String, Object> serializeEntity(Entity e) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("id", e.getId());
        m.put("owner_id", e.getOwnerId());
        m.put("team", e.getOwner() != null ? e.getOwner().getTeam() : -1);
        m.put("short_name", e.getShortName());
        m.put("chassis", e.getChassis());
        m.put("model", e.getModel());
        m.put("weight", e.getWeight());

        Coords pos = e.getPosition();
        m.put("x", pos != null ? pos.getX() : null);
        m.put("y", pos != null ? pos.getY() : null);
        m.put("elevation", e.getElevation());
        m.put("facing", e.getFacing());
        m.put("secondary_facing", e.getSecondaryFacing());

        m.put("prone", e.isProne());
        m.put("shutdown", e.isShutDown());
        m.put("destroyed", e.isDestroyed());
        m.put("immobile", e.isImmobile());
        m.put("done", e.isDone());
        m.put("deployed", e.isDeployed());
        m.put("move_mode", e.getMovementMode() != null ? e.getMovementMode().name() : "NONE");
        String uClass = "BipedMek";
        if (e instanceof Mek) {
            uClass = e.entityIsQuad() ? "QuadMek" : "BipedMek";
        } else if (e instanceof Tank) {
            uClass = "Vehicle";
        } else if (e instanceof Infantry) {
            uClass = "Infantry";
        }
        m.put("unit_class", uClass);
        if (e instanceof Tank tk) {
            m.put("has_turret", !tk.hasNoTurret());
            m.put("turret_locked", !tk.hasNoTurret() && tk.isTurretLocked(tk.getLocTurret()));
            m.put("immobilized", tk.isImmobile());
            m.put("motive_damage", tk.getMotiveDamage());
            m.put("motive_penalty", tk.getMotivePenalty());
            m.put("tank_sensor_hits", tk.getSensorHits());
            m.put("tank_engine_hit", tk.isEngineHit());
            List<Boolean> stab = new ArrayList<>(8);
            for (int loc = 0; loc < 8; loc++) {
                stab.add(loc < tk.locations() && tk.isStabiliserHit(loc));
            }
            m.put("tank_stabilizer_hit", stab);
            m.put("driver_hit", tk.isDriverHit());
            m.put("commander_hit", tk.isCommanderHit());
            m.put("stunned_turns", tk.getStunnedTurns());
        } else {
            m.put("has_turret", false);
            m.put("turret_locked", false);
            m.put("immobilized", false);
            m.put("motive_damage", 0);
            m.put("motive_penalty", 0);
            m.put("tank_sensor_hits", 0);
            m.put("tank_engine_hit", false);
            m.put("tank_stabilizer_hit", List.of(false, false, false, false, false, false, false, false));
            m.put("driver_hit", false);
            m.put("commander_hit", false);
            m.put("stunned_turns", 0);
        }

        m.put("heat", e.getHeat());
        m.put("heat_buildup", e.heatBuildup);
        m.put("heat_capacity", e.getHeatCapacity());

        m.put("moved", e.moved != null ? e.moved.name() : "MOVE_NONE");
        m.put("delta_distance", e.delta_distance);
        m.put("walk_mp", e.getWalkMP());
        m.put("run_mp", e.getRunMP());
        m.put("jump_mp", e.getJumpMP());

        if (e.getCrew() != null) {
            m.put("gunnery", e.getCrew().getGunnery());
            m.put("piloting", e.getCrew().getPiloting());
            m.put("pilot_hits", e.getCrew().getHits());
            m.put("pilot_unconscious", e.getCrew().isUnconscious());
            m.put("pilot_dead", e.getCrew().isDead());
        } else {
            m.put("gunnery", 4);
            m.put("piloting", 5);
            m.put("pilot_hits", 0);
            m.put("pilot_unconscious", false);
            m.put("pilot_dead", false);
        }

        List<Integer> armorFront = new ArrayList<>(8);
        List<Integer> internal = new ArrayList<>(8);
        int locs = Math.min(8, e.locations());
        for (int loc = 0; loc < locs; loc++) {
            armorFront.add(e.getArmor(loc, false));
            internal.add(e.getInternal(loc));
        }
        List<Integer> armorRear = new ArrayList<>(3);
        int[] rearLocs = new int[] { Mek.LOC_CENTER_TORSO, Mek.LOC_RIGHT_TORSO, Mek.LOC_LEFT_TORSO };
        for (int loc : rearLocs) {
            armorRear.add(e.hasRearArmor(loc) ? e.getArmor(loc, true) : 0);
        }
        m.put("armor_front", armorFront);
        m.put("armor_rear", armorRear);
        m.put("internal", internal);

        List<int[]> critsHit = new ArrayList<>();
        if (e instanceof Mek) {
            for (int loc = 0; loc < locs; loc++) {
                List<CriticalSlot> slots = e.getCriticalSlots(loc);
                for (int slot = 0; slot < slots.size(); slot++) {
                    CriticalSlot cs = slots.get(slot);
                    if (cs != null && (cs.isHit() || cs.isDestroyed())) {
                        critsHit.add(new int[] { loc, slot });
                    }
                }
            }
        }
        m.put("crits_hit", critsHit);

        List<Map<String, Object>> ammoShots = new ArrayList<>();
        for (AmmoMounted am : e.getAmmo()) {
            Map<String, Object> amMap = new LinkedHashMap<>();
            amMap.put("eq_num", e.getEquipmentNum(am));
            amMap.put("name", am.getName());
            amMap.put("loc", am.getLocation());
            amMap.put("shots", am.getUsableShotsLeft());
            amMap.put("destroyed", am.isDestroyed());
            ammoShots.add(amMap);
        }
        ammoShots.sort(Comparator.comparingInt(a -> (Integer) a.get("eq_num")));
        m.put("ammo_shots", ammoShots);

        List<Map<String, Object>> weaponsStatus = new ArrayList<>();
        for (WeaponMounted wm : e.getWeaponList()) {
            if (wm.getType() instanceof InfantryAttack) {
                continue;
            }
            Map<String, Object> wMap = new LinkedHashMap<>();
            wMap.put("eq_num", e.getEquipmentNum(wm));
            wMap.put("name", wm.getName());
            wMap.put("loc", wm.getLocation());
            wMap.put("destroyed", wm.isDestroyed());
            wMap.put("jammed", wm.isJammed());
            wMap.put("used_this_round", wm.isUsedThisRound());
            weaponsStatus.add(wMap);
        }
        weaponsStatus.sort(Comparator.comparingInt(w -> (Integer) w.get("eq_num")));
        m.put("weapons_status", weaponsStatus);

        m.put("bv", e.calculateBattleValue(true, true));
        return m;
    }

    public static Map<String, Object> serializeToHit(ToHitData thd) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (thd == null) {
            out.put("value", TargetRoll.IMPOSSIBLE);
            out.put("value_str", "Impossible");
            out.put("is_impossible", true);
            out.put("is_auto_fail", false);
            out.put("modifiers", List.of());
            return out;
        }
        int val = thd.getValue();
        out.put("value", val);
        out.put("value_str", thd.getValueAsString());
        out.put("is_impossible", val == TargetRoll.IMPOSSIBLE);
        out.put("is_auto_fail", val == TargetRoll.AUTOMATIC_FAIL);
        List<Map<String, Object>> mods = new ArrayList<>();
        for (TargetRollModifier mod : thd.getModifiers()) {
            Map<String, Object> mm = new LinkedHashMap<>();
            mm.put("value", mod.value());
            mm.put("desc", mod.getDesc());
            mods.add(mm);
        }
        out.put("modifiers", mods);
        return out;
    }

    public static Map<String, Object> serializeMovePath(Game game, MovePath mp) {
        Map<String, Object> out = new LinkedHashMap<>();
        if (mp == null) {
            out.put("empty", true);
            out.put("steps", List.of());
            return out;
        }
        Coords dest = mp.getFinalCoords();
        out.put("empty", mp.getStepVector().isEmpty());
        out.put("dest_x", dest != null ? dest.getX() : null);
        out.put("dest_y", dest != null ? dest.getY() : null);
        out.put("final_facing", mp.getFinalFacing());
        out.put("mp_used", mp.getMpUsed());
        out.put("hexes_moved", mp.getHexesMoved());
        out.put("is_jumping", mp.isJumping());
        MoveStep lastStep = mp.getLastStep();
        out.put("move_type", (lastStep != null && lastStep.getMovementType(true) != null)
                ? lastStep.getMovementType(true).name() : "MOVE_NONE");

        List<Map<String, Object>> steps = new ArrayList<>();
        for (MoveStep step : mp.getStepVector()) {
            Map<String, Object> sm = new LinkedHashMap<>();
            sm.put("type", step.getType().name());
            Coords p = step.getPosition();
            sm.put("x", p != null ? p.getX() : null);
            sm.put("y", p != null ? p.getY() : null);
            sm.put("facing", step.getFacing());
            sm.put("mp_used", step.getMpUsed());
            sm.put("danger", step.isDanger());
            Targetable target = step.getTarget(game);
            if (target != null) {
                sm.put("target_id", target.getId());
                sm.put("target_type", target.getTargetType());
                Coords tp = target.getPosition();
                if (tp != null) {
                    sm.put("target_x", tp.getX());
                    sm.put("target_y", tp.getY());
                }
            }
            steps.add(sm);
        }
        out.put("steps", steps);
        return out;
    }

    @SuppressWarnings("unchecked")
    public static MovePath reconstructMovePath(Game game, Entity entity, Map<String, Object> actionMap) {
        MovePath mp = new MovePath(game, entity);
        if (actionMap == null) {
            return mp;
        }
        Object stepsObj = actionMap.get("steps");
        if (!(stepsObj instanceof List<?> stepList)) {
            return mp;
        }
        for (Object item : stepList) {
            if (!(item instanceof Map<?, ?> rawStep)) {
                continue;
            }
            Map<String, Object> sm = (Map<String, Object>) rawStep;
            String typeName = (String) sm.get("type");
            if (typeName == null) {
                continue;
            }
            MoveStepType stepType = MoveStepType.valueOf(typeName);
            Object targetIdObj = sm.get("target_id");
            if (targetIdObj instanceof Number) {
                int targetId = ((Number) targetIdObj).intValue();
                Entity tgt = game.getEntity(targetId);
                if (tgt != null) {
                    mp.addStep(stepType, tgt);
                    continue;
                }
            }
            mp.addStep(stepType);
        }
        return mp;
    }

    public static List<Map<String, Object>> serializeEntityActions(Game game,
                                                                   Entity shooter,
                                                                   List<EntityAction> actions,
                                                                   boolean includeToHit) {
        List<Map<String, Object>> out = new ArrayList<>();
        if (actions == null) {
            return out;
        }
        int originalSecondaryFacing = shooter != null ? shooter.getSecondaryFacing() : 0;
        boolean temporarilyTwisted = false;
        try {
            for (EntityAction ea : actions) {
                Map<String, Object> am = new LinkedHashMap<>();
                if (ea instanceof TorsoTwistAction tta) {
                    am.put("kind", "TORSO_TWIST");
                    am.put("entity_id", tta.getEntityId());
                    am.put("facing", tta.getFacing());
                    if (includeToHit && shooter != null) {
                        shooter.setSecondaryFacing(tta.getFacing(), false);
                        temporarilyTwisted = true;
                    }
                } else if (ea instanceof FlipArmsAction faa) {
                    am.put("kind", "FLIP_ARMS");
                    am.put("entity_id", faa.getEntityId());
                    am.put("is_flipped", faa.getIsFlipped());
                } else if (ea instanceof WeaponAttackAction waa) {
                    am.put("kind", "WEAPON_ATTACK");
                    am.put("entity_id", waa.getEntityId());
                    am.put("target_id", waa.getTargetId());
                    am.put("target_type", waa.getTargetType());
                    am.put("weapon_id", waa.getWeaponId());
                    am.put("ammo_id", waa.getAmmoId());
                    am.put("aimed_location", waa.getAimedLocation());
                    am.put("aiming_mode", waa.getAimingMode() != null ? waa.getAimingMode().name() : AimingMode.NONE.name());
                    if (shooter != null && shooter.getEquipment(waa.getWeaponId()) != null) {
                        am.put("weapon_name", shooter.getEquipment(waa.getWeaponId()).getName());
                    }
                    if (includeToHit && game != null && shooter != null) {
                        Targetable tgt = game.getTarget(waa.getTargetType(), waa.getTargetId());
                        if (tgt != null) {
                            ToHitData thd = WeaponAttackAction.toHit(
                                    game, shooter.getId(), tgt, waa.getWeaponId(),
                                    waa.getAimedLocation(), waa.getAimingMode(), false);
                            am.put("to_hit", serializeToHit(thd));
                        }
                    }
                } else if (ea instanceof PunchAttackAction paa) {
                    am.put("kind", "PUNCH");
                    am.put("entity_id", paa.getEntityId());
                    am.put("target_id", paa.getTargetId());
                    am.put("target_type", paa.getTargetType());
                    am.put("arm", paa.getArm());
                    if (includeToHit && game != null && shooter != null) {
                        Targetable tgt = game.getTarget(paa.getTargetType(), paa.getTargetId());
                        if (tgt != null) {
                            ToHitData thd = PunchAttackAction.toHit(game, shooter.getId(), tgt, paa.getArm(), false);
                            am.put("to_hit", serializeToHit(thd));
                        }
                    }
                } else if (ea instanceof KickAttackAction kaa) {
                    am.put("kind", "KICK");
                    am.put("entity_id", kaa.getEntityId());
                    am.put("target_id", kaa.getTargetId());
                    am.put("target_type", kaa.getTargetType());
                    am.put("leg", kaa.getLeg());
                    if (includeToHit && game != null && shooter != null) {
                        Targetable tgt = game.getTarget(kaa.getTargetType(), kaa.getTargetId());
                        if (tgt != null) {
                            ToHitData thd = KickAttackAction.toHit(game, shooter.getId(), tgt, kaa.getLeg());
                            am.put("to_hit", serializeToHit(thd));
                        }
                    }
                } else if (ea instanceof PushAttackAction push) {
                    am.put("kind", "PUSH");
                    am.put("entity_id", push.getEntityId());
                    am.put("target_id", push.getTargetId());
                    am.put("target_type", push.getTargetType());
                    if (includeToHit && game != null && shooter != null) {
                        Targetable tgt = game.getTarget(push.getTargetType(), push.getTargetId());
                        if (tgt != null) {
                            ToHitData thd = PushAttackAction.toHit(game, shooter.getId(), tgt);
                            am.put("to_hit", serializeToHit(thd));
                        }
                    }
                } else if (ea instanceof ClubAttackAction club) {
                    am.put("kind", "CLUB");
                    am.put("entity_id", club.getEntityId());
                    am.put("target_id", club.getTargetId());
                    am.put("target_type", club.getTargetType());
                } else if (ea instanceof ChargeAttackAction charge) {
                    am.put("kind", "CHARGE");
                    am.put("entity_id", charge.getEntityId());
                    am.put("target_id", charge.getTargetId());
                    am.put("target_type", charge.getTargetType());
                } else if (ea instanceof DfaAttackAction dfa) {
                    am.put("kind", "DFA");
                    am.put("entity_id", dfa.getEntityId());
                    am.put("target_id", dfa.getTargetId());
                    am.put("target_type", dfa.getTargetType());
                } else {
                    am.put("kind", "OTHER");
                    am.put("class", ea.getClass().getSimpleName());
                    am.put("entity_id", ea.getEntityId());
                }
                out.add(am);
            }
        } finally {
            if (temporarilyTwisted && shooter != null) {
                shooter.setSecondaryFacing(originalSecondaryFacing, false);
            }
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    public static Vector<EntityAction> reconstructEntityActions(Game game,
                                                                int entityId,
                                                                List<Map<String, Object>> actionMaps) {
        Vector<EntityAction> actions = new Vector<>();
        if (actionMaps == null) {
            return actions;
        }
        for (Map<String, Object> am : actionMaps) {
            String kind = (String) am.get("kind");
            if (kind == null) {
                continue;
            }
            switch (kind) {
                case "TORSO_TWIST" -> {
                    int facing = ((Number) am.get("facing")).intValue();
                    actions.add(new TorsoTwistAction(entityId, facing));
                }
                case "FLIP_ARMS" -> {
                    boolean flipped = Boolean.TRUE.equals(am.get("is_flipped"));
                    actions.add(new FlipArmsAction(entityId, flipped));
                }
                case "WEAPON_ATTACK" -> {
                    int targetId = ((Number) am.get("target_id")).intValue();
                    int targetType = am.get("target_type") instanceof Number n
                            ? n.intValue() : Targetable.TYPE_ENTITY;
                    int weaponId = ((Number) am.get("weapon_id")).intValue();
                    WeaponAttackAction waa = new WeaponAttackAction(entityId, targetType, targetId, weaponId);
                    if (am.get("ammo_id") instanceof Number ammoNum) {
                        waa.setAmmoId(ammoNum.intValue());
                    }
                    if (am.get("aimed_location") instanceof Number aimLoc) {
                        waa.setAimedLocation(aimLoc.intValue());
                    }
                    if (am.get("aiming_mode") instanceof String aimModeStr && !aimModeStr.isEmpty()) {
                        waa.setAimingMode(AimingMode.valueOf(aimModeStr));
                    }
                    actions.add(waa);
                }
                case "PUNCH" -> {
                    int targetId = ((Number) am.get("target_id")).intValue();
                    int targetType = am.get("target_type") instanceof Number n
                            ? n.intValue() : Targetable.TYPE_ENTITY;
                    int arm = ((Number) am.get("arm")).intValue();
                    actions.add(new PunchAttackAction(entityId, targetType, targetId, arm));
                }
                case "KICK" -> {
                    int targetId = ((Number) am.get("target_id")).intValue();
                    int targetType = am.get("target_type") instanceof Number n
                            ? n.intValue() : Targetable.TYPE_ENTITY;
                    int leg = ((Number) am.get("leg")).intValue();
                    actions.add(new KickAttackAction(entityId, targetType, targetId, leg));
                }
                case "PUSH" -> {
                    int targetId = ((Number) am.get("target_id")).intValue();
                    int targetType = am.get("target_type") instanceof Number n
                            ? n.intValue() : Targetable.TYPE_ENTITY;
                    Targetable tgt = game.getTarget(targetType, targetId);
                    Coords pos = tgt != null ? tgt.getPosition() : null;
                    actions.add(new PushAttackAction(entityId, targetType, targetId, pos));
                }
                default -> {
                    // Unsupported non-IntroTech action kind skipped in replay
                }
            }
        }
        return actions;
    }
}
