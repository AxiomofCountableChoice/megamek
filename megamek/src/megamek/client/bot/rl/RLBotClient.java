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

import java.util.HashMap;
import java.util.Map;
import java.util.Vector;
import java.util.ArrayList;
import java.util.List;


import megamek.client.bot.BotClient;
import megamek.client.bot.PhysicalOption;
import megamek.common.board.BoardLocation;
import megamek.common.units.Entity;
import megamek.common.event.player.GamePlayerChatEvent;
import megamek.common.moves.MovePath;
import megamek.common.Report;

public class RLBotClient extends BotClient {
    
    private RLDataPipeline dataPipeline;

    public RLBotClient(String playerName, String host, int port, int listenPort) {
        super(playerName, host, port);
        this.dataPipeline = new RLDataPipeline(this);
        this.dataPipeline.listenForPython(listenPort);
    }

    @Override
    public void initialize() {
        // Prepare bot
    }

    @Override
    protected void processChat(GamePlayerChatEvent ge) {
        if (RLDataPipeline.DEBUG_RL_SYNC) {
            System.err.println("[RLBotClient CHAT] " + ge.getMessage());
        }
    }

    @Override
    public String receiveReport(List<Report> reports) {
        String formatted = super.receiveReport(reports);
        if (dataPipeline != null) {
            dataPipeline.appendReports(formatted);
        }
        return formatted;
    }

    @Override
    public void setBehaviorSettings(megamek.client.bot.princess.BehaviorSettings behaviorSettings) {}

    @Override
    protected void initMovement() {}

    @Override
    protected void initFiring() {}

    @Override
    protected void calculatePreEndDeclarationsTurn() {
        Entity entity = game.getFirstEntity(getMyTurn());
        if (entity != null) {
            sendAttackData(entity.getId(), new Vector<>(0));
        }
        sendDone(true);
    }

    protected void calculateInfantryVsInfantryCombatTurn() {
        Entity entity = game.getFirstEntity(getMyTurn());
        if (entity != null) {
            sendAttackData(entity.getId(), new Vector<>(0));
        }
        sendDone(true);
    }

    @Override
    protected MovePath calculateMoveTurn() {
        List<Entity> myUnits = getEntitiesOwned();
        List<Entity> selectable = new java.util.ArrayList<>();
        for (Entity e : myUnits) {
            if (e.isSelectableThisTurn()) {
                // Immobile/shutdown/stunned units only have a single legal no-op move; resolve immediately
                // so they never pollute the ActionTree with depth-2 Pass nodes or steal healthy units' turns.
                if (RLTensorBuilder.isEffectivelyImmobile(e)
                        || (e instanceof megamek.common.units.Tank tk && tk.getStunnedTurns() > 0)) {
                    return new MovePath(game, e);
                }
                selectable.add(e);
            }
        }
        if (selectable.isEmpty()) {
            return null;
        }
        
        try {
            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = dataPipeline.extractSelectableIndices(selectable);
            List<RLActionMask.RLPathMask> serializedMask = new java.util.ArrayList<>();
            List<MovePath> calculatedPaths = dataPipeline.buildMovementMask(selectable, serializedMask);
            // If any selectable unit has zero valid paths, resolve its no-op move immediately
            java.util.Set<Integer> unitsWithPaths = new java.util.HashSet<>();
            for (MovePath mp : calculatedPaths) {
                if (mp != null && mp.getEntity() != null) {
                    unitsWithPaths.add(mp.getEntity().getId());
                }
            }
            for (Entity e : selectable) {
                if (!unitsWithPaths.contains(e.getId())) {
                    return new MovePath(game, e);
                }
            }
            maskData.valid_paths = serializedMask;

            RLActionResponse response = dataPipeline.queryPython("MOVEMENT_INFERENCE", maskData, RLActionResponse.class);
            
            if (response != null && response.selected_path_index != null) {
                int idx = response.selected_path_index;
                if (idx >= 0 && idx < calculatedPaths.size()) {
                    MovePath chosenPath = calculatedPaths.get(idx);
                    if (chosenPath != null) {
                        java.util.ListIterator<megamek.common.moves.MoveStep> it = chosenPath.getSteps();
                        while (it.hasNext()) {
                            megamek.common.moves.MoveStep step = it.next();
                            megamek.common.Hex hex = game.getBoard(chosenPath.getFinalBoardId()).getHex(step.getPosition());
                            if (hex == null) {
                                return new MovePath(game, chosenPath.getEntity());
                            }
                        }
                        if (dataPipeline != null && chosenPath.getEntity() != null) {
                            megamek.common.board.Coords dest = chosenPath.getFinalCoords();
                            dataPipeline.appendReportLine(String.format("[Move] %s (ID %d) -> (%d, %d) Facing %d [%s]",
                                    chosenPath.getEntity().getShortName(),
                                    chosenPath.getEntity().getId(),
                                    dest != null ? dest.getX() : -1,
                                    dest != null ? dest.getY() : -1,
                                    chosenPath.getFinalFacing(),
                                    chosenPath.isJumping() ? "JUMP" : "GROUND"));
                        }
                    }
                    return chosenPath;
                }
            }
            // Respect the selected entity on fallback instead of defaulting to selectable.get(0)
            if (response != null && response.selected_entity_game_id != null) {
                Entity sel = game.getEntity(response.selected_entity_game_id);
                if (sel != null && selectable.contains(sel)) {
                    return new MovePath(game, sel);
                }
            }
        } catch (Throwable t) {
            t.printStackTrace();
        }
        
        // Fallback: Pick first and stand still
        return new MovePath(game, selectable.get(0));
    }

    @Override
    protected MovePath continueMovementFor(Entity entity) {
        if (entity == null || entity.isImmobile()) {
            return new MovePath(game, entity);
        }
        try {
            RLActionMask maskData = new RLActionMask();
            List<RLActionMask.RLPathMask> serializedMask = new java.util.ArrayList<>();
            List<Entity> singleList = new java.util.ArrayList<>();
            singleList.add(entity);
            maskData.selectable_entities = dataPipeline.extractSelectableIndices(singleList);
            List<MovePath> calculatedPaths = dataPipeline.buildMovementMask(singleList, serializedMask);
            if (calculatedPaths.isEmpty()) {
                return new MovePath(game, entity);
            }
            maskData.valid_paths = serializedMask;

            RLActionResponse response = dataPipeline.queryPython("MOVEMENT_INFERENCE", maskData, RLActionResponse.class);
            
            if (response != null && response.selected_path_index != null) {
                int idx = response.selected_path_index;
                if (idx >= 0 && idx < calculatedPaths.size()) {
                    if (RLDataPipeline.DEBUG_RL_SYNC) {
                        System.err.println("RL_SYNC_DEBUG [continueMovementFor]: Successfully parsed path index " + idx + " out of " + calculatedPaths.size() + " paths.");
                    }
                    MovePath chosenPath = calculatedPaths.get(idx);
                    return truncateInvalidSteps(chosenPath, entity);
                } else {
                    if (RLDataPipeline.DEBUG_RL_SYNC) {
                        System.err.println("RL_SYNC_DEBUG [continueMovementFor]: WARNING! Python returned an out-of-bounds selected_path_index: " + idx + " (max " + calculatedPaths.size() + "). Defaulting to standing still.");
                    }
                }
            } else {
                if (RLDataPipeline.DEBUG_RL_SYNC) {
                    System.err.println("RL_SYNC_DEBUG [continueMovementFor]: WARNING! Python response was null or lacked selected_path_index. Defaulting to standing still.");
                }
            }
            
            // If no path given, command the entity to stand still / end turn
            return new MovePath(game, entity);
        } catch (Throwable t) {
            System.err.println("RL_SYNC_DEBUG [continueMovementFor]: FATAL THROWABLE: " + t.toString());
            t.printStackTrace();
        }
        return new MovePath(game, entity);
    }

    /**
     * Helper to safely truncate out-of-bounds steps from a generated path.
     */
    private MovePath truncateInvalidSteps(MovePath path, Entity entity) {
        if (path == null) return null;
        try {
            java.util.Vector<megamek.common.moves.MoveStep> steps = path.getStepVector();
            int badIndex = -1;
            for (int i = 0; i < steps.size(); i++) {
                megamek.common.moves.MoveStep step = steps.get(i);
                megamek.common.board.Board b = game.getBoard(step.getBoardId());
                if (b == null || !b.contains(step.getPosition())) {
                    badIndex = i;
                    break;
                }
            }
            if (badIndex != -1) {
                System.err.println("RL_SYNC_DEBUG [truncateInvalidSteps]: WARNING! Intercepted a MovePath with an off-board hex at step " + badIndex + ". Truncating path to prevent server crash.");
                int toRemove = steps.size() - badIndex;
                for (int i = 0; i < toRemove; i++) {
                    path.removeLastStep();
                }
            }
            return path;
        } catch (Exception e) {
            System.err.println("RL_SYNC_DEBUG [truncateInvalidSteps]: Exception while validating MovePath: " + e.getMessage());
            return new MovePath(game, entity);
        }
    }

    @Override
    protected void calculateFiringTurn() {
        try {
            List<Entity> shooters = new java.util.ArrayList<>();
            for (Entity e : getEntitiesOwned()) {
                if (e != null && e.isSelectableThisTurn() && !e.isDone()) {
                    // Shutdown / unconscious / stunned / blind Tank units cannot fire; resolve immediately
                    if (e.isShutDown() || (e.getCrew() != null && e.getCrew().isUnconscious())
                            || (e instanceof megamek.common.units.Tank tk
                            && (tk.getStunnedTurns() > 0 || tk.getSensorHits() >= 4))) {
                        sendAttackData(e.getId(), new Vector<>(0));
                        return;
                    }
                    shooters.add(e);
                }
            }

            if (shooters.isEmpty()) {
                sendDone(true);
                return;
            }

            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = dataPipeline.extractSelectableIndices(shooters);
            List<RLActionMask.RLTwistMask> validTwists = dataPipeline.buildFiringMask(shooters);
            // If any selectable unit has zero valid targets across all twists, hold fire immediately
            // so no-target units never inject forced depth-2 Hold-Fire nodes alongside active shooters.
            RLTensorBuilder.CanonicalRoster rosterCheck = dataPipeline.getCanonicalRoster();
            if (rosterCheck != null) {
                java.util.Set<Integer> idxWithShots = new java.util.HashSet<>();
                for (RLActionMask.RLTwistMask tm : validTwists) {
                    if (tm.source_entity_index != null && tm.valid_targets != null && !tm.valid_targets.isEmpty()) {
                        idxWithShots.add(tm.source_entity_index);
                    }
                }
                for (Entity e : shooters) {
                    Integer ui = rosterCheck.indexByEntityId.get(e.getId());
                    if (ui == null || !idxWithShots.contains(ui)) {
                        sendAttackData(e.getId(), new Vector<>(0));
                        return;
                    }
                }
            }
            maskData.valid_twists = validTwists;

            RLActionResponse response = dataPipeline.queryPython("WEAPON_INFERENCE", maskData, RLActionResponse.class, declaredAttacksTracker);

            Vector<megamek.common.actions.EntityAction> actions = new Vector<>();
            Entity shooter = null;
            if (response != null) {
                if (RLDataPipeline.DEBUG_RL_SYNC) {
                    System.out.println("[RLBotClient REPORT] WEAPON_INFERENCE executed. Twist: " + response.twist + ", Attacks: " + (response.attacks != null ? response.attacks.size() : 0));
                }

                if (response.selected_entity_game_id != null) {
                    shooter = game.getEntity(response.selected_entity_game_id);
                }
                if (shooter == null && response.selected_entity_id != null) {
                    RLTensorBuilder.CanonicalRoster roster = dataPipeline.getCanonicalRoster();
                    if (roster != null && response.selected_entity_id >= 0 && response.selected_entity_id < roster.units.size()) {
                        shooter = roster.units.get(response.selected_entity_id);
                    } else if (response.selected_entity_id >= 0 && response.selected_entity_id < game.getEntitiesVector().size()) {
                        shooter = game.getEntitiesVector().get(response.selected_entity_id);
                    }
                }
                if (shooter == null || !shooters.contains(shooter)) {
                    shooter = shooters.isEmpty() ? null : shooters.get(0); // Strict selectable fallback
                }

                if (shooter != null) {
                    if (response.twist != null && RLTensorBuilder.canChangeSecondaryFacing(shooter)) {
                        int newFacing = megamek.client.bot.princess.FireControl.correctFacing(shooter.getFacing() + response.twist);
                        if (newFacing != shooter.getSecondaryFacing()) {
                            actions.add(new megamek.common.actions.TorsoTwistAction(shooter.getId(), newFacing));
                        }
                    }

                    RLTensorBuilder.CanonicalRoster roster = dataPipeline.getCanonicalRoster();
                    if (response.attacks != null) {
                        for (Object attObj : response.attacks) {
                            if (attObj == null) continue;
                            RLActionResponse.RLAttack att = null;
                            if (attObj instanceof RLActionResponse.RLAttack) {
                                att = (RLActionResponse.RLAttack) attObj;
                            } else if (attObj instanceof java.util.Map) {
                                java.util.Map<?, ?> map = (java.util.Map<?, ?>) attObj;
                                att = new RLActionResponse.RLAttack();
                                if (map.containsKey("target_id") && map.get("target_id") != null) {
                                    att.target_id = ((Number) map.get("target_id")).intValue();
                                }
                                if (map.containsKey("target_game_id") && map.get("target_game_id") != null) {
                                    att.target_game_id = ((Number) map.get("target_game_id")).intValue();
                                }
                                if (map.containsKey("weapon_id") && map.get("weapon_id") != null) {
                                    att.weapon_id = ((Number) map.get("weapon_id")).intValue();
                                }
                            }

                            if (att != null && att.weapon_id != null && (att.target_game_id != null || att.target_id != null)) {
                                Entity target = null;
                                if (att.target_game_id != null) {
                                    target = game.getEntity(att.target_game_id);
                                }
                                if (target == null && att.target_id != null) {
                                    if (roster != null && att.target_id >= 0 && att.target_id < roster.units.size()) {
                                        target = roster.units.get(att.target_id);
                                    } else if (att.target_id >= 0 && att.target_id < game.getEntitiesVector().size()) {
                                        target = game.getEntitiesVector().get(att.target_id);
                                    }
                                }
                                if (target != null) {
                                    megamek.common.equipment.Mounted weapon = dataPipeline.getWeaponByGlobalId(att.weapon_id);
                                    if (weapon != null && weapon.getEntity() != null) {
                                        Entity actualShooter = weapon.getEntity();
                                        int localWeaponId = actualShooter.getEquipmentNum(weapon);

                                        megamek.common.actions.WeaponAttackAction wAction = null;
                                        if (weapon instanceof megamek.common.equipment.WeaponMounted) {
                                            megamek.common.equipment.WeaponMounted wm = (megamek.common.equipment.WeaponMounted) weapon;
                                            megamek.common.equipment.AmmoMounted switchedBin =
                                                    RLTensorBuilder.ensureWeaponLoadedFromPool(actualShooter, wm);
                                            if (switchedBin != null) {
                                                sendAmmoChange(actualShooter.getId(), localWeaponId,
                                                        actualShooter.getEquipmentNum(switchedBin),
                                                        actualShooter.getId(), 0);
                                            }
                                            if (wm.getType().hasFlag(megamek.common.equipment.WeaponType.F_ARTILLERY) ||
                                                (wm.getType() instanceof megamek.common.weapons.capitalWeapons.CapitalMissileWeapon &&
                                                 megamek.common.compute.Compute.isGroundToGround(actualShooter, target))) {
                                                wAction = new megamek.common.actions.ArtilleryAttackAction(actualShooter.getId(), target.getTargetType(), target.getId(), localWeaponId, game);
                                            } else {
                                                wAction = new megamek.common.actions.WeaponAttackAction(actualShooter.getId(), target.getTargetType(), target.getId(), localWeaponId);
                                            }
                                        } else {
                                            wAction = new megamek.common.actions.WeaponAttackAction(actualShooter.getId(), target.getId(), localWeaponId);
                                        }
                                        if (wAction != null) {
                                            actions.add(wAction);
                                            declaredAttacksTracker.add(wAction);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            
            if (shooter != null && (!actions.isEmpty() || (response != null && response.twist != null))) {
                if (dataPipeline != null) {
                    dataPipeline.appendReportLine(String.format("[Weapon Decl] %s (ID %d) Twist %d | %d weapon action(s)",
                            shooter.getShortName(), shooter.getId(),
                            response != null && response.twist != null ? response.twist : 0,
                            actions.size()));
                }
                sendAttackData(shooter.getId(), actions);
            } else if (shooter != null) {
                if (dataPipeline != null) {
                    dataPipeline.appendReportLine(String.format("[Weapon Decl] %s (ID %d) Hold Fire",
                            shooter.getShortName(), shooter.getId()));
                }
                sendAttackData(shooter.getId(), new Vector<>(0));
            } else {
                int fallbackId = game.getFirstEntityNum(getMyTurn());
                if (fallbackId != Entity.NONE) {
                    sendAttackData(fallbackId, new Vector<>(0));
                }
                sendDone(true);
            }
        } catch (Throwable t) {
            System.err.println("RL_SYNC_DEBUG [calculateFiringTurn]: FATAL THROWABLE: " + t.toString());
            t.printStackTrace(System.err);
            sendDone(true); // Fallback to avoid game hangs
        }
    }

    @Override
    protected void calculateDeployment() throws Exception {
        var turn = getMyTurn();
        List<Entity> deployables = new ArrayList<>();
        for (Entity e : getEntitiesOwned()) {
            if (e != null && !e.isDeployed() && RLTensorBuilder.isUnitAlive(e)
                    && (turn == null || turn.isValidEntity(e, game))) {
                deployables.add(e);
            }
        }
        if (deployables.isEmpty()) {
            int firstNum = game.getFirstDeployableEntityNum(turn);
            if (firstNum != Entity.NONE) {
                Entity e = game.getEntity(firstNum);
                if (e != null) {
                    deployables.add(e);
                }
            }
        }
        if (deployables.isEmpty()) {
            sendDone(true);
            return;
        }

        try {
            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = dataPipeline.extractSelectableIndices(deployables);
            List<RLActionMask.RLPathMask> serializedMask = new ArrayList<>();
            List<RLTensorBuilder.DeployOption> deployOpts = dataPipeline.buildDeploymentMask(deployables, serializedMask);
            if (deployOpts.isEmpty()) {
                sendDone(true);
                return;
            }
            maskData.valid_paths = serializedMask;

            RLActionResponse response = dataPipeline.queryPython("DEPLOYMENT_INFERENCE", maskData, RLActionResponse.class);
            RLTensorBuilder.DeployOption chosen = null;
            if (response != null && response.selected_path_index != null) {
                int idx = response.selected_path_index;
                if (idx >= 0 && idx < deployOpts.size()) {
                    chosen = deployOpts.get(idx);
                }
            }
            if (chosen == null) {
                chosen = deployOpts.get(0);
            }
            int boardId = game.getBoard(chosen.unit).getBoardId();
            if (dataPipeline != null) {
                dataPipeline.appendReportLine(String.format("[Deploy] %s (ID %d) -> (%d, %d) Facing %d",
                        chosen.unit.getShortName(), chosen.unit.getId(),
                        chosen.dest.getX(), chosen.dest.getY(), chosen.finalFacing));
            }
            deploy(chosen.unit.getId(), chosen.dest, boardId, chosen.finalFacing, chosen.deployElevation,
                    new Vector<>(), false);
            return;
        } catch (Throwable t) {
            System.err.println("RL_SYNC_DEBUG [calculateDeployment]: FATAL THROWABLE: " + t.toString());
            t.printStackTrace(System.err);
        }
        sendDone(true);
    }

    @Override
    protected PhysicalOption calculatePhysicalTurn() {
        try {
            List<Entity> shooters = new java.util.ArrayList<>();
            for (Entity e : getEntitiesOwned()) {
                if (e != null && e.isSelectableThisTurn() && !e.isDone()) {
                    shooters.add(e);
                }
            }

            if (shooters.isEmpty()) {
                return null;
            }

            List<RLActionMask.RLTargetMask> validTargets = dataPipeline.buildPhysicalMask(shooters);
            if (validTargets.isEmpty()) {
                // Tanks, Infantry, and Meks with no adjacent legal physical targets pass cleanly
                return new PhysicalOption(shooters.get(0));
            }

            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = dataPipeline.extractSelectableIndices(shooters);
            maskData.valid_targets = validTargets;

            RLActionResponse response = dataPipeline.queryPython("PHYSICAL_INFERENCE", maskData, RLActionResponse.class);
            
            if (response != null) {
                RLTensorBuilder.CanonicalRoster roster = dataPipeline.getCanonicalRoster();
                Entity shooter = null;
                if (response.selected_entity_game_id != null) {
                    shooter = game.getEntity(response.selected_entity_game_id);
                }
                if (shooter == null && response.selected_entity_id != null) {
                    if (roster != null && response.selected_entity_id >= 0 && response.selected_entity_id < roster.units.size()) {
                        shooter = roster.units.get(response.selected_entity_id);
                    } else if (response.selected_entity_id >= 0 && response.selected_entity_id < game.getEntitiesVector().size()) {
                        shooter = game.getEntitiesVector().get(response.selected_entity_id);
                    }
                }
                if (response.attack != null) {
                    Object attObj = response.attack;
                    RLActionResponse.RLPhysicalAttack att = null;
                    if (attObj instanceof RLActionResponse.RLPhysicalAttack) {
                        att = (RLActionResponse.RLPhysicalAttack) attObj;
                    } else if (attObj instanceof java.util.Map) {
                        java.util.Map<?, ?> map = (java.util.Map<?, ?>) attObj;
                        att = new RLActionResponse.RLPhysicalAttack();
                        if (map.containsKey("target_id") && map.get("target_id") != null) {
                            att.target_id = ((Number) map.get("target_id")).intValue();
                        }
                        if (map.containsKey("target_game_id") && map.get("target_game_id") != null) {
                            att.target_game_id = ((Number) map.get("target_game_id")).intValue();
                        }
                        if (map.containsKey("action_type") && map.get("action_type") != null) {
                            att.action_type = ((Number) map.get("action_type")).intValue();
                        }
                    }

                    if (att != null && att.action_type != null && shooter != null && (att.target_game_id != null || att.target_id != null)) {
                        megamek.common.units.Targetable target = null;
                        if (att.target_game_id != null) {
                            target = game.getEntity(att.target_game_id);
                        }
                        if (target == null && att.target_id != null) {
                            if (roster != null && att.target_id >= 0 && att.target_id < roster.units.size()) {
                                target = roster.units.get(att.target_id);
                            } else if (att.target_id >= 0 && att.target_id < game.getEntitiesVector().size()) {
                                target = game.getEntitiesVector().get(att.target_id);
                            }
                        }
                        if (target != null) {
                            return new PhysicalOption(shooter, target, 0.0, att.action_type, null);
                        }
                    }
                }
                if (shooter != null) {
                    return new PhysicalOption(shooter);
                }
            }
        } catch (Throwable t) {
            System.err.println("RL_SYNC_DEBUG [calculatePhysicalTurn]: FATAL THROWABLE: " + t.toString());
            t.printStackTrace(System.err);
        }
        return null;
    }

    @Override
    protected Vector<BoardLocation> calculateArtyAutoHitHexes() {
        return new Vector<>();
    }

    @Override
    protected void checkMorale() {}

    private boolean hasStartedGame = false;
    private volatile boolean gameOverSent = false;
    private java.util.List<megamek.common.actions.WeaponAttackAction> declaredAttacksTracker = new java.util.ArrayList<>();

    @Override
    public void changePhase(megamek.common.enums.GamePhase phase) {
        if (phase != null && phase.isVictory() && !gameOverSent && dataPipeline != null && dataPipeline.isConnected()) {
            boolean didWin = false;
            if (game != null && getLocalPlayer() != null) {
                int myTeam = getLocalPlayer().getTeam();
                if (myTeam != megamek.common.Player.TEAM_NONE) {
                    didWin = (myTeam == game.getVictoryTeam());
                } else {
                    didWin = (getLocalPlayer().getId() == game.getVictoryPlayerId());
                }
            }
            sendGameOver(didWin);
        }
        super.changePhase(phase);
        declaredAttacksTracker.clear(); // Reset tracker on phase change
        if (dataPipeline != null && game != null) {
            dataPipeline.appendReportLine("=== Round " + game.getCurrentRound() + " | Phase: " + phase.name() + " ===");
        }
        
        if (!hasStartedGame && !phase.isLounge()) {
            dataPipeline.broadcastStartGame();
            hasStartedGame = true;
        }

        // If we are fully automated and pre-deployed by RLServerManager,
        // we never get a Deployment GameTurn, so we must manually skip the phase here.
        if (phase.isDeployment()) {
            boolean hasUndeployed = false;
            for (Entity e : getEntitiesOwned()) {
                if (!e.isDeployed()) {
                    hasUndeployed = true;
                    break;
                }
            }
            if (!hasUndeployed) {
                sendDone(true);
            }
        }
    }

    @Override
    protected void postMovementProcessing() {}

    @Override
    public synchronized void die() {
        if (dataPipeline != null) {
            dataPipeline.close();
        }
        super.die();
    }
    public synchronized void sendGameOver(boolean didWin) {
        if (gameOverSent) {
            return;
        }
        gameOverSent = true;
        if (dataPipeline != null) {
            dataPipeline.sendGameOver(didWin);
        }
    }
}
