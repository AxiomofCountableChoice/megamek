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

import java.io.InputStream;
import java.io.OutputStream;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.msgpack.jackson.dataformat.MessagePackFactory;

import megamek.client.bot.BotClient;
import megamek.client.bot.PhysicalOption;
import megamek.common.Player;
import megamek.common.actions.AbstractAttackAction;
import megamek.common.actions.ClubAttackAction;
import megamek.common.actions.EntityAction;
import megamek.common.actions.KickAttackAction;
import megamek.common.actions.PhysicalAttackAction;
import megamek.common.actions.PunchAttackAction;
import megamek.common.actions.PushAttackAction;
import megamek.common.actions.WeaponAttackAction;
import megamek.common.board.Board;
import megamek.common.board.Coords;
import megamek.common.equipment.Mounted;
import megamek.common.equipment.WeaponMounted;
import megamek.common.game.Game;
import megamek.common.interfaces.IEntityRemovalConditions;
import megamek.common.moves.MovePath;
import megamek.common.units.Entity;
import megamek.logging.MMLogger;
import megamek.server.victory.VictoryResult;

/**
 * Pure {@code v2.1} TCP MessagePack bridge between a MegaMek {@link BotClient} and Python RL
 * inference/gauntlet/debugging clients, backed directly by {@link RLTensorBuilder}.
 */
public class RLDataPipeline {
    private static final MMLogger logger = MMLogger.create(RLDataPipeline.class);

    public static boolean DEBUG_RL_SYNC = !"false".equalsIgnoreCase(System.getenv("RL_DEBUG_SYNC"));

    private final ObjectMapper msgpackMapper;
    private final BotClient baseClient;

    private ServerSocket pythonServerSocket;
    private Socket pythonSocket;
    private InputStream pythonIn;
    private OutputStream pythonOut;

    private boolean hasSentTopology = false;
    private int turnCounter = 0;

    private static final class CachedEntityMoves {
        final String stateSignature;
        final List<RLTensorBuilder.CanonicalMove> moves;

        CachedEntityMoves(String stateSignature, List<RLTensorBuilder.CanonicalMove> moves) {
            this.stateSignature = stateSignature;
            this.moves = moves;
        }
    }

    private final Map<Integer, CachedEntityMoves> entityMoveCache = new HashMap<>();
    private final Map<Integer, Coords> lastKnownPositions = new HashMap<>();
    private int lastCachedRound = -1;
    private final List<String> pendingReports = new ArrayList<>();
    private RLTensorBuilder.CanonicalRoster lastRoster = null;

    public RLDataPipeline(BotClient client) {
        this.baseClient = client;
        this.msgpackMapper = new ObjectMapper(new MessagePackFactory());
    }

    public synchronized void appendReports(String formattedReport) {
        if (formattedReport == null || formattedReport.isEmpty()) {
            return;
        }
        String cleaned = formattedReport
                .replaceAll("(?i)<br\\s*/?>", "\n")
                .replaceAll("<[^>]*>", "")
                .replace("&nbsp;", " ")
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
        for (String line : cleaned.split("\\r?\\n")) {
            String trimmed = line.trim();
            if (!trimmed.isEmpty()) {
                pendingReports.add(trimmed);
            }
        }
    }

    public synchronized void appendReportLine(String line) {
        if (line != null && !line.trim().isEmpty()) {
            pendingReports.add(line.trim());
        }
    }

    public synchronized List<String> drainReports() {
        List<String> drained = new ArrayList<>(pendingReports);
        pendingReports.clear();
        return drained;
    }

    public void listenForPython(int listenPort) {
        if (listenPort <= 0) {
            return;
        }
        try {
            pythonServerSocket = new ServerSocket(listenPort, 50, java.net.InetAddress.getLoopbackAddress());
            pythonServerSocket.setSoTimeout(30000);
            logger.info("RLDataPipeline waiting for Python connection on port " + listenPort);
            try {
                pythonSocket = pythonServerSocket.accept();
                int timeout = 60000;
                if (System.getenv("RL_DEBUG_TIMEOUT") != null) {
                    try {
                        timeout = Integer.parseInt(System.getenv("RL_DEBUG_TIMEOUT"));
                    } catch (NumberFormatException e) {
                        logger.warn("Invalid RL_DEBUG_TIMEOUT format, defaulting to 60000");
                    }
                }
                pythonSocket.setSoTimeout(timeout);
                pythonIn = pythonSocket.getInputStream();
                pythonOut = pythonSocket.getOutputStream();
                logger.info("Python connected on port " + listenPort);
            } catch (java.net.SocketTimeoutException e) {
                logger.warn("Python client did not connect within 30 seconds.");
            }
        } catch (Exception e) {
            logger.error(e, "Error accepting Python connection.");
        }
    }

    public boolean isConnected() {
        return pythonSocket != null && pythonSocket.isConnected();
    }

    public synchronized void sendGameOver(boolean didWin) {
        if (pythonOut == null || !isConnected()) return;
        try {
            Map<String, Object> payloadMap = new HashMap<>();
            payloadMap.put("game_over", true);
            payloadMap.put("win", didWin);
            payloadMap.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
            payloadMap.put("rewards", calculateRewards(didWin));
            payloadMap.put("reports", drainReports());
            sendPayload(payloadMap);
            logger.info("RLDataPipeline: Sent END_GAME payload (win=" + didWin + ")");
        } catch (Exception e) {
            logger.error(e, "Failed to send END_GAME");
        }
    }

    public void close() {
        try {
            if (pythonIn != null) pythonIn.close();
            if (pythonOut != null) pythonOut.close();
            if (pythonSocket != null) pythonSocket.close();
            if (pythonServerSocket != null) pythonServerSocket.close();
        } catch (Exception e) {
            logger.error(e, "Error closing RLDataPipeline sockets");
        }
    }

    public void ensureTopologySent() {
        if (!hasSentTopology && baseClient.getGame() != null && baseClient.getGame().getBoard() != null
                && isConnected()) {
            sendTopologyToPython();
            hasSentTopology = true;
        }
    }

    private void sendTopologyToPython() {
        try {
            Game game = (Game) baseClient.getGame();
            Board board = game.getBoard();
            Map<String, Object> payload = RLTensorBuilder.buildTopologyPayload(board);
            sendPayload(payload);
        } catch (Exception e) {
            System.err.println("RLDataPipeline: Failed to send v2.1 topology: " + e.getMessage());
            e.printStackTrace(System.err);
            logger.error(e, "RLDataPipeline: Failed to send topology");
        }
    }

    public void broadcastStartGame() {
        if (!isConnected()) {
            return;
        }
        try {
            Map<String, Object> payload = new HashMap<>();
            payload.put("context", "START_GAME");
            payload.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
            sendPayload(payload);
        } catch (Exception e) {
            logger.error(e, "RLDataPipeline: Failed to broadcast START_GAME");
        }
    }

    public synchronized void sendPayload(Map<String, Object> payload) throws Exception {
        byte[] bytes = msgpackMapper.writeValueAsBytes(payload);
        pythonOut.write(java.nio.ByteBuffer.allocate(4).putInt(bytes.length).array());
        pythonOut.write(bytes);
        pythonOut.flush();
    }

    public RLTensorBuilder.CanonicalRoster getCanonicalRoster() {
        Game game = (Game) baseClient.getGame();
        if (game == null) {
            return null;
        }
        lastRoster = RLTensorBuilder.collectCanonicalRoster(game);
        return lastRoster;
    }

    public Mounted<?> getWeaponByGlobalId(int globalId) {
        RLTensorBuilder.CanonicalRoster roster = lastRoster != null ? lastRoster : getCanonicalRoster();
        if (roster == null) {
            return null;
        }
        return roster.weaponByGlobalId(globalId);
    }

    public int getGlobalWeaponId(Entity shooter, Mounted<?> weapon) {
        RLTensorBuilder.CanonicalRoster roster = lastRoster != null ? lastRoster : getCanonicalRoster();
        if (roster == null) {
            return -1;
        }
        return roster.globalWeaponId(shooter, weapon);
    }

    private String computeBoardOccupancySignature(Game game) {
        StringBuilder sb = new StringBuilder();
        sb.append(game.getRoundCount()).append('|');
        for (Entity e : game.getEntitiesVector()) {
            if (e != null && RLTensorBuilder.isUnitAlive(e) && e.getPosition() != null) {
                sb.append(e.getId()).append(':')
                        .append(e.getPosition().getX()).append(',')
                        .append(e.getPosition().getY()).append(',')
                        .append(e.getElevation()).append(';');
            }
        }
        return sb.toString();
    }

    private synchronized List<RLTensorBuilder.CanonicalMove> getOrComputeCanonicalMoves(
            Game game, Entity mover, String boardOccSig) {
        int currentRound = game.getRoundCount();
        if (currentRound != lastCachedRound) {
            entityMoveCache.clear();
            lastCachedRound = currentRound;
        }
        if (mover == null || mover.getPosition() == null || !RLTensorBuilder.isUnitAlive(mover) || mover.isImmobile()) {
            return Collections.emptyList();
        }
        String stateSig = currentRound + "|" + mover.getId() + "|"
                + mover.getPosition().getX() + "," + mover.getPosition().getY() + "|"
                + mover.getFacing() + "|" + mover.getWalkMP() + "," + mover.getRunMP() + ","
                + mover.getJumpMP() + "|" + mover.isProne() + "|" + boardOccSig;

        CachedEntityMoves cached = entityMoveCache.get(mover.getId());
        if (cached != null && cached.stateSignature.equals(stateSig)) {
            return cached.moves;
        }
        List<RLTensorBuilder.CanonicalMove> computed = RLTensorBuilder.computeCanonicalMoves(game, mover);
        entityMoveCache.put(mover.getId(), new CachedEntityMoves(stateSig, computed));
        return computed;
    }

    private Map<Integer, List<RLTensorBuilder.CanonicalMove>> computeAllRosterMoves(
            Game game, RLTensorBuilder.CanonicalRoster roster) {
        String occSig = computeBoardOccupancySignature(game);
        Map<Integer, List<RLTensorBuilder.CanonicalMove>> out = new HashMap<>();
        for (Entity u : roster.units) {
            if (RLTensorBuilder.isUnitAlive(u) && u.isDeployed()
                    && !RLTensorBuilder.isEffectivelyImmobile(u)
                    && !(u instanceof megamek.common.units.Tank tk && tk.getStunnedTurns() > 0)) {
                out.put(u.getId(), getOrComputeCanonicalMoves(game, u, occSig));
            }
        }
        return out;
    }

    public <T> T queryPython(String actionContext, Object mask, Class<T> responseType) {
        return queryPython(actionContext, mask, responseType, null);
    }

    public synchronized <T> T queryPython(
            String actionContext,
            Object mask,
            Class<T> responseType,
            List<WeaponAttackAction> declaredAttacks) {
        if (!isConnected()) {
            return null;
        }

        ensureTopologySent();

        long startTime = System.currentTimeMillis();
        try {
            Game game = (Game) baseClient.getGame();
            RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
            Map<Integer, List<RLTensorBuilder.CanonicalMove>> movesById = computeAllRosterMoves(game, roster);

            Map<String, Object> stateMap = RLTensorBuilder.buildStatePayload(
                    game,
                    roster,
                    baseClient.getLocalPlayer(),
                    turnCounter,
                    lastKnownPositions,
                    movesById,
                    null,
                    null);

            Map<String, Object> payload = new HashMap<>();
            payload.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
            payload.put("context", actionContext);
            payload.put("state", stateMap);
            payload.put("mask", mask);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());

            if ("true".equalsIgnoreCase(System.getenv("RL_INCLUDE_PARITY_STATE"))) {
                attachParityState(payload, game, roster);
            }

            byte[] bytes = msgpackMapper.writeValueAsBytes(payload);
            if (DEBUG_RL_SYNC) {
                System.err.println("RL_SYNC_DEBUG [queryPython]: Sending v2.1 payload '" + actionContext
                        + "' | Size: " + bytes.length + " bytes");
            }

            pythonOut.write(java.nio.ByteBuffer.allocate(4).putInt(bytes.length).array());
            pythonOut.write(bytes);
            pythonOut.flush();

            byte[] lenBytes = new byte[4];
            java.io.DataInputStream dis = new java.io.DataInputStream(pythonIn);
            dis.readFully(lenBytes);
            int len = java.nio.ByteBuffer.wrap(lenBytes).getInt();

            byte[] dataBytes = new byte[len];
            dis.readFully(dataBytes);

            turnCounter++;

            if (DEBUG_RL_SYNC) {
                System.err.println("RL_SYNC_DEBUG [queryPython]: Received '" + actionContext + "' | Size: "
                        + len + " bytes | Time: " + (System.currentTimeMillis() - startTime) + "ms");
            }

            return msgpackMapper.readValue(dataBytes, responseType);
        } catch (java.net.SocketTimeoutException e) {
            System.err.println("RL_SYNC_DEBUG [queryPython]: Socket timeout after "
                    + (System.currentTimeMillis() - startTime) + "ms! Context: " + actionContext);
            logger.error(e, "RLDataPipeline: Python query failed due to timeout");
            return null;
        } catch (java.io.IOException e) {
            System.err.println("RL_SYNC_DEBUG [queryPython]: IOException (EOF). Terminating MegaMek Server.");
            this.close();
            pythonSocket = null;
            hasSentTopology = false;
            System.exit(0);
            return null;
        } catch (Exception e) {
            System.err.println("RL_SYNC_DEBUG [queryPython]: Failed! " + e.getClass().getName() + " - " + e.getMessage());
            e.printStackTrace(System.err);
            logger.error(e, "RLDataPipeline: Python query failed");
            return null;
        }
    }

    private void attachParityState(Map<String, Object> payload, Game g, RLTensorBuilder.CanonicalRoster roster) {
        Map<String, Object> parity = ParityStateSerializer.serializeGameState(g);
        // Include out-of-game destroyed ground combatants with last known positions for Layer 4 parity
        @SuppressWarnings("unchecked")
        List<Map<String, Object>> serializedEnts = (List<Map<String, Object>>) parity.get("entities");
        java.util.Set<Integer> presentIds = new java.util.HashSet<>();
        if (serializedEnts != null) {
            for (Map<String, Object> em : serializedEnts) {
                Object idObj = em.get("id");
                if (idObj instanceof Number n) {
                    presentIds.add(n.intValue());
                }
            }
            for (Entity u : roster.units) {
                if (!presentIds.contains(u.getId())) {
                    Map<String, Object> deadMap = ParityStateSerializer.serializeEntity(u);
                    Coords lastPos = lastKnownPositions.get(u.getId());
                    if (lastPos != null && deadMap.get("x") == null) {
                        deadMap.put("x", lastPos.getX());
                        deadMap.put("y", lastPos.getY());
                    }
                    serializedEnts.add(deadMap);
                }
            }
            serializedEnts.sort((a, b) -> Integer.compare(
                    ((Number) a.get("id")).intValue(),
                    ((Number) b.get("id")).intValue()));
            // Align weapons_status to canonical crit-slot order (matching rust-sim/src/mtf.rs)
            for (Map<String, Object> em : serializedEnts) {
                Object idObj = em.get("id");
                if (!(idObj instanceof Number n)) continue;
                Integer v2i = roster.indexByEntityId.get(n.intValue());
                if (v2i == null || v2i < 0 || v2i >= roster.units.size()) continue;
                Entity ent = roster.units.get(v2i);
                List<Map<String, Object>> canonWs = new ArrayList<>();
                for (WeaponMounted wm : roster.orderedWeapons(ent)) {
                    Map<String, Object> wMap = new LinkedHashMap<>();
                    wMap.put("eq_num", ent.getEquipmentNum(wm));
                    wMap.put("name", wm.getName());
                    wMap.put("loc", wm.getLocation());
                    wMap.put("destroyed", wm.isDestroyed());
                    wMap.put("jammed", wm.isJammed());
                    wMap.put("used_this_round", wm.isUsedThisRound());
                    canonWs.add(wMap);
                }
                em.put("weapons_status", canonWs);
            }
        }

        payload.put("parity_state", parity);
        payload.put("my_player_id", baseClient.getLocalPlayer() != null ? baseClient.getLocalPlayer().getId() : -1);
        payload.put("turn_counter", turnCounter);
        payload.put("initiative_winner_is_me",
                RLTensorBuilder.didPlayerWinInitiative(g, baseClient.getLocalPlayer()));
        payload.put("entity_ids", roster.entityIds);

        Map<Integer, List<Integer>> weaponGlobalIds = new LinkedHashMap<>();
        for (Entity e : roster.units) {
            List<Integer> wids = new ArrayList<>();
            for (WeaponMounted wm : roster.orderedWeapons(e)) {
                wids.add(roster.globalWeaponId(e, wm));
            }
            weaponGlobalIds.put(e.getId(), wids);
        }
        payload.put("weapon_global_ids", weaponGlobalIds);

        List<Map<String, Object>> pending = new ArrayList<>();
        for (java.util.Enumeration<EntityAction> it = g.getActions(); it.hasMoreElements(); ) {
            EntityAction ea = it.nextElement();
            if (ea instanceof WeaponAttackAction waa) {
                Entity ae = g.getEntity(waa.getEntityId());
                if (ae == null) continue;
                int wOrd = roster.orderedWeapons(ae).indexOf(ae.getEquipment(waa.getWeaponId()));
                if (wOrd < 0) continue;
                Map<String, Object> pm = new HashMap<>();
                pm.put("attacker_id", waa.getEntityId());
                pm.put("target_id", waa.getTargetId());
                pm.put("weapon_idx", wOrd);
                pending.add(pm);
            }
        }
        payload.put("pending_weapon_attacks", pending);
    }

    public Map<String, Object> calculateRewards() {
        return calculateRewards(null);
    }

    public Map<String, Object> calculateRewards(Boolean won) {
        Game game = (Game) baseClient.getGame();
        Map<String, Object> rewards = new HashMap<>();
        if (game == null) return rewards;

        double bv1 = 0;
        double bv2 = 0;
        double aliveBv1 = 0;
        double aliveBv2 = 0;
        double initialBv1 = 0;
        double initialBv2 = 0;
        double vp1 = 0;
        double vp2 = 0;

        VictoryResult vr = null;
        java.lang.reflect.Method getPlayerScoreMethod = null;
        try {
            vr = game.getVictoryResult();
            getPlayerScoreMethod = vr.getClass().getDeclaredMethod("getPlayerScore", int.class);
            getPlayerScoreMethod.setAccessible(true);
        } catch (Exception ignored) {
        }

        for (Player p : game.getPlayersList()) {
            double bv = 0;
            double aliveBv = 0;
            double initBv = 0;
            double vp = 0;

            boolean isFriendly = false;
            if (baseClient.getLocalPlayer() != null) {
                if (baseClient.getLocalPlayer().getTeam() != Player.TEAM_NONE && p.getTeam() != Player.TEAM_NONE) {
                    isFriendly = p.getTeam() == baseClient.getLocalPlayer().getTeam();
                } else {
                    isFriendly = p.getId() == baseClient.getLocalPlayer().getId();
                }
            }

            if (won != null) {
                vp += isFriendly ? (won ? 1.0 : -1.0) : (won ? -1.0 : 1.0);
            } else if (vr != null && getPlayerScoreMethod != null) {
                try {
                    vp = (Double) getPlayerScoreMethod.invoke(vr, p.getId()) / 100.0;
                } catch (Exception ignored) {
                }
                if (vr.isVictory()) {
                    if (vr.getWinningPlayer() == p.getId()
                            || (vr.getWinningTeam() != Player.TEAM_NONE && vr.getWinningTeam() == p.getTeam())) {
                        vp += 1.0;
                    } else if (!vr.isDraw()) {
                        vp -= 1.0;
                    }
                }
            }

            for (Entity e : game.getEntitiesVector()) {
                if (!RLTensorBuilder.isGroundCombatant(e)) continue;
                if (e.getOwnerId() == p.getId()) {
                    double unitInitBv = RLTensorBuilder.baseInitialBv(e);
                    initBv += unitInitBv;
                    if (RLTensorBuilder.isUnitAlive(e)) {
                        bv += e.calculateBattleValue(true, true);
                        aliveBv += unitInitBv;
                    }
                }
            }

            for (Entity e : game.getOutOfGameEntitiesVector()) {
                if (!RLTensorBuilder.isGroundCombatant(e)) continue;
                if (e.getOwnerId() == p.getId()) {
                    double unitInitBv = RLTensorBuilder.baseInitialBv(e);
                    initBv += unitInitBv;
                    if (e.getRemovalCondition() == IEntityRemovalConditions.REMOVE_IN_RETREAT) {
                        vp -= (unitInitBv / 1000.0) * 2.0;
                    }
                }
            }

            if (isFriendly) {
                bv1 += bv;
                aliveBv1 += aliveBv;
                initialBv1 += initBv;
                vp1 += vp;
            } else {
                bv2 += bv;
                aliveBv2 += aliveBv;
                initialBv2 += initBv;
                vp2 += vp;
            }
        }

        rewards.put("bv1", bv1);
        rewards.put("bv2", bv2);
        rewards.put("alive_bv1", aliveBv1);
        rewards.put("alive_bv2", aliveBv2);
        rewards.put("initial_bv1", initialBv1);
        rewards.put("initial_bv2", initialBv2);
        rewards.put("vp1", vp1 - vp2);
        rewards.put("vp2", vp2 - vp1);
        return rewards;
    }

    public List<Integer> extractSelectableIndices(List<Entity> entities) {
        RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
        if (roster == null) {
            return Collections.emptyList();
        }
        return RLTensorBuilder.extractSelectableIndices(roster, entities);
    }

    public List<RLTensorBuilder.DeployOption> buildDeploymentMask(
            List<Entity> deployables, List<RLActionMask.RLPathMask> serializedMaskOut) {
        Game game = (Game) baseClient.getGame();
        if (game == null) {
            serializedMaskOut.clear();
            return Collections.emptyList();
        }
        RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
        return RLTensorBuilder.buildDeploymentMask(game, roster, deployables, serializedMaskOut);
    }

    public List<MovePath> buildMovementMask(List<Entity> movers, List<RLActionMask.RLPathMask> serializedMaskOut) {
        Game game = (Game) baseClient.getGame();
        if (game == null) {
            serializedMaskOut.clear();
            return Collections.emptyList();
        }
        RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
        Map<Integer, List<RLTensorBuilder.CanonicalMove>> movesById = computeAllRosterMoves(game, roster);
        return RLTensorBuilder.buildMovementMask(roster, movers, movesById, serializedMaskOut);
    }

    public List<RLActionMask.RLTwistMask> buildFiringMask(List<Entity> shooters) {
        Game game = (Game) baseClient.getGame();
        if (game == null) {
            return Collections.emptyList();
        }
        RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
        return RLTensorBuilder.buildFiringMask(game, roster, shooters);
    }

    public List<RLActionMask.RLTargetMask> buildPhysicalMask(List<Entity> shooters) {
        Game game = (Game) baseClient.getGame();
        if (game == null) {
            return Collections.emptyList();
        }
        RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
        return RLTensorBuilder.buildPhysicalMask(game, roster, shooters);
    }

    public void sendBehavioralCloningTrajectory(List<Entity> selectableEntities, Entity mover, MovePath princessChosenPath) {
        if (!isConnected()) return;
        ensureTopologySent();
        try {
            Game game = (Game) baseClient.getGame();
            RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
            Map<Integer, List<RLTensorBuilder.CanonicalMove>> movesById = computeAllRosterMoves(game, roster);
            List<RLActionMask.RLPathMask> serializedMask = new ArrayList<>();
            List<MovePath> calculatedPaths = RLTensorBuilder.buildMovementMask(roster, selectableEntities, movesById, serializedMask);

            int chosenIndex = -1;
            boolean chosenIsJump = princessChosenPath.isJumping();
            int chosenFacing = princessChosenPath.getFinalFacing() != -1 ? princessChosenPath.getFinalFacing() : mover.getFacing();
            for (int i = 0; i < calculatedPaths.size(); i++) {
                MovePath mp = calculatedPaths.get(i);
                if (mp.getFinalCoords() != null && princessChosenPath.getFinalCoords() != null
                        && mp.getFinalCoords().equals(princessChosenPath.getFinalCoords())
                        && mp.isJumping() == chosenIsJump
                        && (mp.getFinalFacing() == chosenFacing
                        || (mp.getFinalFacing() == -1 && chosenFacing == mover.getFacing()))) {
                    chosenIndex = i;
                    break;
                }
            }
            if (chosenIndex == -1) return;

            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = RLTensorBuilder.extractSelectableIndices(roster, selectableEntities);
            maskData.valid_paths = serializedMask;

            Map<String, Object> payload = new HashMap<>();
            payload.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
            payload.put("context", "MOVEMENT_BC");
            payload.put("state", RLTensorBuilder.buildStatePayload(
                    game, roster, baseClient.getLocalPlayer(), turnCounter, lastKnownPositions, movesById, null, null));
            payload.put("mask", maskData);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());

            Map<String, Object> targetAction = new HashMap<>();
            targetAction.put("selected_path_index", chosenIndex);
            payload.put("target_action", targetAction);
            sendPayload(payload);
            turnCounter++;
        } catch (Exception e) {
            logger.error("RLDataPipeline: Failed to send Movement BC trajectory", e);
        }
    }

    public void sendWeaponBehavioralCloningTrajectory(
            List<Entity> selectableEntities, Entity shooter, java.util.Vector<EntityAction> attacks, int chosenTwist) {
        if (!isConnected()) return;
        ensureTopologySent();
        try {
            Game game = (Game) baseClient.getGame();
            RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
            Map<Integer, List<RLTensorBuilder.CanonicalMove>> movesById = computeAllRosterMoves(game, roster);

            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = RLTensorBuilder.extractSelectableIndices(roster, selectableEntities);
            maskData.valid_twists = RLTensorBuilder.buildFiringMask(game, roster, selectableEntities);

            RLActionMask.RLTargetAction targetAction = new RLActionMask.RLTargetAction();
            targetAction.selected_entity_index = roster.indexByEntityId.getOrDefault(shooter.getId(), -1);
            targetAction.torso_twist = (attacks == null || attacks.isEmpty()) ? 0 : chosenTwist;
            targetAction.attacks = new ArrayList<>();
            if (attacks != null) {
                for (EntityAction ea : attacks) {
                    if (ea instanceof WeaponAttackAction waa) {
                        Entity target = game.getEntity(waa.getTargetId());
                        Mounted<?> weapon = shooter.getEquipment(waa.getWeaponId());
                        if (target != null && weapon != null) {
                            RLActionMask.RLAttack att = new RLActionMask.RLAttack();
                            att.target_entity_index = roster.indexByEntityId.getOrDefault(target.getId(), -1);
                            att.weapon_id = roster.globalWeaponId(shooter, weapon);
                            targetAction.attacks.add(att);
                        }
                    }
                }
            }
            maskData.target_action = targetAction;

            Map<String, Object> payload = new HashMap<>();
            payload.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
            payload.put("context", "WEAPON_BC");
            payload.put("state", RLTensorBuilder.buildStatePayload(
                    game, roster, baseClient.getLocalPlayer(), turnCounter, lastKnownPositions, movesById, null, null));
            payload.put("mask", maskData);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());
            payload.put("target_action", targetAction);
            sendPayload(payload);
            turnCounter++;
        } catch (Exception e) {
            logger.error("RLDataPipeline: Failed to send Weapon BC trajectory", e);
        }
    }

    public void sendPhysicalBehavioralCloningTrajectory(
            List<Entity> selectableEntities, Entity shooter, java.util.Vector<EntityAction> attacks) {
        if (!isConnected()) return;
        ensureTopologySent();
        try {
            Game game = (Game) baseClient.getGame();
            RLTensorBuilder.CanonicalRoster roster = getCanonicalRoster();
            Map<Integer, List<RLTensorBuilder.CanonicalMove>> movesById = computeAllRosterMoves(game, roster);

            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = RLTensorBuilder.extractSelectableIndices(roster, selectableEntities);
            maskData.valid_targets = RLTensorBuilder.buildPhysicalMask(game, roster, selectableEntities);

            RLActionMask.RLTargetAction targetAction = new RLActionMask.RLTargetAction();
            targetAction.selected_entity_index = roster.indexByEntityId.getOrDefault(shooter.getId(), -1);
            targetAction.attacks = new ArrayList<>();
            if (attacks != null) {
                for (EntityAction ea : attacks) {
                    if (ea instanceof PhysicalAttackAction || ea instanceof PushAttackAction) {
                        AbstractAttackAction paa = (AbstractAttackAction) ea;
                        Entity target = game.getEntity(paa.getTargetId());
                        if (target != null) {
                            RLActionMask.RLAttack att = new RLActionMask.RLAttack();
                            att.target_entity_index = roster.indexByEntityId.getOrDefault(target.getId(), -1);
                            if (paa instanceof PunchAttackAction punch) {
                                att.physical_action_type = (punch.getArm() == PunchAttackAction.LEFT)
                                        ? PhysicalOption.PUNCH_LEFT : PhysicalOption.PUNCH_RIGHT;
                            } else if (paa instanceof KickAttackAction kick) {
                                att.physical_action_type = (kick.getLeg() == KickAttackAction.LEFT)
                                        ? PhysicalOption.KICK_LEFT : PhysicalOption.KICK_RIGHT;
                            } else if (paa instanceof PushAttackAction) {
                                att.physical_action_type = PhysicalOption.PUSH_ATTACK;
                            } else if (paa instanceof ClubAttackAction) {
                                att.physical_action_type = PhysicalOption.USE_CLUB;
                            }
                            if (att.physical_action_type != null) {
                                targetAction.attacks.add(att);
                            }
                        }
                    }
                }
            }
            maskData.target_action = targetAction;

            Map<String, Object> payload = new HashMap<>();
            payload.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
            payload.put("context", "PHYSICAL_BC");
            payload.put("state", RLTensorBuilder.buildStatePayload(
                    game, roster, baseClient.getLocalPlayer(), turnCounter, lastKnownPositions, movesById, null, null));
            payload.put("mask", maskData);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());
            payload.put("target_action", targetAction);
            sendPayload(payload);
            turnCounter++;
        } catch (Exception e) {
            logger.error("RLDataPipeline: Failed to send Physical BC trajectory", e);
        }
    }
}
