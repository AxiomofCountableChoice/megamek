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
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.msgpack.jackson.dataformat.MessagePackFactory;

import megamek.client.bot.BotClient;
import megamek.common.board.Board;
import megamek.common.units.Entity;
import megamek.common.equipment.Mounted;
import megamek.common.Hex;
import megamek.common.game.Game;
import megamek.common.Player;
import megamek.common.units.Terrains;
import megamek.common.equipment.WeaponType;
import megamek.common.moves.MovePath;
import megamek.logging.MMLogger;

public class RLDataPipeline {
    private static final MMLogger logger = MMLogger.create(RLDataPipeline.class);

    private ObjectMapper msgpackMapper;
    private BotClient baseClient;

    private ServerSocket pythonServerSocket;
    private Socket pythonSocket;
    private InputStream pythonIn;
    private OutputStream pythonOut;

    private boolean hasSentTopology = false;

    private static class CachedEntityPaths {
        final String stateSignature;
        final List<MovePath> paths;

        CachedEntityPaths(String stateSignature, List<MovePath> paths) {
            this.stateSignature = stateSignature;
            this.paths = paths;
        }
    }

    private final Map<Integer, CachedEntityPaths> entityPathCache = new HashMap<>();
    private int lastCachedRound = -1;
    private final List<String> pendingReports = new ArrayList<>();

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
        try {
            pythonServerSocket = new ServerSocket(listenPort, 50, java.net.InetAddress.getLoopbackAddress());
            pythonServerSocket.setSoTimeout(30000); // 30 seconds to connect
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
            java.util.Map<String, Object> payloadMap = new java.util.HashMap<>();
            payloadMap.put("game_over", true);
            payloadMap.put("win", didWin);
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
            if (pythonIn != null)
                pythonIn.close();
            if (pythonOut != null)
                pythonOut.close();
            if (pythonSocket != null)
                pythonSocket.close();
            if (pythonServerSocket != null)
                pythonServerSocket.close();
        } catch (Exception e) {
            logger.error(e, "Error closing RLDataPipeline sockets");
        }
    }

    public void ensureTopologySent() {
        System.err.println("RL_SYNC_DEBUG [ensureTopologySent]: Check. hasSent: " + hasSentTopology + ", connected: "
                + isConnected());
        if (!hasSentTopology && baseClient.getGame() != null && baseClient.getGame().getBoard() != null
                && isConnected()) {
            System.err.println("RL_SYNC_DEBUG [ensureTopologySent]: Sending now!");
            sendTopologyToPython();
            hasSentTopology = true;
        }
    }

    private void sendTopologyToPython() {
        try {
            Map<String, Object> payload = new HashMap<>();
            payload.put("context", "TOPOLOGY");

            Game game = (Game) baseClient.getGame();
            Board board = game.getBoard();
            int width = board.getWidth();
            int height = board.getHeight();
            payload.put("width", width);
            payload.put("height", height);

            List<float[]> hexes = new ArrayList<>();
            List<int[]> edges = new ArrayList<>();

            for (int y = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    Hex hex = board.getHex(x, y);
                    if (hex == null) {
                        hexes.add(new float[] { 0f, 0f, 0f, 0f, 0f });
                        continue;
                    }

                    float elev = hex.getLevel();
                    float woods = Math.max(hex.terrainLevel(Terrains.WOODS), hex.terrainLevel(Terrains.JUNGLE));
                    if (woods < 0)
                        woods = 0;
                    float water = hex.terrainLevel(Terrains.WATER);
                    if (water < 0)
                        water = 0;
                    float isPavement = hex.hasPavement() ? 1f : 0f;
                    float isBuilding = hex.containsTerrain(Terrains.BUILDING) ? 1f : 0f;
                    float rough = hex.terrainLevel(Terrains.ROUGH) > 0 ? hex.terrainLevel(Terrains.ROUGH) : 0f;
                    float rubble = hex.terrainLevel(Terrains.RUBBLE) > 0 ? hex.terrainLevel(Terrains.RUBBLE) : 0f;
                    float swamp = hex.terrainLevel(Terrains.SWAMP) > 0 ? hex.terrainLevel(Terrains.SWAMP) : 0f;
                    float mud = hex.terrainLevel(Terrains.MUD) > 0 ? hex.terrainLevel(Terrains.MUD) : 0f;
                    float ice = hex.terrainLevel(Terrains.ICE) > 0 ? hex.terrainLevel(Terrains.ICE) : 0f;
                    float snow = hex.terrainLevel(Terrains.SNOW) > 0 ? hex.terrainLevel(Terrains.SNOW) : 0f;
                    float fire = hex.terrainLevel(Terrains.FIRE) > 0 ? hex.terrainLevel(Terrains.FIRE) : 0f;
                    float smoke = hex.terrainLevel(Terrains.SMOKE) > 0 ? hex.terrainLevel(Terrains.SMOKE) : 0f;
                    float isImpassable = hex.containsTerrain(Terrains.IMPASSABLE) ? 1f : 0f;

                    hexes.add(new float[] { elev, woods, water, isPavement, isBuilding, rough, rubble, swamp, mud, ice,
                            snow, fire, smoke, isImpassable });

                    int currentIndex = y * width + x;
                    for (int dir = 0; dir < 6; dir++) {
                        Hex adj = board.getHexInDir(x, y, dir);
                        if (adj != null) {
                            int adjIndex = adj.getCoords().getY() * width + adj.getCoords().getX();
                            edges.add(new int[] { currentIndex, adjIndex, dir });
                        }
                    }
                }
            }

            payload.put("hex_nodes", hexes);
            payload.put("hex_edges", edges);

            java.util.Map<String, Integer> featureDims = new java.util.HashMap<>();
            featureDims.put("hex", 14);
            featureDims.put("unit", 45);
            featureDims.put("weapon", 10);
            payload.put("feature_dims", featureDims);

            sendPayload(payload);
        } catch (Exception e) {
            System.err.println("RLDataPipeline: Failed to send topology: " + e.getMessage());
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
            sendPayload(payload);
        } catch (Exception e) {
            System.err.println("RLDataPipeline: Failed to broadcast START_GAME: " + e.getMessage());
            e.printStackTrace(System.err);
            logger.error(e, "RLDataPipeline: Failed to broadcast START_GAME");
        }
    }

    public synchronized void sendPayload(Map<String, Object> payload) throws Exception {
        byte[] bytes = msgpackMapper.writeValueAsBytes(payload);
        pythonOut.write(java.nio.ByteBuffer.allocate(4).putInt(bytes.length).array());
        pythonOut.write(bytes);
        pythonOut.flush();
    }

    // Entity / Unit Feature Indices
    public static final int UNIT_FEAT_IS_FRIENDLY = 0;
    public static final int UNIT_FEAT_X = 1;
    public static final int UNIT_FEAT_Y = 2;
    public static final int UNIT_FEAT_SIN_FACING = 3;
    public static final int UNIT_FEAT_COS_FACING = 4;
    public static final int UNIT_FEAT_HEAT = 5;
    public static final int UNIT_FEAT_MAX_HEAT = 6;
    public static final int UNIT_FEAT_ARMOR = 7;
    public static final int UNIT_FEAT_STRUCTURE = 8;
    public static final int UNIT_FEAT_TMM = 9;
    public static final int UNIT_FEAT_SPEED_MODE = 10;
    public static final int UNIT_FEAT_GUNNERY = 11;
    public static final int UNIT_FEAT_PILOTING = 12;
    public static final int UNIT_FEAT_WALK_MP = 13;
    public static final int UNIT_FEAT_RUN_MP = 14;
    public static final int UNIT_FEAT_JUMP_MP = 15;
    public static final int UNIT_FEAT_WEIGHT = 16;
    public static final int UNIT_FEAT_IS_PRONE = 17;
    public static final int UNIT_FEAT_IS_DESTROYED = 18;
    public static final int UNIT_FEAT_IS_IMMOBILE = 19;
    public static final int UNIT_FEAT_HEIGHT = 20;
    public static final int UNIT_FEAT_LOCATIONS_ARMOR_OFFSET = 21;
    public static final int UNIT_FEAT_LOCATIONS_REAR_ARMOR_OFFSET = 29;
    public static final int UNIT_FEAT_LOCATIONS_INTERNAL_OFFSET = 37;

    // Weapon Feature Indices
    public static final int WEAPON_FEAT_MIN_RANGE = 0;
    public static final int WEAPON_FEAT_SHORT_RANGE = 1;
    public static final int WEAPON_FEAT_MEDIUM_RANGE = 2;
    public static final int WEAPON_FEAT_LONG_RANGE = 3;
    public static final int WEAPON_FEAT_DAMAGE = 4;
    public static final int WEAPON_FEAT_IS_OPERATIONAL = 5;
    public static final int WEAPON_FEAT_IS_CLUSTER = 6;
    public static final int WEAPON_FEAT_NUM_CLUSTERS = 7;
    public static final int WEAPON_FEAT_SALVOS_REMAINING = 8;
    public static final int WEAPON_FEAT_HEAT = 9;

    public static boolean DEBUG_RL_SYNC = true;

    public <T> T queryPython(String actionContext, Object mask, Class<T> responseType) {
        return queryPython(actionContext, mask, responseType, null);
    }

    public synchronized <T> T queryPython(String actionContext, Object mask, Class<T> responseType, List<megamek.common.actions.WeaponAttackAction> declaredAttacks) {
        if (!isConnected()) {
            return null;
        }

        ensureTopologySent();

        long startTime = System.currentTimeMillis();
        try {
            Map<String, Object> payload = new HashMap<>();
            payload.put("context", actionContext);
            payload.put("state", serializeGameState(declaredAttacks));
            payload.put("mask", mask);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());

            if ("true".equalsIgnoreCase(System.getenv("RL_INCLUDE_PARITY_STATE"))) {
                Game g = (Game) baseClient.getGame();
                payload.put("parity_state", ParityStateSerializer.serializeGameState(g));
                payload.put("my_player_id", baseClient.getLocalPlayer() != null ? baseClient.getLocalPlayer().getId() : -1);
                List<Integer> entityIds = new ArrayList<>();
                Map<Integer, List<Integer>> weaponGlobalIds = new HashMap<>();
                for (Entity e : g.getEntitiesVector()) {
                    if (e == null) {
                        entityIds.add(-1);
                        continue;
                    }
                    entityIds.add(e.getId());
                    List<Integer> wids = new ArrayList<>();
                    for (megamek.common.equipment.WeaponMounted wm : e.getWeaponList()) {
                        wids.add(getGlobalWeaponId(e, wm));
                    }
                    weaponGlobalIds.put(e.getId(), wids);
                }
                payload.put("entity_ids", entityIds);
                payload.put("weapon_global_ids", weaponGlobalIds);
                if (declaredAttacks != null) {
                    List<Map<String, Object>> pending = new ArrayList<>();
                    for (megamek.common.actions.WeaponAttackAction waa : declaredAttacks) {
                        Entity ae = g.getEntity(waa.getEntityId());
                        if (ae == null) continue;
                        int wOrd = ae.getWeaponList().indexOf(ae.getEquipment(waa.getWeaponId()));
                        if (wOrd < 0) continue;
                        Map<String, Object> pm = new HashMap<>();
                        pm.put("attacker_id", waa.getEntityId());
                        pm.put("target_id", waa.getTargetId());
                        pm.put("weapon_idx", wOrd);
                        pending.add(pm);
                    }
                    payload.put("pending_weapon_attacks", pending);
                }
            }

            byte[] bytes = msgpackMapper.writeValueAsBytes(payload);

            if (DEBUG_RL_SYNC) {
                System.err.println("RL_SYNC_DEBUG [queryPython]: Sending payload for context '" + actionContext
                        + "' | Size: " + bytes.length + " bytes");
            }

            pythonOut.write(java.nio.ByteBuffer.allocate(4).putInt(bytes.length).array());
            pythonOut.write(bytes);
            pythonOut.flush();

            // Read response
            byte[] lenBytes = new byte[4];
            java.io.DataInputStream dis = new java.io.DataInputStream(pythonIn);
            dis.readFully(lenBytes);
            int len = java.nio.ByteBuffer.wrap(lenBytes).getInt();

            byte[] dataBytes = new byte[len];
            dis.readFully(dataBytes);

            long endTime = System.currentTimeMillis();
            if (DEBUG_RL_SYNC) {
                System.err.println("RL_SYNC_DEBUG [queryPython]: Received response for '" + actionContext + "' | Size: "
                        + len + " bytes | Time: " + (endTime - startTime) + "ms");
            }

            return msgpackMapper.readValue(dataBytes, responseType);
        } catch (java.net.SocketTimeoutException e) {
            System.err.println("RL_SYNC_DEBUG [queryPython]: Socket timeout after "
                    + (System.currentTimeMillis() - startTime) + "ms! Context: " + actionContext);
            e.printStackTrace(System.err);
            logger.error(e, "RLDataPipeline: Python query failed due to timeout");
            return null;
        } catch (java.io.IOException e) {
            System.err.println(
                    "RL_SYNC_DEBUG [queryPython]: IOException (Broken Pipe / EOF). Disconnecting python client.");
            this.close();
            pythonSocket = null;
            hasSentTopology = false;
            System.err.println("RL_SYNC_DEBUG [queryPython]: Terminating MegaMek Server due to Python disconnection.");
            System.exit(0);
            return null;
        } catch (Exception e) {
            System.err.println("RL_SYNC_DEBUG [queryPython]: Failed! Exception: " + e.getClass().getName() + " - "
                    + e.getMessage());
            e.printStackTrace(System.err);
            logger.error(e, "RLDataPipeline: Python query failed");
            return null;
        }
    }

    public Map<String, Object> calculateRewards() {
        return calculateRewards(null);
    }

    public Map<String, Object> calculateRewards(Boolean won) {
        Game game = (Game) baseClient.getGame();
        Map<String, Object> rewards = new HashMap<>();
        if (game == null) return rewards;

        // Compute current BV and initial BV for Player 1 and Player 2
        double bv1 = 0;
        double bv2 = 0;
        double initialBv1 = 0;
        double initialBv2 = 0;
        double vp1 = 0;
        double vp2 = 0;
        double tp1 = 0;
        double tp2 = 0;

        megamek.server.victory.VictoryResult vr = null;
        java.lang.reflect.Method getPlayerScoreMethod = null;
        try {
            vr = game.getVictoryResult();
            getPlayerScoreMethod = vr.getClass().getDeclaredMethod("getPlayerScore", int.class);
            getPlayerScoreMethod.setAccessible(true);
        } catch (Exception e) {
            // Ignore
        }

        for (Player p : game.getPlayersList()) {
            double bv = 0;
            double initBv = 0;
            double tp = 0;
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
                if (isFriendly) {
                    vp += won ? 1.0 : -1.0;
                } else {
                    vp += won ? -1.0 : 1.0;
                }
            } else if (vr != null && getPlayerScoreMethod != null) {
                try {
                    vp = (Double) getPlayerScoreMethod.invoke(vr, p.getId()) / 100.0;
                } catch (Exception ex) {}
                if (vr.isVictory()) {
                    if (vr.getWinningPlayer() == p.getId() || (vr.getWinningTeam() != Player.TEAM_NONE && vr.getWinningTeam() == p.getTeam())) {
                        vp += 1.0;
                    } else if (!vr.isDraw()) {
                        vp -= 1.0;
                    }
                }
            }

            for (Entity e : game.getEntitiesVector()) {
                if (e == null) continue;
                if (e.getOwnerId() == p.getId()) {
                    double unitInitBv = (e.getInitialBV() > 0) ? e.getInitialBV() : e.calculateBattleValue(true, false);
                    initBv += unitInitBv;
                    if (!e.isDestroyed()) {
                        bv += e.calculateBattleValue();
                    }
                    // TP calculation
                    if (e.getHeat() >= 5)
                        tp += 1; // movement penalty
                    if (e.getHeat() >= 8)
                        tp += 1; // accuracy penalty
                    if (e.getHeat() >= 14)
                        tp += 1; // shutdown check
                    if (e.getHeat() >= 19 && e.getAmmo().size() > 0)
                        tp += 1; // ammo explosion
                }
            }

            // Apply massive VP penalty for fleeing and include out-of-game units in initial BV
            for (Entity e : game.getOutOfGameEntitiesVector()) {
                if (e != null && e.getOwnerId() == p.getId()) {
                    double unitInitBv = (e.getInitialBV() > 0) ? e.getInitialBV() : e.calculateBattleValue(true, false);
                    initBv += unitInitBv;
                    if (e.getRemovalCondition() == megamek.common.interfaces.IEntityRemovalConditions.REMOVE_IN_RETREAT) {
                        vp -= (unitInitBv / 1000.0) * 2.0;
                    }
                }
            }

            if (isFriendly) {
                bv1 += bv;
                initialBv1 += initBv;
                vp1 += vp;
                tp1 += tp;
            } else {
                bv2 += bv;
                initialBv2 += initBv;
                vp2 += vp;
                tp2 += tp;
            }
        }

        rewards.put("bv1", bv1);
        rewards.put("bv2", bv2);
        rewards.put("initial_bv1", initialBv1);
        rewards.put("initial_bv2", initialBv2);
        rewards.put("vp1", vp1 - vp2); // Zero sum
        rewards.put("vp2", vp2 - vp1); // Zero sum
        rewards.put("tp1", tp1);
        rewards.put("tp2", tp2);

        return rewards;
    }

    public float[] extractEntityFeatures(Entity e) {
        Game game = (Game) baseClient.getGame();
        Player localPlayer = baseClient.getLocalPlayer();

        float isFriendly = (localPlayer != null && e.getOwnerId() == localPlayer.getId()) ? 1f : 0f;
        float x = e.getPosition() != null ? e.getPosition().getX() : -1f;
        float y = e.getPosition() != null ? e.getPosition().getY() : -1f;
        float sinFacing = (float) Math.sin(e.getFacing() * Math.PI / 3.0);
        float cosFacing = (float) Math.cos(e.getFacing() * Math.PI / 3.0);
        float heat = e.getHeat();
        float maxHeat = e.getHeatCapacity();
        float armor = e.getTotalArmor();
        float structure = e.getTotalInternal();
        float tmm = megamek.common.compute.Compute.getTargetMovementModifier(game, e.getId()).getValue();

        float speedMode = 0f;
        if (e.moved != megamek.common.units.EntityMovementType.MOVE_NONE) {
            if (e.moved == megamek.common.units.EntityMovementType.MOVE_WALK)
                speedMode = 1f;
            else if (e.moved == megamek.common.units.EntityMovementType.MOVE_RUN)
                speedMode = 2f;
            else if (e.moved == megamek.common.units.EntityMovementType.MOVE_JUMP)
                speedMode = 3f;
        }

        float gunnery = e.getCrew() != null ? e.getCrew().getGunnery() : 4f;
        float piloting = e.getCrew() != null ? e.getCrew().getPiloting() : 5f;

        float walkMP = e.getWalkMP();
        float runMP = e.getRunMP();
        float jumpMP = e.getAnyTypeMaxJumpMP();
        float weight = (float) e.getWeight();
        float isProne = e.isProne() ? 1f : 0f;
        float isDestroyed = e.isDestroyed() ? 1f : 0f;
        float isImmobile = e.isImmobile() ? 1f : 0f;
        float height = (float) e.getHeight();

        float[] features = new float[45];
        features[UNIT_FEAT_IS_FRIENDLY] = isFriendly;
        features[UNIT_FEAT_X] = x;
        features[UNIT_FEAT_Y] = y;
        features[UNIT_FEAT_SIN_FACING] = sinFacing;
        features[UNIT_FEAT_COS_FACING] = cosFacing;
        features[UNIT_FEAT_HEAT] = heat;
        features[UNIT_FEAT_MAX_HEAT] = maxHeat;
        features[UNIT_FEAT_ARMOR] = armor;
        features[UNIT_FEAT_STRUCTURE] = structure;
        features[UNIT_FEAT_TMM] = tmm;
        features[UNIT_FEAT_SPEED_MODE] = speedMode;
        features[UNIT_FEAT_GUNNERY] = gunnery;
        features[UNIT_FEAT_PILOTING] = piloting;
        features[UNIT_FEAT_WALK_MP] = walkMP;
        features[UNIT_FEAT_RUN_MP] = runMP;
        features[UNIT_FEAT_JUMP_MP] = jumpMP;
        features[UNIT_FEAT_WEIGHT] = weight;
        features[UNIT_FEAT_IS_PRONE] = isProne;
        features[UNIT_FEAT_IS_DESTROYED] = isDestroyed;
        features[UNIT_FEAT_IS_IMMOBILE] = isImmobile;
        features[UNIT_FEAT_HEIGHT] = height;

        for (int i = 0; i < 8; i++) {
            if (i < e.locations()) {
                float maxArmor = Math.max(1f, e.getOArmor(i));
                features[UNIT_FEAT_LOCATIONS_ARMOR_OFFSET + i] = e.getArmor(i) / maxArmor;
                
                float maxRearArmor = e.hasRearArmor(i) ? Math.max(1f, e.getOArmor(i, true)) : 1f;
                features[UNIT_FEAT_LOCATIONS_REAR_ARMOR_OFFSET + i] = e.hasRearArmor(i) ? (e.getArmor(i, true) / maxRearArmor) : 0f;
                
                float maxInternal = Math.max(1f, e.getOInternal(i));
                features[UNIT_FEAT_LOCATIONS_INTERNAL_OFFSET + i] = e.getInternal(i) / maxInternal;
            } else {
                features[UNIT_FEAT_LOCATIONS_ARMOR_OFFSET + i] = 0f;
                features[UNIT_FEAT_LOCATIONS_REAR_ARMOR_OFFSET + i] = 0f;
                features[UNIT_FEAT_LOCATIONS_INTERNAL_OFFSET + i] = 0f;
            }
        }

        return features;
    }

    public float[] extractWeaponFeatures(Mounted<?> weapon) {
        WeaponType wt = (WeaponType) weapon.getType();
        float minRange = wt.getMinimumRange();
        float shortRange = wt.getShortRange();
        float mediumRange = wt.getMediumRange();
        float longRange = wt.getLongRange();
        float damage = wt.getDamage();
        float isOperational = weapon.isOperable() ? 1f : 0f;
        float isCluster = (wt.getRackSize() > 1 || wt.hasFlag(WeaponType.F_MISSILE)) ? 1f : 0f;
        float numClusters = wt.getRackSize();

        float salvosRemaining = 99f;
        if (wt.getAmmoType() != null && wt.getAmmoType() != megamek.common.equipment.AmmoType.AmmoTypeEnum.NA) {
            Mounted<?> ammo = weapon.getLinked();
            if (ammo != null) {
                salvosRemaining = ammo.getUsableShotsLeft();
            } else {
                salvosRemaining = 0f;
            }
        }

        float heat = wt.getHeat();

        float[] features = new float[10];
        features[WEAPON_FEAT_MIN_RANGE] = minRange;
        features[WEAPON_FEAT_SHORT_RANGE] = shortRange;
        features[WEAPON_FEAT_MEDIUM_RANGE] = mediumRange;
        features[WEAPON_FEAT_LONG_RANGE] = longRange;
        features[WEAPON_FEAT_DAMAGE] = damage;
        features[WEAPON_FEAT_IS_OPERATIONAL] = isOperational;
        features[WEAPON_FEAT_IS_CLUSTER] = isCluster;
        features[WEAPON_FEAT_NUM_CLUSTERS] = numClusters;
        features[WEAPON_FEAT_SALVOS_REMAINING] = salvosRemaining;
        features[WEAPON_FEAT_HEAT] = heat;
        return features;
    }

    public int getGlobalWeaponId(Entity shooter, Mounted<?> weapon) {
        Game game = baseClient.getGame();
        int globalId = 0;
        for (Entity e : game.getEntitiesVector()) {
            if (e == null) continue;
            for (Mounted<?> m : e.getEquipment()) {
                if (m.getType() instanceof WeaponType) {
                    if (e.equals(shooter) && m.equals(weapon)) {
                        return globalId;
                    }
                    globalId++;
                }
            }
        }
        return -1;
    }

    public Mounted<?> getWeaponByGlobalId(int globalId) {
        Game game = baseClient.getGame();
        int currentId = 0;
        for (Entity e : game.getEntitiesVector()) {
            if (e == null) continue;
            for (Mounted<?> m : e.getEquipment()) {
                if (m.getType() instanceof WeaponType) {
                    if (currentId == globalId) {
                        return m;
                    }
                    currentId++;
                }
            }
        }
        return null;
    }

    public Map<String, Object> serializeGameState(List<megamek.common.actions.WeaponAttackAction> declaredAttacks) {
        Game game = (Game) baseClient.getGame();
        Player localPlayer = baseClient.getLocalPlayer();

        Map<String, Object> state = new HashMap<>();

        state.put("phase_main", game.getPhase().name());
        state.put("turn_number", game.getTurnIndex());
        state.put("round_number", game.getRoundCount());

        int myActivations = 0;
        int enemyActivations = 0;
        if (localPlayer != null) {
            state.put("current_player_id", localPlayer.getId());
            for (Entity e : game.getEntitiesVector()) {
                if (e == null) continue;
                if (!e.isDone() && !e.isDestroyed()) {
                    if (e.getOwnerId() == localPlayer.getId()) {
                        myActivations++;
                    } else {
                        enemyActivations++;
                    }
                }
            }
        }
        state.put("my_activations_left", myActivations);
        state.put("enemy_activations_left", enemyActivations);

        List<float[]> entityArray = new ArrayList<>();
        List<Integer> entityIds = new ArrayList<>();
        List<float[]> weaponArray = new ArrayList<>();
        List<int[]> equipsEdges = new ArrayList<>();
        List<int[]> losTargetEdges = new ArrayList<>();
        List<int[]> losThreatEdges = new ArrayList<>();
        List<int[]> partialCoverEdges = new ArrayList<>();
        List<int[]> movementThreatEdges = new ArrayList<>();
        List<int[]> moveTypeTMM0Edges = new ArrayList<>();
        List<int[]> moveTypeTMM1Edges = new ArrayList<>();
        List<int[]> moveTypeTMM2Edges = new ArrayList<>();
        List<int[]> moveTypeTMM3Edges = new ArrayList<>();
        List<int[]> moveTypeTMM4Edges = new ArrayList<>();
        List<int[]> declaredAttackEdges = new ArrayList<>();

        int weaponNodeId = 0;
        int boardWidth = game.getBoard().getWidth();
        boolean isMovementPhase = game.getPhase() != null && game.getPhase().isMovement();
        String boardOccSig = isMovementPhase ? computeBoardOccupancySignature(game) : "";

        // Pass 1: Compute reachable hexes for all entities (cached & restricted to active movement)
        java.util.Map<Integer, java.util.Map<Integer, Integer>> entityReachableHexes = new java.util.HashMap<>();
        java.util.Set<Integer> friendlyGlobalReachableHexes = new java.util.HashSet<>();
        java.util.Set<Integer> enemyOccupiedHexes = new java.util.HashSet<>();

        for (int i = 0; i < game.getEntitiesVector().size(); i++) {
            Entity e1 = game.getEntitiesVector().get(i);
            if (e1 == null)
                continue;
            boolean isFriendly = (localPlayer != null && e1.getOwnerId() == localPlayer.getId());
            java.util.Map<Integer, Integer> reachableHexes = new java.util.HashMap<>();

            // A unit can always "reach" its own hex
            if (e1.getPosition() != null) {
                int startHexIdx = e1.getPosition().getY() * boardWidth + e1.getPosition().getX();
                int currentTmm = megamek.common.compute.Compute.getTargetMovementModifier(game, e1.getId()).getValue();
                reachableHexes.put(startHexIdx, Math.max(0, currentTmm));
                if (!isFriendly) {
                    enemyOccupiedHexes.add(startHexIdx);
                }

                // Only run/query ShortestPathFinder during the Movement phase for units that have not yet moved
                if (isMovementPhase && !e1.isDone() && !e1.isDestroyed() && !e1.isImmobile()) {
                    try {
                        boolean airborneNonAerospace = e1.isAirborneVTOLorWIGE();
                        List<MovePath> legalPaths = getOrComputeLegalMovePaths(game, e1, boardOccSig);
                        for (MovePath p : legalPaths) {
                            if (p.getFinalCoords() != null) {
                                int hexIdx = p.getFinalCoords().getY() * boardWidth + p.getFinalCoords().getX();
                                int tmm = megamek.common.compute.Compute
                                        .getTargetMovementModifier(p.getHexesMoved(),
                                                p.isJumping(), airborneNonAerospace, game)
                                        .getValue();
                                if (!reachableHexes.containsKey(hexIdx) || tmm > reachableHexes.get(hexIdx)) {
                                    reachableHexes.put(hexIdx, tmm);
                                }
                            }
                        }
                    } catch (Exception ex) {
                        // Ignore if pathfinding fails for some entities
                    }
                }
            }

            entityReachableHexes.put(i, reachableHexes);
            if (isFriendly) {
                friendlyGlobalReachableHexes.addAll(reachableHexes.keySet());
            }
        }

        // Pass 2: Extract features and build edges
        List<java.util.Map<String, Object>> entitiesMeta = new java.util.ArrayList<>();
        for (int i = 0; i < game.getEntitiesVector().size(); i++) {
            Entity e1 = game.getEntitiesVector().get(i);
            if (e1 == null) continue;
            entityIds.add(e1.getId());
            entityArray.add(extractEntityFeatures(e1));

            java.util.Map<String, Object> stateMeta = new java.util.HashMap<>();
            stateMeta.put("id", e1.getId());
            stateMeta.put("name", e1.getDisplayName());
            stateMeta.put("owner", e1.getOwner() != null ? e1.getOwner().getName() : "Unknown");
            List<java.util.Map<String, Object>> locs = new java.util.ArrayList<>();
            for (int loc = 0; loc < e1.locations(); loc++) {
                java.util.Map<String, Object> locData = new java.util.HashMap<>();
                locData.put("name", e1.getLocationName(loc));
                locData.put("armor", e1.getArmor(loc));
                locData.put("o_armor", e1.getOArmor(loc));
                locData.put("internal", e1.getInternal(loc));
                locData.put("o_internal", e1.getOInternal(loc));
                if (e1.hasRearArmor(loc)) {
                    locData.put("rear_armor", e1.getArmor(loc, true));
                    locData.put("o_rear_armor", e1.getOArmor(loc, true));
                }
                locs.add(locData);
            }
            stateMeta.put("locations", locs);
            
            List<String> weapons = new java.util.ArrayList<>();
            for (Mounted<?> m : e1.getEquipment()) {
                if (m.getType() instanceof WeaponType) {
                    WeaponType wt = (WeaponType) m.getType();
                    String wName = wt.getName();
                    if (m instanceof megamek.common.equipment.WeaponMounted) {
                        megamek.common.equipment.WeaponMounted wm = (megamek.common.equipment.WeaponMounted) m;
                        if (wm.getLinkedAmmo() != null) {
                            wName += " (" + wm.getLinkedAmmo().getUsableShotsLeft() + ")";
                        }
                    }
                    weapons.add(wName);
                }
            }
            stateMeta.put("weapons", weapons);
            entitiesMeta.add(stateMeta);

            for (Mounted<?> m : e1.getEquipment()) {
                if (m.getType() instanceof WeaponType) {
                    weaponArray.add(extractWeaponFeatures(m));
                    equipsEdges.add(new int[] { weaponNodeId, i });
                    weaponNodeId++;
                }
            }

            // LOS Target Edges
            for (int j = 0; j < game.getEntitiesVector().size(); j++) {
                if (i == j)
                    continue;
                Entity e2 = game.getEntitiesVector().get(j);
            if (e2 == null || !e1.isEnemyOf(e2)) continue;
                if (e1.getPosition() == null || e2.getPosition() == null) continue;
                megamek.common.LosEffects los = megamek.common.LosEffects.calculateLOS(game, e1, e2);
                if (los.canSee()) {
                    losTargetEdges.add(new int[] { i, j });
                }
            }

            boolean isFriendly = (localPlayer != null && e1.getOwnerId() == localPlayer.getId());

            // LOS Threat and Partial Cover Edges (Restricted to reachable hexes and enemy units)
            if (!isFriendly && e1.getPosition() != null) {
                for (int hexIdx : friendlyGlobalReachableHexes) {
                    if (enemyOccupiedHexes.contains(hexIdx)) {
                        continue;
                    }
                    int hexX = hexIdx % boardWidth;
                    int hexY = hexIdx / boardWidth;
                    megamek.common.board.Coords targetCoords = new megamek.common.board.Coords(hexX, hexY);
                    megamek.common.HexTarget target = new megamek.common.HexTarget(targetCoords, game.getBoard(),
                            megamek.common.units.Targetable.TYPE_HEX_CLEAR) {
                        @Override
                        public int getHeight() {
                            return 2; // Assume standard Mek height for evaluating hex visibility
                        }
                    };
                    megamek.common.LosEffects los = megamek.common.LosEffects.calculateLOS(game, e1, target);
                    if (los.canSee()) {
                        losThreatEdges.add(new int[] { i, hexIdx });
                        if (los.getTargetCover() > megamek.common.LosEffects.COVER_NONE) {
                            partialCoverEdges.add(new int[] { i, hexIdx });
                        }
                    }
                }
            }

            // Movement Threat and TMM Edges
            for (java.util.Map.Entry<Integer, Integer> entry : entityReachableHexes.get(i).entrySet()) {
                int hexIdx = entry.getKey();
                int tmm = entry.getValue();

                if (isFriendly) {
                    int[] edge = new int[] { i, hexIdx };
                    if (tmm <= 0)
                        moveTypeTMM0Edges.add(edge);
                    else if (tmm == 1)
                        moveTypeTMM1Edges.add(edge);
                    else if (tmm == 2)
                        moveTypeTMM2Edges.add(edge);
                    else if (tmm == 3)
                        moveTypeTMM3Edges.add(edge);
                    else
                        moveTypeTMM4Edges.add(edge);
                } else {
                    movementThreatEdges.add(new int[] { i, hexIdx });
                }
            }
        }

        // Parse declared attacks into edges
        if (declaredAttacks != null) {
            for (megamek.common.actions.WeaponAttackAction atk : declaredAttacks) {
                Entity shooter = game.getEntity(atk.getEntityId());
                Entity target = game.getEntity(atk.getTargetId());
                if (shooter != null && target != null) {
                    Mounted<?> weapon = shooter.getEquipment(atk.getWeaponId());
                    if (weapon != null) {
                        int globalWeaponId = getGlobalWeaponId(shooter, weapon);
                        int targetEntityIndex = game.getEntitiesVector().indexOf(target);
                        if (globalWeaponId != -1 && targetEntityIndex != -1) {
                            declaredAttackEdges.add(new int[] { globalWeaponId, targetEntityIndex });
                        }
                    }
                }
            }
        }

        state.put("entities", entityArray);
        state.put("entities_meta", entitiesMeta);
        state.put("entity_id_map", entityIds);
        state.put("weapons", weaponArray);
        state.put("equips_edges", equipsEdges);
        state.put("los_target_edges", losTargetEdges);
        state.put("los_threat_edges", losThreatEdges);
        state.put("partial_cover_edges", partialCoverEdges);
        state.put("movement_threat_edges", movementThreatEdges);
        state.put("move_type_tmm_0_edges", moveTypeTMM0Edges);
        state.put("move_type_tmm_1_edges", moveTypeTMM1Edges);
        state.put("move_type_tmm_2_edges", moveTypeTMM2Edges);
        state.put("move_type_tmm_3_edges", moveTypeTMM3Edges);
        state.put("move_type_tmm_4_edges", moveTypeTMM4Edges);
        state.put("declared_attack_edges", declaredAttackEdges);

        return state;
    }

    private String computeBoardOccupancySignature(Game game) {
        StringBuilder sb = new StringBuilder();
        sb.append(game.getRoundCount()).append('|');
        for (Entity e : game.getEntitiesVector()) {
            if (e != null && !e.isDestroyed() && e.getPosition() != null) {
                sb.append(e.getId()).append(':')
                  .append(e.getPosition().getX()).append(',')
                  .append(e.getPosition().getY()).append(',')
                  .append(e.getElevation()).append(';');
            }
        }
        return sb.toString();
    }

    private synchronized List<MovePath> getOrComputeLegalMovePaths(Game game, Entity mover, String boardOccupancySig) {
        int currentRound = game.getRoundCount();
        if (currentRound != lastCachedRound) {
            entityPathCache.clear();
            lastCachedRound = currentRound;
        }
        if (mover.getPosition() == null || mover.isDestroyed() || mover.isImmobile()) {
            return java.util.Collections.emptyList();
        }
        String stateSig = currentRound + "|" + mover.getId() + "|"
                + mover.getPosition().getX() + "," + mover.getPosition().getY() + "|"
                + mover.getFacing() + "|" + mover.getWalkMP() + "," + mover.getRunMP() + ","
                + mover.getAnyTypeMaxJumpMP() + "|" + mover.isProne() + "|" + boardOccupancySig;

        CachedEntityPaths cached = entityPathCache.get(mover.getId());
        if (cached != null && cached.stateSignature.equals(stateSig)) {
            return cached.paths;
        }

        List<MovePath> legalPaths = new ArrayList<>();
        int groundMove = Math.max(mover.getWalkMP(), mover.getRunMP());
        if (groundMove > 0) {
            megamek.common.pathfinder.ShortestPathFinder spfGround = megamek.common.pathfinder.ShortestPathFinder
                    .newInstanceOfOneToAll(groundMove, megamek.common.enums.MoveStepType.FORWARDS, game);
            spfGround.run(new megamek.common.moves.MovePath(game, mover, null));
            for (MovePath p : spfGround.getAllComputedPathsUncategorized()) {
                if (isPathValidAndOnBoard(game, mover, p)) {
                    legalPaths.add(p);
                }
            }
        }

        int jumpMove = mover.getAnyTypeMaxJumpMP();
        if (jumpMove > 0) {
            megamek.common.pathfinder.ShortestPathFinder spfJump = megamek.common.pathfinder.ShortestPathFinder
                    .newInstanceOfOneToAll(jumpMove, megamek.common.enums.MoveStepType.FORWARDS, game);
            spfJump.run(new megamek.common.moves.MovePath(game, mover, null)
                    .addStep(megamek.common.enums.MoveStepType.START_JUMP));
            for (MovePath p : spfJump.getAllComputedPathsUncategorized()) {
                if (isPathValidAndOnBoard(game, mover, p)) {
                    legalPaths.add(p);
                }
            }
        }

        entityPathCache.put(mover.getId(), new CachedEntityPaths(stateSig, legalPaths));
        return legalPaths;
    }

    private boolean isPathValidAndOnBoard(Game game, Entity mover, MovePath p) {
        if (!p.isMoveLegal() || megamek.common.compute.Compute.stackingViolation(game, mover.getId(),
                p.getFinalCoords(), mover.climbMode()) != null) {
            return false;
        }
        if (p.getFinalCoords() != null && game.getBoard().getHex(p.getFinalCoords()) == null) {
            return false;
        }
        for (megamek.common.moves.MoveStep step : p.getStepVector()) {
            if (game.getBoard().getHex(step.getPosition()) == null) {
                return false;
            }
        }
        return true;
    }

    public List<Integer> extractSelectableIndices(List<Entity> entities) {
        List<Integer> indices = new ArrayList<>();
        Game game = (Game) baseClient.getGame();
        if (game == null || entities == null) {
            return indices;
        }
        for (Entity e : entities) {
            if (e != null) {
                int idx = game.getEntitiesVector().indexOf(e);
                if (idx >= 0 && !indices.contains(idx)) {
                    indices.add(idx);
                }
            }
        }
        return indices;
    }

    public List<MovePath> buildMovementMask(List<Entity> movers, List<RLActionMask.RLPathMask> serializedMaskOut) {
        Game game = (Game) baseClient.getGame();
        List<MovePath> calculatedPaths = new ArrayList<>();
        serializedMaskOut.clear();
        if (game == null) {
            return calculatedPaths;
        }

        String boardOccSig = computeBoardOccupancySignature(game);
        int pathIndexCounter = 0;

        for (Entity mover : movers) {
            if (mover == null) continue;
            int sourceEntityIndex = game.getEntitiesVector().indexOf(mover);
            List<MovePath> legalPaths = getOrComputeLegalMovePaths(game, mover, boardOccSig);
            for (MovePath p : legalPaths) {
                calculatedPaths.add(p);
                RLActionMask.RLPathMask pm = new RLActionMask.RLPathMask();
                pm.source_entity_index = sourceEntityIndex;
                pm.path_index = pathIndexCounter++;
                if (p.getFinalCoords() != null && game.getBoard() != null) {
                    pm.dest_index = p.getFinalCoords().getY() * game.getBoard().getWidth() + p.getFinalCoords().getX();
                }
                pm.dest_facing = p.getFinalFacing();
                pm.mp_used = p.getMpUsed();
                pm.is_jump = p.isJumping();
                pm.is_walk = (!pm.is_jump && pm.mp_used <= mover.getWalkMP());
                pm.is_run = (!pm.is_jump && pm.mp_used > mover.getWalkMP());
                pm.has_masc = p.hasActiveMASC();
                pm.has_supercharger = p.hasActiveSupercharger();
                serializedMaskOut.add(pm);
            }
        }
        return calculatedPaths;
    }
    
    public void sendBehavioralCloningTrajectory(List<Entity> selectableEntities, Entity mover, MovePath princessChosenPath) {
        if (!isConnected())
            return;
        ensureTopologySent();

        try {
            List<RLActionMask.RLPathMask> serializedMask = new ArrayList<>();
            List<MovePath> calculatedPaths = buildMovementMask(selectableEntities, serializedMask);

            // Find target action index
            int chosenIndex = -1;
            boolean chosenIsJump = princessChosenPath.isJumping();
            int chosenFacing = princessChosenPath.getFinalFacing() != -1 ? princessChosenPath.getFinalFacing()
                    : mover.getFacing();

            for (int i = 0; i < calculatedPaths.size(); i++) {
                MovePath mp = calculatedPaths.get(i);
                if (mp.getFinalCoords() != null && princessChosenPath.getFinalCoords() != null &&
                        mp.getFinalCoords().equals(princessChosenPath.getFinalCoords()) &&
                        mp.isJumping() == chosenIsJump &&
                        (mp.getFinalFacing() == chosenFacing
                                || mp.getFinalFacing() == -1 && chosenFacing == mover.getFacing())) {
                    chosenIndex = i;
                    break;
                }
            }

            if (chosenIndex == -1) {
                // If somehow the engine allowed a move that mathematically our
                // ShortestPathFinder didn't flag,
                // we can't reliably use it for supervised training since the target pointer
                // doesn't exist in the input sequence.
                return;
            }

            // Translate the absolute calculated path index into the continuous subset index
            int subsetChoiceIndex = -1;
            for (int k = 0; k < serializedMask.size(); k++) {
                int absIdx = serializedMask.get(k).path_index;
                if (absIdx == chosenIndex) {
                    subsetChoiceIndex = k;
                    break;
                }
            }

            // If the maneuver was filtered out (e.g. stacking limit hit), discard this
            // payload
            if (subsetChoiceIndex == -1) {
                return;
            }

            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = extractSelectableIndices(selectableEntities);
            maskData.valid_paths = serializedMask;

            Map<String, Object> payload = new HashMap<>();
            payload.put("context", "MOVEMENT_BC");
            payload.put("state", serializeGameState(null));
            payload.put("mask", maskData);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());

            Map<String, Object> targetAction = new HashMap<>();
            targetAction.put("selected_path_index", subsetChoiceIndex);
            payload.put("target_action", targetAction);

            sendPayload(payload);
            System.err.println("RLDataPipeline: BC Trajectory Sent (Action " + chosenIndex + " / "
                    + calculatedPaths.size() + " options)");

        } catch (Exception e) {
            logger.error("RLDataPipeline: Failed to send BC trajectory", e);
        }
    }

    public List<RLActionMask.RLTwistMask> buildFiringMask(List<Entity> shooters) {
        List<RLActionMask.RLTwistMask> validTwists = new ArrayList<>();
        megamek.common.game.Game game = baseClient.getGame();

        for (Entity shooter : shooters) {
            if (shooter == null) continue;
            int sourceEntityIndex = game.getEntitiesVector().indexOf(shooter);
            int originalFacing = shooter.getSecondaryFacing();
            List<Integer> facingChanges = new ArrayList<>(
                    megamek.client.bot.princess.FireControl.getValidFacingChanges(shooter));
            if (!facingChanges.contains(0)) {
                facingChanges.add(0); // "no facing change"
            }

            for (int twist : facingChanges) {
                // Apply the twist temporarily
                int newFacing = megamek.client.bot.princess.FireControl.correctFacing(originalFacing + twist);
                shooter.setSecondaryFacing(newFacing, false);

                List<RLActionMask.RLTargetMask> targetsMask = new ArrayList<>();
                for (Entity target : game.getEntitiesVector()) {
                    if (target == null) continue;
                    if (!target.isTargetable() || target.isDestroyed() || !target.isEnemyOf(shooter)) {
                        continue;
                    }

                    if (shooter.getPosition() == null || target.getPosition() == null) {
                        continue;
                    }
                    boolean inFrontArc = megamek.common.compute.ComputeArc.isInArc(shooter.getPosition(),
                            shooter.getSecondaryFacing(), target, shooter.getForwardArc());
                    int secondaryPenalty = 2;
                    if (inFrontArc || shooter instanceof megamek.common.battleArmor.BattleArmor) {
                        secondaryPenalty = 1;
                    }
                    if (shooter.hasAbility(megamek.common.options.OptionsConstants.GUNNERY_MULTI_TASKER)) {
                        secondaryPenalty--;
                    }

                    List<RLActionMask.RLWeaponMask> validWeapons = new ArrayList<>();
                    for (megamek.common.equipment.WeaponMounted wm : shooter.getWeaponList()) {
                        if (!wm.canFire() || (wm.getLinkedAmmo() != null && wm.getLinkedAmmo().getUsableShotsLeft() == 0)) {
                            continue;
                        }

                        // Leverage the game's actual attack resolution engine
                        megamek.common.ToHitData toHit = megamek.common.actions.WeaponAttackAction.toHit(
                                game, shooter.getId(), target, shooter.getEquipmentNum(wm), false);

                        if (toHit.getValue() != megamek.common.rolls.TargetRoll.IMPOSSIBLE
                                && toHit.getValue() != megamek.common.rolls.TargetRoll.AUTOMATIC_FAIL) {

                            RLActionMask.RLWeaponMask wData = new RLActionMask.RLWeaponMask();
                            wData.weapon_id = getGlobalWeaponId(shooter, wm);
                            wData.weapon_name = wm.getName();
                            wData.to_hit = toHit.getValue();
                            wData.secondary_to_hit = wData.to_hit + secondaryPenalty;
                            validWeapons.add(wData);
                        }
                    }

                    if (!validWeapons.isEmpty()) {
                        RLActionMask.RLTargetMask tm = new RLActionMask.RLTargetMask();
                        int targetIndex = game.getEntitiesVector().indexOf(target);
                        tm.source_entity_index = sourceEntityIndex;
                        tm.target_entity_index = targetIndex;
                        tm.valid_weapons = validWeapons;
                        targetsMask.add(tm);
                    }
                }

                if (!targetsMask.isEmpty() || twist == 0) {
                    RLActionMask.RLTwistMask twistMask = new RLActionMask.RLTwistMask();
                    twistMask.source_entity_index = sourceEntityIndex;
                    twistMask.twist = twist;
                    twistMask.valid_targets = targetsMask;
                    validTwists.add(twistMask);
                }

                // Revert the twist
                shooter.setSecondaryFacing(originalFacing, false);
            }
        }

        return validTwists;
    }

    public void sendWeaponBehavioralCloningTrajectory(List<Entity> selectableEntities, Entity shooter,
            java.util.Vector<megamek.common.actions.EntityAction> attacks, int chosenTwist) {
        if (!isConnected())
            return;

        ensureTopologySent();

        try {
            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = extractSelectableIndices(selectableEntities);
            maskData.valid_twists = buildFiringMask(selectableEntities);

            RLActionMask.RLTargetAction targetAction = new RLActionMask.RLTargetAction();
            targetAction.selected_entity_index = baseClient.getGame().getEntitiesVector().indexOf(shooter);
            targetAction.torso_twist = (attacks == null || attacks.isEmpty()) ? 0 : chosenTwist;
            targetAction.attacks = new ArrayList<>();

            for (megamek.common.actions.EntityAction ea : attacks) {
                if (ea instanceof megamek.common.actions.WeaponAttackAction) {
                    megamek.common.actions.WeaponAttackAction waa = (megamek.common.actions.WeaponAttackAction) ea;
                    Entity target = baseClient.getGame().getEntity(waa.getTargetId());

                    if (target != null) {
                        megamek.common.equipment.Mounted weapon = shooter.getEquipment(waa.getWeaponId());
                        if (weapon != null) {
                            RLActionMask.RLAttack att = new RLActionMask.RLAttack();
                            att.target_entity_index = baseClient.getGame().getEntitiesVector().indexOf(target);
                            att.weapon_id = getGlobalWeaponId(shooter, weapon);
                            targetAction.attacks.add(att);
                        }
                    }
                }
            }

            maskData.target_action = targetAction;

            Map<String, Object> payload = new HashMap<>();
            payload.put("context", "WEAPON_BC");
            payload.put("state", serializeGameState(null));
            payload.put("mask", maskData);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());
            payload.put("target_action", targetAction);

            sendPayload(payload);

        } catch (Exception e) {
            logger.error("RLDataPipeline: Failed to send Weapon BC trajectory", e);
        }
    }

    public List<RLActionMask.RLTargetMask> buildPhysicalMask(List<Entity> shooters) {
        List<RLActionMask.RLTargetMask> targetsMask = new ArrayList<>();
        megamek.common.game.Game game = baseClient.getGame();

        for (Entity shooter : shooters) {
            if (shooter == null) continue;
            int sourceEntityIndex = game.getEntitiesVector().indexOf(shooter);

            for (Entity target : game.getEntitiesVector()) {
                if (target == null) continue;
            if (!target.isTargetable() || target.isDestroyed() || !target.isEnemyOf(shooter))
                continue;

            List<RLActionMask.RLPhysicalMask> validAttacks = new ArrayList<>();

            // Try PUNCH
            for (int i = 0; i < 2; i++) {
                int arm = (i == 0) ? megamek.common.actions.PunchAttackAction.LEFT
                        : megamek.common.actions.PunchAttackAction.RIGHT;
                int poType = (i == 0) ? megamek.client.bot.PhysicalOption.PUNCH_LEFT
                        : megamek.client.bot.PhysicalOption.PUNCH_RIGHT;

                megamek.common.ToHitData th = megamek.common.actions.PunchAttackAction.toHit(
                        game, shooter.getId(), target, arm, false);
                if (th.getValue() != megamek.common.rolls.TargetRoll.IMPOSSIBLE
                        && th.getValue() != megamek.common.rolls.TargetRoll.AUTOMATIC_FAIL) {
                    RLActionMask.RLPhysicalMask att = new RLActionMask.RLPhysicalMask();
                    att.action_type = poType;
                    att.name = (i == 0) ? "PUNCH_LEFT" : "PUNCH_RIGHT";
                    att.to_hit = th.getValue();
                    validAttacks.add(att);
                }
            }

            // Try KICK
            for (int i = 0; i < 2; i++) {
                int leg = (i == 0) ? megamek.common.actions.KickAttackAction.LEFT
                        : megamek.common.actions.KickAttackAction.RIGHT;
                int poType = (i == 0) ? megamek.client.bot.PhysicalOption.KICK_LEFT
                        : megamek.client.bot.PhysicalOption.KICK_RIGHT;

                megamek.common.ToHitData th = megamek.common.actions.KickAttackAction.toHit(
                        game, shooter.getId(), target, leg);
                if (th.getValue() != megamek.common.rolls.TargetRoll.IMPOSSIBLE
                        && th.getValue() != megamek.common.rolls.TargetRoll.AUTOMATIC_FAIL) {
                    RLActionMask.RLPhysicalMask att = new RLActionMask.RLPhysicalMask();
                    att.action_type = poType;
                    att.name = (i == 0) ? "KICK_LEFT" : "KICK_RIGHT";
                    att.to_hit = th.getValue();
                    validAttacks.add(att);
                }
            }

            // Try PUSH
            megamek.common.ToHitData pushTh = megamek.common.actions.PushAttackAction.toHit(game, shooter.getId(),
                    target);
            if (pushTh.getValue() != megamek.common.rolls.TargetRoll.IMPOSSIBLE
                    && pushTh.getValue() != megamek.common.rolls.TargetRoll.AUTOMATIC_FAIL) {
                RLActionMask.RLPhysicalMask att = new RLActionMask.RLPhysicalMask();
                att.action_type = megamek.client.bot.PhysicalOption.PUSH_ATTACK;
                att.name = "PUSH";
                att.to_hit = pushTh.getValue();
                validAttacks.add(att);
            }

            if (!validAttacks.isEmpty()) {
                RLActionMask.RLTargetMask tm = new RLActionMask.RLTargetMask();
                tm.source_entity_index = sourceEntityIndex;
                tm.target_entity_index = game.getEntitiesVector().indexOf(target);
                tm.target_entity_id = target.getId();
                tm.valid_attacks = validAttacks;
                targetsMask.add(tm);
            }
        }
    }

        return targetsMask;
    }

    public void sendPhysicalBehavioralCloningTrajectory(List<Entity> selectableEntities, Entity shooter,
            java.util.Vector<megamek.common.actions.EntityAction> attacks) {
        if (!isConnected())
            return;

        ensureTopologySent();

        try {
            RLActionMask maskData = new RLActionMask();
            maskData.selectable_entities = extractSelectableIndices(selectableEntities);
            maskData.valid_targets = buildPhysicalMask(selectableEntities);

            RLActionMask.RLTargetAction targetAction = new RLActionMask.RLTargetAction();
            targetAction.selected_entity_index = baseClient.getGame().getEntitiesVector().indexOf(shooter);
            targetAction.attacks = new ArrayList<>();

            for (megamek.common.actions.EntityAction ea : attacks) {
                if (ea instanceof megamek.common.actions.PhysicalAttackAction
                        || ea instanceof megamek.common.actions.PushAttackAction) {
                    megamek.common.actions.AbstractAttackAction paa = (megamek.common.actions.AbstractAttackAction) ea;
                    Entity target = baseClient.getGame().getEntity(paa.getTargetId());

                    if (target != null) {
                        RLActionMask.RLAttack att = new RLActionMask.RLAttack();
                        att.target_entity_index = baseClient.getGame().getEntitiesVector().indexOf(target);
                        // Map physical actions back to the constants used in the mask
                        if (paa instanceof megamek.common.actions.PunchAttackAction) {
                            att.physical_action_type = (((megamek.common.actions.PunchAttackAction) paa)
                                    .getArm() == megamek.common.actions.PunchAttackAction.LEFT)
                                            ? megamek.client.bot.PhysicalOption.PUNCH_LEFT
                                            : megamek.client.bot.PhysicalOption.PUNCH_RIGHT;
                        } else if (paa instanceof megamek.common.actions.KickAttackAction) {
                            att.physical_action_type = (((megamek.common.actions.KickAttackAction) paa)
                                    .getLeg() == megamek.common.actions.KickAttackAction.LEFT)
                                            ? megamek.client.bot.PhysicalOption.KICK_LEFT
                                            : megamek.client.bot.PhysicalOption.KICK_RIGHT;
                        } else if (paa instanceof megamek.common.actions.PushAttackAction) {
                            att.physical_action_type = megamek.client.bot.PhysicalOption.PUSH_ATTACK;
                        } else if (paa instanceof megamek.common.actions.ClubAttackAction) {
                            att.physical_action_type = megamek.client.bot.PhysicalOption.USE_CLUB;
                        }

                        if (att.physical_action_type != null) {
                            targetAction.attacks.add(att);
                        }
                    }
                }
            }

            maskData.target_action = targetAction;

            Map<String, Object> payload = new HashMap<>();
            payload.put("context", "PHYSICAL_BC");
            payload.put("state", serializeGameState(null));
            payload.put("mask", maskData);
            payload.put("rewards", calculateRewards());
            payload.put("reports", drainReports());
            payload.put("target_action", targetAction);

            sendPayload(payload);

        } catch (Exception e) {
            logger.error("RLDataPipeline: Failed to send Physical BC trajectory", e);
        }
    }
}
