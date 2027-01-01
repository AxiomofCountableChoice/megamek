/*
 * Copyright (c) 2026 - The MegaMek RL Integration Team. All Rights Reserved.
 *
 * This file is part of MegaMek.
 */
package megamek.client.bot.rl;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.Vector;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;

import megamek.common.CriticalSlot;
import megamek.common.Hex;
import megamek.common.LosEffects;
import megamek.common.Player;
import megamek.common.Report;
import megamek.common.TechConstants;
import megamek.common.ToHitData;
import megamek.common.actions.EntityAction;
import megamek.common.actions.KickAttackAction;
import megamek.common.actions.PunchAttackAction;
import megamek.common.actions.PushAttackAction;
import megamek.common.actions.TorsoTwistAction;
import megamek.common.actions.WeaponAttackAction;
import megamek.common.board.Board;
import megamek.common.board.Coords;
import megamek.common.compute.Compute;
import megamek.common.compute.ComputeArc;
import megamek.common.enums.GamePhase;
import megamek.common.enums.MoveStepType;
import megamek.common.equipment.AmmoMounted;
import megamek.common.equipment.AmmoType;
import megamek.common.equipment.EquipmentType;
import megamek.common.equipment.Mounted;
import megamek.common.equipment.WeaponMounted;
import megamek.common.equipment.WeaponType;
import megamek.common.game.Game;
import megamek.common.loaders.MekFileParser;
import megamek.common.moves.MovePath;
import megamek.common.net.packets.Packet;
import megamek.common.options.OptionsConstants;
import megamek.common.pathfinder.ShortestPathFinder;
import megamek.common.rolls.TargetRoll;
import megamek.common.units.BipedMek;
import megamek.common.units.EjectedCrew;
import megamek.common.units.Entity;
import megamek.common.units.EntityMovementMode;
import megamek.common.units.EntityMovementType;
import megamek.common.units.Infantry;
import megamek.common.units.Mek;
import megamek.common.units.Tank;
import megamek.common.units.Terrains;
import megamek.common.weapons.attacks.InfantryAttack;
import megamek.common.weapons.infantry.InfantryWeapon;
import megamek.server.Server;
import megamek.server.totalWarfare.TWGameManager;

/**
 * Lightweight headless JSON-Lines CLI wrapping MegaMek's live rule classes for
 * Layer 2 differential oracle testing of {@code rust-sim}.
 *
 * <p>Reads one JSON command per line on stdin and emits one JSON response per line on stdout.
 * All accidental {@code System.out} logs from MegaMek internals are redirected to {@code System.err}
 * so the JSON-Lines wire protocol stays 100% clean.
 */
public class RLParityOracle {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final Set<Integer> SUPPORTED_V1_TERRAINS = new HashSet<>(Arrays.asList(
            Terrains.WOODS,
            Terrains.FOLIAGE_ELEV,
            Terrains.WATER,
            Terrains.ROUGH,
            Terrains.PAVEMENT,
            Terrains.ROAD,
            Terrains.FLUFF,
            Terrains.BLDG_FLUFF,
            Terrains.ROAD_FLUFF,
            Terrains.GROUND_FLUFF,
            Terrains.WATER_FLUFF,
            Terrains.ARMS,
            Terrains.LEGS,
            Terrains.INCLINE_TOP,
            Terrains.INCLINE_BOTTOM,
            Terrains.INCLINE_HIGH_TOP,
            Terrains.INCLINE_HIGH_BOTTOM,
            Terrains.DEPLOYMENT_ZONE,
            Terrains.METAL_CONTENT
    ));

    private final Map<String, Board> boardCache = new HashMap<>();
    private HeadlessTWGameManager atomicGm = null;
    private Server dummyServer = null;

    private HeadlessTWGameManager ensureAtomicGameManager() throws IOException {
        if (atomicGm == null) {
            int port;
            try (ServerSocket ss = new ServerSocket(0)) {
                port = ss.getLocalPort();
            }
            atomicGm = new HeadlessTWGameManager();
            dummyServer = new Server(null, port, atomicGm, false, "", null, true);
            Game ag = atomicGm.getGame();
            if (ag != null) {
                ag.getOptions().getOption(OptionsConstants.RULES_SYSTEM).setValue(OptionsConstants.RULES_TW);
                ag.initializeRulesManager(OptionsConstants.RULES_TW);
            }
        }
        return atomicGm;
    }

    private void shutdown() {
        if (dummyServer != null) {
            try {
                dummyServer.die();
            } catch (Throwable ignored) {}
            dummyServer = null;
            atomicGm = null;
        }
    }

    /**
     * In-memory {@link TWGameManager} that suppresses all network packet broadcasts and autosaves,
     * allowing pure synchronous atomic phase resolution inside {@link RLParityOracle}.
     */
    private static final class HeadlessTWGameManager extends TWGameManager {
        @Override
        public void send(Packet packet) {
            // No-op in headless oracle mode
        }

        @Override
        public void send(int connId, Packet p) {
            // No-op in headless oracle mode
        }

        @Override
        public void autoSave() {
            // No-op in headless oracle mode
        }

        public void triggerEndCurrentPhase() {
            endCurrentPhase();
        }
    }

    public static void main(String[] args) throws Exception {
        PrintStream protoOut = System.out;
        System.setOut(System.err);

        EquipmentType.initializeTypes();
        // MegaMek 0.51.02.4 defaults Game.rulesManager to 2026 Core Rules; pin Total Warfare for Classic BT parity.
        Game initGame = new Game();
        initGame.getOptions().getOption(OptionsConstants.RULES_SYSTEM).setValue(OptionsConstants.RULES_TW);
        initGame.initializeRulesManager(OptionsConstants.RULES_TW);

        RLParityOracle oracle = new RLParityOracle();
        BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
        String line;
        while ((line = reader.readLine()) != null) {
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                continue;
            }
            Map<String, Object> response;
            try {
                Map<String, Object> req = MAPPER.readValue(trimmed, new TypeReference<>() {});
                String cmd = (String) req.get("cmd");
                if ("quit".equals(cmd)) {
                    oracle.shutdown();
                    response = okMap();
                    response.put("bye", true);
                    protoOut.println(MAPPER.writeValueAsString(response));
                    protoOut.flush();
                    break;
                }
                response = oracle.dispatch(cmd, req);
            } catch (Throwable t) {
                response = new LinkedHashMap<>();
                response.put("ok", false);
                response.put("error", t.getClass().getSimpleName() + ": " + t.getMessage());
            }
            protoOut.println(MAPPER.writeValueAsString(response));
            protoOut.flush();
        }
        oracle.shutdown();
        System.exit(0);
    }

    private static Map<String, Object> okMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("ok", true);
        return m;
    }

    private Map<String, Object> dispatch(String cmd, Map<String, Object> req) throws Exception {
        if (cmd == null) {
            throw new IllegalArgumentException("Missing 'cmd' field");
        }
        return switch (cmd) {
            case "ping" -> handlePing();
            case "parse_mtf", "parse_unit" -> handleParseMtf(req);
            case "parse_board" -> handleParseBoard(req);
            case "calc_los" -> handleCalcLos(req);
            case "calc_paths" -> handleCalcPaths(req);
            case "calc_deployment" -> handleCalcDeployment(req);
            case "calc_weapon_to_hit" -> handleCalcWeaponToHit(req);
            case "calc_physical_to_hit" -> handleCalcPhysicalToHit(req);
            case "resolve_atomic_phase" -> handleResolveAtomicPhase(req);
            case "extract_obs" -> handleExtractObs(req);
            default -> throw new IllegalArgumentException("Unknown command: " + cmd);
        };
    }

    private Map<String, Object> handlePing() {
        Map<String, Object> res = okMap();
        res.put("version", "1.5");
        return res;
    }

    private Board loadBoardCached(String path) {
        return boardCache.computeIfAbsent(path, p -> {
            File f = new File(p);
            if (!f.exists()) {
                throw new IllegalArgumentException("Board file not found: " + f.getAbsolutePath());
            }
            Board b = new Board();
            b.load(f);
            return b;
        });
    }

    private Entity parseEntity(String mtfPath) throws Exception {
        File f = new File(mtfPath);
        if (!f.exists()) {
            throw new IllegalArgumentException("MTF file not found: " + f.getAbsolutePath());
        }
        Entity entity = new MekFileParser(f).getEntity();
        if (entity == null) {
            throw new IllegalStateException("MekFileParser returned null for: " + mtfPath);
        }
        return entity;
    }

    private Map<String, Object> handleParseMtf(Map<String, Object> req) throws Exception {
        String path = (String) req.get("path");
        Entity e = parseEntity(path);
        Map<String, Object> res = okMap();
        res.put("path", path);
        res.put("chassis", e.getChassis());
        res.put("model", e.getModel());
        res.put("short_name", e.getShortName());
        res.put("weight", e.getWeight());
        res.put("is_mek", e instanceof Mek);
        res.put("is_biped", e instanceof BipedMek);
        res.put("is_quad", e instanceof Mek && e.entityIsQuad());
        res.put("is_tank", e instanceof Tank);
        res.put("is_infantry", e instanceof Infantry);
        res.put("move_mode", e.getMovementMode() != null ? e.getMovementMode().name() : "NONE");
        res.put("has_turret", (e instanceof Tank tk) && !tk.hasNoTurret());
        if (e instanceof megamek.common.units.ConvInfantry inf) {
            res.put("infantry_damage_per_trooper", inf.getDamagePerTrooper());
            res.put("infantry_shooting_strength", inf.getShootingStrength());
            InfantryWeapon pw = inf.getPrimaryWeapon();
            InfantryWeapon sw = inf.getSecondaryWeapon();
            int infRange = 0;
            if (inf.getSecondaryWeaponsPerSquad() > 0 && sw != null) {
                infRange = sw.getInfantryRange();
            } else if (pw != null) {
                infRange = pw.getInfantryRange();
            }
            res.put("infantry_range", infRange);
        }
        res.put("is_clan", e.isClan());
        res.put("tech_level", e.getTechLevel());
        res.put("tech_level_name", TechConstants.getLevelName(e.getTechLevel()));
        res.put("walk_mp", e.getOriginalWalkMP());
        res.put("run_mp", e.getOriginalRunMP());
        res.put("jump_mp", e.getOriginalJumpMP());
        res.put("eff_walk_mp", e.getWalkMP());
        res.put("eff_run_mp", e.getRunMP());
        res.put("eff_jump_mp", e.getJumpMP());
        res.put("heat_sinks", (e instanceof Mek mek) ? mek.heatSinks() : 0);
        res.put("heat_capacity", e.getHeatCapacity());
        res.put("bv", e.calculateBattleValue(true, true));
        res.put("bv_with_skill", e.calculateBattleValue(true, false));

        int locs = Math.min(8, e.locations());
        List<Integer> armorFront = new ArrayList<>(locs);
        List<Integer> internal = new ArrayList<>(locs);
        for (int loc = 0; loc < locs; loc++) {
            armorFront.add(e.getOArmor(loc, false));
            internal.add(e.getOInternal(loc));
        }
        int[] rearLocs = new int[] { Mek.LOC_CENTER_TORSO, Mek.LOC_RIGHT_TORSO, Mek.LOC_LEFT_TORSO };
        List<Integer> armorRear = new ArrayList<>(3);
        for (int loc : rearLocs) {
            armorRear.add(e.hasRearArmor(loc) ? e.getOArmor(loc, true) : 0);
        }
        res.put("armor_front", armorFront);
        res.put("armor_rear", armorRear);
        res.put("internal", internal);

        List<Map<String, Object>> weapons = new ArrayList<>();
        for (WeaponMounted wm : RLTensorBuilder.canonicalWeaponList(e)) {
            WeaponType wt = wm.getType();
            Map<String, Object> w = new LinkedHashMap<>();
            w.put("eq_num", e.getEquipmentNum(wm));
            w.put("name", wm.getName());
            w.put("internal_name", wt.getInternalName());
            w.put("loc", wm.getLocation());
            w.put("rear_mounted", wm.isRearMounted());
            w.put("heat", wt.getHeat());
            w.put("damage", wt.getDamage());
            w.put("min_range", wt.getMinimumRange());
            w.put("short_range", wt.getShortRange());
            w.put("med_range", wt.getMediumRange());
            w.put("long_range", wt.getLongRange());
            w.put("rack_size", wt.getRackSize());
            w.put("ammo_type", wt.getAmmoType() != null ? wt.getAmmoType().name() : "NA");
            w.put("is_cluster", !(wt instanceof InfantryWeapon)
                    && (wt.getDamage() == WeaponType.DAMAGE_BY_CLUSTER_TABLE || wt.getRackSize() > 1));
            weapons.add(w);
        }
        weapons.sort(Comparator.comparingInt(a -> (Integer) a.get("eq_num")));
        res.put("weapons", weapons);

        List<Map<String, Object>> ammoBins = new ArrayList<>();
        for (AmmoMounted am : e.getAmmo()) {
            AmmoType at = am.getType();
            Map<String, Object> a = new LinkedHashMap<>();
            a.put("eq_num", e.getEquipmentNum(am));
            a.put("name", am.getName());
            a.put("internal_name", at.getInternalName());
            a.put("loc", am.getLocation());
            a.put("shots", am.getUsableShotsLeft());
            a.put("ammo_type", at.getAmmoType() != null ? at.getAmmoType().name() : "NA");
            ammoBins.add(a);
        }
        ammoBins.sort(Comparator.comparingInt(a -> (Integer) a.get("eq_num")));
        res.put("ammo_bins", ammoBins);

        List<List<Map<String, Object>>> crits = new ArrayList<>(locs);
        for (int loc = 0; loc < locs; loc++) {
            List<CriticalSlot> slots = e.getCriticalSlots(loc);
            List<Map<String, Object>> locCrits = new ArrayList<>(slots.size());
            for (int slot = 0; slot < slots.size(); slot++) {
                CriticalSlot cs = slots.get(slot);
                Map<String, Object> cm = new LinkedHashMap<>();
                cm.put("slot", slot);
                if (cs == null) {
                    cm.put("type", "EMPTY");
                    cm.put("name", "Empty");
                    cm.put("index", -1);
                    cm.put("hittable", false);
                } else if (cs.getType() == CriticalSlot.TYPE_SYSTEM) {
                    cm.put("type", "SYSTEM");
                    cm.put("index", cs.getIndex());
                    cm.put("name", (e instanceof Mek mek) ? mek.getSystemName(cs.getIndex()) : ("SYS_" + cs.getIndex()));
                    cm.put("hittable", cs.isHittable());
                } else {
                    cm.put("type", "EQUIPMENT");
                    Mounted<?> mnt = cs.getMount();
                    cm.put("index", mnt != null ? e.getEquipmentNum(mnt) : -1);
                    cm.put("name", mnt != null ? mnt.getName() : "UnknownEquip");
                    cm.put("hittable", cs.isHittable());
                }
                locCrits.add(cm);
            }
            crits.add(locCrits);
        }
        res.put("crits", crits);
        return res;
    }

    private Map<String, Object> handleParseBoard(Map<String, Object> req) {
        String path = (String) req.get("path");
        Board board = loadBoardCached(path);
        int w = board.getWidth();
        int h = board.getHeight();
        boolean isCleanV1 = true;

        List<Map<String, Object>> hexes = new ArrayList<>(w * h);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Hex hex = board.getHex(x, y);
                Map<String, Object> hm = new LinkedHashMap<>();
                hm.put("x", x);
                hm.put("y", y);
                if (hex == null) {
                    hm.put("elev", 0);
                    hm.put("woods", 0);
                    hm.put("water", 0);
                    hm.put("rough", 0);
                    hm.put("pavement", 0);
                    hm.put("road", 0);
                    hm.put("terrain_types", List.of());
                    hm.put("has_unsupported_terrain", false);
                } else {
                    hm.put("elev", hex.getLevel());
                    hm.put("woods", Math.max(0, hex.terrainLevel(Terrains.WOODS)));
                    hm.put("water", Math.max(0, hex.terrainLevel(Terrains.WATER)));
                    hm.put("rough", Math.max(0, hex.terrainLevel(Terrains.ROUGH)));
                    hm.put("pavement", Math.max(0, hex.terrainLevel(Terrains.PAVEMENT)));
                    hm.put("road", Math.max(0, hex.terrainLevel(Terrains.ROAD)));

                    int[] tTypes = hex.getTerrainTypes();
                    List<String> tNames = new ArrayList<>();
                    boolean unsupported = false;
                    for (int t : tTypes) {
                        tNames.add(Terrains.getName(t) + ":" + hex.terrainLevel(t));
                        if (!SUPPORTED_V1_TERRAINS.contains(t)) {
                            unsupported = true;
                            isCleanV1 = false;
                        }
                    }
                    hm.put("terrain_types", tNames);
                    hm.put("has_unsupported_terrain", unsupported);
                }
                hexes.add(hm);
            }
        }

        Map<String, Object> res = okMap();
        res.put("path", path);
        res.put("width", w);
        res.put("height", h);
        res.put("is_clean_v1", isCleanV1);
        res.put("hexes", hexes);
        return res;
    }

    @SuppressWarnings("unchecked")
    private Game buildHydratedGame(Map<String, Object> req) throws Exception {
        Game game = new Game();
        game.getOptions().getOption(OptionsConstants.RULES_SYSTEM).setValue(OptionsConstants.RULES_TW);
        game.initializeRulesManager(OptionsConstants.RULES_TW);
        String boardPath = (String) req.get("board_path");
        if (boardPath != null && !boardPath.isEmpty()) {
            game.setBoard(loadBoardCached(boardPath));
        } else {
            int w = req.get("board_width") instanceof Number n ? n.intValue() : 16;
            int h = req.get("board_height") instanceof Number n ? n.intValue() : 17;
            Hex[] hexes = new Hex[w * h];
            for (int i = 0; i < hexes.length; i++) {
                hexes[i] = new Hex();
            }
            game.setBoard(new Board(w, h, hexes));
        }

        Player p0 = new Player(0, "Player0");
        p0.setTeam(1);
        p0.setStartingPos(Board.START_W);
        p0.setStartOffset(0);
        p0.setStartWidth(3);
        Player p1 = new Player(1, "Player1");
        p1.setTeam(2);
        p1.setStartingPos(Board.START_E);
        p1.setStartOffset(0);
        p1.setStartWidth(3);
        game.addPlayer(0, p0);
        game.addPlayer(1, p1);
        game.setRoundCount(req.get("round") instanceof Number n ? n.intValue() : 1);
        game.createVictoryConditions();

        List<Map<String, Object>> unitSpecs = (List<Map<String, Object>>) req.get("units");
        if (unitSpecs != null) {
            for (Map<String, Object> us : unitSpecs) {
                String unitPath = us.get("path") instanceof String s ? s : (String) us.get("mtf");
                Entity e = parseEntity(unitPath);
                int pristineBv = e.calculateBattleValue(true, true);
                int id = ((Number) us.get("id")).intValue();
                int ownerIdx = us.get("player") instanceof Number n ? n.intValue() : 0;
                Player owner = ownerIdx == 0 ? p0 : p1;
                e.setId(id);
                e.setOwner(owner);
                e.setGame(game);
                e.setStartingPos(ownerIdx == 0 ? Board.START_W : Board.START_E);
                e.setStartingOffset(0);
                e.setStartingWidth(3);

                boolean deployed = !Boolean.FALSE.equals(us.get("deployed"));
                e.setDeployed(deployed);

                if (deployed && us.get("x") instanceof Number xn && us.get("y") instanceof Number yn) {
                    int x = xn.intValue();
                    int y = yn.intValue();
                    e.setPosition(new Coords(x, y));
                    if (us.get("elevation") instanceof Number elev) {
                        e.setElevation(elev.intValue());
                    } else {
                        e.setElevation(RLTensorBuilder.computeDeployElevation(game.getBoard(), e, new Coords(x, y)));
                    }
                } else {
                    e.setPosition(null);
                    e.setElevation(0);
                }

                int facing = us.get("facing") instanceof Number n ? n.intValue() : 0;
                int secFacing = us.get("secondary_facing") instanceof Number n ? n.intValue() : facing;
                e.setFacing(facing);
                e.setSecondaryFacing(secFacing, false);

                if (Boolean.TRUE.equals(us.get("prone"))) {
                    e.setProne(true);
                }
                if (Boolean.TRUE.equals(us.get("shutdown"))) {
                    e.setShutDown(true);
                }
                if (us.get("heat") instanceof Number hVal) {
                    e.heat = hVal.intValue();
                }
                if (us.get("heat_buildup") instanceof Number hbVal) {
                    e.heatBuildup = hbVal.intValue();
                }
                if (us.get("moved") instanceof String mStr && !mStr.isEmpty()) {
                    e.moved = EntityMovementType.valueOf(mStr);
                }
                if (us.get("delta_distance") instanceof Number dd) {
                    e.delta_distance = dd.intValue();
                }
                if (e.getCrew() != null) {
                    if (us.get("gunnery") instanceof Number gVal) {
                        e.getCrew().setGunnery(gVal.intValue(), 0);
                    }
                    if (us.get("piloting") instanceof Number pVal) {
                        e.getCrew().setPiloting(pVal.intValue(), 0);
                    }
                    if (us.get("pilot_hits") instanceof Number phVal) {
                        e.getCrew().setHits(phVal.intValue(), 0);
                    }
                    if (Boolean.TRUE.equals(us.get("pilot_unconscious"))) {
                        e.getCrew().setUnconscious(true, 0);
                    }
                    if (Boolean.TRUE.equals(us.get("pilot_dead"))) {
                        e.getCrew().setDead(true, 0);
                        e.setDestroyed(true);
                    }
                }
                if (e instanceof Tank tk) {
                    if (Boolean.TRUE.equals(us.get("turret_locked")) && !tk.hasNoTurret()) {
                        tk.lockTurret(tk.getLocTurret());
                    }
                    if (us.get("stunned_turns") instanceof Number stVal) {
                        tk.setStunnedTurns(stVal.intValue());
                    }
                    if (us.get("motive_damage") instanceof Number mdVal) {
                        tk.setMotiveDamage(mdVal.intValue());
                    }
                    if (us.get("motive_penalty") instanceof Number mpVal) {
                        tk.setMotivePenalty(mpVal.intValue());
                    }
                    if (Boolean.TRUE.equals(us.get("immobilized"))) {
                        tk.immobilize();
                        tk.applyDamage();
                    }
                    if (us.get("tank_sensor_hits") instanceof Number shVal) {
                        tk.setSensorHits(shVal.intValue());
                    }
                    if (Boolean.TRUE.equals(us.get("tank_engine_hit"))) {
                        tk.engineHit();
                        tk.applyDamage();
                    }
                    if (us.get("tank_stabilizer_hit") instanceof List<?> stList) {
                        for (int loc = 0; loc < Math.min(tk.locations(), stList.size()); loc++) {
                            if (Boolean.TRUE.equals(stList.get(loc))) {
                                tk.setStabiliserHit(loc);
                            }
                        }
                    }
                    if (Boolean.TRUE.equals(us.get("driver_hit"))) {
                        tk.setDriverHit(true);
                    }
                    if (Boolean.TRUE.equals(us.get("commander_hit"))) {
                        tk.setCommanderHit(true);
                    }
                }
                if (us.get("armor_front") instanceof List<?> afList) {
                    for (int loc = 0; loc < Math.min(e.locations(), afList.size()); loc++) {
                        e.setArmor(((Number) afList.get(loc)).intValue(), loc, false);
                    }
                }
                if (us.get("armor_rear") instanceof List<?> arList) {
                    int[] rearLocs = new int[] { Mek.LOC_CENTER_TORSO, Mek.LOC_RIGHT_TORSO, Mek.LOC_LEFT_TORSO };
                    for (int i = 0; i < Math.min(3, arList.size()); i++) {
                        if (rearLocs[i] < e.locations() && e.hasRearArmor(rearLocs[i])) {
                            e.setArmor(((Number) arList.get(i)).intValue(), rearLocs[i], true);
                        }
                    }
                }
                if (us.get("internal") instanceof List<?> intList) {
                    boolean anyDestroyed = false;
                    for (int loc = 0; loc < Math.min(e.locations(), intList.size()); loc++) {
                        int iv = ((Number) intList.get(loc)).intValue();
                        if (iv <= 0) {
                            if (e instanceof Tank && loc == Tank.LOC_BODY) {
                                continue;
                            }
                            if (e instanceof megamek.common.units.ConvInfantry && loc != megamek.common.units.ConvInfantry.LOC_INFANTRY) {
                                continue;
                            }
                            e.destroyLocation(loc);
                            if (e instanceof Mek) {
                                if (loc == Mek.LOC_RIGHT_TORSO) {
                                    e.destroyLocation(Mek.LOC_RIGHT_ARM);
                                } else if (loc == Mek.LOC_LEFT_TORSO) {
                                    e.destroyLocation(Mek.LOC_LEFT_ARM);
                                }
                            }
                            anyDestroyed = true;
                        } else {
                            e.setInternal(iv, loc);
                        }
                    }
                    if (anyDestroyed || e instanceof Infantry) {
                        e.applyDamage();
                    }
                }
                if (us.get("ammo_shots") instanceof List<?> amList) {
                    List<AmmoMounted> bins = e.getAmmo();
                    boolean[] used = new boolean[bins.size()];
                    for (Object obj : amList) {
                        if (!(obj instanceof Map<?, ?> ab)) continue;
                        int loc = ab.get("loc") instanceof Number n ? n.intValue() : -1;
                        int shots = ab.get("shots") instanceof Number n ? n.intValue() : 0;
                        boolean dest = Boolean.TRUE.equals(ab.get("destroyed"));
                        String nameLc = ab.get("name") instanceof String s ? s.toLowerCase() : "";
                        int match = -1;
                        if (!nameLc.isEmpty()) {
                            for (int bi = 0; bi < bins.size(); bi++) {
                                if (!used[bi] && bins.get(bi).getLocation() == loc
                                        && bins.get(bi).getName().toLowerCase().contains(nameLc)) {
                                    match = bi;
                                    break;
                                }
                            }
                        }
                        if (match < 0) {
                            for (int bi = 0; bi < bins.size(); bi++) {
                                if (!used[bi] && bins.get(bi).getLocation() == loc) {
                                    match = bi;
                                    break;
                                }
                            }
                        }
                        if (match >= 0) {
                            bins.get(match).setShotsLeft(shots);
                            if (dest) {
                                bins.get(match).setDestroyed(true);
                                bins.get(match).setHit(true);
                            }
                            used[match] = true;
                        }
                    }
                }
                if (us.get("weapons_status") instanceof List<?> wsList) {
                    List<WeaponMounted> wms = RLTensorBuilder.canonicalWeaponList(e);
                    for (int wi = 0; wi < Math.min(wms.size(), wsList.size()); wi++) {
                        if (!(wsList.get(wi) instanceof Map<?, ?> ws)) continue;
                        if (Boolean.TRUE.equals(ws.get("destroyed"))) {
                            wms.get(wi).setDestroyed(true);
                            wms.get(wi).setHit(true);
                        }
                        if (Boolean.TRUE.equals(ws.get("used_this_round"))) {
                            wms.get(wi).setUsedThisRound(true);
                        }
                    }
                }
                if (us.get("crits_hit") instanceof List<?> chList) {
                    for (Object pairObj : chList) {
                        if (pairObj instanceof List<?> pair && pair.size() == 2) {
                            int loc = ((Number) pair.get(0)).intValue();
                            int slot = ((Number) pair.get(1)).intValue();
                            CriticalSlot cs = e.getCritical(loc, slot);
                            if (cs != null) {
                                cs.setHit(true);
                                cs.setDestroyed(true);
                                if (cs.getType() == CriticalSlot.TYPE_EQUIPMENT && cs.getMount() != null) {
                                    cs.getMount().setHit(true);
                                    cs.getMount().setDestroyed(true);
                                }
                            }
                        }
                    }
                    e.applyDamage();
                }
                if (Boolean.TRUE.equals(us.get("destroyed"))) {
                    e.setDestroyed(true);
                }
                if (Boolean.TRUE.equals(us.get("done"))) {
                    e.setDone(true);
                }
                if (Boolean.TRUE.equals(us.get("out_of_game"))) {
                    e.setDestroyed(true);
                    e.setPosition(null);
                    game.getOutOfGameEntitiesVector().add(e);
                } else {
                    game.addEntity(e);
                }
                e.setInitialBV(pristineBv);
            }
        }
        if (Boolean.TRUE.equals(req.get("inject_ejected_crew"))) {
            EjectedCrew crewEnt = new EjectedCrew();
            crewEnt.setId(999);
            crewEnt.setOwner(p0);
            crewEnt.setGame(game);
            crewEnt.setDeployed(true);
            crewEnt.setPosition(new Coords(1, 1));
            game.addEntity(crewEnt);
        }
        return game;
    }

    private Map<String, Object> handleCalcLos(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        game.setPhase(GamePhase.FIRING);
        int attackerId = ((Number) req.get("attacker_id")).intValue();
        int targetId = ((Number) req.get("target_id")).intValue();
        Entity attacker = game.getEntity(attackerId);
        Entity target = game.getEntity(targetId);
        if (attacker == null || target == null) {
            throw new IllegalArgumentException("Attacker or target entity missing");
        }

        LosEffects los = LosEffects.calculateLOS(game, attacker, target);
        TargetRoll mods = los.losModifiers(game);
        ToHitData modAsToHit = new ToHitData();
        modAsToHit.append(mods);

        Map<String, Object> res = okMap();
        res.put("can_see", los.canSee());
        res.put("light_woods", los.getLightWoods());
        res.put("heavy_woods", los.getHeavyWoods());
        res.put("target_cover", los.getTargetCover());
        res.put("attacker_cover", los.getAttackerCover());
        res.put("los_mod_value", mods.getValue());
        res.put("los_modifiers", ParityStateSerializer.serializeToHit(modAsToHit).get("modifiers"));
        return res;
    }

    private Map<String, Object> handleCalcPaths(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        game.setPhase(GamePhase.MOVEMENT);
        int moverId = ((Number) req.get("mover_id")).intValue();
        Entity mover = game.getEntity(moverId);
        if (mover == null) {
            throw new IllegalArgumentException("Mover entity not found: " + moverId);
        }

        List<MovePath> legalPaths = new ArrayList<>();
        int groundMove = Math.max(mover.getWalkMP(), mover.getRunMP());
        if (groundMove > 0) {
            ShortestPathFinder spfFwd = ShortestPathFinder.newInstanceOfOneToAll(
                    groundMove, MoveStepType.FORWARDS, game);
            spfFwd.run(new MovePath(game, mover, null));
            for (MovePath p : spfFwd.getAllComputedPathsUncategorized()) {
                if (isPathValidAndOnBoard(game, mover, p)) {
                    legalPaths.add(p);
                }
            }
            if (Boolean.TRUE.equals(req.get("include_backwards"))) {
                ShortestPathFinder spfBack = ShortestPathFinder.newInstanceOfOneToAll(
                        mover.getWalkMP(), MoveStepType.BACKWARDS, game);
                spfBack.run(new MovePath(game, mover, null));
                for (MovePath p : spfBack.getAllComputedPathsUncategorized()) {
                    if (isPathValidAndOnBoard(game, mover, p)) {
                        legalPaths.add(p);
                    }
                }
            }
        }
        int jumpMove = mover.getAnyTypeMaxJumpMP();
        if (jumpMove > 0 && !mover.isProne()) {
            ShortestPathFinder spfJump = ShortestPathFinder.newInstanceOfOneToAll(
                    jumpMove, MoveStepType.FORWARDS, game);
            spfJump.run(new MovePath(game, mover, null).addStep(MoveStepType.START_JUMP));
            for (MovePath p : spfJump.getAllComputedPathsUncategorized()) {
                if (isPathValidAndOnBoard(game, mover, p)) {
                    legalPaths.add(p);
                }
            }
        }

        List<Map<String, Object>> serializedPaths = new ArrayList<>(legalPaths.size());
        for (MovePath p : legalPaths) {
            Map<String, Object> pm = ParityStateSerializer.serializeMovePath(game, p);
            int tmm = Compute.getTargetMovementModifier(p.getHexesMoved(), p.isJumping(), false, game).getValue();
            pm.put("tmm", tmm);
            serializedPaths.add(pm);
        }

        Map<String, Object> res = okMap();
        res.put("mover_id", moverId);
        res.put("walk_mp", mover.getWalkMP());
        res.put("run_mp", mover.getRunMP());
        res.put("jump_mp", mover.getJumpMP());
        res.put("paths", serializedPaths);
        return res;
    }

    private boolean isPathValidAndOnBoard(Game game, Entity mover, MovePath p) {
        if (!p.isMoveLegal()) {
            return false;
        }
        if (p.getFinalCoords() == null || game.getBoard().getHex(p.getFinalCoords()) == null) {
            return false;
        }
        if (Compute.stackingViolation(game, mover.getId(), p.getFinalCoords(), mover.climbMode()) != null) {
            return false;
        }
        for (var step : p.getStepVector()) {
            if (step.getPosition() == null || game.getBoard().getHex(step.getPosition()) == null) {
                return false;
            }
        }
        return true;
    }

    private Map<String, Object> handleCalcDeployment(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        game.setPhase(GamePhase.DEPLOYMENT);
        int unitId = ((Number) req.get("unit_id")).intValue();
        Entity unit = game.getEntity(unitId);
        if (unit == null) {
            throw new IllegalArgumentException("Unit entity not found: " + unitId);
        }
        List<RLTensorBuilder.DeployOption> opts = RLTensorBuilder.computeDeploymentOptions(game, unit);
        List<Map<String, Object>> serialized = new ArrayList<>(opts.size());
        for (RLTensorBuilder.DeployOption opt : opts) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("dest_x", opt.dest.getX());
            m.put("dest_y", opt.dest.getY());
            m.put("final_facing", opt.finalFacing);
            m.put("deploy_elevation", opt.deployElevation);
            serialized.add(m);
        }
        Map<String, Object> res = okMap();
        res.put("unit_id", unitId);
        res.put("options", serialized);
        return res;
    }

    private Map<String, Object> handleCalcWeaponToHit(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        game.setPhase(GamePhase.FIRING);
        int attackerId = ((Number) req.get("attacker_id")).intValue();
        int targetId = ((Number) req.get("target_id")).intValue();
        int weaponEqNum = ((Number) req.get("weapon_eq_num")).intValue();
        int twist = req.get("torso_twist") instanceof Number n ? n.intValue() : 0;

        Entity attacker = game.getEntity(attackerId);
        Entity target = game.getEntity(targetId);
        if (attacker == null || target == null) {
            throw new IllegalArgumentException("Attacker or target entity missing");
        }
        if (twist != 0) {
            int newSec = ((attacker.getFacing() + twist) % 6 + 6) % 6;
            attacker.setSecondaryFacing(newSec, false);
        }

        ToHitData thd = WeaponAttackAction.toHit(game, attackerId, target, weaponEqNum, false);
        boolean inForwardArc = ComputeArc.isInArc(
                attacker.getPosition(), attacker.getSecondaryFacing(), target, attacker.getForwardArc());
        int secondaryPenalty = inForwardArc ? 1 : 2;
        int dist = attacker.getPosition().distance(target.getPosition());

        Map<String, Object> res = okMap();
        res.put("attacker_id", attackerId);
        res.put("target_id", targetId);
        res.put("weapon_eq_num", weaponEqNum);
        res.put("distance", dist);
        res.put("in_forward_arc", inForwardArc);
        res.put("secondary_penalty", secondaryPenalty);
        res.put("to_hit", ParityStateSerializer.serializeToHit(thd));
        return res;
    }

    private Map<String, Object> handleCalcPhysicalToHit(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        game.setPhase(GamePhase.PHYSICAL);
        int attackerId = ((Number) req.get("attacker_id")).intValue();
        int targetId = ((Number) req.get("target_id")).intValue();
        String attackType = (String) req.get("attack_type");

        Entity attacker = game.getEntity(attackerId);
        Entity target = game.getEntity(targetId);
        if (attacker == null || target == null) {
            throw new IllegalArgumentException("Attacker or target entity missing");
        }

        ToHitData thd = switch (attackType) {
            case "punch_left" -> PunchAttackAction.toHit(game, attackerId, target, PunchAttackAction.LEFT, false);
            case "punch_right" -> PunchAttackAction.toHit(game, attackerId, target, PunchAttackAction.RIGHT, false);
            case "kick_left" -> KickAttackAction.toHit(game, attackerId, target, KickAttackAction.LEFT);
            case "kick_right" -> KickAttackAction.toHit(game, attackerId, target, KickAttackAction.RIGHT);
            case "push" -> PushAttackAction.toHit(game, attackerId, target);
            default -> throw new IllegalArgumentException("Unknown physical attack_type: " + attackType);
        };

        Map<String, Object> res = okMap();
        res.put("attacker_id", attackerId);
        res.put("target_id", targetId);
        res.put("attack_type", attackType);
        res.put("to_hit", ParityStateSerializer.serializeToHit(thd));
        return res;
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> handleResolveAtomicPhase(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        String phaseName = (String) req.get("phase");
        if (phaseName == null) {
            throw new IllegalArgumentException("Missing 'phase'");
        }

        TapeMMRandom tape;
        if (req.get("rng_tape") instanceof List<?> rawTape) {
            List<int[]> parsed = new ArrayList<>(rawTape.size());
            for (Object item : rawTape) {
                List<?> pair = (List<?>) item;
                parsed.add(new int[] { ((Number) pair.get(0)).intValue(), ((Number) pair.get(1)).intValue() });
            }
            tape = TapeMMRandom.replay(parsed, List.of(), null);
        } else {
            long seed = req.get("seed") instanceof Number n ? n.longValue() : 42L;
            tape = TapeMMRandom.record(seed, null);
        }
        Compute.setRNG(tape);

        HeadlessTWGameManager gm = ensureAtomicGameManager();
        gm.setGame(game);

        Map<String, Object> preState = ParityStateSerializer.serializeGameState(game);

        List<Map<String, Object>> actionsSpec = (List<Map<String, Object>>) req.get("actions");
        if ("FIRING".equals(phaseName)) {
            game.setPhase(GamePhase.FIRING);
            if (actionsSpec != null) {
                for (Map<String, Object> a : actionsSpec) {
                    int entityId = ((Number) a.get("entity_id")).intValue();
                    Vector<EntityAction> built = ParityStateSerializer.reconstructEntityActions(game, entityId, List.of(a));
                    for (EntityAction ea : built) {
                        if (ea instanceof TorsoTwistAction tta) {
                            Entity ent = game.getEntity(entityId);
                            if (ent != null) {
                                ent.setSecondaryFacing(tta.getFacing(), false);
                            }
                        }
                        game.addAction(ea);
                    }
                }
            }
            gm.triggerEndCurrentPhase();
        } else if ("PHYSICAL".equals(phaseName)) {
            game.setPhase(GamePhase.PHYSICAL);
            if (actionsSpec != null) {
                for (Map<String, Object> a : actionsSpec) {
                    int entityId = ((Number) a.get("entity_id")).intValue();
                    Vector<EntityAction> built = ParityStateSerializer.reconstructEntityActions(game, entityId, List.of(a));
                    for (EntityAction ea : built) {
                        game.addAction(ea);
                    }
                }
            }
            gm.triggerEndCurrentPhase();
        } else if ("HEAT".equals(phaseName)) {
            game.setPhase(GamePhase.INFANTRY_VS_INFANTRY_COMBAT);
            gm.triggerEndCurrentPhase();
        } else {
            throw new IllegalArgumentException("Unsupported atomic phase: " + phaseName);
        }

        Map<String, Object> postState = ParityStateSerializer.serializeGameState(game);
        List<String> reports = new ArrayList<>();
        for (Report r : gm.getMainPhaseReport()) {
            if (r != null) {
                reports.add(r.text());
            }
        }

        Map<String, Object> res = okMap();
        res.put("phase", phaseName);
        res.put("pre_state", preState);
        res.put("post_state", postState);
        res.put("rng_int_tape", tape.getIntTape());
        res.put("rng_int_consumed", tape.getIntCursor());
        res.put("reports", reports);
        return res;
    }

    /**
     * Layer 4 Parity Oracle command: hydrates a full game state and returns the exact canonical
     * {@code TOPOLOGY} + step payload produced by {@link RLTensorBuilder} so
     * {@code test_schema_parity.py} can verify {@code torch.allclose(..., atol=1e-6)} against
     * {@code rust_sim.extract_obs_from_parity_json}.
     */
    @SuppressWarnings("unchecked")
    private Map<String, Object> handleExtractObs(Map<String, Object> req) throws Exception {
        Game game = buildHydratedGame(req);
        String phaseStr = ((String) req.getOrDefault("phase", "MOVEMENT")).toUpperCase();
        GamePhase gp;
        String context;
        switch (phaseStr) {
            case "DEPLOYMENT", "DEPLOYMENT_INFERENCE" -> {
                gp = GamePhase.DEPLOYMENT;
                context = "DEPLOYMENT_INFERENCE";
            }
            case "MOVEMENT", "MOVEMENT_INFERENCE" -> {
                gp = GamePhase.MOVEMENT;
                context = "MOVEMENT_INFERENCE";
            }
            case "FIRING", "WEAPON_INFERENCE" -> {
                gp = GamePhase.FIRING;
                context = "WEAPON_INFERENCE";
            }
            case "PHYSICAL", "PHYSICAL_INFERENCE" -> {
                gp = GamePhase.PHYSICAL;
                context = "PHYSICAL_INFERENCE";
            }
            default -> throw new IllegalArgumentException("Unsupported phase: " + phaseStr);
        }
        game.setPhase(gp);

        int activePlayerId = req.get("active_player") instanceof Number n ? n.intValue() : 0;
        Player localPlayer = game.getPlayer(activePlayerId);
        int turnCounter = req.get("turn_counter") instanceof Number n ? n.intValue() : 0;
        boolean initWinnerIsMe;
        if (req.get("initiative_winner_is_me") instanceof Boolean b) {
            initWinnerIsMe = b;
        } else {
            int initWinner = req.get("initiative_winner") instanceof Number n ? n.intValue() : 0;
            initWinnerIsMe = (initWinner == activePlayerId);
        }

        double[] initBvOverride = null;
        if (req.get("initial_team_bv") instanceof List<?> bvList && bvList.size() == 2) {
            double b0 = ((Number) bvList.get(0)).doubleValue();
            double b1 = ((Number) bvList.get(1)).doubleValue();
            initBvOverride = activePlayerId == 0 ? new double[] { b0, b1 } : new double[] { b1, b0 };
        }

        // Preserve fallback positions for out-of-game destroyed units from unit spec
        Map<Integer, Coords> lastKnownPos = new HashMap<>();
        if (req.get("units") instanceof List<?> unitSpecs) {
            for (Object uo : unitSpecs) {
                if (uo instanceof Map<?, ?> us && us.get("id") instanceof Number idN
                        && us.get("x") instanceof Number xN && us.get("y") instanceof Number yN) {
                    lastKnownPos.put(idN.intValue(), new Coords(xN.intValue(), yN.intValue()));
                }
            }
        }

        // Add any already-declared pending weapon attacks in FIRING phase
        if (req.get("pending_weapon_attacks") instanceof List<?> pendList) {
            for (Object po : pendList) {
                if (!(po instanceof Map<?, ?> pm)) continue;
                int aid = ((Number) pm.get("attacker_id")).intValue();
                int tid = ((Number) pm.get("target_id")).intValue();
                int wOrd = ((Number) pm.get("weapon_idx")).intValue();
                Entity ae = game.getEntity(aid);
                Entity te = game.getEntity(tid);
                if (ae != null && te != null) {
                    List<WeaponMounted> awms = RLTensorBuilder.canonicalWeaponList(ae);
                    if (wOrd >= 0 && wOrd < awms.size()) {
                        int eqNum = ae.getEquipmentNum(awms.get(wOrd));
                        game.addAction(new WeaponAttackAction(aid, te.getTargetType(), tid, eqNum));
                    }
                }
            }
        }

        RLTensorBuilder.CanonicalRoster roster = RLTensorBuilder.collectCanonicalRoster(game);
        Map<Integer, List<RLTensorBuilder.CanonicalMove>> movesById = new HashMap<>();
        for (Entity u : roster.units) {
            if (RLTensorBuilder.isUnitAlive(u) && u.isDeployed()
                    && !RLTensorBuilder.isEffectivelyImmobile(u)
                    && !(u instanceof Tank tk && tk.getStunnedTurns() > 0)) {
                movesById.put(u.getId(), RLTensorBuilder.computeCanonicalMoves(game, u));
            }
        }

        // Determine selectable units (explicit `selectable_ids` or eligible owned units)
        List<Entity> selectable = new ArrayList<>();
        if (req.get("selectable_ids") instanceof List<?> selIds && !selIds.isEmpty()) {
            Set<Integer> selSet = new HashSet<>();
            for (Object sid : selIds) {
                if (sid instanceof Number n) selSet.add(n.intValue());
            }
            for (Entity u : roster.units) {
                if (RLTensorBuilder.isFriendly(u, localPlayer)) {
                    boolean isSel = selSet.contains(u.getId()) && RLTensorBuilder.isUnitAlive(u);
                    u.setDone(!isSel);
                    if (isSel) {
                        selectable.add(u);
                    }
                }
            }
        } else {
            for (Entity u : roster.units) {
                if (RLTensorBuilder.isFriendly(u, localPlayer)
                        && RLTensorBuilder.isEligibleForCurrentPhase(game, roster, u)) {
                    selectable.add(u);
                }
            }
        }

        Map<String, Object> topology = RLTensorBuilder.buildTopologyPayload(game.getBoard());
        Map<String, Object> stateMap = RLTensorBuilder.buildStatePayload(
                game, roster, localPlayer, turnCounter, lastKnownPos, movesById, initWinnerIsMe, initBvOverride);

        RLActionMask maskData = new RLActionMask();
        maskData.selectable_entities = RLTensorBuilder.extractSelectableIndices(roster, selectable);
        if (gp == GamePhase.DEPLOYMENT) {
            List<RLActionMask.RLPathMask> pmOut = new ArrayList<>();
            RLTensorBuilder.buildDeploymentMask(game, roster, selectable, pmOut);
            maskData.valid_paths = pmOut;
        } else if (gp == GamePhase.MOVEMENT) {
            List<RLActionMask.RLPathMask> pmOut = new ArrayList<>();
            RLTensorBuilder.buildMovementMask(roster, selectable, movesById, pmOut);
            maskData.valid_paths = pmOut;
        } else if (gp == GamePhase.FIRING) {
            maskData.valid_twists = RLTensorBuilder.buildFiringMask(game, roster, selectable);
        } else if (gp == GamePhase.PHYSICAL) {
            maskData.valid_targets = RLTensorBuilder.buildPhysicalMask(game, roster, selectable);
        }

        Map<String, Object> stepPayload = new LinkedHashMap<>();
        stepPayload.put("schema_version", RLTensorBuilder.SCHEMA_VERSION);
        stepPayload.put("context", context);
        stepPayload.put("state", stateMap);
        stepPayload.put("mask", maskData);
        stepPayload.put("rewards", Map.of(
                "bv1", 0.0, "bv2", 0.0, "alive_bv1", 0.0, "alive_bv2", 0.0,
                "initial_bv1", 0.0, "initial_bv2", 0.0, "vp1", 0.0, "vp2", 0.0));

        Map<String, Object> res = okMap();
        res.put("topology", topology);
        res.put("payload", stepPayload);
        return res;
    }
}
