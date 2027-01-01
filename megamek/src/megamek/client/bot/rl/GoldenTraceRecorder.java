/*
 * Copyright (c) 2026 - The MegaMek RL Integration Team. All Rights Reserved.
 *
 * This file is part of MegaMek.
 */
package megamek.client.bot.rl;

import java.io.File;
import java.io.IOException;
import java.net.ServerSocket;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.Vector;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

import megamek.client.HeadlessClient;
import megamek.client.bot.BotClient;
import megamek.client.bot.PhysicalOption;
import megamek.client.bot.princess.BehaviorSettings;
import megamek.client.bot.princess.Princess;
import megamek.common.Hex;
import megamek.common.Player;
import megamek.common.actions.EntityAction;
import megamek.common.board.Board;
import megamek.common.board.BoardLocation;
import megamek.common.board.Coords;
import megamek.common.compute.Compute;
import megamek.common.enums.GamePhase;
import megamek.common.equipment.EquipmentType;
import megamek.common.event.player.GamePlayerChatEvent;
import megamek.common.force.Force;
import megamek.common.game.Game;
import megamek.common.game.IGame;
import megamek.common.loaders.MekFileParser;
import megamek.common.moves.MovePath;
import megamek.common.net.enums.PacketCommand;
import megamek.common.net.packets.Packet;
import megamek.common.options.OptionsConstants;
import megamek.common.units.Entity;
import megamek.common.units.Terrains;
import megamek.server.Server;
import megamek.server.totalWarfare.TWGameManager;

/**
 * Layer 3 Golden Trace Recorder &amp; Deterministic Self-Replay Verifier.
 *
 * <p><b>Record Mode ({@code --record}):</b> Runs a headless IntroTech 3025 Princess-vs-Princess
 * match under {@link TapeMMRandom} isolated to MegaMek's {@code "Packet Pump"} thread, capturing
 * every {@code ENTITY_MOVE}, {@code ENTITY_ATTACK} (with live {@code ToHitData} breakdowns),
 * and phase resolution with exact {@code pre_state}, RNG tape slice, and {@code post_state}.
 *
 * <p><b>Self-Replay Mode ({@code --replay}):</b> Hydrates the exact same board, units, initial
 * placement, and {@link TapeMMRandom} in {@code REPLAY} mode, connects two lightweight
 * {@link ReplayBotClient}s feeding back the recorded actions, and verifies bit-exact 0-diff
 * equality against the recorded trace before a single line of Rust rules exists.
 */
public class GoldenTraceRecorder {

    private static final ObjectMapper MAPPER = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
    private static final String P1_NAME = "Princess_Alpha";
    private static final String P2_NAME = "Princess_Beta";
    private static final String HOST_NAME = "RL_Host";

    /**
     * {@link TWGameManager} subclass executing strictly on the {@code "Packet Pump"} thread.
     * Unpauses {@link TapeMMRandom} when exiting {@code LOUNGE} and captures every move, attack,
     * and phase-end transition with exact pre/post states and RNG tape slices.
     */
    private static final class RecordingTWGameManager extends TWGameManager {
        private final TapeMMRandom tape;
        private final Board fixedBoard;
        private final List<Map<String, Object>> events = new ArrayList<>();
        private int stepCounter = 0;
        private int phaseEndDepth = 0;
        private boolean gameplayStarted = false;

        RecordingTWGameManager(TapeMMRandom tape, Board fixedBoard) {
            this.tape = tape;
            this.fixedBoard = fixedBoard;
        }

        List<Map<String, Object>> getEvents() {
            return events;
        }

        @Override
        public void applyBoardSettings() {
            if (fixedBoard != null) {
                getGame().setBoard(fixedBoard);
            } else {
                super.applyBoardSettings();
            }
        }

        @Override
        public void autoSave() {
            // Disabled during trace recording/replay
        }

        @Override
        public void handlePacket(int connId, Packet packet) {
            if (packet == null) {
                super.handlePacket(connId, packet);
                return;
            }
            PacketCommand cmd = packet.command();
            if (cmd == PacketCommand.ENTITY_MOVE || cmd == PacketCommand.ENTITY_ATTACK) {
                Game g = getGame();
                int round = g.getRoundCount();
                String phaseName = g.getPhase() != null ? g.getPhase().name() : "UNKNOWN";
                int entityId;
                Object serializedAction;
                try {
                    entityId = packet.getIntValue(0);
                    Entity entity = g.getEntity(entityId);
                    if (cmd == PacketCommand.ENTITY_MOVE) {
                        MovePath mp = packet.getMovePath(1);
                        if (mp != null) {
                            mp.setGame(g);
                            mp.setEntity(entity);
                        }
                        serializedAction = ParityStateSerializer.serializeMovePath(g, mp);
                    } else {
                        List<EntityAction> actionList = packet.getEntityActionList(1);
                        serializedAction = ParityStateSerializer.serializeEntityActions(g, entity, actionList, true);
                    }
                } catch (Exception ex) {
                    throw new RuntimeException("Failed to inspect packet " + cmd + " for trace recording", ex);
                }

                Player player = g.getPlayer(connId);
                Map<String, Object> preState = ParityStateSerializer.serializeGameState(g);

                int rngStart = tape.getIntCursor();
                int floatStart = tape.getFloatCursor();

                super.handlePacket(connId, packet);

                int rngEnd = tape.getIntCursor();
                int floatEnd = tape.getFloatCursor();
                Map<String, Object> postState = ParityStateSerializer.serializeGameState(g);

                Map<String, Object> ev = new LinkedHashMap<>();
                ev.put("step_index", stepCounter++);
                ev.put("kind", cmd == PacketCommand.ENTITY_MOVE ? "MOVE" : "ATTACK");
                ev.put("round", round);
                ev.put("phase", phaseName);
                ev.put("entity_id", entityId);
                ev.put("player_name", player != null ? player.getName() : "UNKNOWN");
                ev.put("rng_start", rngStart);
                ev.put("rng_end", rngEnd);
                ev.put("float_start", floatStart);
                ev.put("float_end", floatEnd);
                ev.put("rng_slice", tape.sliceIntTape(rngStart, rngEnd));
                ev.put("action", serializedAction);
                ev.put("pre_state", preState);
                ev.put("post_state", postState);
                events.add(ev);
                return;
            }
            super.handlePacket(connId, packet);
        }

        @Override
        protected void endCurrentPhase() {
            Game g = getGame();
            GamePhase fromPhase = g.getPhase();
            if (!gameplayStarted && fromPhase == GamePhase.LOUNGE) {
                gameplayStarted = true;
                tape.setPaused(false);
            }

            boolean recordOuter = (phaseEndDepth == 0) && gameplayStarted;
            phaseEndDepth++;
            int fromRound = g.getRoundCount();
            Map<String, Object> preState = recordOuter ? ParityStateSerializer.serializeGameState(g) : null;
            int rngStart = recordOuter ? tape.getIntCursor() : 0;
            int floatStart = recordOuter ? tape.getFloatCursor() : 0;

            try {
                super.endCurrentPhase();
            } finally {
                phaseEndDepth--;
            }

            if (recordOuter) {
                int rngEnd = tape.getIntCursor();
                int floatEnd = tape.getFloatCursor();
                GamePhase toPhase = g.getPhase();
                int toRound = g.getRoundCount();

                boolean interestingPhase = fromPhase == GamePhase.LOUNGE
                        || fromPhase == GamePhase.INITIATIVE
                        || fromPhase == GamePhase.MOVEMENT
                        || fromPhase == GamePhase.FIRING
                        || fromPhase == GamePhase.PHYSICAL
                        || fromPhase == GamePhase.INFANTRY_VS_INFANTRY_COMBAT
                        || fromPhase == GamePhase.END
                        || rngEnd > rngStart
                        || floatEnd > floatStart;

                if (interestingPhase) {
                    Map<String, Object> ev = new LinkedHashMap<>();
                    ev.put("step_index", stepCounter++);
                    ev.put("kind", "PHASE_END");
                    ev.put("from_round", fromRound);
                    ev.put("from_phase", fromPhase != null ? fromPhase.name() : "UNKNOWN");
                    ev.put("to_round", toRound);
                    ev.put("to_phase", toPhase != null ? toPhase.name() : "UNKNOWN");
                    ev.put("rng_start", rngStart);
                    ev.put("rng_end", rngEnd);
                    ev.put("float_start", floatStart);
                    ev.put("float_end", floatEnd);
                    ev.put("rng_slice", tape.sliceIntTape(rngStart, rngEnd));
                    ev.put("pre_state", preState);
                    ev.put("post_state", ParityStateSerializer.serializeGameState(g));
                    events.add(ev);
                }
            }
        }
    }

    /**
     * Minimal deterministic {@link BotClient} that replays the exact recorded {@code MOVE} and
     * {@code ATTACK} actions for one player from a Golden Trace JSON file.
     */
    private static final class ReplayBotClient extends BotClient {
        private final Deque<Map<String, Object>> actionQueue;

        ReplayBotClient(String playerName, String host, int port, List<Map<String, Object>> playerActions) {
            super(playerName, host, port);
            this.actionQueue = new ArrayDeque<>(playerActions);
        }

        private synchronized Map<String, Object> popNextExpected(String expectedKind, String expectedPhase) {
            Map<String, Object> next = actionQueue.pollFirst();
            if (next == null) {
                throw new IllegalStateException("ReplayBotClient[" + getName()
                        + "] ran out of recorded actions expecting " + expectedKind + " in phase " + expectedPhase);
            }
            String actualKind = (String) next.get("kind");
            String actualPhase = (String) next.get("phase");
            if (!expectedKind.equals(actualKind) || !expectedPhase.equals(actualPhase)) {
                throw new IllegalStateException("ReplayBotClient[" + getName()
                        + "] action queue desync: expected (" + expectedKind + ", " + expectedPhase
                        + ") at round " + game.getRoundCount()
                        + ", got (" + actualKind + ", " + actualPhase + ") at recorded round " + next.get("round"));
            }
            return next;
        }

        @Override
        public void initialize() {}

        @Override
        protected void processChat(GamePlayerChatEvent ge) {}

        @Override
        protected void initMovement() {}

        @Override
        protected void initFiring() {}

        @Override
        @SuppressWarnings("unchecked")
        protected MovePath calculateMoveTurn() {
            Map<String, Object> ev = popNextExpected("MOVE", "MOVEMENT");
            int entityId = ((Number) ev.get("entity_id")).intValue();
            Entity entity = game.getEntity(entityId);
            if (entity == null) {
                throw new IllegalStateException("ReplayBotClient: entity not found for MOVE: " + entityId);
            }
            return ParityStateSerializer.reconstructMovePath(game, entity, (Map<String, Object>) ev.get("action"));
        }

        @Override
        @SuppressWarnings("unchecked")
        protected MovePath continueMovementFor(Entity entity) {
            Map<String, Object> ev = popNextExpected("MOVE", "MOVEMENT");
            return ParityStateSerializer.reconstructMovePath(game, entity, (Map<String, Object>) ev.get("action"));
        }

        @Override
        @SuppressWarnings("unchecked")
        protected void calculateFiringTurn() {
            Map<String, Object> ev = popNextExpected("ATTACK", "FIRING");
            int entityId = ((Number) ev.get("entity_id")).intValue();
            List<Map<String, Object>> actList = (List<Map<String, Object>>) ev.get("action");
            Vector<EntityAction> actions = ParityStateSerializer.reconstructEntityActions(game, entityId, actList);
            sendAttackData(entityId, actions);
        }

        @Override
        @SuppressWarnings("unchecked")
        protected PhysicalOption calculatePhysicalTurn() {
            Map<String, Object> ev = popNextExpected("ATTACK", "PHYSICAL");
            int entityId = ((Number) ev.get("entity_id")).intValue();
            Entity attacker = game.getEntity(entityId);
            List<Map<String, Object>> actList = (List<Map<String, Object>>) ev.get("action");
            Vector<EntityAction> actions = ParityStateSerializer.reconstructEntityActions(game, entityId, actList);
            return new PhysicalOption(attacker) {
                @Override
                public Vector<EntityAction> getVector() {
                    return actions;
                }
            };
        }

        @Override
        public void setBehaviorSettings(megamek.client.bot.princess.BehaviorSettings behaviorSettings) {}

        @Override
        protected void calculateDeployment() {
            sendDone(true);
        }

        @Override
        protected void calculatePreEndDeclarationsTurn() {
            int eid = game.getFirstEntityNum(getMyTurn());
            if (eid != Entity.NONE) {
                sendAttackData(eid, new Vector<>(0));
            }
            sendDone(true);
        }

        protected void calculateInfantryVsInfantryCombatTurn() {
            int eid = game.getFirstEntityNum(getMyTurn());
            if (eid != Entity.NONE) {
                sendAttackData(eid, new Vector<>(0));
            }
            sendDone(true);
        }

        @Override
        protected Vector<BoardLocation> calculateArtyAutoHitHexes() {
            return new Vector<>();
        }

        @Override
        protected void checkMorale() {}

        @Override
        protected void postMovementProcessing() {}

        @Override
        public void changePhase(GamePhase phase) {
            super.changePhase(phase);
            if (phase != null && phase.isDeployment()) {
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
    }

    /**
     * Princess subclass that prevents fleeing/withdrawal and keeps off-board path truncation safe.
     */
    private static final class CleanPrincess extends Princess {
        CleanPrincess(String name, String host, int port) throws Exception {
            super(name, host, port);
            BehaviorSettings bs = getBehaviorSettings().getCopy();
            bs.setAutoFlee(false);
            bs.setForcedWithdrawal(false);
            setBehaviorSettings(bs);
        }

        @Override
        protected MovePath continueMovementFor(Entity entity) {
            try {
                MovePath path = super.continueMovementFor(entity);
                if (path != null) {
                    var steps = path.getStepVector();
                    int badIndex = -1;
                    for (int i = 0; i < steps.size(); i++) {
                        Board b = getGame().getBoard(steps.get(i).getBoardId());
                        if (b == null || steps.get(i).getPosition() == null || !b.contains(steps.get(i).getPosition())) {
                            badIndex = i;
                            break;
                        }
                    }
                    if (badIndex != -1) {
                        int toRemove = steps.size() - badIndex;
                        for (int i = 0; i < toRemove; i++) {
                            path.removeLastStep();
                        }
                    }
                }
                return path;
            } catch (Exception e) {
                return new MovePath(getGame(), entity);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        Thread.setDefaultUncaughtExceptionHandler((t, e) -> {
            System.err.println("Uncaught exception in thread " + t.getName() + ": " + e);
            e.printStackTrace(System.err);
        });

        EquipmentType.initializeTypes();

        boolean recordMode = false;
        String replayTracePath = null;
        String outPath = null;
        String verifyOutPath = null;
        String boardPath = null;
        String p1MeksArg = null;
        String p2MeksArg = null;
        long seed = 42L;
        int maxRounds = 12;
        int port = -1;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--record" -> recordMode = true;
                case "--replay" -> replayTracePath = args[++i];
                case "--out" -> outPath = args[++i];
                case "--verify-out" -> verifyOutPath = args[++i];
                case "--board" -> boardPath = args[++i];
                case "--p1" -> p1MeksArg = args[++i];
                case "--p2" -> p2MeksArg = args[++i];
                case "--seed" -> seed = Long.parseLong(args[++i]);
                case "--max-rounds" -> maxRounds = Integer.parseInt(args[++i]);
                case "--port" -> port = Integer.parseInt(args[++i]);
                default -> throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }

        if (port <= 0) {
            port = findFreePort();
        }

        if (recordMode) {
            if (boardPath == null || p1MeksArg == null || p2MeksArg == null || outPath == null) {
                throw new IllegalArgumentException(
                        "Record mode requires --board, --p1, --p2, and --out");
            }
            List<String> p1Meks = splitCsv(p1MeksArg);
            List<String> p2Meks = splitCsv(p2MeksArg);
            runRecord(seed, boardPath, p1Meks, p2Meks, maxRounds, port, outPath);
        } else if (replayTracePath != null) {
            runReplayAndVerify(replayTracePath, port, verifyOutPath);
        } else {
            throw new IllegalArgumentException("Specify either --record or --replay <trace.json>");
        }
        System.exit(0);
    }

    private static int findFreePort() throws IOException {
        try (ServerSocket ss = new ServerSocket(0)) {
            return ss.getLocalPort();
        }
    }

    private static List<String> splitCsv(String s) {
        List<String> out = new ArrayList<>();
        for (String part : s.split(",")) {
            String trimmed = part.trim();
            if (!trimmed.isEmpty()) {
                out.add(trimmed);
            }
        }
        return out;
    }

    private static List<Map<String, Object>> computeInitialUnits(long seed,
                                                                 Board board,
                                                                 List<String> p1Meks,
                                                                 List<String> p2Meks) {
        Random placementRng = new Random(seed ^ 0x9E3779B97F4A7C15L);
        Set<Coords> occupied = new HashSet<>();
        List<Map<String, Object>> units = new ArrayList<>();
        int nextId = 0;

        for (String mtf : p1Meks) {
            int p1MinX = Math.min(2, board.getWidth() - 1);
            int p1MaxX = Math.min(4, board.getWidth() - 1);
            Coords pos = pickStartHex(board, placementRng, occupied, p1MinX, p1MaxX);
            occupied.add(pos);
            Map<String, Object> u = new LinkedHashMap<>();
            u.put("id", nextId++);
            u.put("player_idx", 0);
            u.put("team", 1);
            u.put("mtf", mtf);
            u.put("x", pos.getX());
            u.put("y", pos.getY());
            u.put("facing", 2);
            u.put("gunnery", 4);
            u.put("piloting", 5);
            units.add(u);
        }
        for (String mtf : p2Meks) {
            int p2MinX = Math.max(0, board.getWidth() - 5);
            int p2MaxX = Math.max(0, board.getWidth() - 3);
            Coords pos = pickStartHex(board, placementRng, occupied, p2MinX, p2MaxX);
            occupied.add(pos);
            Map<String, Object> u = new LinkedHashMap<>();
            u.put("id", nextId++);
            u.put("player_idx", 1);
            u.put("team", 2);
            u.put("mtf", mtf);
            u.put("x", pos.getX());
            u.put("y", pos.getY());
            u.put("facing", 5);
            u.put("gunnery", 4);
            u.put("piloting", 5);
            units.add(u);
        }
        return units;
    }

    private static Coords pickStartHex(Board board, Random rng, Set<Coords> occupied, int minX, int maxX) {
        int h = board.getHeight();
        for (int attempt = 0; attempt < 500; attempt++) {
            int x = minX + rng.nextInt(maxX - minX + 1);
            int y = rng.nextInt(h);
            Coords c = new Coords(x, y);
            if (occupied.contains(c)) {
                continue;
            }
            Hex hex = board.getHex(c);
            if (hex == null) {
                continue;
            }
            if (hex.containsTerrain(Terrains.WATER) || hex.containsTerrain(Terrains.IMPASSABLE)) {
                continue;
            }
            return c;
        }
        // Fallback: any unoccupied in-bounds hex
        for (int x = minX; x <= maxX; x++) {
            for (int y = 0; y < h; y++) {
                Coords c = new Coords(x, y);
                if (!occupied.contains(c) && board.getHex(c) != null) {
                    return c;
                }
            }
        }
        throw new IllegalStateException("Unable to find unoccupied start hex");
    }

    private static void runRecord(long seed,
                                  String boardPath,
                                  List<String> p1Meks,
                                  List<String> p2Meks,
                                  int maxRounds,
                                  int port,
                                  String outPath) throws Exception {
        Board board = new Board();
        board.load(new File(boardPath));
        List<Map<String, Object>> initialUnits = computeInitialUnits(seed, board, p1Meks, p2Meks);

        TapeMMRandom tape = TapeMMRandom.record(seed, "Packet Pump");
        tape.setPaused(true);
        Compute.setRNG(tape);

        RecordingTWGameManager gm = new RecordingTWGameManager(tape, board);
        Server server = new Server(null, port, gm, false, "", null, true);

        HeadlessClient watcher = new HeadlessClient(HOST_NAME, "localhost", port);
        watcher.setSendDoneOnVictoryAutomatically(false);
        watcher.connect();
        waitForPlayer(gm.getGame(), HOST_NAME);

        CleanPrincess p1 = new CleanPrincess(P1_NAME, "localhost", port);
        p1.connect();
        waitForPlayer(gm.getGame(), P1_NAME);

        CleanPrincess p2 = new CleanPrincess(P2_NAME, "localhost", port);
        p2.connect();
        waitForPlayer(gm.getGame(), P2_NAME);

        try {
            runMatchLifecycle(server, gm, watcher, p1, p2, board, initialUnits, maxRounds);

            Map<String, Object> trace = new LinkedHashMap<>();
            trace.put("schema_version", "1.5");
            trace.put("seed", seed);
            trace.put("board_path", boardPath);
            trace.put("board_width", board.getWidth());
            trace.put("board_height", board.getHeight());
            trace.put("max_rounds", maxRounds);
            trace.put("initial_units", initialUnits);
            trace.put("rng_int_tape", tape.getIntTape());
            trace.put("rng_float_tape", tape.getFloatTape());
            trace.put("events", gm.getEvents());
            trace.put("final_state", ParityStateSerializer.serializeGameState(gm.getGame()));

            File outFile = new File(outPath);
            if (outFile.getParentFile() != null) {
                outFile.getParentFile().mkdirs();
            }
            MAPPER.writeValue(outFile, trace);
            System.out.println("GoldenTraceRecorder: Recorded " + gm.getEvents().size()
                    + " events (" + tape.getIntTapeSize() + " RNG ints) to " + outFile.getAbsolutePath());
        } finally {
            safeShutdown(server, watcher, p1, p2);
        }
    }

    @SuppressWarnings("unchecked")
    private static void runReplayAndVerify(String tracePath, int port, String verifyOutPath) throws Exception {
        Map<String, Object> recorded = MAPPER.readValue(new File(tracePath), new TypeReference<>() {});
        String boardPath = (String) recorded.get("board_path");
        int maxRounds = ((Number) recorded.get("max_rounds")).intValue();
        List<Map<String, Object>> initialUnits = (List<Map<String, Object>>) recorded.get("initial_units");
        List<List<Number>> rawIntTape = (List<List<Number>>) recorded.get("rng_int_tape");
        List<Number> rawFloatTape = (List<Number>) recorded.get("rng_float_tape");
        List<Map<String, Object>> recordedEvents = (List<Map<String, Object>>) recorded.get("events");

        List<int[]> intTape = new ArrayList<>(rawIntTape.size());
        for (List<Number> pair : rawIntTape) {
            intTape.add(new int[] { pair.get(0).intValue(), pair.get(1).intValue() });
        }
        List<Float> floatTape = new ArrayList<>();
        if (rawFloatTape != null) {
            for (Number f : rawFloatTape) {
                floatTape.add(f.floatValue());
            }
        }

        List<Map<String, Object>> p1Actions = new ArrayList<>();
        List<Map<String, Object>> p2Actions = new ArrayList<>();
        for (Map<String, Object> ev : recordedEvents) {
            String kind = (String) ev.get("kind");
            if ("MOVE".equals(kind) || "ATTACK".equals(kind)) {
                String pname = (String) ev.get("player_name");
                if (P1_NAME.equals(pname)) {
                    p1Actions.add(ev);
                } else if (P2_NAME.equals(pname)) {
                    p2Actions.add(ev);
                }
            }
        }

        Board board = new Board();
        board.load(new File(boardPath));

        TapeMMRandom tape = TapeMMRandom.replay(intTape, floatTape, "Packet Pump");
        tape.setPaused(true);
        Compute.setRNG(tape);

        RecordingTWGameManager gm = new RecordingTWGameManager(tape, board);
        Server server = new Server(null, port, gm, false, "", null, true);

        HeadlessClient watcher = new HeadlessClient(HOST_NAME, "localhost", port);
        watcher.setSendDoneOnVictoryAutomatically(false);
        watcher.connect();
        waitForPlayer(gm.getGame(), HOST_NAME);

        ReplayBotClient p1 = new ReplayBotClient(P1_NAME, "localhost", port, p1Actions);
        p1.connect();
        waitForPlayer(gm.getGame(), P1_NAME);

        ReplayBotClient p2 = new ReplayBotClient(P2_NAME, "localhost", port, p2Actions);
        p2.connect();
        waitForPlayer(gm.getGame(), P2_NAME);

        try {
            runMatchLifecycle(server, gm, watcher, p1, p2, board, initialUnits, maxRounds);

            List<Map<String, Object>> replayedEvents = gm.getEvents();
            Map<String, Object> report = compareTraces(recordedEvents, replayedEvents,
                    intTape.size(), tape.getIntCursor(),
                    (Map<String, Object>) recorded.get("final_state"),
                    ParityStateSerializer.serializeGameState(gm.getGame()));

            if (verifyOutPath != null) {
                File rf = new File(verifyOutPath);
                if (rf.getParentFile() != null) {
                    rf.getParentFile().mkdirs();
                }
                MAPPER.writeValue(rf, report);
            }
            System.out.println(MAPPER.writeValueAsString(report));
            if (!Boolean.TRUE.equals(report.get("passed"))) {
                System.err.println("GoldenTraceRecorder SELF-REPLAY FAILED: " + report.get("first_divergence"));
                System.exit(2);
            }
        } finally {
            safeShutdown(server, watcher, p1, p2);
        }
    }

    private static Player waitForPlayer(Game game, String playerName) throws InterruptedException {
        for (int attempt = 0; attempt < 150; attempt++) {
            for (Player p : game.getPlayersList()) {
                if (playerName.equals(p.getName())) {
                    return p;
                }
            }
            Thread.sleep(50);
        }
        throw new IllegalStateException("Player '" + playerName + "' did not appear in server lobby");
    }

    private static void runMatchLifecycle(Server server,
                                          RecordingTWGameManager gm,
                                          HeadlessClient watcher,
                                          BotClient p1,
                                          BotClient p2,
                                          Board board,
                                          List<Map<String, Object>> initialUnits,
                                          int maxRounds) throws Exception {
        for (int i = 0; i < 60 && (p1.getLocalPlayer() == null || p2.getLocalPlayer() == null); i++) {
            Thread.sleep(50);
        }
        if (p1.getLocalPlayer() != null) {
            p1.getLocalPlayer().setTeam(1);
        }
        if (p2.getLocalPlayer() != null) {
            p2.getLocalPlayer().setTeam(2);
        }
        watcher.sendPlayerInfo();
        p1.sendPlayerInfo();
        p2.sendPlayerInfo();

        Game game = gm.getGame();
        Player player1 = waitForPlayer(game, P1_NAME);
        Player player2 = waitForPlayer(game, P2_NAME);

        // Wait briefly for PLAYER_UPDATE packets to settle, then enforce canonical teams on server
        for (int i = 0; i < 40 && (player1.getTeam() != 1 || player2.getTeam() != 2); i++) {
            Thread.sleep(50);
        }
        player1.setTeam(1);
        player2.setTeam(2);

        game.setBoard(board);
        game.getOptions().getOption(OptionsConstants.RULES_SYSTEM).setValue(OptionsConstants.RULES_TW);
        game.initializeRulesManager(OptionsConstants.RULES_TW);
        game.getOptions().getOption(OptionsConstants.VICTORY_USE_GAME_TURN_LIMIT).setValue(true);
        game.getOptions().getOption(OptionsConstants.VICTORY_GAME_TURN_LIMIT).setValue(maxRounds);
        game.getOptions().getOption(OptionsConstants.BASE_MAX_NUMBER_ROUND_SAVES).setValue(0);

        Force f1 = Force.createToplevelForce("Force Alpha", player1);
        Force f2 = Force.createToplevelForce("Force Beta", player2);
        int f1Id = game.getForces().addTopLevelForce(f1, player1);
        int f2Id = game.getForces().addTopLevelForce(f2, player2);
        player1.setTeam(1);
        player2.setTeam(2);

        List<Map<String, Object>> sortedUnits = new ArrayList<>(initialUnits);
        sortedUnits.sort(Comparator.comparingInt(u -> ((Number) u.get("id")).intValue()));

        for (Map<String, Object> us : sortedUnits) {
            String mtf = (String) us.get("mtf");
            Entity ent = new MekFileParser(new File(mtf)).getEntity();
            int unitId = ((Number) us.get("id")).intValue();
            int playerIdx = ((Number) us.get("player_idx")).intValue();
            Player owner = playerIdx == 0 ? player1 : player2;
            int forceId = playerIdx == 0 ? f1Id : f2Id;

            ent.setId(unitId);
            ent.setOwner(owner);
            ent.setDeployed(true);
            int x = ((Number) us.get("x")).intValue();
            int y = ((Number) us.get("y")).intValue();
            int facing = ((Number) us.get("facing")).intValue();
            ent.setPosition(new Coords(x, y));
            ent.setFacing(facing);
            ent.setSecondaryFacing(facing, false);
            if (ent.getCrew() != null) {
                ent.getCrew().setGunnery(((Number) us.get("gunnery")).intValue(), 0);
                ent.getCrew().setPiloting(((Number) us.get("piloting")).intValue(), 0);
            }
            game.addEntity(ent);
            game.getForces().addEntity(ent, forceId);
        }

        gm.send(new Packet(PacketCommand.SENDING_GAME_SETTINGS, game.getOptions()));
        gm.send(gm.createFullEntitiesPacket());
        gm.send(new Packet(PacketCommand.SENDING_BOARD, new HashMap<>(game.getBoards())));
        Thread.sleep(300);

        int lobbyTicks = 0;
        while (server.getGame().getPhase().isLounge() || server.getGame().getPhase().isExchange()) {
            p1.sendDone(true);
            p2.sendDone(true);
            watcher.sendDone(true);
            Thread.sleep(200);
            if (++lobbyTicks > 150) {
                throw new IllegalStateException("Timed out waiting to leave LOUNGE");
            }
        }

        long lastEventChange = System.currentTimeMillis();
        int lastCount = 0;
        while (true) {
            IGame g = server.getGame();
            if (g == null) {
                break;
            }
            GamePhase phase = g.getPhase();
            if (phase == null || phase.isVictory() || phase.isLounge() || !watcher.isConnected()) {
                break;
            }
            int currentCount = gm.getEvents().size();
            if (currentCount != lastCount) {
                lastCount = currentCount;
                lastEventChange = System.currentTimeMillis();
            } else if (System.currentTimeMillis() - lastEventChange > 120_000) {
                throw new IllegalStateException("Match stalled in phase " + phase + " round " + g.getCurrentRound());
            }
            Thread.sleep(100);
        }
        Thread.sleep(250);
    }

    private static Map<String, Object> compareTraces(List<Map<String, Object>> recordedEvents,
                                                     List<Map<String, Object>> replayedEvents,
                                                     int expectedRngInts,
                                                     int actualRngInts,
                                                     Map<String, Object> recordedFinalState,
                                                     Map<String, Object> replayedFinalState) throws Exception {
        Map<String, Object> report = new LinkedHashMap<>();
        report.put("recorded_event_count", recordedEvents.size());
        report.put("replayed_event_count", replayedEvents.size());
        report.put("expected_rng_ints", expectedRngInts);
        report.put("actual_rng_ints", actualRngInts);

        ObjectMapper canonical = new ObjectMapper();
        int minLen = Math.min(recordedEvents.size(), replayedEvents.size());
        Map<String, Object> firstDiff = null;

        for (int i = 0; i < minLen; i++) {
            Map<String, Object> rec = recordedEvents.get(i);
            Map<String, Object> rep = replayedEvents.get(i);

            String recKind = String.valueOf(rec.get("kind"));
            String repKind = String.valueOf(rep.get("kind"));
            String recPreJson = canonical.writeValueAsString(rec.get("pre_state"));
            String repPreJson = canonical.writeValueAsString(rep.get("pre_state"));
            String recPostJson = canonical.writeValueAsString(rec.get("post_state"));
            String repPostJson = canonical.writeValueAsString(rep.get("post_state"));
            String recRngJson = canonical.writeValueAsString(rec.get("rng_slice"));
            String repRngJson = canonical.writeValueAsString(rep.get("rng_slice"));

            if (!recKind.equals(repKind)
                    || !recPreJson.equals(repPreJson)
                    || !recPostJson.equals(repPostJson)
                    || !recRngJson.equals(repRngJson)) {
                firstDiff = new LinkedHashMap<>();
                firstDiff.put("step_index", i);
                firstDiff.put("recorded_kind", recKind);
                firstDiff.put("replayed_kind", repKind);
                firstDiff.put("pre_state_equal", recPreJson.equals(repPreJson));
                firstDiff.put("post_state_equal", recPostJson.equals(repPostJson));
                firstDiff.put("rng_slice_equal", recRngJson.equals(repRngJson));
                firstDiff.put("recorded_event", rec);
                firstDiff.put("replayed_event", rep);
                break;
            }
        }

        boolean countsEqual = recordedEvents.size() == replayedEvents.size();
        boolean rngExhaustedExactly = expectedRngInts == actualRngInts;
        boolean finalStateEqual = canonical.writeValueAsString(recordedFinalState)
                .equals(canonical.writeValueAsString(replayedFinalState));

        if (firstDiff == null && (!countsEqual || !rngExhaustedExactly || !finalStateEqual)) {
            firstDiff = new LinkedHashMap<>();
            firstDiff.put("step_index", minLen);
            firstDiff.put("counts_equal", countsEqual);
            firstDiff.put("rng_exhausted_exactly", rngExhaustedExactly);
            firstDiff.put("final_state_equal", finalStateEqual);
        }

        report.put("counts_equal", countsEqual);
        report.put("rng_exhausted_exactly", rngExhaustedExactly);
        report.put("final_state_equal", finalStateEqual);
        report.put("passed", firstDiff == null);
        report.put("first_divergence", firstDiff);
        return report;
    }

    private static void safeShutdown(Server server, HeadlessClient watcher, BotClient p1, BotClient p2) {
        try {
            if (p1 != null) p1.die();
        } catch (Throwable ignored) {}
        try {
            if (p2 != null) p2.die();
        } catch (Throwable ignored) {}
        try {
            if (watcher != null) watcher.die();
        } catch (Throwable ignored) {}
        try {
            if (server != null) server.die();
        } catch (Throwable ignored) {}
    }
}
