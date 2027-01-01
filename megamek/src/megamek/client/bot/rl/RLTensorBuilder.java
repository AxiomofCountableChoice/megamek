/*
 * Copyright (c) 2026 - The MegaMek RL Integration Team. All Rights Reserved.
 *
 * This file is part of MegaMek.
 */
package megamek.client.bot.rl;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import megamek.client.bot.PhysicalOption;
import megamek.client.bot.princess.FireControl;
import megamek.common.CriticalSlot;
import megamek.common.Hex;
import megamek.common.HexTarget;
import megamek.common.LosEffects;
import megamek.common.Player;
import megamek.common.Team;
import megamek.common.ToHitData;
import megamek.common.actions.EntityAction;
import megamek.common.actions.KickAttackAction;
import megamek.common.actions.PunchAttackAction;
import megamek.common.actions.PushAttackAction;
import megamek.common.actions.WeaponAttackAction;
import megamek.common.battleArmor.BattleArmor;
import megamek.common.board.Board;
import megamek.common.board.Coords;
import megamek.common.compute.Compute;
import megamek.common.compute.ComputeArc;
import megamek.common.enums.GamePhase;
import megamek.common.enums.MoveStepType;
import megamek.common.equipment.AmmoMounted;
import megamek.common.equipment.AmmoType;
import megamek.common.equipment.MiscType;
import megamek.common.equipment.Mounted;
import megamek.common.equipment.WeaponMounted;
import megamek.common.equipment.WeaponType;
import megamek.common.game.Game;
import megamek.common.game.InitiativeRoll;
import megamek.common.moves.MovePath;
import megamek.common.moves.MoveStep;
import megamek.common.options.OptionsConstants;
import megamek.common.pathfinder.MovePathFinder;
import megamek.common.pathfinder.MovePathRelaxer;
import megamek.common.pathfinder.NextStepsAdjacencyMap;
import megamek.common.pathfinder.ShortestPathFinder;
import megamek.common.pathfinder.filters.MovePathLegalityFilter;
import megamek.common.pathfinder.filters.MovePathLengthFilter;
import megamek.common.rolls.TargetRoll;
import megamek.common.units.BipedMek;
import megamek.common.units.EjectedCrew;
import megamek.common.units.Entity;
import megamek.common.units.EntityMovementMode;
import megamek.common.units.EntityMovementType;
import megamek.common.units.IAero;
import megamek.common.units.Infantry;
import megamek.common.units.Mek;
import megamek.common.units.Tank;
import megamek.common.units.Targetable;
import megamek.common.units.Terrains;
import megamek.common.weapons.attacks.InfantryAttack;
import megamek.common.weapons.infantry.InfantryWeapon;

/**
 * Canonical Shared StateGraph &amp; Canonical Action-Mask Builder conforming strictly to
 * {@code schema/state_schema.json} (TRO 3025 Ground Combined Arms + Deployment sigma-algebra:
 * {@code hex:16, unit:100, weapon:23, global_context:12, action:18, 28 sorted edges}).
 *
 * <p>Shared directly by {@link RLDataPipeline} (live MegaMek play) and {@link RLParityOracle}
 * (Layer 4 {@code torch.allclose(atol=1e-6)} differential verification against {@code rust-sim}).
 */
public final class RLTensorBuilder {

    public static final String SCHEMA_VERSION = "1.0";
    public static final int HEX_FEAT_DIM = 16;
    public static final int UNIT_FEAT_DIM = 100;
    public static final int WEAPON_FEAT_DIM = 23;
    public static final int GLOBAL_CTX_DIM = 12;
    public static final int ACTION_FEAT_DIM = 18;
    public static final int LOS_TARGET_ATTR_DIM = 7;
    public static final int LOS_THREAT_ATTR_DIM = 7;

    private RLTensorBuilder() {}

    /** Canonical unit roster sorted ascending by {@code Entity.getId()}, excluding ejected pilots &amp; aero. */
    public static final class CanonicalRoster {
        public final List<Entity> units;
        public final Map<Integer, Integer> indexByEntityId;
        public final List<Integer> entityIds;
        public final List<Integer> mmVecIndices;
        public final int[] weaponNodeOffset;
        public final List<WeaponMounted> weaponsByGlobalId;
        public final Map<String, Integer> globalWeaponIdByKey;
        public final Map<Integer, List<WeaponMounted>> orderedWeaponsByEntityId;

        CanonicalRoster(
                List<Entity> units,
                Map<Integer, Integer> indexByEntityId,
                List<Integer> entityIds,
                List<Integer> mmVecIndices,
                int[] weaponNodeOffset,
                List<WeaponMounted> weaponsByGlobalId,
                Map<String, Integer> globalWeaponIdByKey,
                Map<Integer, List<WeaponMounted>> orderedWeaponsByEntityId) {
            this.units = units;
            this.indexByEntityId = indexByEntityId;
            this.entityIds = entityIds;
            this.mmVecIndices = mmVecIndices;
            this.weaponNodeOffset = weaponNodeOffset;
            this.weaponsByGlobalId = weaponsByGlobalId;
            this.globalWeaponIdByKey = globalWeaponIdByKey;
            this.orderedWeaponsByEntityId = orderedWeaponsByEntityId;
        }

        public List<WeaponMounted> orderedWeapons(Entity e) {
            if (e == null) {
                return List.of();
            }
            return orderedWeaponsByEntityId.getOrDefault(e.getId(), List.of());
        }

        public int globalWeaponId(Entity shooter, Mounted<?> m) {
            if (shooter == null || m == null) {
                return -1;
            }
            Integer id = globalWeaponIdByKey.get(shooter.getId() + ":" + shooter.getEquipmentNum(m));
            return id != null ? id : -1;
        }

        public WeaponMounted weaponByGlobalId(int gid) {
            if (gid < 0 || gid >= weaponsByGlobalId.size()) {
                return null;
            }
            return weaponsByGlobalId.get(gid);
        }
    }

    /** Deduplicated canonical legal move retaining its executable MegaMek {@link MovePath}. */
    public static final class CanonicalMove {
        public final MovePath path;
        public final int destIdx;
        public final int finalFacing;
        public final int mpUsed;
        public final int hexesMoved;
        public final int moveMode; // 0=NONE, 1=WALK, 2=RUN, 3=JUMP
        public final int tmm;
        public final boolean endsProne;
        public final boolean psrRisk;

        CanonicalMove(MovePath path, int destIdx, int finalFacing, int mpUsed, int hexesMoved,
                      int moveMode, int tmm, boolean endsProne, boolean psrRisk) {
            this.path = path;
            this.destIdx = destIdx;
            this.finalFacing = finalFacing;
            this.mpUsed = mpUsed;
            this.hexesMoved = hexesMoved;
            this.moveMode = moveMode;
            this.tmm = tmm;
            this.endsProne = endsProne;
            this.psrRisk = psrRisk;
        }
    }

    /** Executable legal deployment placement inside a player's edge zone. */
    public static final class DeployOption {
        public final Entity unit;
        public final Coords dest;
        public final int destIdx;
        public final int finalFacing;
        public final int deployElevation;

        DeployOption(Entity unit, Coords dest, int destIdx, int finalFacing, int deployElevation) {
            this.unit = unit;
            this.dest = dest;
            this.destIdx = destIdx;
            this.finalFacing = finalFacing;
            this.deployElevation = deployElevation;
        }
    }

    /** Returns true iff {@code e} is a TRO 3025 ground combatant (excludes EjectedCrew &amp; Aerospace). */
    public static boolean isGroundCombatant(Entity e) {
        if (e == null) {
            return false;
        }
        if (e instanceof EjectedCrew) {
            return false;
        }
        if (e instanceof IAero) {
            return false;
        }
        return true;
    }

    /**
     * Canonical weapon ordering matching {@code rust-sim/src/mtf.rs} / {@code blk.rs}
     * (critical-slot scan across locations {@code 0..7} for Meks, sorted {@code (location, equipmentNum)}
     * for Vehicles/Infantry, excluding Infantry Anti-Mek {@link InfantryAttack} pseudo-weapons).
     */
    public static List<WeaponMounted> canonicalWeaponList(Entity e) {
        if (e == null) {
            return List.of();
        }
        List<WeaponMounted> raw = e.getWeaponList();
        if (raw == null || raw.isEmpty()) {
            return List.of();
        }
        if (e instanceof Mek) {
            List<WeaponMounted> ordered = new ArrayList<>(raw.size());
            Set<Integer> seenEq = new HashSet<>();
            int numLocs = Math.min(8, e.locations());
            for (int loc = 0; loc < numLocs; loc++) {
                List<CriticalSlot> slots = e.getCriticalSlots(loc);
                if (slots == null) continue;
                for (CriticalSlot cs : slots) {
                    if (cs == null || cs.getType() != CriticalSlot.TYPE_EQUIPMENT) continue;
                    Mounted<?> m = cs.getMount();
                    if (m instanceof WeaponMounted wm && !(wm.getType() instanceof InfantryAttack)) {
                        int eqNum = e.getEquipmentNum(wm);
                        if (seenEq.add(eqNum)) {
                            ordered.add(wm);
                        }
                    }
                }
            }
            for (WeaponMounted wm : raw) {
                if (wm.getType() instanceof InfantryAttack) continue;
                int eqNum = e.getEquipmentNum(wm);
                if (seenEq.add(eqNum)) {
                    ordered.add(wm);
                }
            }
            return ordered;
        }
        List<WeaponMounted> sorted = new ArrayList<>(raw.size());
        for (WeaponMounted wm : raw) {
            if (!(wm.getType() instanceof InfantryAttack)) {
                sorted.add(wm);
            }
        }
        sorted.sort(Comparator.comparingInt(WeaponMounted::getLocation)
                .thenComparingInt(e::getEquipmentNum));
        return sorted;
    }

    public static boolean isEffectivelyImmobile(Entity e) {
        if (e == null) {
            return true;
        }
        if (e.isImmobile()) {
            return true;
        }
        if (e instanceof Mek) {
            int gyroHits = e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_GYRO, Mek.LOC_CENTER_TORSO);
            int engineHits = e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_ENGINE, Mek.LOC_CENTER_TORSO)
                    + e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_ENGINE, Mek.LOC_LEFT_TORSO)
                    + e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_ENGINE, Mek.LOC_RIGHT_TORSO);
            return gyroHits >= 2 || engineHits >= 3;
        }
        if (e instanceof Tank tk) {
            return tk.isEngineHit();
        }
        return false;
    }

    /** Exact secondary-facing twist legality matching {@code unit.rs::can_change_secondary_facing}. */
    public static boolean canChangeSecondaryFacing(Entity e) {
        if (e == null) {
            return false;
        }
        if (e instanceof Mek) {
            if (e.entityIsQuad()) {
                return false;
            }
            return !e.isProne() && !isEffectivelyImmobile(e);
        }
        if (e instanceof Tank tk) {
            return !tk.hasNoTurret() && !tk.isTurretLocked(tk.getLocTurret()) && tk.getStunnedTurns() == 0;
        }
        return false;
    }

    /** Exact Firing Phase twist offsets matching {@code unit.rs::valid_twists}. */
    public static List<Integer> validTwistsFor(Entity e) {
        if (e instanceof Mek && !e.entityIsQuad()) {
            return canChangeSecondaryFacing(e) ? List.of(-1, 0, 1) : List.of(0);
        }
        if (e instanceof Tank) {
            return canChangeSecondaryFacing(e) ? List.of(-2, -1, 0, 1, 2, 3) : List.of(0);
        }
        return List.of(0);
    }

    /** Exact 7-slot movement mode index for {@code unit.x[89..95]}. */
    public static int movementModeSlot(Entity e) {
        EntityMovementMode mm = e.getMovementMode();
        if (mm == EntityMovementMode.QUAD || mm == EntityMovementMode.QUAD_SWIM || e.entityIsQuad()) {
            return 1;
        }
        if (mm == EntityMovementMode.TRACKED) {
            return 2;
        }
        if (mm == EntityMovementMode.WHEELED) {
            return 3;
        }
        if (mm == EntityMovementMode.HOVER) {
            return 4;
        }
        if (mm == EntityMovementMode.INF_MOTORIZED) {
            return 6;
        }
        if (mm == EntityMovementMode.INF_LEG || mm == EntityMovementMode.INF_JUMP || e instanceof Infantry) {
            return 5;
        }
        return 0; // BIPED default
    }

    /** Exact deploy elevation above hex surface (Hover/Infantry stay at 0; others sink to -waterDepth). */
    public static int computeDeployElevation(Board board, Entity e, Coords c) {
        if (e instanceof Infantry || e.getMovementMode() == EntityMovementMode.HOVER) {
            return 0;
        }
        Hex hx = board.getHex(c);
        if (hx != null && hx.terrainLevel(Terrains.WATER) > 0) {
            return -hx.terrainLevel(Terrains.WATER);
        }
        return 0;
    }

    /** Exact Track B ground terrain prohibition check matching {@code movement.rs::is_hex_prohibited}. */
    public static boolean isGroundHexProhibited(Board board, Entity e, Coords c) {
        Hex hx = board.getHex(c);
        if (hx == null) {
            return true;
        }
        int woods = Math.max(0, Math.max(hx.terrainLevel(Terrains.WOODS), hx.terrainLevel(Terrains.JUNGLE)));
        int water = Math.max(0, hx.terrainLevel(Terrains.WATER));
        boolean rough = hx.terrainLevel(Terrains.ROUGH) > 0;
        EntityMovementMode mm = e.getMovementMode();
        if (mm == EntityMovementMode.TRACKED) {
            return woods >= 2 || water >= 1;
        }
        if (mm == EntityMovementMode.WHEELED) {
            return woods >= 1 || rough || water >= 1;
        }
        if (mm == EntityMovementMode.HOVER) {
            return woods >= 1;
        }
        if (mm == EntityMovementMode.INF_LEG || mm == EntityMovementMode.INF_MOTORIZED
                || mm == EntityMovementMode.INF_JUMP || e instanceof Infantry) {
            return water >= 1;
        }
        return false;
    }

    /** Exact legal deployment options matching {@code movement.rs::compute_deployment_options}. */
    public static List<DeployOption> computeDeploymentOptions(Game game, Entity unit) {
        List<DeployOption> out = new ArrayList<>();
        if (game == null || unit == null || !isUnitAlive(unit) || unit.isDeployed()) {
            return out;
        }
        Board board = game.getBoard();
        int w = board.getWidth();
        int h = board.getHeight();
        int startPos = unit.getStartingPos();
        int startOffset = unit.getStartingOffset();
        int startWidth = unit.getStartingWidth();
        if (startPos == Board.START_NONE || startPos == Board.START_ANY) {
            boolean west = unit.getOwner() != null && (unit.getOwner().getTeam() == 1 || unit.getOwnerId() == 0);
            startPos = west ? Board.START_W : Board.START_E;
            startOffset = 0;
            startWidth = 3;
        }

        boolean isInfantry = unit instanceof Infantry && !(unit instanceof BattleArmor);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Coords c = new Coords(x, y);
                if (!board.isLegalDeployment(c, startPos, startWidth, startOffset,
                        unit.getStartingAnyNWx(), unit.getStartingAnyNWy(),
                        unit.getStartingAnySEx(), unit.getStartingAnySEy())) {
                    continue;
                }
                if (isGroundHexProhibited(board, unit, c)) {
                    continue;
                }
                int deployElev = computeDeployElevation(board, unit, c);
                if (unit.isLocationProhibited(c, deployElev)) {
                    continue;
                }
                if (Compute.stackingViolation(game, unit.getId(), c, unit.climbMode()) != null) {
                    continue;
                }
                boolean enemyInHex = false;
                for (Entity other : game.getEntitiesVector()) {
                    if (other != null && other.getId() != unit.getId() && isUnitAlive(other)
                            && other.isDeployed() && c.equals(other.getPosition())
                            && other.isEnemyOf(unit)) {
                        enemyInHex = true;
                        break;
                    }
                }
                if (enemyInHex) {
                    continue;
                }
                int destIdx = y * w + x;
                if (isInfantry) {
                    out.add(new DeployOption(unit, c, destIdx, 0, deployElev));
                } else {
                    for (int f = 0; f < 6; f++) {
                        out.add(new DeployOption(unit, c, destIdx, f, deployElev));
                    }
                }
            }
        }
        out.sort(Comparator.comparingInt((DeployOption d) -> d.destIdx)
                .thenComparingInt(d -> d.finalFacing));
        return out;
    }

    /** Build canonical Deployment mask + executable DeployOption list aligned with {@code path_index}. */
    public static List<DeployOption> buildDeploymentMask(
            Game game,
            CanonicalRoster roster,
            List<Entity> deployables,
            List<RLActionMask.RLPathMask> maskOut) {
        List<DeployOption> optsOut = new ArrayList<>();
        maskOut.clear();
        List<Entity> sortedUnits = new ArrayList<>();
        for (Entity u : deployables) {
            if (u != null && roster.indexByEntityId.containsKey(u.getId())) {
                sortedUnits.add(u);
            }
        }
        sortedUnits.sort(Comparator.comparingInt(e -> roster.indexByEntityId.get(e.getId())));

        int pathIdx = 0;
        for (Entity u : sortedUnits) {
            int srcIdx = roster.indexByEntityId.get(u.getId());
            List<DeployOption> opts = computeDeploymentOptions(game, u);
            for (DeployOption opt : opts) {
                optsOut.add(opt);
                RLActionMask.RLPathMask pm = new RLActionMask.RLPathMask();
                pm.source_entity_index = srcIdx;
                pm.path_index = pathIdx++;
                pm.dest_index = opt.destIdx;
                pm.dest_x = opt.dest.getX();
                pm.dest_y = opt.dest.getY();
                pm.dest_facing = opt.finalFacing;
                pm.mp_used = 0;
                pm.hexes_moved = 0;
                pm.move_mode = 0;
                pm.tmm = 0;
                pm.ends_prone = false;
                pm.psr_risk = false;
                pm.is_walk = false;
                pm.is_run = false;
                pm.is_jump = false;
                pm.has_masc = false;
                pm.has_supercharger = false;
                maskOut.add(pm);
            }
        }
        return optsOut;
    }

    /**
     * Builds the deterministic v2.1 combatant roster: union of in-game and out-of-game ground
     * combatants (retaining destroyed Meks/Vehicles/Infantry as {@code is_destroyed = 1.0}),
     * sorted ascending by {@code Entity.getId()}.
     */
    public static CanonicalRoster collectCanonicalRoster(Game game) {
        Map<Integer, Entity> byId = new HashMap<>();
        List<Entity> inGame = game.getEntitiesVector();
        Map<Integer, Integer> mmVecIdxById = new HashMap<>();
        for (int i = 0; i < inGame.size(); i++) {
            Entity e = inGame.get(i);
            if (isGroundCombatant(e)) {
                byId.put(e.getId(), e);
                mmVecIdxById.put(e.getId(), i);
            }
        }
        for (Entity e : game.getOutOfGameEntitiesVector()) {
            if (isGroundCombatant(e) && !byId.containsKey(e.getId())) {
                byId.put(e.getId(), e);
            }
        }

        List<Entity> sorted = new ArrayList<>(byId.values());
        sorted.sort(Comparator.comparingInt(Entity::getId));

        Map<Integer, Integer> v2Idx = new HashMap<>(sorted.size() * 2);
        List<Integer> entityIds = new ArrayList<>(sorted.size());
        List<Integer> mmVecIndices = new ArrayList<>(sorted.size());
        int[] weaponOffsets = new int[sorted.size()];
        List<WeaponMounted> allWeapons = new ArrayList<>();
        Map<String, Integer> wKeyToGid = new HashMap<>();
        Map<Integer, List<WeaponMounted>> orderedWeaponsById = new HashMap<>(sorted.size() * 2);

        for (int ui = 0; ui < sorted.size(); ui++) {
            Entity e = sorted.get(ui);
            v2Idx.put(e.getId(), ui);
            entityIds.add(e.getId());
            mmVecIndices.add(mmVecIdxById.getOrDefault(e.getId(), -1));
            weaponOffsets[ui] = allWeapons.size();
            List<WeaponMounted> wOrdered = canonicalWeaponList(e);
            orderedWeaponsById.put(e.getId(), wOrdered);
            for (WeaponMounted wm : wOrdered) {
                int gid = allWeapons.size();
                allWeapons.add(wm);
                wKeyToGid.put(e.getId() + ":" + e.getEquipmentNum(wm), gid);
            }
        }

        return new CanonicalRoster(
                sorted, v2Idx, entityIds, mmVecIndices, weaponOffsets, allWeapons, wKeyToGid, orderedWeaponsById);
    }

    public static boolean isFriendly(Entity e, Player localPlayer) {
        if (e == null || localPlayer == null) {
            return false;
        }
        if (localPlayer.getTeam() != Player.TEAM_NONE && e.getOwner() != null
                && e.getOwner().getTeam() != Player.TEAM_NONE) {
            return e.getOwner().getTeam() == localPlayer.getTeam();
        }
        return e.getOwnerId() == localPlayer.getId();
    }

    public static boolean isUnitAlive(Entity e) {
        return e != null && !e.isDestroyed() && (e.getCrew() == null || !e.getCrew().isDead());
    }

    /** Exact {@code CachedBoardGraph::from_board} 16-dim normalized hex nodes &amp; 6-dir adjacency edges. */
    public static Map<String, Object> buildTopologyPayload(Board board) {
        int w = board.getWidth();
        int h = board.getHeight();
        int numHexes = w * h;

        float sumElev = 0.0f;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Hex hex = board.getHex(x, y);
                if (hex != null) {
                    sumElev += (float) hex.getLevel();
                }
            }
        }
        float meanElev = numHexes > 0 ? (sumElev / (float) numHexes) : 0.0f;
        float wDenom = (float) Math.max(w - 1, 1);
        float hDenom = (float) Math.max(h - 1, 1);

        List<float[]> hexNodes = new ArrayList<>(numHexes);
        List<int[]> hexEdges = new ArrayList<>(numHexes * 6);

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Hex hex = board.getHex(x, y);
                float minEx = Math.min(x, w - 1 - x) / 16.0f;
                float minEy = Math.min(y, h - 1 - y) / 17.0f;
                float elev = hex != null ? (float) hex.getLevel() : 0.0f;
                int woods = hex != null ? Math.max(0, Math.max(hex.terrainLevel(Terrains.WOODS), hex.terrainLevel(Terrains.JUNGLE))) : 0;
                int water = hex != null ? Math.max(0, hex.terrainLevel(Terrains.WATER)) : 0;
                boolean rough = hex != null && hex.terrainLevel(Terrains.ROUGH) > 0;
                boolean pavement = hex != null && hex.terrainLevel(Terrains.PAVEMENT) > 0;
                boolean road = hex != null && hex.terrainLevel(Terrains.ROAD) > 0;
                boolean fireSmoke = hex != null && (hex.terrainLevel(Terrains.FIRE) > 0 || hex.terrainLevel(Terrains.SMOKE) > 0);
                int bldgCf = hex != null ? Math.max(0, hex.terrainLevel(Terrains.BLDG_CF)) : 0;

                hexNodes.add(new float[] {
                        2.0f * (x / wDenom) - 1.0f,       // 0: x_norm (centered [-1, 1])
                        2.0f * (y / hDenom) - 1.0f,       // 1: y_norm (centered [-1, 1])
                        minEx,                            // 2: min_edge_x_phys
                        minEy,                            // 3: min_edge_y_phys
                        elev / 10.0f,                     // 4: elevation
                        woods == 1 ? 1.0f : 0.0f,         // 5: light_woods
                        woods >= 2 ? 1.0f : 0.0f,         // 6: heavy_woods
                        water / 4.0f,                     // 7: water_depth
                        rough ? 1.0f : 0.0f,              // 8: rough
                        pavement ? 1.0f : 0.0f,           // 9: pavement
                        road ? 1.0f : 0.0f,               // 10: road
                        fireSmoke ? 1.0f : 0.0f,          // 11: fire_smoke
                        bldgCf / 100.0f,                  // 12: building_cf
                        0.0f,                             // 13: objective_vp
                        0.0f,                             // 14: is_extraction_zone
                        (elev - meanElev) / 10.0f         // 15: elev_above_mean
                });

                int curIdx = y * w + x;
                for (int dir = 0; dir < 6; dir++) {
                    Hex adj = board.getHexInDir(x, y, dir);
                    if (adj != null && adj.getCoords() != null) {
                        int adjIdx = adj.getCoords().getY() * w + adj.getCoords().getX();
                        hexEdges.add(new int[] { curIdx, adjIdx, dir });
                    }
                }
            }
        }

        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("context", "TOPOLOGY");
        payload.put("schema_version", SCHEMA_VERSION);
        payload.put("width", w);
        payload.put("height", h);
        payload.put("hex_nodes", hexNodes);
        payload.put("hex_edges", hexEdges);

        Map<String, Integer> featureDims = new LinkedHashMap<>();
        featureDims.put("hex", HEX_FEAT_DIM);
        featureDims.put("unit", UNIT_FEAT_DIM);
        featureDims.put("weapon", WEAPON_FEAT_DIM);
        featureDims.put("global_context", GLOBAL_CTX_DIM);
        featureDims.put("action", ACTION_FEAT_DIM);
        payload.put("feature_dims", featureDims);
        return payload;
    }

    /** Exact canonical 89-dim normalized unit feature vector (Mek + Tank + Infantry). */
    private static final java.util.concurrent.ConcurrentHashMap<String, Integer> BASE_BV_BY_MODEL =
            new java.util.concurrent.ConcurrentHashMap<>();

    /**
     * Exact base initial BV ({@code ignoreC3=true, ignoreSkill=true}), invariant to pilot skill
     * (e.g., 3/4 Veteran pilots or Infantry Anti-Mek piloting skill 8) and post-damage HP loss.
     */
    public static int baseInitialBv(Entity e) {
        if (e == null) {
            return 0;
        }
        String key = e.getShortNameRaw();
        if (key != null && !key.isEmpty()) {
            Integer cached = BASE_BV_BY_MODEL.get(key);
            if (cached != null && cached > 0) {
                return cached;
            }
        }
        // If unit is pristine (undamaged armor/internal/ammo/weapons/systems), calculateBattleValue(true, true) is exact base initial BV!
        if (isUnitAlive(e)) {
            boolean pristine = true;
            int numLocs = Math.min(8, e.locations());
            for (int loc = 0; loc < numLocs; loc++) {
                if (e.getArmor(loc, false) != e.getOArmor(loc, false)
                        || e.getInternal(loc) != e.getOInternal(loc)
                        || (e.hasRearArmor(loc) && e.getArmor(loc, true) != e.getOArmor(loc, true))) {
                    pristine = false;
                    break;
                }
            }
            if (pristine) {
                for (AmmoMounted am : e.getAmmo()) {
                    int fullShots = (am != null && am.getType() != null)
                            ? Math.max(am.getOriginalShots(), am.getType().getShots()) : 0;
                    if (am != null && (am.isDestroyed() || am.isHit()
                            || am.getUsableShotsLeft() < fullShots)) {
                        pristine = false;
                        break;
                    }
                }
            }
            if (pristine) {
                for (WeaponMounted wm : e.getWeaponList()) {
                    if (wm != null && (wm.isDestroyed() || wm.isHit())) {
                        pristine = false;
                        break;
                    }
                }
            }
            if (pristine && e instanceof Tank tk) {
                if (tk.isEngineHit() || tk.getSensorHits() > 0 || tk.getMotiveDamage() > 0 || tk.isImmobile()) {
                    pristine = false;
                }
            }
            if (pristine) {
                int bv = e.calculateBattleValue(true, true);
                if (bv > 0 && key != null && !key.isEmpty()) {
                    BASE_BV_BY_MODEL.put(key, bv);
                }
                return bv;
            }
        }
        if (key != null && !key.isEmpty()) {
            try {
                var cache = megamek.common.loaders.MekSummaryCache.getInstance();
                if (cache != null && cache.isInitialized()) {
                    var ms = cache.getMek(key);
                    if (ms != null && ms.getBV() > 0) {
                        BASE_BV_BY_MODEL.put(key, ms.getBV());
                        return ms.getBV();
                    }
                }
            } catch (Exception ignored) {
                // Fall back to stored initial BV
            }
        }
        return e.getInitialBV() > 0 ? e.getInitialBV() : e.calculateBattleValue(true, true);
    }

    public static float[] extractUnitFeatures(
            Game game,
            Entity e,
            Player localPlayer,
            int boardWidth,
            int boardHeight,
            Coords fallbackPos) {
        return extractUnitFeatures(game, e, localPlayer, boardWidth, boardHeight, fallbackPos, 0, false, false);
    }

    public static float[] extractUnitFeatures(
            Game game,
            Entity e,
            Player localPlayer,
            int boardWidth,
            int boardHeight,
            Coords fallbackPos,
            int pendingWeaponHeat,
            boolean pendingArmLa,
            boolean pendingArmRa) {
        float wDenom = (float) Math.max(boardWidth - 1, 1);
        float hDenom = (float) Math.max(boardHeight - 1, 1);
        boolean deployed = e.isDeployed();
        Coords pos = deployed ? (e.getPosition() != null ? e.getPosition() : fallbackPos) : null;
        float xNorm = (deployed && pos != null) ? (2.0f * (pos.getX() / wDenom) - 1.0f) : 0.0f;
        float yNorm = (deployed && pos != null) ? (2.0f * (pos.getY() / hDenom) - 1.0f) : 0.0f;

        boolean isQuadMek = e instanceof Mek && e.entityIsQuad();
        boolean isBipedMek = e instanceof BipedMek || (e instanceof Mek && !isQuadMek);
        boolean isVehicle = e instanceof Tank;
        boolean isInfantry = (e instanceof Infantry) && !(e instanceof BattleArmor);

        // Infantry platoons are 360-degree omnidirectional (canonical facing 0 matching unit.rs)
        int facing = isInfantry ? 0 : (((e.getFacing() % 6) + 6) % 6);
        int secFacing = isInfantry ? 0 : (((e.getSecondaryFacing() % 6) + 6) % 6);
        double fRad = facing * Math.PI / 3.0;
        double sfRad = secFacing * Math.PI / 3.0;

        int gyroHits = 0;
        int engineHits = 0;
        int sensorHits = 0;
        int laPen = 0;
        int raPen = 0;
        int legHits = 0;
        if (e instanceof Mek) {
            gyroHits = e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_GYRO, Mek.LOC_CENTER_TORSO);
            engineHits = e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_ENGINE, Mek.LOC_CENTER_TORSO)
                    + e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_ENGINE, Mek.LOC_LEFT_TORSO)
                    + e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_ENGINE, Mek.LOC_RIGHT_TORSO);
            sensorHits = e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_SENSORS, Mek.LOC_HEAD)
                    + e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_SENSORS, Mek.LOC_CENTER_TORSO);
            if (isBipedMek) {
                laPen = armActuatorPenalty(e, Mek.LOC_LEFT_ARM);
                raPen = armActuatorPenalty(e, Mek.LOC_RIGHT_ARM);
            }
            legHits = legActuatorHits(e);
        } else if (e instanceof Tank tk) {
            engineHits = tk.isEngineHit() ? 1 : 0;
            sensorHits = tk.getSensorHits();
        }

        boolean alive = isUnitAlive(e);
        boolean immobile = isEffectivelyImmobile(e);
        boolean tankStunned = (e instanceof Tank tk) && tk.getStunnedTurns() > 0;
        int tmm = (immobile || !deployed) ? 0
                : targetMovementModifier(e.delta_distance, e.moved == EntityMovementType.MOVE_JUMP);

        int speedMode = 0;
        if (e.moved == EntityMovementType.MOVE_WALK) {
            speedMode = 1;
        } else if (e.moved == EntityMovementType.MOVE_RUN) {
            speedMode = 2;
        } else if (e.moved == EntityMovementType.MOVE_JUMP) {
            speedMode = 3;
        }

        int gunnery = e.getCrew() != null ? e.getCrew().getGunnery() : 4;
        int piloting = e.getCrew() != null ? e.getCrew().getPiloting() : 5;

        int totalArmor = 0;
        int maxTotalArmor = 0;
        int totalInternal = 0;
        int maxTotalInternal = 0;
        int numLocs = Math.min(8, e.locations());
        for (int loc = 0; loc < numLocs; loc++) {
            totalArmor += Math.max(0, e.getArmor(loc, false));
            maxTotalArmor += Math.max(0, e.getOArmor(loc, false));
            if (e.hasRearArmor(loc)) {
                totalArmor += Math.max(0, e.getArmor(loc, true));
                maxTotalArmor += Math.max(0, e.getOArmor(loc, true));
            }
            totalInternal += Math.max(0, e.getInternal(loc));
            maxTotalInternal += Math.max(0, e.getOInternal(loc));
        }

        boolean pilotUnconscious = (e.getCrew() != null && e.getCrew().isUnconscious()) || tankStunned;
        int crewHits = (e instanceof Mek && e.getCrew() != null) ? Math.min(6, Math.max(0, e.getCrew().getHits())) : 0;
        boolean secFacingLocked = !canChangeSecondaryFacing(e);
        boolean donePhase = (game != null && game.getPhase() != null && game.getPhase().isDeployment())
                ? deployed : e.isDone();

        int initBv = baseInitialBv(e);

        float[] f = new float[UNIT_FEAT_DIM];
        f[0] = isFriendly(e, localPlayer) ? 1.0f : 0.0f;
        f[1] = xNorm;
        f[2] = yNorm;
        f[3] = (float) Math.sin(fRad);
        f[4] = (float) Math.cos(fRad);
        f[5] = (float) Math.sin(sfRad);
        f[6] = (float) Math.cos(sfRad);
        int heatCap = (e instanceof Mek) ? e.getHeatCapacity() : 0;
        if (!alive && e instanceof Mek) {
            int hitOnlySinks = 0;
            for (Mounted<?> m : e.getMisc()) {
                if (m != null && m.getType() instanceof MiscType mt && mt.hasFlag(MiscType.F_HEAT_SINK)
                        && m.isHit() && !m.isDestroyed()) {
                    hitOnlySinks += mt.hasFlag(MiscType.F_DOUBLE_HEAT_SINK) ? 2 : 1;
                }
            }
            heatCap = Math.max(0, heatCap - hitOnlySinks);
        }
        f[7] = (e instanceof Mek) ? (e.getHeat() / 30.0f) : 0.0f;
        f[8] = heatCap / 30.0f;
        f[9] = totalArmor / (float) Math.max(maxTotalArmor, 1);
        f[10] = totalInternal / (float) Math.max(maxTotalInternal, 1);
        f[11] = tmm / 5.0f;
        f[12] = speedMode / 3.0f;
        f[13] = gunnery / 8.0f;
        f[14] = piloting / 8.0f;
        f[15] = (!alive || immobile || tankStunned) ? 0.0f : (e.getWalkMP() / 10.0f);
        f[16] = (!alive || immobile || tankStunned) ? 0.0f : (e.getRunMP() / 15.0f);
        f[17] = (!alive || immobile || tankStunned) ? 0.0f : (e.getJumpMP() / 10.0f);
        f[18] = (float) e.getWeight() / 100.0f;
        f[19] = e.isProne() ? 1.0f : 0.0f;
        f[20] = alive ? 0.0f : 1.0f;
        f[21] = immobile ? 1.0f : 0.0f;
        f[22] = e.isShutDown() ? 1.0f : 0.0f;
        f[23] = pilotUnconscious ? 1.0f : 0.0f;
        f[24] = gyroHits / 2.0f;
        f[25] = engineHits / 3.0f;
        f[26] = sensorHits / 2.0f;
        f[27] = laPen / 4.0f;
        f[28] = raPen / 4.0f;
        f[29] = legHits / 8.0f;
        f[30] = donePhase ? 1.0f : 0.0f;
        f[31] = isBipedMek ? 1.0f : 0.0f;
        f[32] = isVehicle ? 1.0f : 0.0f;
        f[33] = isInfantry ? 1.0f : 0.0f;
        f[34] = isQuadMek ? 1.0f : 0.0f;
        f[35] = e.getHeight() / 3.0f;

        // 36..43: Front armor ratios [0..7]
        for (int loc = 0; loc < numLocs; loc++) {
            int maxA = Math.max(1, e.getOArmor(loc, false));
            f[36 + loc] = Math.max(0, e.getArmor(loc, false)) / (float) maxA;
        }
        // 44..46: Rear armor ratios [CT, RT, LT]
        int[] rearLocs = new int[] { Mek.LOC_CENTER_TORSO, Mek.LOC_RIGHT_TORSO, Mek.LOC_LEFT_TORSO };
        for (int r = 0; r < 3; r++) {
            int loc = rearLocs[r];
            if (loc < e.locations() && e.hasRearArmor(loc)) {
                int maxR = Math.max(1, e.getOArmor(loc, true));
                f[44 + r] = Math.max(0, e.getArmor(loc, true)) / (float) maxR;
            }
        }
        // 47..54: Internal structure ratios [0..7]
        for (int loc = 0; loc < numLocs; loc++) {
            int maxI = Math.max(1, e.getOInternal(loc));
            f[47 + loc] = Math.max(0, e.getInternal(loc)) / (float) maxI;
        }

        f[55] = initBv / 3000.0f;
        f[56] = crewHits / 6.0f;
        f[57] = secFacingLocked ? 1.0f : 0.0f;

        // 58..65: Per-location explosive ammo blast potential `min(dmg, 200) / 200`
        float[] explDmg = new float[8];
        for (AmmoMounted am : e.getAmmo()) {
            if (am == null || am.isDestroyed() || am.isHit() || am.getUsableShotsLeft() <= 0) {
                continue;
            }
            AmmoType at = am.getType();
            if (at == null || !at.isExplosive(am, true)) {
                continue;
            }
            int loc = am.getLocation();
            if (loc < 0 || loc >= 8) {
                continue;
            }
            explDmg[loc] += Math.max(0, am.getExplosionDamage());
        }
        for (int loc = 0; loc < 8; loc++) {
            f[58 + loc] = Math.min(explDmg[loc], 200.0f) / 200.0f;
        }
        // 66..73: Absolute remaining front armor [0..7] `min(max(armor, 0), 100) / 50` (Assault Tank cap)
        for (int loc = 0; loc < numLocs; loc++) {
            f[66 + loc] = Math.min(Math.max(0, e.getArmor(loc, false)), 100.0f) / 50.0f;
        }
        // 74..76: Absolute remaining rear armor [CT, RT, LT] `min(max(rear, 0), 30) / 20`
        for (int r = 0; r < 3; r++) {
            int loc = rearLocs[r];
            if (loc < e.locations() && e.hasRearArmor(loc)) {
                f[74 + r] = Math.min(Math.max(0, e.getArmor(loc, true)), 30.0f) / 20.0f;
            }
        }
        // 77..84: Absolute remaining internal structure [0..7] `min(max(internal, 0), 52.5) / 35`
        for (int loc = 0; loc < numLocs; loc++) {
            f[77 + loc] = Math.min(Math.max(0, e.getInternal(loc)), 52.5f) / 35.0f;
        }
        // 85: Committed intra-round heat (Meks only; 0 for Vehicles/Infantry)
        float committedHeat = 0.0f;
        if (e instanceof Mek) {
            int moveHeat = 0;
            if (e.moved == EntityMovementType.MOVE_WALK) {
                moveHeat = 1;
            } else if (e.moved == EntityMovementType.MOVE_RUN) {
                moveHeat = 2;
            } else if (e.moved == EntityMovementType.MOVE_JUMP) {
                moveHeat = Math.max(3, e.delta_distance);
            }
            committedHeat = Math.max(0, moveHeat + e.heatBuildup + pendingWeaponHeat);
        }
        f[85] = Math.min(committedHeat, 45.0f) / 30.0f;
        // 86: Hexes moved this round (`min(delta_distance, 15) / 15`)
        f[86] = Math.min(Math.max(0, e.delta_distance), 15.0f) / 15.0f;
        // 87..88: Left / Right Arm weapon fired or declared this round (Biped Physical Punch legality)
        boolean laFired = isBipedMek && pendingArmLa;
        boolean raFired = isBipedMek && pendingArmRa;
        if (isBipedMek) {
            for (WeaponMounted wm : e.getWeaponList()) {
                if (wm != null && wm.isUsedThisRound()) {
                    if (wm.getLocation() == Mek.LOC_LEFT_ARM) laFired = true;
                    else if (wm.getLocation() == Mek.LOC_RIGHT_ARM) raFired = true;
                }
            }
        }
        f[87] = laFired ? 1.0f : 0.0f;
        f[88] = raFired ? 1.0f : 0.0f;
        // 89..95: Combined-Arms Movement Mode one-hot [BIPED, QUAD, TRACKED, WHEELED, HOVER, INF_LEG/JUMP, INF_MOTORIZED]
        f[89 + movementModeSlot(e)] = 1.0f;
        // 96..98: Bounded Tank damage observables
        if (e instanceof Tank tk) {
            f[96] = Math.min(6, Math.max(0, tk.getMotivePenalty())) / 6.0f;
            f[97] = tankStabilizerDamageFrac(tk);
            f[98] = ((tk.isDriverHit() ? 1 : 0) + (tk.isCommanderHit() ? 1 : 0)) / 2.0f;
        }
        // 99: Explicit deployment status (disambiguates undeployed units from center hex 0,0)
        f[99] = deployed ? 1.0f : 0.0f;
        return f;
    }

    private static float tankStabilizerDamageFrac(Tank tk) {
        boolean[] hasWpn = new boolean[8];
        for (WeaponMounted wm : canonicalWeaponList(tk)) {
            int loc = wm.getLocation();
            if (loc >= 0 && loc < 8) {
                hasWpn[loc] = true;
            }
        }
        int totalLocs = 0;
        int damagedLocs = 0;
        for (int loc = 0; loc < 8; loc++) {
            if (hasWpn[loc]) {
                totalLocs++;
                if (loc < tk.locations() && tk.isStabiliserHit(loc)) {
                    damagedLocs++;
                }
            }
        }
        return totalLocs == 0 ? 0.0f : (damagedLocs / (float) totalLocs);
    }

    private static int armActuatorPenalty(Entity e, int armLoc) {
        if (e.isLocationBad(armLoc)) {
            return 4;
        }
        if (e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_SHOULDER, armLoc) > 0) {
            return 4;
        }
        int pen = 0;
        if (e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_UPPER_ARM, armLoc) > 0) {
            pen += 1;
        }
        if (e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_LOWER_ARM, armLoc) > 0) {
            pen += 1;
        }
        return pen;
    }

    private static int legActuatorHits(Entity e) {
        int hits = 0;
        int[] legs = e.entityIsQuad()
                ? new int[] { Mek.LOC_LEFT_LEG, Mek.LOC_RIGHT_LEG, Mek.LOC_LEFT_ARM, Mek.LOC_RIGHT_ARM }
                : new int[] { Mek.LOC_LEFT_LEG, Mek.LOC_RIGHT_LEG };
        int[] sys = new int[] { Mek.ACTUATOR_HIP, Mek.ACTUATOR_UPPER_LEG, Mek.ACTUATOR_LOWER_LEG, Mek.ACTUATOR_FOOT };
        for (int leg : legs) {
            for (int s : sys) {
                hits += e.getHitCriticalSlots(CriticalSlot.TYPE_SYSTEM, s, leg);
            }
        }
        return Math.min(hits, 8);
    }

    /** Exact BattleTech/Rust TMM lookup matching {@code types.rs::target_movement_modifier}. */
    public static int targetMovementModifier(int hexesMoved, boolean jumped) {
        int base;
        if (hexesMoved <= 2) {
            base = 0;
        } else if (hexesMoved <= 4) {
            base = 1;
        } else if (hexesMoved <= 6) {
            base = 2;
        } else if (hexesMoved <= 9) {
            base = 3;
        } else if (hexesMoved <= 17) {
            base = 4;
        } else {
            base = 5;
        }
        return base + (jumped ? 1 : 0);
    }

    /**
     * If {@code wm} uses ammo and its currently linked bin is empty/destroyed, switches its link to
     * the first non-destroyed matching {@link AmmoMounted} bin with usable shots remaining.
     *
     * @return the newly linked {@link AmmoMounted} if switched, or {@code null} if unchanged.
     */
    public static AmmoMounted ensureWeaponLoadedFromPool(Entity owner, WeaponMounted wm) {
        if (owner == null || wm == null) {
            return null;
        }
        WeaponType wt = wm.getType();
        if (wt == null || wt.getAmmoType() == null || wt.getAmmoType() == AmmoType.AmmoTypeEnum.NA) {
            return null;
        }
        AmmoMounted cur = wm.getLinkedAmmo();
        if (cur != null && !cur.isDestroyed() && !cur.isHit() && cur.getUsableShotsLeft() > 0) {
            return null;
        }
        for (AmmoMounted am : owner.getAmmo()) {
            if (am == null || am.isDestroyed() || am.isHit() || am.getUsableShotsLeft() <= 0) {
                continue;
            }
            AmmoType at = am.getType();
            if (at != null && at.getAmmoType() == wt.getAmmoType() && at.getRackSize() == wt.getRackSize()) {
                if (owner.loadWeapon(wm, am)) {
                    return am;
                }
            }
        }
        return null;
    }

    /** Total pooled usable ammo shots across all non-destroyed matching ammo bins on {@code e}. */
    public static int pooledAmmoShots(Entity e, WeaponType wt) {
        if (wt.getAmmoType() == null || wt.getAmmoType() == AmmoType.AmmoTypeEnum.NA) {
            return -1; // unlimited / energy
        }
        int total = 0;
        for (AmmoMounted am : e.getAmmo()) {
            if (am == null || am.isDestroyed() || am.isHit() || am.getUsableShotsLeft() <= 0) {
                continue;
            }
            AmmoType at = am.getType();
            if (at != null && at.getAmmoType() == wt.getAmmoType() && at.getRackSize() == wt.getRackSize()) {
                total += am.getUsableShotsLeft();
            }
        }
        return total;
    }

    public static boolean isClusterWeapon(WeaponType wt) {
        return wt.getDamage() == WeaponType.DAMAGE_BY_CLUSTER_TABLE || wt.hasFlag(WeaponType.F_MISSILE);
    }

    public static boolean isLrmWeapon(WeaponType wt) {
        return isClusterWeapon(wt) && wt.getAmmoType() != null
                && wt.getAmmoType().name().startsWith("LRM");
    }

    public static boolean isSrmWeapon(WeaponType wt) {
        return isClusterWeapon(wt) && wt.getAmmoType() != null
                && wt.getAmmoType().name().startsWith("SRM");
    }

    /** Effective Infantry shooting strength (falls back to active internal troopers before first applyDamage). */
    public static int infantryShootingStrength(Infantry inf) {
        if (inf == null) {
            return 0;
        }
        int ss = inf.getShootingStrength();
        if (ss > 0) {
            return ss;
        }
        return Math.max(0, inf.getInternal(megamek.common.units.ConvInfantry.LOC_INFANTRY));
    }

    public static float weaponMaxDamage(Entity owner, WeaponType wt) {
        if (owner instanceof megamek.common.units.ConvInfantry ci && wt instanceof InfantryWeapon) {
            return (float) (ci.getDamagePerTrooper() * infantryShootingStrength(ci));
        }
        if (isClusterWeapon(wt)) {
            int rack = Math.max(1, wt.getRackSize());
            return isSrmWeapon(wt) ? (rack * 2.0f) : (float) rack;
        }
        return (float) Math.max(0, wt.getDamage());
    }

    public static boolean isAntiInfantryBurst(WeaponType wt) {
        if (wt == null) {
            return false;
        }
        if (wt instanceof InfantryWeapon) {
            return true;
        }
        if (wt.hasFlag(WeaponType.F_FLAMER) || wt.hasFlag(WeaponType.F_MG)) {
            return true;
        }
        return wt.hasFlag(WeaponType.F_LASER) && wt.getDamage() == 3 && wt.getLongRange() == 3;
    }

    public static boolean isWeaponReady(Entity owner, WeaponMounted wm) {
        if (owner == null || wm == null || !isUnitAlive(owner)) {
            return false;
        }
        if (wm.isDestroyed() || wm.isHit() || wm.isJammed() || wm.isUsedThisRound()) {
            return false;
        }
        if (owner instanceof Tank tk && (tk.getStunnedTurns() > 0 || tk.getSensorHits() >= 4)) {
            return false;
        }
        if (owner instanceof Infantry inf && infantryShootingStrength(inf) <= 0) {
            return false;
        }
        int loc = wm.getLocation();
        if (loc >= 0 && loc < owner.locations() && owner.isLocationBad(loc)) {
            return false;
        }
        int secLoc = wm.getSecondLocation();
        if (secLoc >= 0 && secLoc < owner.locations() && owner.isLocationBad(secLoc)) {
            return false;
        }
        if (owner instanceof Infantry && wm.getType() instanceof InfantryWeapon) {
            return true;
        }
        int shots = pooledAmmoShots(owner, wm.getType());
        return shots < 0 || shots > 0;
    }

    /** Maximum long range (in hexes) across all currently ready/operable weapons (matches {@code unit.rs::max_ready_weapon_range}). */
    public static int maxReadyWeaponRange(CanonicalRoster roster, Entity owner) {
        int maxR = 0;
        for (WeaponMounted wm : roster.orderedWeapons(owner)) {
            if (isWeaponReady(owner, wm)) {
                maxR = Math.max(maxR, Math.max(0, wm.getType().getLongRange()));
            }
        }
        return maxR;
    }

    /** Exact canonical 23-dim normalized weapon feature vector (Mek + Tank + Infantry, 8-dim location one-hot). */
    public static float[] extractWeaponFeatures(Entity owner, WeaponMounted wm) {
        WeaponType wt = wm.getType();
        boolean isInfWpn = (owner instanceof Infantry) && (wt instanceof InfantryWeapon);
        boolean isCluster = !isInfWpn && isClusterWeapon(wt);
        int rackSize = isCluster ? Math.max(1, wt.getRackSize()) : 1;
        int pooled = isInfWpn ? -1 : pooledAmmoShots(owner, wt);
        float ammoRatio = (pooled < 0) ? 1.0f : (Math.min(pooled, 20) / 20.0f);
        int loc = isInfWpn ? 0 : wm.getLocation();

        boolean isRearMounted = !isInfWpn
                && (wm.isRearMounted() || (owner instanceof Tank && wm.getLocation() == Tank.LOC_REAR));
        boolean tracksSecondary;
        if (owner instanceof Mek) {
            boolean isLeg = (wm.getLocation() == Mek.LOC_LEFT_LEG || wm.getLocation() == Mek.LOC_RIGHT_LEG)
                    || (owner.entityIsQuad() && (wm.getLocation() == Mek.LOC_LEFT_ARM
                    || wm.getLocation() == Mek.LOC_RIGHT_ARM));
            tracksSecondary = !isLeg;
        } else if (owner instanceof Tank tk) {
            tracksSecondary = (wm.getLocation() == tk.getLocTurret()
                    || (!tk.hasNoDualTurret() && wm.getLocation() == tk.getLocTurret2()));
        } else {
            tracksSecondary = true; // Infantry 360-degree arc
        }

        float[] wf = new float[WEAPON_FEAT_DIM];
        wf[0] = isInfWpn ? 0.0f : (Math.max(0, wt.getMinimumRange()) / 24.0f); // 0: min_range
        wf[1] = Math.max(0, wt.getShortRange()) / 24.0f;                       // 1: short_range
        wf[2] = Math.max(0, wt.getMediumRange()) / 24.0f;                      // 2: medium_range
        wf[3] = Math.max(0, wt.getLongRange()) / 24.0f;                        // 3: long_range
        wf[4] = weaponMaxDamage(owner, wt) / 20.0f;                            // 4: max_damage
        wf[5] = isWeaponReady(owner, wm) ? 1.0f : 0.0f;                        // 5: is_operable
        wf[6] = isCluster ? 1.0f : 0.0f;                                       // 6: is_cluster
        wf[7] = rackSize / 20.0f;                                              // 7: rack_size
        wf[8] = ammoRatio;                                                     // 8: ammo_ratio
        wf[9] = isInfWpn ? 0.0f : (Math.max(0, wt.getHeat()) / 15.0f);         // 9: heat
        wf[10] = wt.hasFlag(WeaponType.F_FLAMER) ? 1.0f : 0.0f;                // 10: is_heat_weapon
        if (loc >= 0 && loc < 8) {
            wf[11 + loc] = 1.0f;                                               // 11..18: categorical location one-hot
        }
        wf[19] = isRearMounted ? 1.0f : 0.0f;                                  // 19: is_rear_mounted
        wf[20] = tracksSecondary ? 1.0f : 0.0f;                                // 20: tracks_secondary_facing
        wf[21] = isAntiInfantryBurst(wt) ? 1.0f : 0.0f;                        // 21: is_anti_infantry_burst
        wf[22] = isInfWpn ? 1.0f : 0.0f;                                       // 22: is_infantry_weapon
        return wf;
    }

    /** Compute legal MovePaths via MegaMek ShortestPathFinder and deduplicate canonically to match {@code movement.rs}. */
    public static List<CanonicalMove> computeCanonicalMoves(Game game, Entity mover) {
        List<CanonicalMove> result = new ArrayList<>();
        if (mover == null || !mover.isDeployed() || mover.getPosition() == null
                || !isUnitAlive(mover) || isEffectivelyImmobile(mover)
                || (mover instanceof Tank tk && tk.getStunnedTurns() > 0)) {
            return result;
        }
        Board board = game.getBoard();
        int width = board.getWidth();
        Coords startPos = mover.getPosition();
        boolean isInfantry = mover instanceof Infantry && !(mover instanceof BattleArmor);

        // Save and temporarily clear prior-movement counters so hypothetical reachability
        // computed during Firing/Physical phases does not add mover.delta_distance to path hexes
        // or reject ground paths after an earlier jump.
        EntityMovementType savedMoved = mover.moved;
        int savedDelta = mover.delta_distance;
        int savedMpUsed = mover.mpUsed;
        boolean savedBackwards = mover.getMovedBackwards();
        boolean savedInReverse = mover.inReverse;
        mover.moved = EntityMovementType.MOVE_NONE;
        mover.delta_distance = 0;
        mover.mpUsed = 0;
        mover.setMovedBackwards(false);
        mover.inReverse = false;
        try {
            List<MovePath> rawGround = new ArrayList<>();
            int walkMp = mover.getWalkMP();
            int groundMove = Math.max(walkMp, mover.getRunMP());
            if (groundMove > 0) {
                Comparator<MovePath> mpThenMaxHexes = (a, b) -> {
                    int cmp = Integer.compare(a.getMpUsed(), b.getMpUsed());
                    return cmp != 0 ? cmp : Integer.compare(b.getHexesMoved(), a.getHexesMoved());
                };
                var spfGround = new MovePathFinder<MovePath>(
                        new MovePathRelaxer(),
                        new NextStepsAdjacencyMap(MoveStepType.FORWARDS),
                        mpThenMaxHexes,
                        game) {
                    java.util.Collection<MovePath> allPaths() {
                        return getPathCostMap().values();
                    }
                };
                spfGround.addFilter(new MovePathLengthFilter(groundMove));
                spfGround.addFilter(new MovePathLegalityFilter(game));
                spfGround.run(new MovePath(game, mover, null));
                for (MovePath p : spfGround.allPaths()) {
                    if (isPathValidAndOnBoard(game, mover, p)) {
                        rawGround.add(p);
                    }
                }
                // Backwards Walk/Cruise movement (TW p. 49 / MoveStep.java, Meks & Ground Vehicles)
                if (walkMp > 0 && !mover.isProne() && !isInfantry) {
                    var spfBack = new MovePathFinder<MovePath>(
                            new MovePathRelaxer(),
                            new NextStepsAdjacencyMap(MoveStepType.BACKWARDS),
                            mpThenMaxHexes,
                            game) {
                        java.util.Collection<MovePath> allPaths() {
                            return getPathCostMap().values();
                        }
                    };
                    spfBack.addFilter(new MovePathLengthFilter(walkMp));
                    spfBack.addFilter(new MovePathLegalityFilter(game));
                    spfBack.run(new MovePath(game, mover, null));
                    for (MovePath p : spfBack.allPaths()) {
                        if (isPathValidAndOnBoard(game, mover, p)) {
                            rawGround.add(p);
                        }
                    }
                }
                // MovePathFinder keys by (Coords, Facing), so MovePathRelaxer overwrites stay-prone
                // facings at startPos with GET_UP paths. Explicitly retain legal stay-prone turns too!
                if (mover.isProne()) {
                    rawGround.add(new MovePath(game, mover, null));
                    for (int turns = 1; turns <= 3; turns++) {
                        MovePath pr = new MovePath(game, mover, null);
                        for (int t = 0; t < turns; t++) pr.addStep(MoveStepType.TURN_RIGHT);
                        if (pr.getMpUsed() <= groundMove && isPathValidAndOnBoard(game, mover, pr)) {
                            rawGround.add(pr);
                        }
                        if (turns < 3) {
                            MovePath pl = new MovePath(game, mover, null);
                            for (int t = 0; t < turns; t++) pl.addStep(MoveStepType.TURN_LEFT);
                            if (pl.getMpUsed() <= groundMove && isPathValidAndOnBoard(game, mover, pl)) {
                                rawGround.add(pl);
                            }
                        }
                    }
                }
            } else {
                MovePath stay = new MovePath(game, mover, null);
                if (isPathValidAndOnBoard(game, mover, stay)) {
                    rawGround.add(stay);
                }
            }

            // Deduplicate ground paths by (destIdx, finalFacing, endsProne) keeping min mpUsed, tie-break max hexesMoved
            Map<Long, CanonicalMove> bestGround = new HashMap<>();
            for (MovePath p : rawGround) {
                Coords dest = p.getFinalCoords();
                if (dest == null) continue;
                int destIdx = dest.getY() * width + dest.getX();
                int facing = isInfantry ? 0 : (((p.getFinalFacing() % 6) + 6) % 6);
                boolean endsProne = p.getFinalProne();
                int mpUsed = p.getMpUsed();
                int hexesMoved = p.getHexesMoved();

                int mode;
                if (mpUsed == 0) {
                    mode = 0; // MOVE_NONE
                } else if (p.getLastStep() != null
                        && p.getLastStep().getMovementType(true) == EntityMovementType.MOVE_RUN) {
                    mode = 2; // MOVE_RUN (captures 1-hex amnesty run too!)
                } else if (mpUsed <= walkMp) {
                    mode = 1; // MOVE_WALK
                } else {
                    mode = 2; // MOVE_RUN
                }
                int tmm = targetMovementModifier(hexesMoved, false);
                boolean psrRisk = groundPathHasPsrRisk(board, mover, p);

                long key = (((long) destIdx) << 8) | (((long) facing) << 1) | (endsProne ? 1L : 0L);
                CanonicalMove prev = bestGround.get(key);
                if (prev == null || mpUsed < prev.mpUsed
                        || (mpUsed == prev.mpUsed && hexesMoved > prev.hexesMoved)) {
                    bestGround.put(key, new CanonicalMove(p, destIdx, facing, mpUsed, hexesMoved, mode, tmm, endsProne, psrRisk));
                }
            }
            result.addAll(bestGround.values());

            // Jump paths (exclude jump-in-place dest == startPos matching movement.rs)
            int jumpMove = mover.getJumpMP();
            if (jumpMove > 0 && !mover.isProne()) {
                ShortestPathFinder spfJump = ShortestPathFinder.newInstanceOfOneToAll(
                        jumpMove, MoveStepType.FORWARDS, game);
                spfJump.run(new MovePath(game, mover, null).addStep(MoveStepType.START_JUMP));
                Map<Long, CanonicalMove> bestJump = new HashMap<>();
                for (MovePath p : spfJump.getAllComputedPathsUncategorized()) {
                    if (!isPathValidAndOnBoard(game, mover, p)) continue;
                    Coords dest = p.getFinalCoords();
                    if (dest == null || dest.equals(startPos)) continue;
                    int destIdx = dest.getY() * width + dest.getX();
                    int facing = isInfantry ? 0 : (((p.getFinalFacing() % 6) + 6) % 6);
                    int mpUsed = p.getMpUsed();
                    int straight = startPos.distance(dest);
                    int tmm = targetMovementModifier(straight, true);
                    Hex dh = board.getHex(dest);
                    boolean psrRisk = (mover instanceof Mek) && dh != null && (dh.terrainLevel(Terrains.WATER) >= 1
                            || Math.max(dh.terrainLevel(Terrains.WOODS), dh.terrainLevel(Terrains.JUNGLE)) >= 2);
                    long key = (((long) destIdx) << 8) | (long) facing;
                    CanonicalMove prev = bestJump.get(key);
                    if (prev == null || mpUsed < prev.mpUsed) {
                        bestJump.put(key, new CanonicalMove(p, destIdx, facing, mpUsed, straight, 3, tmm, false, psrRisk));
                    }
                }
                result.addAll(bestJump.values());
            }
        } finally {
            mover.moved = savedMoved;
            mover.delta_distance = savedDelta;
            mover.mpUsed = savedMpUsed;
            mover.setMovedBackwards(savedBackwards);
            mover.inReverse = savedInReverse;
        }

        // Canonical sort matching action_tree.rs
        result.sort(Comparator
                .comparingInt((CanonicalMove m) -> m.destIdx)
                .thenComparingInt(m -> m.moveMode)
                .thenComparingInt(m -> m.finalFacing)
                .thenComparing(m -> m.endsProne)
                .thenComparingInt(m -> m.mpUsed));
        return result;
    }

    private static boolean groundPathHasPsrRisk(Board board, Entity mover, MovePath p) {
        if (!(mover instanceof Mek)) {
            return false;
        }
        for (MoveStep step : p.getStepVector()) {
            MoveStepType st = step.getType();
            if (st == MoveStepType.GET_UP) {
                return true;
            }
            if (st == MoveStepType.FORWARDS || st == MoveStepType.BACKWARDS
                    || st == MoveStepType.LATERAL_LEFT || st == MoveStepType.LATERAL_RIGHT
                    || st == MoveStepType.LATERAL_LEFT_BACKWARDS || st == MoveStepType.LATERAL_RIGHT_BACKWARDS) {
                Hex hx = board.getHex(step.getPosition());
                if (hx != null && hx.terrainLevel(Terrains.WATER) >= 1) {
                    return true;
                }
            }
        }
        return false;
    }

    public static boolean isPathValidAndOnBoard(Game game, Entity mover, MovePath p) {
        if (p == null || !p.isMoveLegal()) {
            return false;
        }
        if (p.getFinalCoords() == null || game.getBoard().getHex(p.getFinalCoords()) == null) {
            return false;
        }
        if (Compute.stackingViolation(game, mover.getId(), p.getFinalCoords(), mover.climbMode()) != null) {
            return false;
        }
        for (MoveStep step : p.getStepVector()) {
            if (step.getPosition() == null || game.getBoard().getHex(step.getPosition()) == null) {
                return false;
            }
        }
        return true;
    }

    /** Determines whether {@code localPlayer} won initiative this round (1.0 vs 0.0). */
    public static boolean didPlayerWinInitiative(Game game, Player localPlayer) {
        if (game == null || localPlayer == null) {
            return false;
        }
        int myTeamId = localPlayer.getTeam();
        if (myTeamId != Player.TEAM_NONE) {
            Team myTeam = game.getTeamForPlayer(localPlayer);
            if (myTeam != null && myTeam.getInitiative() != null && myTeam.getInitiative().size() > 0) {
                InitiativeRoll myRoll = myTeam.getInitiative();
                boolean beatAll = true;
                boolean compared = false;
                for (Team t : game.getTeams()) {
                    if (t == null || t.getId() == myTeamId) continue;
                    if (t.getInitiative() != null && t.getInitiative().size() > 0) {
                        compared = true;
                        if (myRoll.compareTo(t.getInitiative()) <= 0) {
                            beatAll = false;
                            break;
                        }
                    }
                }
                if (compared) {
                    return beatAll;
                }
            }
        }
        InitiativeRoll myRoll = localPlayer.getInitiative();
        if (myRoll != null && myRoll.size() > 0) {
            boolean beatAll = true;
            boolean compared = false;
            for (Player p : game.getPlayersList()) {
                if (p == null || p.getId() == localPlayer.getId() || p.isObserver()) continue;
                if (p.getInitiative() != null && p.getInitiative().size() > 0) {
                    compared = true;
                    if (myRoll.compareTo(p.getInitiative()) <= 0) {
                        beatAll = false;
                        break;
                    }
                }
            }
            if (compared) {
                return beatAll;
            }
        }
        return false;
    }

    public static boolean isEligibleForCurrentPhase(Game game, CanonicalRoster roster, Entity e) {
        if (!isUnitAlive(e)) {
            return false;
        }
        GamePhase ph = game.getPhase();
        if (ph == null) {
            return false;
        }
        if (ph.isDeployment()) {
            return !e.isDeployed();
        }
        if (!e.isDeployed() || e.isDone()) {
            return false;
        }
        if (ph.isMovement()) {
            if (isEffectivelyImmobile(e)) {
                return false;
            }
            if (e instanceof Tank tk && tk.getStunnedTurns() > 0) {
                return false;
            }
            return true;
        }
        if (ph.isFiring()) {
            if (e.isShutDown() || (e.getCrew() != null && e.getCrew().isUnconscious())) {
                return false;
            }
            if (e instanceof Tank tk && (tk.getStunnedTurns() > 0 || tk.getSensorHits() >= 4)) {
                return false;
            }
            return true;
        }
        if (ph.isPhysical()) {
            if (!(e instanceof Mek)) {
                return false;
            }
            if (isEffectivelyImmobile(e) || e.isProne() || e.isShutDown()
                    || (e.getCrew() != null && e.getCrew().isUnconscious())) {
                return false;
            }
            return !buildPhysicalMask(game, roster, List.of(e)).isEmpty();
        }
        return false;
    }

    private static void sortEdgePairs(List<int[]> edges) {
        edges.sort((a, b) -> {
            int c = Integer.compare(a[0], b[0]);
            return c != 0 ? c : Integer.compare(a[1], b[1]);
        });
    }

    private static void sortEdgePairsWithAttr(List<int[]> edges, List<float[]> attrs) {
        int n = edges.size();
        if (n <= 1) {
            return;
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        java.util.Arrays.sort(order, (i, j) -> {
            int[] a = edges.get(i);
            int[] b = edges.get(j);
            int c = Integer.compare(a[0], b[0]);
            return c != 0 ? c : Integer.compare(a[1], b[1]);
        });
        List<int[]> sortedE = new ArrayList<>(n);
        List<float[]> sortedA = new ArrayList<>(n);
        for (int idx : order) {
            sortedE.add(edges.get(idx));
            sortedA.add(attrs.get(idx));
        }
        edges.clear();
        edges.addAll(sortedE);
        attrs.clear();
        attrs.addAll(sortedA);
    }

    /** Surviving BV scaled strictly by remaining armor+structure ratio (matching {@code unit.rs::surviving_bv}). */
    public static double computeSurvivingBv(Entity e) {
        if (!isUnitAlive(e)) {
            return 0.0;
        }
        double initBv = baseInitialBv(e);
        int numLocs = Math.min(8, e.locations());
        int totalArmor = 0;
        int maxTotalArmor = 0;
        int totalInternal = 0;
        int maxTotalInternal = 0;
        for (int loc = 0; loc < numLocs; loc++) {
            totalArmor += Math.max(0, e.getArmor(loc, false));
            maxTotalArmor += Math.max(0, e.getOArmor(loc, false));
            if (e.hasRearArmor(loc)) {
                totalArmor += Math.max(0, e.getArmor(loc, true));
                maxTotalArmor += Math.max(0, e.getOArmor(loc, true));
            }
            totalInternal += Math.max(0, e.getInternal(loc));
            maxTotalInternal += Math.max(0, e.getOInternal(loc));
        }
        double maxHp = Math.max(1.0, (double) (maxTotalArmor + maxTotalInternal));
        double curHp = Math.max(0.0, (double) (totalArmor + totalInternal));
        return initBv * (curHp / maxHp);
    }

    /**
     * Serializes the exact {@code v2.1} dynamic StateGraph (66-dim units, 14-dim weapons,
     * 14-dim global_context, all 28 edge types sorted canonically).
     */
    public static Map<String, Object> buildStatePayload(
            Game game,
            CanonicalRoster roster,
            Player localPlayer,
            int turnCounter,
            Map<Integer, Coords> lastKnownPositions,
            Map<Integer, List<CanonicalMove>> movesByEntityId,
            Boolean initiativeWinnerOverride,
            double[] initialTeamBvOverride) {
        Board board = game.getBoard();
        int width = board.getWidth();
        int height = board.getHeight();
        List<Entity> units = roster.units;
        int numUnits = units.size();

        List<float[]> entityFeatures = new ArrayList<>(numUnits);
        List<Map<String, Object>> entitiesMeta = new ArrayList<>(numUnits);
        List<float[]> weaponFeatures = new ArrayList<>();

        List<int[]> occupiesEdges = new ArrayList<>();
        List<int[]> equipsEdges = new ArrayList<>();
        List<int[]> declaredAttackEdges = new ArrayList<>();
        List<int[]> losTargetEdges = new ArrayList<>();
        List<float[]> losTargetAttr = new ArrayList<>();
        List<int[]> losThreatEdges = new ArrayList<>();
        List<float[]> losThreatAttr = new ArrayList<>();
        List<int[]> partialCoverEdges = new ArrayList<>();
        List<int[]> movementThreatEdges = new ArrayList<>();
        List<List<int[]>> tmmEdges = new ArrayList<>(5);
        for (int b = 0; b < 5; b++) {
            tmmEdges.add(new ArrayList<>());
        }

        // Pre-scan declared WeaponAttackActions for both `targeted` edges and exact intra-round heat/arm flags
        int[] pendingHeat = new int[numUnits];
        boolean[] pendingArmLa = new boolean[numUnits];
        boolean[] pendingArmRa = new boolean[numUnits];
        for (Enumeration<EntityAction> it = game.getActions(); it.hasMoreElements(); ) {
            EntityAction ea = it.nextElement();
            if (ea instanceof WeaponAttackAction waa) {
                Entity shooter = game.getEntity(waa.getEntityId());
                Integer si = shooter != null ? roster.indexByEntityId.get(shooter.getId()) : null;
                Integer ti = roster.indexByEntityId.get(waa.getTargetId());
                if (shooter != null) {
                    Mounted<?> m = shooter.getEquipment(waa.getWeaponId());
                    if (si != null && shooter instanceof Mek && m instanceof WeaponMounted wm) {
                        pendingHeat[si] += Math.max(0, wm.getType().getHeat());
                        if (!shooter.entityIsQuad()) {
                            if (wm.getLocation() == Mek.LOC_LEFT_ARM) pendingArmLa[si] = true;
                            else if (wm.getLocation() == Mek.LOC_RIGHT_ARM) pendingArmRa[si] = true;
                        }
                    }
                    if (ti != null) {
                        int gid = roster.globalWeaponId(shooter, m);
                        if (gid >= 0) {
                            declaredAttackEdges.add(new int[] { gid, ti });
                        }
                    }
                }
            }
        }

        // Track reachable hexes for every alive deployed non-immobile unit (both teams, all phases!)
        boolean isDeploymentPhase = game.getPhase() != null && game.getPhase().isDeployment();
        List<Set<Integer>> unitReachableHexes = new ArrayList<>(numUnits);
        Set<Integer> friendlyCandidateHexes = new HashSet<>();

        int weaponNodeId = 0;
        for (int ui = 0; ui < numUnits; ui++) {
            Entity u = units.get(ui);
            boolean deployed = u.isDeployed();
            Coords pos = deployed ? u.getPosition() : null;
            if (pos != null && lastKnownPositions != null) {
                lastKnownPositions.put(u.getId(), pos);
            }
            Coords fallbackPos = (deployed && lastKnownPositions != null) ? lastKnownPositions.get(u.getId()) : null;
            entityFeatures.add(extractUnitFeatures(
                    game, u, localPlayer, width, height, fallbackPos,
                    pendingHeat[ui], pendingArmLa[ui], pendingArmRa[ui]));
            entitiesMeta.add(buildEntityMeta(u));

            boolean alive = isUnitAlive(u);
            boolean friendly = isFriendly(u, localPlayer);
            if (alive && deployed && pos != null && board.contains(pos)) {
                int hidx = pos.getY() * width + pos.getX();
                occupiesEdges.add(new int[] { ui, hidx });
                if (friendly) {
                    friendlyCandidateHexes.add(hidx);
                }
            }

            for (WeaponMounted wm : roster.orderedWeapons(u)) {
                weaponFeatures.add(extractWeaponFeatures(u, wm));
                equipsEdges.add(new int[] { weaponNodeId, ui });
                weaponNodeId++;
            }

            Set<Integer> reachSet = new HashSet<>();
            if (alive && !deployed && isDeploymentPhase && friendly) {
                for (DeployOption dop : computeDeploymentOptions(game, u)) {
                    friendlyCandidateHexes.add(dop.destIdx);
                }
            }
            if (alive && deployed && !isEffectivelyImmobile(u)
                    && !(u instanceof Tank tk && tk.getStunnedTurns() > 0)) {
                List<CanonicalMove> moves = movesByEntityId.getOrDefault(u.getId(), List.of());
                Map<Integer, Integer> bestTmm = new HashMap<>();
                for (CanonicalMove mv : moves) {
                    int bucket = Math.max(0, Math.min(4, mv.tmm));
                    Integer prev = bestTmm.get(mv.destIdx);
                    if (prev == null || bucket > prev) {
                        bestTmm.put(mv.destIdx, bucket);
                    }
                    reachSet.add(mv.destIdx);
                    if (friendly) {
                        friendlyCandidateHexes.add(mv.destIdx);
                    }
                }
                for (Map.Entry<Integer, Integer> en : bestTmm.entrySet()) {
                    tmmEdges.get(en.getValue()).add(new int[] { ui, en.getKey() });
                }
                // movementThreat: all in-bounds hexes ADJACENT (distance 1) to enemy reachable hexes
                if (!friendly) {
                    Set<Integer> threatHexes = new HashSet<>();
                    for (int hidx : bestTmm.keySet()) {
                        int hx = hidx % width;
                        int hy = hidx / width;
                        for (int dir = 0; dir < 6; dir++) {
                            Hex adj = board.getHexInDir(hx, hy, dir);
                            if (adj != null && adj.getCoords() != null) {
                                threatHexes.add(adj.getCoords().getY() * width + adj.getCoords().getX());
                            }
                        }
                    }
                    for (int th : threatHexes) {
                        movementThreatEdges.add(new int[] { ui, th });
                    }
                }
            }
            unitReachableHexes.add(reachSet);
        }

        // LOSTarget (unit -> enemy unit + 7-dim SE(2) edge_attr)
        // + LOSThreat / partialCover (enemy -> friendly candidate hexes + 4-dim SE(2) edge_attr)
        List<Integer> sortedFriendlyCand = new ArrayList<>(friendlyCandidateHexes);
        sortedFriendlyCand.sort(Integer::compareTo);
        final double piOver3 = Math.PI / 3.0;

        for (int ui = 0; ui < numUnits; ui++) {
            Entity u = units.get(ui);
            if (!isUnitAlive(u) || !u.isDeployed() || u.getPosition() == null) {
                continue;
            }
            Hex uHex = board.getHex(u.getPosition());
            int uAbsElev = (uHex != null ? uHex.getLevel() : 0) + u.getElevation();
            boolean uIsInf = (u instanceof Infantry) && !(u instanceof BattleArmor);
            int uFacing = uIsInf ? 0 : (((u.getFacing() % 6) + 6) % 6);
            int uSecFacing = uIsInf ? 0 : (((u.getSecondaryFacing() % 6) + 6) % 6);

            for (int ti = 0; ti < numUnits; ti++) {
                if (ui == ti) continue;
                Entity t = units.get(ti);
                if (!isUnitAlive(t) || !t.isDeployed() || t.getPosition() == null || !u.isEnemyOf(t)) {
                    continue;
                }
                LosEffects los = LosEffects.calculateLOS(game, u, t);
                if (los.canSee()) {
                    losTargetEdges.add(new int[] { ui, ti });
                    float dist = u.getPosition().distance(t.getPosition()) / 24.0f;
                    Hex tHex = board.getHex(t.getPosition());
                    int tAbsElev = (tHex != null ? tHex.getLevel() : 0) + t.getElevation();
                    float elevDiff = (uAbsElev - tAbsElev) / 10.0f;
                    int rawMod = los.getLightWoods() + 2 * los.getHeavyWoods()
                            + (los.getTargetCover() != LosEffects.COVER_NONE ? 1 : 0);
                    float losMod = Math.min(4, Math.max(0, rawMod)) / 4.0f;
                    float sinAtk, cosAtk, sinDef, cosDef;
                    if (u.getPosition().equals(t.getPosition())) {
                        sinAtk = 0.0f;
                        cosAtk = 1.0f;
                        sinDef = 0.0f;
                        cosDef = 1.0f;
                    } else {
                        boolean tIsInf = (t instanceof Infantry) && !(t instanceof BattleArmor);
                        int tFacing = tIsInf ? 0 : (((t.getFacing() % 6) + 6) % 6);
                        double relAtk = u.getPosition().radian(t.getPosition()) - uSecFacing * piOver3;
                        double relDef = t.getPosition().radian(u.getPosition()) - tFacing * piOver3;
                        sinAtk = (float) Math.sin(relAtk);
                        cosAtk = (float) Math.cos(relAtk);
                        sinDef = (float) Math.sin(relDef);
                        cosDef = (float) Math.cos(relDef);
                    }
                    losTargetAttr.add(new float[] { dist, elevDiff, losMod, sinAtk, cosAtk, sinDef, cosDef });
                }
            }

            if (!isFriendly(u, localPlayer)) {
                int uMaxReadyRange = maxReadyWeaponRange(roster, u);
                for (int hidx : sortedFriendlyCand) {
                    int hx = hidx % width;
                    int hy = hidx / width;
                    Coords hc = new Coords(hx, hy);
                    int dist = u.getPosition().distance(hc);
                    if (dist == 0) {
                        continue;
                    }
                    Hex attHex = board.getHex(u.getPosition());
                    Hex tgtHex = board.getHex(hc);
                    if (attHex == null || tgtHex == null) {
                        continue;
                    }
                    int waterDepth = Math.max(0, tgtHex.terrainLevel(Terrains.WATER));
                    int targetElevH2 = waterDepth > 0 ? -waterDepth : 0;
                    int attHeight = u.getHeight();
                    int attAbs = attHeight + u.getElevation() + attHex.getLevel();
                    boolean attUW = attHex.containsTerrain(Terrains.WATER) && attHex.depth() > 0 && attAbs < attHex.getLevel();
                    boolean attIW = attHex.containsTerrain(Terrains.WATER) && attHex.depth() > 0 && attAbs == attHex.getLevel();
                    boolean attOL = !(attUW || attIW);

                    // Height-2 standing Mek LOS at targetElevH2 (-waterDepth)
                    int tgtAbsH2 = 1 + targetElevH2 + tgtHex.getLevel();
                    LosEffects.AttackInfo aiH2 = new LosEffects.AttackInfo();
                    aiH2.attackerIsMek = u instanceof Mek;
                    aiH2.attackPos = u.getPosition();
                    aiH2.boardId = game.getBoard().getBoardId();
                    aiH2.attackerId = u.getId();
                    aiH2.targetPos = hc;
                    aiH2.targetEntity = true;
                    aiH2.targetIsMek = true;
                    aiH2.targetId = Entity.NONE;
                    aiH2.attackHeight = attHeight;
                    aiH2.targetHeight = 1;
                    aiH2.attackAbsHeight = attAbs;
                    aiH2.targetAbsHeight = tgtAbsH2;
                    aiH2.attUnderWater = attUW;
                    aiH2.attInWater = attIW;
                    aiH2.attOnLand = attOL;
                    boolean tgtUwH2 = tgtHex.containsTerrain(Terrains.WATER) && tgtHex.depth() > 0 && tgtAbsH2 < tgtHex.getLevel();
                    boolean tgtIwH2 = tgtHex.containsTerrain(Terrains.WATER) && tgtHex.depth() > 0 && tgtAbsH2 == tgtHex.getLevel();
                    aiH2.targetUnderWater = tgtUwH2;
                    aiH2.targetInWater = tgtIwH2;
                    aiH2.targetOnLand = !(tgtUwH2 || tgtIwH2);
                    aiH2.underWaterCombat = tgtUwH2 || attUW;
                    LosEffects losH2 = LosEffects.calculateLos(game, aiH2);

                    // Height-1 Tank/Infantry/Prone-Mek/Hover-surface LOS at targetElev = 0
                    int tgtAbsH1 = tgtHex.getLevel();
                    LosEffects.AttackInfo aiH1 = new LosEffects.AttackInfo();
                    aiH1.attackerIsMek = u instanceof Mek;
                    aiH1.attackPos = u.getPosition();
                    aiH1.boardId = game.getBoard().getBoardId();
                    aiH1.attackerId = u.getId();
                    aiH1.targetPos = hc;
                    aiH1.targetEntity = true;
                    aiH1.targetIsMek = false;
                    aiH1.targetId = Entity.NONE;
                    aiH1.attackHeight = attHeight;
                    aiH1.targetHeight = 0;
                    aiH1.attackAbsHeight = attAbs;
                    aiH1.targetAbsHeight = tgtAbsH1;
                    aiH1.attUnderWater = attUW;
                    aiH1.attInWater = attIW;
                    aiH1.attOnLand = attOL;
                    boolean tgtIwH1 = tgtHex.containsTerrain(Terrains.WATER) && tgtHex.depth() > 0;
                    aiH1.targetUnderWater = false;
                    aiH1.targetInWater = tgtIwH1;
                    aiH1.targetOnLand = !tgtIwH1;
                    aiH1.underWaterCombat = attUW;
                    LosEffects losH1 = LosEffects.calculateLos(game, aiH1);

                    boolean seeH2 = losH2.canSee();
                    boolean seeH1 = losH1.canSee();
                    if (seeH2 || seeH1) {
                        int hElevEff = seeH2 ? targetElevH2 : 0;
                        int hAbsElev = tgtHex.getLevel() + hElevEff;
                        float elevDiff = (uAbsElev - hAbsElev) / 10.0f;
                        LosEffects losRef = seeH2 ? losH2 : losH1;
                        int rawMod = losRef.getLightWoods() + 2 * losRef.getHeavyWoods()
                                + (losRef.getTargetCover() != LosEffects.COVER_NONE ? 1 : 0);
                        float losMod = Math.min(4, Math.max(0, rawMod)) / 4.0f;
                        float relCos = (float) Math.cos(u.getPosition().radian(hc) - uFacing * piOver3);
                        float enemyInRange = (dist <= uMaxReadyRange) ? 1.0f : 0.0f;
                        losThreatEdges.add(new int[] { ui, hidx });
                        losThreatAttr.add(new float[] {
                                dist / 24.0f, elevDiff, losMod, relCos,
                                seeH2 ? 1.0f : 0.0f, seeH1 ? 1.0f : 0.0f,
                                enemyInRange
                        });
                        if (seeH2 && losH2.getTargetCover() != LosEffects.COVER_NONE) {
                            partialCoverEdges.add(new int[] { ui, hidx });
                        }
                    }
                }
            }
        }

        // Canonical (src, dst) edge sort (with edge_attr rows) for bit-exact Layer 4 parity
        sortEdgePairs(occupiesEdges);
        sortEdgePairs(equipsEdges);
        sortEdgePairs(declaredAttackEdges);
        sortEdgePairsWithAttr(losTargetEdges, losTargetAttr);
        sortEdgePairsWithAttr(losThreatEdges, losThreatAttr);
        sortEdgePairs(partialCoverEdges);
        sortEdgePairs(movementThreatEdges);
        for (int b = 0; b < 5; b++) {
            sortEdgePairs(tmmEdges.get(b));
        }

        // Global context (12 dims, schema/state_schema.json)
        double myCurBv = 0.0;
        double enCurBv = 0.0;
        double myInitBv = 0.0;
        double enInitBv = 0.0;
        int myActLeft = 0;
        int enActLeft = 0;
        for (Entity u : units) {
            boolean friendly = isFriendly(u, localPlayer);
            double uInit = baseInitialBv(u);
            double uCur = computeSurvivingBv(u);
            if (friendly) {
                myInitBv += uInit;
                myCurBv += uCur;
                if (isEligibleForCurrentPhase(game, roster, u)) myActLeft++;
            } else {
                enInitBv += uInit;
                enCurBv += uCur;
                if (isEligibleForCurrentPhase(game, roster, u)) enActLeft++;
            }
        }
        if (initialTeamBvOverride != null && initialTeamBvOverride.length == 2) {
            myInitBv = initialTeamBvOverride[0];
            enInitBv = initialTeamBvOverride[1];
        }
        float totalInitBv = (float) Math.max(myInitBv + enInitBv, 1.0);

        float phaseId = 3.0f;
        if (game.getPhase() != null) {
            if (game.getPhase().isDeployment()) phaseId = 0.0f;
            else if (game.getPhase().isMovement()) phaseId = 1.0f;
            else if (game.getPhase().isFiring()) phaseId = 2.0f;
            else if (game.getPhase().isPhysical()) phaseId = 3.0f;
        }
        boolean initWin = initiativeWinnerOverride != null
                ? initiativeWinnerOverride
                : didPlayerWinInitiative(game, localPlayer);

        float[] globalContext = new float[] {
                Math.min(turnCounter, 300) / 300.0f,       // 0: turn_norm (compact [0, 1])
                game.getRoundCount() / 30.0f,              // 1: round_norm
                phaseId / 3.0f,                            // 2: phase_id_norm (0=Deploy..3=Phys)
                initWin ? 1.0f : 0.0f,                     // 3: is_initiative_winner
                myActLeft / 12.0f,                         // 4: my_activations_left
                enActLeft / 12.0f,                         // 5: enemy_activations_left
                (float) myCurBv / totalInitBv,             // 6: bv1_norm
                (float) enCurBv / totalInitBv,             // 7: bv2_norm
                0.0f,                                      // 8: vp1
                0.0f,                                      // 9: vp2
                width / 32.0f,                             // 10: board_width_norm
                height / 34.0f                             // 11: board_height_norm
        };

        Map<String, Object> state = new LinkedHashMap<>();
        state.put("schema_version", SCHEMA_VERSION);
        state.put("phase_main", game.getPhase() != null ? game.getPhase().name() : "UNKNOWN");
        state.put("turn_number", turnCounter);
        state.put("round_number", game.getRoundCount());
        state.put("current_player_id", localPlayer != null ? localPlayer.getId() : 0);
        state.put("my_activations_left", myActLeft);
        state.put("enemy_activations_left", enActLeft);
        state.put("global_context", globalContext);

        state.put("entities", entityFeatures);
        state.put("entities_meta", entitiesMeta);
        state.put("entity_id_map", roster.entityIds);
        state.put("entity_vec_indices", roster.mmVecIndices);
        state.put("weapons", weaponFeatures);

        state.put("occupies_edges", occupiesEdges);
        state.put("equips_edges", equipsEdges);
        state.put("declared_attack_edges", declaredAttackEdges);
        state.put("los_target_edges", losTargetEdges);
        state.put("los_target_edge_attr", losTargetAttr);
        state.put("los_threat_edges", losThreatEdges);
        state.put("los_threat_edge_attr", losThreatAttr);
        state.put("partial_cover_edges", partialCoverEdges);
        state.put("movement_threat_edges", movementThreatEdges);
        for (int b = 0; b < 5; b++) {
            state.put("move_type_tmm_" + b + "_edges", tmmEdges.get(b));
        }
        return state;
    }

    private static Map<String, Object> buildEntityMeta(Entity e) {
        Map<String, Object> meta = new LinkedHashMap<>();
        meta.put("id", e.getId());
        meta.put("name", e.getDisplayName());
        meta.put("owner", e.getOwner() != null ? e.getOwner().getName() : "Unknown");
        List<Map<String, Object>> locs = new ArrayList<>();
        for (int loc = 0; loc < e.locations(); loc++) {
            Map<String, Object> ld = new LinkedHashMap<>();
            ld.put("name", e.getLocationName(loc));
            ld.put("armor", Math.max(0, e.getArmor(loc)));
            ld.put("o_armor", Math.max(0, e.getOArmor(loc)));
            ld.put("internal", Math.max(0, e.getInternal(loc)));
            ld.put("o_internal", Math.max(0, e.getOInternal(loc)));
            if (e.hasRearArmor(loc)) {
                ld.put("rear_armor", Math.max(0, e.getArmor(loc, true)));
                ld.put("o_rear_armor", Math.max(0, e.getOArmor(loc, true)));
            }
            locs.add(ld);
        }
        meta.put("locations", locs);
        List<String> wNames = new ArrayList<>();
        for (WeaponMounted wm : canonicalWeaponList(e)) {
            String nm = wm.getType().getName();
            int pooled = pooledAmmoShots(e, wm.getType());
            if (pooled >= 0) {
                nm += " (" + pooled + ")";
            }
            wNames.add(nm);
        }
        meta.put("weapons", wNames);
        return meta;
    }

    /** Extract canonical v2 indices for selectable entities (sorted ascending by v2 unit index). */
    public static List<Integer> extractSelectableIndices(CanonicalRoster roster, List<Entity> selectable) {
        List<Integer> out = new ArrayList<>();
        if (selectable == null) return out;
        for (Entity e : selectable) {
            if (e == null) continue;
            Integer idx = roster.indexByEntityId.get(e.getId());
            if (idx != null && !out.contains(idx)) {
                out.add(idx);
            }
        }
        out.sort(Integer::compareTo);
        return out;
    }

    /** Build v2 Movement mask + executable MovePath list aligned with {@code path_index}. */
    public static List<MovePath> buildMovementMask(
            CanonicalRoster roster,
            List<Entity> movers,
            Map<Integer, List<CanonicalMove>> movesByEntityId,
            List<RLActionMask.RLPathMask> maskOut) {
        List<MovePath> pathsOut = new ArrayList<>();
        maskOut.clear();
        List<Entity> sortedMovers = new ArrayList<>();
        for (Entity m : movers) {
            if (m != null && roster.indexByEntityId.containsKey(m.getId())) {
                sortedMovers.add(m);
            }
        }
        sortedMovers.sort(Comparator.comparingInt(e -> roster.indexByEntityId.get(e.getId())));

        int pathIdx = 0;
        for (Entity mover : sortedMovers) {
            int srcIdx = roster.indexByEntityId.get(mover.getId());
            List<CanonicalMove> moves = movesByEntityId.getOrDefault(mover.getId(), List.of());
            for (CanonicalMove cm : moves) {
                pathsOut.add(cm.path);
                RLActionMask.RLPathMask pm = new RLActionMask.RLPathMask();
                pm.source_entity_index = srcIdx;
                pm.path_index = pathIdx++;
                pm.dest_index = cm.destIdx;
                if (cm.path != null && cm.path.getFinalCoords() != null) {
                    pm.dest_x = cm.path.getFinalCoords().getX();
                    pm.dest_y = cm.path.getFinalCoords().getY();
                }
                pm.dest_facing = cm.finalFacing;
                pm.mp_used = cm.mpUsed;
                pm.hexes_moved = cm.hexesMoved;
                pm.move_mode = cm.moveMode;
                pm.tmm = cm.tmm;
                pm.ends_prone = cm.endsProne;
                pm.psr_risk = cm.psrRisk;
                pm.is_walk = (cm.moveMode == 1);
                pm.is_run = (cm.moveMode == 2);
                pm.is_jump = (cm.moveMode == 3);
                pm.has_masc = cm.path.hasActiveMASC();
                pm.has_supercharger = cm.path.hasActiveSupercharger();
                maskOut.add(pm);
            }
        }
        return pathsOut;
    }

    /**
     * Build v2 Firing mask matching {@code action_tree.rs} exactly (including {@code to_hit <= 12}
     * cutoff, {@code is_rear_arc}, {@code in_forward_arc} for TW p. 109 primary enforcement,
     * and full weapon kinematics for canonical weapon-slot construction in Python {@code StateParser}).
     */
    public static List<RLActionMask.RLTwistMask> buildFiringMask(
            Game game,
            CanonicalRoster roster,
            List<Entity> shooters) {
        List<RLActionMask.RLTwistMask> validTwists = new ArrayList<>();
        List<Entity> sortedShooters = new ArrayList<>();
        for (Entity s : shooters) {
            if (s != null && roster.indexByEntityId.containsKey(s.getId())) {
                sortedShooters.add(s);
            }
        }
        sortedShooters.sort(Comparator.comparingInt(e -> roster.indexByEntityId.get(e.getId())));

        for (Entity shooter : sortedShooters) {
            if (!shooter.isDeployed() || shooter.getPosition() == null) continue;
            if (shooter instanceof Tank tk && (tk.getStunnedTurns() > 0 || tk.getSensorHits() >= 4)) {
                continue;
            }
            int srcIdx = roster.indexByEntityId.get(shooter.getId());
            int originalSecFacing = shooter.getSecondaryFacing();
            boolean canTwist = canChangeSecondaryFacing(shooter);
            List<Integer> twists = validTwistsFor(shooter);

            try {
                for (int tw : twists) {
                    if (canTwist) {
                        int newFacing = ((shooter.getFacing() + tw) % 6 + 6) % 6;
                        shooter.setSecondaryFacing(newFacing, false);
                    }

                    List<RLActionMask.RLTargetMask> targetsMask = new ArrayList<>();
                    for (int ti = 0; ti < roster.units.size(); ti++) {
                        Entity target = roster.units.get(ti);
                        if (!isUnitAlive(target) || !target.isDeployed() || !target.isEnemyOf(shooter)) continue;
                        if (shooter.getPosition() == null || target.getPosition() == null) continue;

                        boolean inFrontArc = ComputeArc.isInArc(
                                shooter.getPosition(), shooter.getSecondaryFacing(), target, shooter.getForwardArc());
                        int secondaryPenalty = (inFrontArc || shooter instanceof BattleArmor) ? 1 : 2;
                        if (shooter.hasAbility(OptionsConstants.GUNNERY_MULTI_TASKER)) {
                            secondaryPenalty = Math.max(0, secondaryPenalty - 1);
                        }

                        List<RLActionMask.RLWeaponMask> validWeapons = new ArrayList<>();
                        List<WeaponMounted> wList = roster.orderedWeapons(shooter);
                        for (int wi = 0; wi < wList.size(); wi++) {
                            WeaponMounted wm = wList.get(wi);
                            if (!isWeaponReady(shooter, wm)) continue;

                            ensureWeaponLoadedFromPool(shooter, wm);
                            ToHitData toHit = WeaponAttackAction.toHit(
                                    game, shooter.getId(), target, shooter.getEquipmentNum(wm), false);
                            int thVal = toHit.getValue();
                            if (thVal == TargetRoll.IMPOSSIBLE || thVal == TargetRoll.AUTOMATIC_FAIL || thVal > 12) {
                                continue;
                            }
                            WeaponType wt = wm.getType();
                            boolean isInfWpn = (shooter instanceof Infantry) && (wt instanceof InfantryWeapon);
                            boolean isCluster = !isInfWpn && isClusterWeapon(wt);
                            int rack = isCluster ? Math.max(1, wt.getRackSize()) : 1;
                            int pooled = isInfWpn ? -1 : pooledAmmoShots(shooter, wt);

                            RLActionMask.RLWeaponMask wData = new RLActionMask.RLWeaponMask();
                            wData.weapon_id = roster.weaponNodeOffset[srcIdx] + wi;
                            wData.weapon_ord = wi;
                            wData.weapon_name = wm.getName();
                            wData.to_hit = thVal;
                            wData.secondary_to_hit = thVal + secondaryPenalty;
                            wData.weapon_heat = (shooter instanceof Mek) ? (float) Math.max(0, wt.getHeat()) : 0.0f;
                            wData.ammo_ratio = (pooled < 0) ? 1.0f : (Math.min(pooled, 20) / 20.0f);
                            wData.base_damage = weaponMaxDamage(shooter, wt);
                            wData.is_cluster = isCluster;
                            wData.is_lrm = !isInfWpn && isLrmWeapon(wt);
                            wData.is_srm = !isInfWpn && isSrmWeapon(wt);
                            wData.rack_size = rack;
                            wData.is_infantry_weapon = isInfWpn;
                            if (isInfWpn && shooter instanceof megamek.common.units.ConvInfantry ci) {
                                wData.infantry_shooters = infantryShootingStrength(ci);
                                wData.infantry_dmg_per_trooper = (float) ci.getDamagePerTrooper();
                            } else {
                                wData.infantry_shooters = 0;
                                wData.infantry_dmg_per_trooper = 0.0f;
                            }
                            validWeapons.add(wData);
                        }

                        if (!validWeapons.isEmpty()) {
                            RLActionMask.RLTargetMask tm = new RLActionMask.RLTargetMask();
                            tm.source_entity_index = srcIdx;
                            tm.target_entity_index = ti;
                            tm.target_entity_id = target.getId();
                            tm.target_dist = shooter.getPosition().distance(target.getPosition());
                            tm.target_armor_ratio = computeTotalArmorRatio(target);
                            tm.target_is_prone = target.isProne();
                            tm.in_forward_arc = inFrontArc;
                            tm.is_rear_arc = !inFrontArc;
                            tm.valid_weapons = validWeapons;
                            targetsMask.add(tm);
                        }
                    }

                    // Match action_tree.rs:939 — only emit TORSO_TWIST branch if >= 1 valid target exists!
                    if (!targetsMask.isEmpty()) {
                        RLActionMask.RLTwistMask twistMask = new RLActionMask.RLTwistMask();
                        twistMask.source_entity_index = srcIdx;
                        twistMask.twist = tw;
                        twistMask.valid_targets = targetsMask;
                        validTwists.add(twistMask);
                    }
                }
            } finally {
                shooter.setSecondaryFacing(originalSecFacing, false);
            }
        }
        return validTwists;
    }

    /** Build v2 Physical mask matching {@code action_tree.rs:1139-1256} (distance==1, to_hit<=12, exact damage). */
    public static List<RLActionMask.RLTargetMask> buildPhysicalMask(
            Game game,
            CanonicalRoster roster,
            List<Entity> shooters) {
        List<RLActionMask.RLTargetMask> targetsMask = new ArrayList<>();
        List<Entity> sortedShooters = new ArrayList<>();
        for (Entity s : shooters) {
            if (s != null && roster.indexByEntityId.containsKey(s.getId())) {
                sortedShooters.add(s);
            }
        }
        sortedShooters.sort(Comparator.comparingInt(e -> roster.indexByEntityId.get(e.getId())));

        for (Entity shooter : sortedShooters) {
            if (!(shooter instanceof Mek) || !shooter.isDeployed() || shooter.getPosition() == null) {
                continue;
            }
            int srcIdx = roster.indexByEntityId.get(shooter.getId());
            boolean isQuad = shooter.entityIsQuad();

            for (int ti = 0; ti < roster.units.size(); ti++) {
                Entity target = roster.units.get(ti);
                if (!isUnitAlive(target) || !target.isDeployed() || !target.isEnemyOf(shooter)
                        || target.getPosition() == null) {
                    continue;
                }
                if (shooter.getPosition().distance(target.getPosition()) != 1) {
                    continue;
                }

                List<RLActionMask.RLPhysicalMask> validAttacks = new ArrayList<>();
                boolean tgtInf = target instanceof Infantry;

                // 0: PunchLeft, 1: PunchRight (Biped Meks only)
                if (!isQuad) {
                    int[] arms = new int[] { PunchAttackAction.LEFT, PunchAttackAction.RIGHT };
                    int[] punchPo = new int[] { PhysicalOption.PUNCH_LEFT, PhysicalOption.PUNCH_RIGHT };
                    String[] punchNames = new String[] { "PUNCH_LEFT", "PUNCH_RIGHT" };
                    for (int i = 0; i < 2; i++) {
                        ToHitData th = PunchAttackAction.toHit(game, shooter.getId(), target, arms[i], false);
                        int val = th.getValue();
                        if (val != TargetRoll.IMPOSSIBLE && val != TargetRoll.AUTOMATIC_FAIL && val <= 12) {
                            RLActionMask.RLPhysicalMask att = new RLActionMask.RLPhysicalMask();
                            att.action_type = punchPo[i];
                            att.atk_kind_idx = i; // 0=PunchL, 1=PunchR
                            att.name = punchNames[i];
                            att.to_hit = val;
                            att.base_damage = (float) PunchAttackAction.getDamageFor(shooter, arms[i], tgtInf, false);
                            att.self_psr_risk = false;
                            validAttacks.add(att);
                        }
                    }
                }

                // 2: KickLeft, 3: KickRight (Biped rear legs & Quad front legs)
                int[] legs = new int[] { KickAttackAction.LEFT, KickAttackAction.RIGHT };
                int[] kickPo = new int[] { PhysicalOption.KICK_LEFT, PhysicalOption.KICK_RIGHT };
                String[] kickNames = new String[] { "KICK_LEFT", "KICK_RIGHT" };
                for (int i = 0; i < 2; i++) {
                    ToHitData th = KickAttackAction.toHit(game, shooter.getId(), target, legs[i]);
                    int val = th.getValue();
                    if (val != TargetRoll.IMPOSSIBLE && val != TargetRoll.AUTOMATIC_FAIL && val <= 12) {
                        RLActionMask.RLPhysicalMask att = new RLActionMask.RLPhysicalMask();
                        att.action_type = kickPo[i];
                        att.atk_kind_idx = 2 + i; // 2=KickL, 3=KickR
                        att.name = kickNames[i];
                        att.to_hit = val;
                        att.base_damage = (float) KickAttackAction.getDamageFor(shooter, legs[i], tgtInf);
                        att.self_psr_risk = true;
                        validAttacks.add(att);
                    }
                }

                // 4: Push (Biped Meks only)
                if (!isQuad) {
                    ToHitData pushTh = PushAttackAction.toHit(game, shooter.getId(), target);
                    int pVal = pushTh.getValue();
                    if (pVal != TargetRoll.IMPOSSIBLE && pVal != TargetRoll.AUTOMATIC_FAIL && pVal <= 12) {
                        RLActionMask.RLPhysicalMask att = new RLActionMask.RLPhysicalMask();
                        att.action_type = PhysicalOption.PUSH_ATTACK;
                        att.atk_kind_idx = 4;
                        att.name = "PUSH";
                        att.to_hit = pVal;
                        att.base_damage = 0.0f;
                        att.self_psr_risk = false;
                        validAttacks.add(att);
                    }
                }

                if (!validAttacks.isEmpty()) {
                    RLActionMask.RLTargetMask tm = new RLActionMask.RLTargetMask();
                    tm.source_entity_index = srcIdx;
                    tm.target_entity_index = ti;
                    tm.target_entity_id = target.getId();
                    tm.target_armor_ratio = computeTotalArmorRatio(target);
                    tm.target_is_prone = target.isProne();
                    tm.valid_attacks = validAttacks;
                    targetsMask.add(tm);
                }
            }
        }
        return targetsMask;
    }

    private static float computeTotalArmorRatio(Entity e) {
        int cur = 0;
        int maxA = 0;
        int n = Math.min(8, e.locations());
        for (int loc = 0; loc < n; loc++) {
            cur += Math.max(0, e.getArmor(loc, false));
            maxA += Math.max(0, e.getOArmor(loc, false));
            if (e.hasRearArmor(loc)) {
                cur += Math.max(0, e.getArmor(loc, true));
                maxA += Math.max(0, e.getOArmor(loc, true));
            }
        }
        return cur / (float) Math.max(maxA, 1);
    }
}
