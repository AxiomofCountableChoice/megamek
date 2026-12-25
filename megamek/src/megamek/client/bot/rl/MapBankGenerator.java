/*
 * Copyright (c) 2026 - The MegaMek Team. All Rights Reserved.
 *
 * Headless MegaMek Procedural Map Bank Generator for BattleTech RL Training.
 * Uses live MegaMek `BoardUtilities.generateRandom(MapSettings)` across 6 diverse
 * IntroTech-clean terrain themes to export authentic 16x17 and 32x17 `.board` files
 * with zero Java-to-Rust map-generator port drift.
 */
package megamek.client.bot.rl;

import megamek.common.board.Board;
import megamek.common.loaders.MapSettings;
import megamek.common.util.BoardUtilities;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Random;

public class MapBankGenerator {

    private static final String[] THEMES = new String[] {
        "open_plains",
        "rolling_hills",
        "wooded_ridge",
        "desert_canyon",
        "lakes_valleys",
        "mixed_skirmish"
    };

    private static MapSettings buildCleanThemeSettings(int width, int height, String theme, Random rng) {
        MapSettings ms = MapSettings.getInstance();
        ms.setBoardSize(width, height);
        ms.setMedium(MapSettings.MEDIUM_GROUND);
        ms.setAlgorithmToUse(rng.nextInt(3));

        // Zero out all non-IntroTech / unsupported v1 terrains so 100% of maps pass Board::is_clean_v1
        ms.setJungleParams(0, 0, 0, 0, 0, 0);
        ms.setFoliageParams(0, 0, 0, 0, 0);
        ms.setSandParams(0, 0, 0, 0);
        ms.setSnowParams(0, 0, 0, 0);
        ms.setTundraParams(0, 0, 0, 0);
        ms.setPlantedFieldParams(0, 0, 0, 0);
        ms.setSwampParams(0, 0, 0, 0);
        ms.setRubbleParams(0, 0, 0, 0, 0);
        ms.setFortifiedParams(0, 0, 0, 0);
        ms.setIceParams(0, 0, 0, 0);
        ms.setCliffParam(0);
        ms.setCraterParam(0, 0, 0, 0, 0);
        ms.setSpecialFX(0, 0, 0, 0, 0);
        ms.setCityParams(0, "NONE", 10, 40, 1, 2, 0, 0);
        ms.setMountainParams(0, 4, 6, 3, 5, MapSettings.MOUNTAIN_PLAIN);
        ms.setPavementParams(0, 0, 0, 0);
        ms.setRiverParam(0);
        ms.setRoadParam(0);
        ms.setInvertNegativeTerrain(0);

        int scale = (width >= 30) ? 2 : 1;

        switch (theme) {
            case "open_plains":
                // Open low-woods maneuver battlefields punishing stationary woods-camping
                ms.setElevationParams(15 + rng.nextInt(25), 2 + rng.nextInt(2), 10);
                ms.setForestParams(0, 2 * scale, 2, 5, 15, 0);
                ms.setRoughParams(1 * scale, 4 * scale, 1, 3, 0);
                ms.setWaterParams(0, 1 * scale, 2, 5, 20);
                ms.setRoadParam(rng.nextInt(100) < 40 ? 60 : 0);
                break;

            case "rolling_hills":
                // Elevation-rich ridgelines with moderate cover and strong Height-1/Height-2 LOS geometry
                ms.setElevationParams(50 + rng.nextInt(35), 4 + rng.nextInt(3), 15);
                ms.setForestParams(2 * scale, 5 * scale, 3, 7, 25, 0);
                ms.setRoughParams(1 * scale, 4 * scale, 1, 3, 0);
                ms.setWaterParams(0, 1 * scale, 2, 5, 20);
                ms.setMountainParams(scale, 4, 7, 3, 5, MapSettings.MOUNTAIN_PLAIN);
                break;

            case "wooded_ridge":
                // Classic BattleTech woodland corridors with clear firing lanes
                ms.setElevationParams(30 + rng.nextInt(35), 3 + rng.nextInt(3), 10);
                ms.setForestParams(4 * scale, 8 * scale, 4, 10, 35, 0);
                ms.setRoughParams(1, 3 * scale, 1, 2, 0);
                ms.setWaterParams(0, 1 * scale, 3, 6, 25);
                ms.setRoadParam(rng.nextInt(100) < 50 ? 70 : 0);
                break;

            case "desert_canyon":
                // Sparse cover, sharp elevation ridges, rough corridors (stress-tests mobile TMM & brawlers!)
                ms.setElevationParams(55 + rng.nextInt(35), 5 + rng.nextInt(3), 45);
                ms.setForestParams(0, 1 * scale, 2, 4, 10, 0);
                ms.setRoughParams(3 * scale, 7 * scale, 2, 4, 0);
                ms.setWaterParams(0, 0, 0, 0, 0);
                ms.setMountainParams(scale, 3, 6, 4, 6, MapSettings.MOUNTAIN_PLAIN);
                break;

            case "lakes_valleys":
                // Water hazards & river/lake choke points (tests Hover water-gliding & heat-sink cooling!)
                ms.setElevationParams(25 + rng.nextInt(30), 3 + rng.nextInt(2), 20);
                ms.setForestParams(2 * scale, 5 * scale, 3, 7, 25, 0);
                ms.setRoughParams(1, 3 * scale, 1, 3, 0);
                ms.setWaterParams(2 * scale, 4 * scale, 4, 9, 45);
                ms.setRiverParam(rng.nextInt(100) < 40 ? 75 : 0);
                break;

            default: // "mixed_skirmish"
                ms.setElevationParams(35 + rng.nextInt(40), 3 + rng.nextInt(4), 20);
                ms.setForestParams(2 * scale, 6 * scale, 3, 9, 30, 0);
                ms.setRoughParams(1 * scale, 5 * scale, 1, 3, 0);
                ms.setWaterParams(0, 2 * scale, 3, 7, 30);
                ms.setRoadParam(rng.nextInt(100) < 35 ? 65 : 0);
                ms.setPavementParams(0, rng.nextInt(2) * scale, 2, 4);
                break;
        }
        return ms;
    }

    public static void main(String[] args) throws Exception {
        Path outDir = Path.of("python-rl/generated_maps");
        int count16 = 150;
        int count32 = 150;
        long seed = 20261225L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--out-dir":
                    outDir = Path.of(args[++i]);
                    break;
                case "--count-16":
                    count16 = Integer.parseInt(args[++i]);
                    break;
                case "--count-32":
                    count32 = Integer.parseInt(args[++i]);
                    break;
                case "--seed":
                    seed = Long.parseLong(args[++i]);
                    break;
                default:
                    break;
            }
        }

        Path dir16 = outDir.resolve("16x17");
        Path dir32 = outDir.resolve("32x17");
        Files.createDirectories(dir16);
        Files.createDirectories(dir32);

        Random rng = new Random(seed);
        long t0 = System.currentTimeMillis();

        int gen16 = 0;
        for (int i = 0; i < count16; i++) {
            String theme = THEMES[i % THEMES.length];
            MapSettings ms = buildCleanThemeSettings(16, 17, theme, rng);
            Board board = BoardUtilities.generateRandom(ms);
            File dst = dir16.resolve(String.format("16x17_mmgen_%03d_%s.board", i, theme)).toFile();
            try (OutputStream os = new BufferedOutputStream(new FileOutputStream(dst))) {
                board.save(os);
            }
            gen16++;
        }

        int gen32 = 0;
        for (int i = 0; i < count32; i++) {
            String theme = THEMES[i % THEMES.length];
            MapSettings ms = buildCleanThemeSettings(32, 17, theme, rng);
            Board board = BoardUtilities.generateRandom(ms);
            File dst = dir32.resolve(String.format("32x17_mmgen_%03d_%s.board", i, theme)).toFile();
            try (OutputStream os = new BufferedOutputStream(new FileOutputStream(dst))) {
                board.save(os);
            }
            gen32++;
        }

        long elapsedMs = System.currentTimeMillis() - t0;
        System.out.printf(
            "MapBankGenerator: exported %d (16x17) + %d (32x17) procedural MegaMek maps to %s in %.2fs%n",
            gen16, gen32, outDir.toAbsolutePath(), elapsedMs / 1000.0
        );
    }
}
