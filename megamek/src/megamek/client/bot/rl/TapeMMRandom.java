/*
 * Copyright (c) 2026 - The MegaMek RL Integration Team. All Rights Reserved.
 *
 * This file is part of MegaMek.
 */
package megamek.client.bot.rl;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import megamek.common.MMRandom;

/**
 * Deterministic recording &amp; replay {@link MMRandom} implementation installed via
 * {@link megamek.common.compute.Compute#setRNG(MMRandom)}.
 *
 * <p>Supports optional thread-name isolation (e.g. {@code "Packet Pump"}) so that concurrent
 * client AI threads (such as Princess path evaluation / Precognition) use an independent
 * unrecorded thread-local fallback RNG and never pollute or desynchronize the server RNG tape.
 */
public class TapeMMRandom extends MMRandom {

    public enum Mode {
        RECORD,
        REPLAY
    }

    private final Mode mode;
    private final String trackedThreadName;
    private final Random rng;
    private final ThreadLocal<Random> fallbackRandom = ThreadLocal.withInitial(() -> new Random(0x5EED_CAFE_1234L));

    private final List<int[]> intTape;
    private final List<Float> floatTape;
    private int intCursor = 0;
    private int floatCursor = 0;
    private volatile boolean paused = false;

    private TapeMMRandom(Mode mode,
                         long seed,
                         List<int[]> intTape,
                         List<Float> floatTape,
                         String trackedThreadName) {
        this.mode = mode;
        this.trackedThreadName = trackedThreadName;
        this.rng = new Random(seed);
        this.intTape = new ArrayList<>();
        if (intTape != null) {
            for (int[] entry : intTape) {
                this.intTape.add(new int[] { entry[0], entry[1] });
            }
        }
        this.floatTape = new ArrayList<>();
        if (floatTape != null) {
            this.floatTape.addAll(floatTape);
        }
    }

    /**
     * Create a recording RNG backed by {@code new java.util.Random(seed)}.
     *
     * @param seed              deterministic seed for recorded rolls
     * @param trackedThreadName if non-null, only calls from a thread with this exact name are
     *                          recorded; calls from all other threads use an unrecorded fallback
     */
    public static TapeMMRandom record(long seed, String trackedThreadName) {
        return new TapeMMRandom(Mode.RECORD, seed, null, null, trackedThreadName);
    }

    /**
     * Create a replay RNG that feeds back exact recorded {@code (maxValue, value)} pairs and
     * asserts that every requested {@code maxValue} matches the tape.
     */
    public static TapeMMRandom replay(List<int[]> intTape, List<Float> floatTape, String trackedThreadName) {
        return new TapeMMRandom(Mode.REPLAY, 0L, intTape, floatTape, trackedThreadName);
    }

    public Mode getMode() {
        return mode;
    }

    public void setPaused(boolean paused) {
        this.paused = paused;
    }

    public boolean isPaused() {
        return paused;
    }

    private boolean isTrackedCurrentThread() {
        if (paused) {
            return false;
        }
        if (trackedThreadName == null) {
            return true;
        }
        return trackedThreadName.equals(Thread.currentThread().getName());
    }

    @Override
    public int randomInt(int maxValue) {
        if (maxValue <= 0) {
            throw new IllegalArgumentException("maxValue must be positive, got: " + maxValue);
        }
        if (!isTrackedCurrentThread()) {
            return fallbackRandom.get().nextInt(maxValue);
        }
        synchronized (this) {
            if (mode == Mode.RECORD) {
                int val = rng.nextInt(maxValue);
                intTape.add(new int[] { maxValue, val });
                intCursor = intTape.size();
                return val;
            } else {
                if (intCursor >= intTape.size()) {
                    throw new IllegalStateException(
                            "TapeMMRandom replay exhausted int tape at cursor " + intCursor
                                    + " (requested maxValue=" + maxValue + ")");
                }
                int[] entry = intTape.get(intCursor);
                if (entry[0] != maxValue) {
                    throw new IllegalStateException(
                            "TapeMMRandom replay bound mismatch at cursor " + intCursor
                                    + ": expected maxValue=" + entry[0] + ", got maxValue=" + maxValue);
                }
                intCursor++;
                return entry[1];
            }
        }
    }

    @Override
    public float randomFloat() {
        if (!isTrackedCurrentThread()) {
            return fallbackRandom.get().nextFloat();
        }
        synchronized (this) {
            if (mode == Mode.RECORD) {
                float val = rng.nextFloat();
                floatTape.add(val);
                floatCursor = floatTape.size();
                return val;
            } else {
                if (floatCursor >= floatTape.size()) {
                    throw new IllegalStateException(
                            "TapeMMRandom replay exhausted float tape at cursor " + floatCursor);
                }
                return floatTape.get(floatCursor++);
            }
        }
    }

    public synchronized int getIntCursor() {
        return intCursor;
    }

    public synchronized int getFloatCursor() {
        return floatCursor;
    }

    public synchronized int getIntTapeSize() {
        return intTape.size();
    }

    public synchronized int getFloatTapeSize() {
        return floatTape.size();
    }

    public synchronized List<int[]> getIntTape() {
        List<int[]> copy = new ArrayList<>(intTape.size());
        for (int[] entry : intTape) {
            copy.add(new int[] { entry[0], entry[1] });
        }
        return Collections.unmodifiableList(copy);
    }

    public synchronized List<Float> getFloatTape() {
        return Collections.unmodifiableList(new ArrayList<>(floatTape));
    }

    public synchronized List<int[]> sliceIntTape(int fromInclusive, int toExclusive) {
        int lo = Math.max(0, Math.min(fromInclusive, intTape.size()));
        int hi = Math.max(lo, Math.min(toExclusive, intTape.size()));
        List<int[]> slice = new ArrayList<>(hi - lo);
        for (int i = lo; i < hi; i++) {
            int[] e = intTape.get(i);
            slice.add(new int[] { e[0], e[1] });
        }
        return slice;
    }

    public synchronized void resetReplayCursor() {
        if (mode != Mode.REPLAY) {
            throw new IllegalStateException("resetReplayCursor() is only valid in REPLAY mode");
        }
        this.intCursor = 0;
        this.floatCursor = 0;
    }
}
