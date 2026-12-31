/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.github.jbellis.jvector.graph.disk.merge;

import io.github.jbellis.jvector.graph.ImmutableGraphIndex.NodeAtLevel;
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.util.AtomicFixedBitSet;
import org.agrona.collections.Int2ObjectHashMap;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;
import java.util.BitSet;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.stream.IntStream;

/**
 * The merged base layer, by position, as the orphan repair reads and edits it. The unreached nodes come in order of
 * position, so those of an interval are repaired together, with the interval in memory: its nodes' lists, and the
 * vectors of its nodes and of all their neighbours. Only its own nodes are searched and take edges. A node that none of
 * them could link is tried again in the interval after its own, then in the one after that, and so on around the graph;
 * but if that was because none of its own interval was reached, only until one of them is, which can link the others.
 * With room for two intervals, the next one that has unreached nodes is read while one is repaired.
 * Nothing is written: the lists that changed are left in {@link #lists} for the index writer.
 */
final class BaseRepair extends RepairGraph implements CodeScores.Codes {
    interface Loader {
        /** Reads the merged lists of interval {@code p}. */
        void lists(int p, ProvisionalInterval into) throws IOException;
    }

    /** What a list takes in {@link #lists}, its object, its place in the table and its share of empty places included. */
    private static final int LIST_OVERHEAD = 48;
    /** Unreached nodes repaired together: a few for every thread, and few enough to be far apart in an interval. */
    private static final int BATCH = 32;
    private static final long RESERVE = 1 << 20;

    private final MergeLayout layout;
    private final int entry; // of the first output
    private final int[] outputStarts;
    private final Interval[] intervals; // one or two, and their stored lists
    private final ProvisionalInterval[] storedLists;
    private Interval interval; // the one at hand
    private ProvisionalInterval stored;
    private int side, coming = -1; // which one that is, and the number of the one being read into the other
    private Future<?> reading;
    private final ExecutorService ahead;
    private final Loader loader;
    private final Workers loaders;
    private final MemoryBudget budget;
    private final BaseWalk walk;
    private final WorkingCodes working;
    private int loaded = -1, shift, spreadFrom, spreadTo;
    private long unreserved;
    /** Lists by position: those of every unreached node, and those the repair changed. */
    final Int2ObjectHashMap<int[]> lists = new Int2ObjectHashMap<>();
    /** By interval and output, where none of the output's nodes in the interval was reached when their repair was tried. */
    private final BitSet unreachedIntervals = new BitSet();
    // Codes of nodes at an end of an edge between intervals, or that will be, for when the other end's is in memory
    private final Int2ObjectHashMap<byte[]> away = new Int2ObjectHashMap<>();
    int loads, unreached;

    /**
     * @param entry        where {@code walk} began in the first output; it began in every output, so there is no walk left to do from any
     * @param outputStarts each output's first position, then the number of nodes; no edge may lead from one to another
     */
    BaseRepair(MergeLayout layout, int entry, int[] outputStarts, Interval[] intervals, ProvisionalInterval[] storedLists, Loader loader, Workers loaders, ExecutorService ahead, MemoryBudget budget, BaseWalk walk, WorkingCodes working) throws IOException {
        this.layout = layout;
        this.entry = entry;
        this.outputStarts = outputStarts;
        this.intervals = intervals;
        this.storedLists = storedLists;
        this.ahead = ahead;
        interval = intervals[0];
        stored = storedLists[0];
        this.loader = loader;
        this.loaders = loaders;
        this.budget = budget;
        this.walk = walk;
        this.working = working;
        // The repair follows the edges of unreached nodes wherever they are.
        for (int p = unreachedFrom(0), next; p < layout.intervals; p = next) {
            use(p, false);
            next = unreachedFrom(p + 1);
            if (next < layout.intervals) read(next, false);
            for (int u = layout.start(p); u < layout.end(p); u++) {
                if (walk.visited.get(u)) continue;
                unreached++;
                setList(0, u, copy(u - layout.start(p)));
            }
        }
        loaded = -1; // only its lists are
    }

    private int unreachedFrom(int p) {
        for (int u = p < layout.intervals ? layout.start(p) : layout.nodes; u < layout.nodes; u++) if (!walk.visited.get(u)) return layout.intervalOf(u);
        return layout.intervals;
    }

    private void load(int p, int into, Interval previous, boolean whole) throws IOException {
        if (whole) intervals[into].load(p, previous, loaders);
        loader.lists(p, storedLists[into]);
    }

    /** Starts reading interval {@code p}, or only its lists, if there is room beside the one at hand. */
    private void read(int p, boolean whole) {
        if (intervals.length == 1 || coming >= 0) return;
        int into = 1 - side;
        var previous = whole && p == loaded + 1 ? interval : null;
        coming = p;
        reading = ahead.submit(() -> {
            load(p, into, previous, whole);
            return null;
        });
    }

    /** Waits for what is being read, which must be before its memory is given back. */
    void finishReading() throws IOException {
        if (coming < 0) return;
        coming = -1;
        Workers.await(reading);
    }

    /** Makes interval {@code p}, or only its lists, the one at hand. */
    private void use(int p, boolean whole) throws IOException {
        boolean came = coming == p;
        finishReading();
        if (came) side = 1 - side;
        else load(p, side, null, whole);
        interval = intervals[side];
        stored = storedLists[side];
        loaded = p;
    }

    private int[] copy(int i) {
        int[] list = new int[stored.count(i)];
        for (int e = 0; e < list.length; e++) list[e] = stored.edge(i, e);
        return list;
    }

    private void reserve(long bytes) {
        for (; unreserved < bytes; unreserved += RESERVE) budget.reserve("the lists the orphan repair changes", RESERVE); // until the index is written
        unreserved -= bytes;
    }

    @Override
    int[] list(int level, int node) {
        int[] list = lists.get(node);
        return list != null ? list : copy(node - interval.start);
    }

    @Override
    void setList(int level, int node, int[] list) {
        if (lists.put(node, list) == null) reserve(LIST_OVERHEAD + Integer.BYTES * layout.degree);
    }

    @Override
    CodeScores.Codes codes() {
        return this;
    }

    @Override
    public byte[] array(int node) {
        int at = interval.locate(node);
        return at == Interval.ABSENT ? away.get(node) : interval.vectors(at);
    }

    @Override
    public int offset(int node) {
        int at = interval.locate(node);
        return at == Interval.ABSENT ? 0 : interval.offset(at);
    }

    /** The walk from the entry node is done; the ones from repaired nodes go over the unreached nodes' lists, all in memory. */
    @Override
    public boolean walk(int level, int start, AtomicFixedBitSet visited, int[] parent) {
        return start == entry;
    }

    @Override
    public int prepare(int level, int[] orphans, int from, int to, int most) {
        int own = layout.intervalOf(orphans[from]), p = (own + shift) % layout.intervals;
        if (from >= spreadTo || from < spreadFrom) spread(orphans, from, to, own);
        int output = output(orphans[from]);
        boolean alone = shift > 0 && unreachedIntervals.get(own * outputs() + output);
        if (alone && anyReached(own, output)) {
            alone = false;
            p = own;
        }
        if (p != loaded) {
            try {
                use(p, true);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            loads++;
            // Later rounds go back and forth between intervals, so there is no telling which is next.
            int next = spreadTo;
            while (next < to && walk.visited.get(orphans[next])) next++;
            if (shift == 0 && next < to) read(layout.intervalOf(orphans[next]), true);
        }
        return alone ? 1 : Math.min(Math.min(most, BATCH), spreadTo - from);
    }

    /** Orders the interval's orphans, which are next to each other, so that every batch of them reaches across the interval. */
    private void spread(int[] orphans, int from, int to, int own) {
        int end = from + 1;
        while (end < to && layout.intervalOf(orphans[end]) == own) end++;
        int n = end - from, batches = (n + BATCH - 1) / BATCH, at = from;
        int[] sorted = Arrays.copyOfRange(orphans, from, end);
        for (int b = 0; b < batches; b++) for (int i = b; i < n; i += batches) orphans[at++] = sorted[i];
        spreadFrom = from;
        spreadTo = end;
    }

    /** In one interval, most of a batch would search again. */
    @Override
    public boolean searchesAgainInNextBatch() {
        return true;
    }

    private int outputs() {
        return outputStarts.length - 1;
    }

    private int output(int node) {
        int i = Arrays.binarySearch(outputStarts, node);
        return i < 0 ? -i - 2 : i;
    }

    private boolean anyReached(int p, int output) {
        int end = Math.min(layout.end(p), outputStarts[output + 1]);
        for (int u = Math.max(layout.start(p), outputStarts[output]); u < end; u++) if (walk.visited.get(u)) return true;
        return false;
    }

    @Override
    public boolean isAtHand(int level, int node) {
        return node >= interval.start && node < interval.end;
    }

    /**
     * The nearest of a sample of the interval's reached nodes of the same output, half of them from around the node's place in the order.
     * It stands in for the descent through the layers above, which leads to nodes that are not in memory.
     */
    @Override
    public NodeAtLevel searchEntry(int level, int node) {
        int output = output(node), start = Math.max(interval.start, outputStarts[output]), end = Math.min(interval.end, outputStarts[output + 1]);
        int size = Math.max(0, end - start), best = -1, sample = 256;
        var score = new CodeScores(working, this).scoreFunctionFor(node);
        float bestScore = Float.NEGATIVE_INFINITY;
        int near = isAtHand(level, node) ? node - sample / 2 : start;
        for (int i = 0; i < 2 * sample; i++) {
            int u = i < sample ? near + i : start + (int) ((long) size * (i - sample) / sample);
            if (u < start || u >= end || !walk.visited.get(u)) continue;
            float s = score.similarityTo(u);
            if (s > bestScore) {
                best = u;
                bestScore = s;
            }
        }
        for (int u = start; best < 0 && u < end; u++) if (walk.visited.get(u)) best = u;
        return new NodeAtLevel(0, best < 0 ? node : best); // from itself the search finds nothing that was reached
    }

    @Override
    public void setAside(int level, int node) {
        int own = layout.intervalOf(node);
        if (loaded == own) unreachedIntervals.set(own * outputs() + output(node), !anyReached(own, output(node)));
        keepCode(node);
    }

    @Override
    void linked(int level, int from, int to) {
        if (layout.intervalOf(from) != layout.intervalOf(to)) keepCode(to);
    }

    private void keepCode(int node) {
        if (away.containsKey(node)) return;
        reserve(LIST_OVERHEAD + layout.codeBytes);
        int at = offset(node);
        away.put(node, Arrays.copyOfRange(array(node), at, at + layout.codeBytes));
    }

    @Override
    public boolean widen(int level) {
        spreadTo = 0;
        return ++shift < layout.intervals;
    }

    @Override public int getIdUpperBound() { return layout.nodes; }
    @Override public int getMaxLevel() { return 0; }
    @Override public NodeAtLevel entryNode() { return new NodeAtLevel(0, entry); }
    @Override public int getDegree(int level) { return layout.degree; }
    @Override public int maxDegree() { return layout.degree; }
    @Override public NodesIterator getNodes(int level) {
        return NodesIterator.fromPrimitiveIterator(IntStream.range(0, layout.nodes).iterator(), layout.nodes);
    }
}
