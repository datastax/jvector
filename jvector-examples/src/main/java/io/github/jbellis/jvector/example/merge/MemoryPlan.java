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
package io.github.jbellis.jvector.example.merge;

/**
 * Divides a memory limit over the merge's stages. Each stage holds different things, so each has its own sum, and the
 * limit binds the largest. The sizes that may vary, intervals, sort buffers, popular vectors and unwritten output, start
 * from the least that keeps recall, which is {@link #minimum}, and grow into what the limit leaves.
 * <p>
 * How many vectors intervals need from each other is only known once the edges are sorted. The sums use what merges
 * measured so far needed, with a margin; the stages then use the real numbers, and reserve them in the {@link MemoryBudget}.
 */
final class MemoryPlan {
    /**
     * Cells' worth of nodes in the smallest interval. An interval sees only the parts of its nodes' nearest cells that it
     * holds, so this is what recall depends on. Merges of 2M and 20M nodes with 16 and 13 kept the recall of a full build.
     */
    private static final int INTERVAL_CELLS = 16;
    /** The least memory for popular vectors, per node of the graph: what the 20M merge had. A vector kept is found by every interval. */
    private static final int POPULAR_BYTES_PER_NODE = 27;
    /** What a sorted range reads from each run at least, on average, so that reads stay long. */
    private static final int RUN_READ = 64 << 10;
    private static final long SORT_FLOOR = 64L << 20, SORT_CEILING = 512L << 20;
    private static final long UNWRITTEN_FLOOR = 64L << 20, UNWRITTEN_CEILING = 512L << 20;
    // Per node, copies of vectors for other intervals, vectors sent with new edges, and new edges. Measured: at most 5.8,
    // 1.8 and 14.1 on average over a graph's nodes; intervals differ, so what one holds is taken as half as much again.
    private static final double REMOTE = 8, VISITORS = 2.5, LINKS = 16, SKEW = 1.5;
    /** For what is not itemized: small arrays, and the rounding of those that are. */
    private static final long SMALL = 8L << 20;

    /** What is known before the merge of the graphs, and of what is made of them. */
    static final class Graphs {
        final int nodes, degree, dimension;
        /** What a thread that reads nodes holds per node of its window, and a base-layer record of the merged index. */
        final long windowBytes, outputBytes;
        /** What a thread holds to make one vector of the merged index. */
        final long encodeBytes;
        /** Of the layers above the base layer, both graphs together. */
        final int[] layerNodes, layerDegrees;
        /** What JVector holds for the open graphs, and the merged index's own model, if any. */
        final long heldBytes;

        Graphs(int nodes, int degree, int dimension, long windowBytes, long outputBytes, long encodeBytes, int[] layerNodes, int[] layerDegrees, long heldBytes) {
            this.nodes = nodes;
            this.degree = degree;
            this.dimension = dimension;
            this.windowBytes = windowBytes;
            this.outputBytes = outputBytes;
            this.encodeBytes = encodeBytes;
            this.layerNodes = layerNodes;
            this.layerDegrees = layerDegrees;
            this.heldBytes = heldBytes;
        }
    }

    final int intervalNodes, halo;
    final long sortBytes, popularBytes, unwrittenBytes;
    /** Whether two intervals are to be in memory, so that one is read while the other is computed. */
    final boolean readAhead;
    /** Whether the upper layers are merged while the neighbours' vectors are joined, rather than before. */
    final boolean upperBeside;
    /** The largest sum of a stage. */
    final long bytes;

    private MemoryPlan(Graphs g, MergeOptions o, int intervalNodes, long sortBytes, long popularBytes, long unwrittenBytes, boolean readAhead, boolean upperBeside) {
        this.intervalNodes = intervalNodes;
        halo = Math.min(o.halo, intervalNodes);
        this.sortBytes = sortBytes;
        this.popularBytes = popularBytes;
        this.unwrittenBytes = unwrittenBytes;
        this.readAhead = readAhead;
        this.upperBeside = upperBeside;
        bytes = sum(g, o);
    }

    /** The smallest plan that keeps recall. */
    static MemoryPlan minimum(Graphs g, MergeOptions o) {
        int interval = o.intervalNodes > 0 ? o.intervalNodes : (int) Math.max(1024, ((long) INTERVAL_CELLS * g.nodes + o.cells(g.nodes) - 1) / o.cells(g.nodes));
        interval = Math.min(interval, g.nodes);
        int intervals = (g.nodes + interval - 1) / interval;
        // A chunk, which becomes a run, is less than a quarter of a sorter's memory: see ExternalSorter.
        long sort = o.sortBytes > 0 ? o.sortBytes : Math.min(SORT_CEILING, Math.max(SORT_FLOOR, 5L * RUN_READ * intervals));
        long popular = o.popularBytes > 0 ? o.popularBytes : (long) POPULAR_BYTES_PER_NODE * g.nodes;
        return new MemoryPlan(g, o, interval, sort, popular, UNWRITTEN_FLOOR, false, false);
    }

    /** @throws IllegalArgumentException if the limit is below the minimum */
    static MemoryPlan within(long limit, Graphs g, MergeOptions o) {
        MemoryPlan p = minimum(g, o);
        if (p.bytes > limit) {
            throw new IllegalArgumentException(String.format("the memory limit of %d MB is below the %d MB that merging these graphs needs", limit >> 20, (p.bytes + (1 << 20) - 1) >> 20));
        }
        // First what keeps the disk and the processors busy at the same time.
        MemoryPlan next = new MemoryPlan(g, o, p.intervalNodes, p.sortBytes, p.popularBytes, p.unwrittenBytes, o.intervalsInMemory > 1, false);
        if (next.bytes <= limit) p = next;
        next = new MemoryPlan(g, o, p.intervalNodes, p.sortBytes, p.popularBytes, p.unwrittenBytes, p.readAhead, true);
        if (next.bytes <= limit) p = next;
        // Then a third of what is left for each of longer reads, larger intervals and more popular vectors, in turn.
        long spare = limit - p.bytes;
        MemoryPlan q = p;
        long unwritten = largest(p.unwrittenBytes, UNWRITTEN_CEILING, limit, v -> new MemoryPlan(g, o, q.intervalNodes, q.sortBytes, q.popularBytes, v, q.readAhead, q.upperBeside));
        long sort = o.sortBytes > 0 ? p.sortBytes : largest(p.sortBytes, SORT_CEILING, limit - spare / 3 * 2, v -> new MemoryPlan(g, o, q.intervalNodes, v, q.popularBytes, unwritten, q.readAhead, q.upperBeside));
        int interval = o.intervalNodes > 0 ? p.intervalNodes : (int) largest(p.intervalNodes, Math.min(g.nodes, 2L * p.intervalNodes), limit - spare / 3, v -> new MemoryPlan(g, o, (int) v, sort, q.popularBytes, unwritten, q.readAhead, q.upperBeside));
        long popular = o.popularBytes > 0 ? p.popularBytes : largest(p.popularBytes, 4 * p.popularBytes, limit, v -> new MemoryPlan(g, o, interval, sort, v, unwritten, q.readAhead, q.upperBeside));
        return new MemoryPlan(g, o, interval, sort, popular, unwritten, q.readAhead, q.upperBeside);
    }

    /** The largest value in [from, to] whose plan is within the limit, to a 64th; {@code from} if none is. */
    private static long largest(long from, long to, long limit, java.util.function.LongFunction<MemoryPlan> plan) {
        for (int i = 64; i > 0 && to > from; i--) {
            long v = from + (to - from) / 64 * i + (i == 64 ? (to - from) % 64 : 0);
            if (plan.apply(v).bytes <= limit) return v;
        }
        return from;
    }

    private long sum(Graphs g, MergeOptions o) {
        var layout = new MergeLayout(g.nodes, g.degree, o.working.bytes(g.dimension), intervalNodes, halo, o.probes);
        long n = g.nodes, block = SourceScan.BLOCK;
        long base = baseBytes(g, o);
        long upperKept = UpperLayers.keptBytes(g, layout), upperMerged = UpperLayers.mergedBytes(g), upperWork = UpperLayers.workBytes(g, layout, o);
        // The page keys of the sorted files
        long workKeys = ExternalSorter.keyBytes(n * layout.workBytes), remoteKeys = ExternalSorter.keyBytes((long) (REMOTE * n) * layout.remoteBytes);
        long requestKeys = ExternalSorter.keyBytes(n * layout.degree * Long.BYTES);
        long newKeys = newEdgeKeys(layout);
        long finalKeys = ExternalSorter.keyBytes(n * layout.finalBytes);
        long popular = PopularVectors.bytes(popularBytes, layout.codeBytes, g.nodes);

        long train = Training.bytes(g, o);
        long scan = 8 * n + upperKept + SourceScan.bytes(g, layout, o);
        long upperAlone = 8 * n + upperKept + upperMerged + upperWork;
        long sortWork = 8 * n + (upperBeside ? upperKept : upperMerged) + 2 * sortBytes + block * (layout.scanBytes + layout.workBytes + 8L * layout.degree) * o.scanThreads
                        + workKeys + requestKeys;
        long join = 8 * n + upperMerged + (upperBeside ? upperKept + upperWork : 0) + popular + sortBytes + 2 * OutOfCoreGraphMerger.joinWindowBytes(layout)
                    + 256L * layout.remoteBytes * o.threads + workKeys + requestKeys + remoteKeys;

        long slots = Math.min(n, intervalNodes + 2L * halo);
        long own = Interval.ownBytes(layout), raw = Math.addExact(slots * layout.workBytes, sortSlack(n * layout.workBytes, layout.workBytes));
        long remote = Interval.keyedBytes(layout, (long) (SKEW * REMOTE * intervalNodes) + slack(REMOTE * n * layout.remoteBytes, layout.remoteBytes));
        long visitors = Interval.keyedBytes(layout, (long) (SKEW * VISITORS * intervalNodes) + slack(VISITORS * n * layout.remoteBytes, layout.remoteBytes));
        long offers = (long) (SKEW * LINKS * intervalNodes) * MergeLayout.LINK_BYTES + sortSlack((long) (LINKS * n) * MergeLayout.LINK_BYTES, MergeLayout.LINK_BYTES);
        long image = ProvisionalInterval.bytes(layout);
        int held = readAhead ? 2 : 1;
        long after = 4 * n + upperMerged + popular + workKeys + remoteKeys + newKeys;
        long prune = after + 2 * sortBytes + held * (own + Interval.locationBytes(layout) + remote) + raw + 2 * image + TilePruner.bytes(layout, o) * o.threads;
        // The walk that finds unreached nodes, and two intervals' merged lists on their way to disk; their repair needs less than this.
        long walk = o.reconnect ? BaseWalk.bytes(g.nodes) + 2 * image : 0;
        long reconcile = after + walk + sortBytes + finalKeys + held * (own + remote + visitors + offers + image) + raw + OutOfCoreGraphMerger.reconcileScratchBytes(layout, o) * o.threads;
        long write = upperMerged + finalKeys + unwrittenBytes + (OutOfCoreGraphMerger.writerBytes(g)
                     + (long) StreamedGraph.WINDOW * layout.finalBytes + sortSlack(n * layout.finalBytes, layout.finalBytes)) * o.scanThreads;
        long most = Math.max(Math.max(Math.max(train, scan), Math.max(upperAlone, sortWork)), Math.max(Math.max(join, prune), Math.max(reconcile, write)));
        return base + most;
    }

    /** What is held from beginning to end. */
    static long baseBytes(Graphs g, MergeOptions o) {
        long clusters = 2L * o.cells(g.nodes) * (o.working.bytes(g.dimension) + Integer.BYTES);
        return SMALL + g.heldBytes + o.working.modelBytes(g.dimension) + clusters + Disk.bufferBytes(ioThreads(o));
    }

    /** What the page keys of the new edges and of the vectors sent with them are expected to take. */
    static long newEdgeKeys(MergeLayout layout) {
        return ExternalSorter.keyBytes((long) (LINKS * layout.nodes) * MergeLayout.LINK_BYTES + (long) (VISITORS * layout.nodes) * layout.remoteBytes);
    }

    /** Threads that read or write files themselves: the disk's, the scanners, the index writer's, and the caller. */
    static int ioThreads(MergeOptions o) {
        return o.queueDepth + 2 * o.scanThreads + 1;
    }

    /** What a range read from a sorted file may take beyond its records: two pages from each run. */
    private long sortSlack(long fileBytes, int recordBytes) {
        long chunk = Math.max(1, sortBytes / (2 * (2L * recordBytes + ExternalSorter.SORT_BYTES)) * recordBytes);
        return (fileBytes / chunk + 1) * 2 * (Disk.PAGE + recordBytes);
    }

    private long slack(double fileBytes, int recordBytes) { // in records
        return sortSlack((long) fileBytes, recordBytes) / recordBytes;
    }

    @Override
    public String toString() {
        return String.format("intervals of %d nodes, %s; %d MB per sorter, %d MB of popular vectors, %d MB unwritten; upper layers merged %s; %d MB in all",
                             intervalNodes, readAhead ? "two in memory" : "one in memory", sortBytes >> 20, popularBytes >> 20, unwrittenBytes >> 20,
                             upperBeside ? "beside the join" : "on their own", bytes >> 20);
    }
}
