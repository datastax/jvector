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

import io.github.jbellis.jvector.graph.disk.OnDiskParallelGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import org.agrona.collections.Int2ObjectHashMap;

import java.io.Closeable;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.Future;
import java.util.function.IntPredicate;

/**
 * Merges two on-disk graphs into one, with sequential I/O and within a memory limit. The caller asks {@link #minimumMemory}
 * for the least that merging the graphs needs, and gives the merge that or more; {@link MemoryPlan} sizes intervals,
 * buffers and caches to it, and everything large is reserved in a {@link MemoryBudget} before it is allocated. What must
 * grow with the graph is 8 bytes per node, and the layers above the base layer, which JVector always keeps in memory.
 * What the merge compares ({@link WorkingCodes}), where full-precision vectors come from ({@link VectorSource}) and what
 * the merged index stores ({@link OutputVectors}) are independent of each other, and each tells the plan its sizes.
 * Every stage runs on all processors and reads ahead, or writes behind, of its compute.
 * <pre>
 * Phase 0  {@link #train}            fit the working codes and the clusters to a sample
 *          {@link #scan}             read both graphs into codes, edges and cells; order the nodes by cell
 *          {@link #mergeUpperLayers} merge the layers above the base layer, in memory
 *          {@link #sortWork}         external sort of (vector, edges) by position
 *          {@link #joinRemoteCodes}  give each interval the vectors of its nodes' neighbours outside it
 * Phase 1  {@link #prune}            merge the runs interval by interval, choosing edges tile by tile;
 * Phase 2                       the new edges are sorted by target into runs meanwhile
 * Phase 3  {@link #reconcile}        offer each node its reverse edges and choose again
 *          {@link #reconnect}        link the nodes that no path from the entry node reaches
 * Phase 4  {@link #write}            write the edges, sorted back to id order, beside the full-precision vectors as a JVector index
 * </pre>
 * It works for every similarity, degree, alpha and set of layers that a graph can be built with, and for vectors of any
 * length: see {@link WorkingCodes} for the distances it uses, and {@link EdgeRule} for how edges are chosen. The output's
 * ordinals are the first graph's, then the second's. The stages run once each, in this order.
 */
final class OutOfCoreGraphMerger implements Closeable {
    private static final int BLOCK = SourceScan.BLOCK;
    private static final int REQUEST_INTERVAL_BITS = 20;

    private final VectorSimilarityFunction similarity;
    private final MergeOptions options;
    private final MemoryPlan.Graphs graphs;
    private final OutputVectors output;
    final MemoryBudget budget;
    final MemoryPlan plan;
    // What the per-node maps, the kept and the merged upper layers, and the popular vectors hold, from stage to stage
    private MemoryBudget.Lease positionLease, idLease, keptLease, mergedLease, popularLease;
    private final Path dir;
    private final Disk disk;
    /** For stages whose compute and I/O overlap on their own; for compute; and to unpack what was read ahead. */
    private final Workers scanners, workers, loaders;
    private final Workers sorters; // only sort: whoever appends to a sorter may wait for them
    private final ExecutorService ahead = Executors.newSingleThreadExecutor(r -> Workers.daemon(r, "read-ahead"));
    private final ExecutorService beside = Executors.newSingleThreadExecutor(r -> Workers.daemon(r, "upper-layers"));
    final MergeSources sources;
    final MergeLayout layout;

    Training training;
    private EdgeRule rule;
    int[] positionOf, idAt;
    Cells cells;
    /** The node searches start from. */
    int entry;
    private int entryPosition;
    private UpperLayers upperLayers;
    PopularVectors popular;
    /** The merged layers above the base layer, the first at index 0. */
    UpperLayers.Layer[] upper;
    /** Lists, by id, that the orphan repair changed after {@link #adjacency} was sorted. */
    private Int2ObjectHashMap<int[]> changed = new Int2ObjectHashMap<>();
    private BaseWalk walk;
    private MemoryBudget.Lease walkLease;
    private final ForkJoinPool repairers;
    /** For tests: the merge drops its edges to these positions. */
    IntPredicate cutOff = position -> false;
    final Path scanFile;
    final ExternalSorter runs, requests, remoteCodes, links, visitors, adjacency;

    /**
     * The least memory limit that merging {@code graphs} accepts: enough to finish, and to keep the recall that a merge
     * with more has. How many vectors the parts of the merge need from each other is only estimated, from other merges
     * and with a margin; a merge of graphs that need far more fails when it finds out, saying what it needed.
     *
     * @param vectors the nodes' full-precision vectors, or null if the graphs hold them
     */
    static long minimumMemory(List<Path> graphs, VectorSource vectors, MergeOptions options) throws IOException {
        try (var disk = new Disk(1); var sources = new MergeSources(disk, graphs, vectors)) {
            return MemoryPlan.minimum(describe(sources, options.output.apply(sources.dimension)), options).bytes;
        }
    }

    private static MemoryPlan.Graphs describe(MergeSources sources, OutputVectors output) {
        int layers = Math.max(sources.graphs[0].getMaxLevel(), sources.graphs[1].getMaxLevel());
        int[] nodes = new int[layers], degrees = new int[layers];
        for (var g : sources.graphs) {
            for (int level = 1; level <= g.getMaxLevel(); level++) {
                nodes[level - 1] += g.size(level);
                degrees[level - 1] = Math.max(degrees[level - 1], g.getDegree(level));
            }
        }
        long record = Integer.BYTES * (2L + sources.degree) + output.feature().featureSize();
        return new MemoryPlan.Graphs(sources.nodes, sources.degree, sources.dimension, sources.windowBytes(), record, output.scratchBytes(),
                                     nodes, degrees, sources.heldBytes() + output.feature().ramBytesUsed());
    }

    /**
     * @param vectors     the nodes' full-precision vectors, or null if the graphs hold them
     * @param memoryLimit bytes this merge may hold, on and off the heap and in the file cache as output not yet on disk;
     *                    at least {@link #minimumMemory}
     */
    OutOfCoreGraphMerger(List<Path> graphs, VectorSource vectors, VectorSimilarityFunction similarity, long memoryLimit, MergeOptions options, Path workDir) throws IOException {
        this.similarity = similarity;
        this.options = options;
        disk = new Disk(options.queueDepth);
        MergeSources opened = null;
        try {
            sources = opened = new MergeSources(disk, graphs, vectors);
            output = options.output.apply(sources.dimension);
            this.graphs = describe(sources, output);
            plan = MemoryPlan.within(memoryLimit, this.graphs, options);
            budget = new MemoryBudget(memoryLimit);
            budget.reserve("the open graphs and the threads' I/O buffers", MemoryPlan.baseBytes(this.graphs, options)); // for good
            layout = new MergeLayout(sources.nodes, sources.degree, options.working.bytes(sources.dimension), plan.intervalNodes, plan.halo, options.probes);
            options.poolSize(layout.degree); // checked
            if (layout.intervals >= 1 << REQUEST_INTERVAL_BITS) throw new IllegalArgumentException("too many intervals");
            dir = Files.createTempDirectory(workDir, "merge");
        } catch (IOException | RuntimeException e) {
            if (opened != null) opened.close();
            disk.close();
            throw e;
        }
        scanners = new Workers("merge-scan", options.scanThreads);
        workers = new Workers("merge-compute", options.threads);
        loaders = new Workers("merge-load", options.threads);
        sorters = new Workers("merge-sort", options.threads);
        repairers = new ForkJoinPool(options.threads);
        scanFile = dir.resolve("scan");
        runs = sorter("work", layout.workBytes);
        requests = sorter("request", Long.BYTES);
        remoteCodes = sorter("remote", layout.remoteBytes);
        links = sorter("link", MergeLayout.LINK_BYTES);
        visitors = sorter("visitor", layout.remoteBytes);
        popular = new PopularVectors(0, layout.codeBytes, layout.nodes);
        adjacency = sorter("final", layout.finalBytes);
    }

    private ExternalSorter sorter(String name, int recordBytes) {
        return new ExternalSorter(dir, name, recordBytes, plan.sortBytes, sorters, disk, budget);
    }

    void merge(Path output, PhaseLog log) throws IOException {
        System.out.printf("PLAN for %d MB: %s%n", budget.limit >> 20, plan);
        train();
        done(log, "0 train");
        scan();
        done(log, "0 scan + order");
        if (!plan.upperBeside) {
            mergeUpperLayers();
            done(log, "0 upper layers");
        }
        sortWork();
        done(log, "0 sort by position");
        if (plan.upperBeside) {
            // The join waits for the disk with most processors idle; the upper layers need only processors.
            Future<?> upperLayers = beside.submit(() -> {
                mergeUpperLayers();
                return null;
            });
            joinRemoteCodes();
            Workers.await(upperLayers);
            done(log, "0 remote vectors + upper");
        } else {
            joinRemoteCodes();
            done(log, "0 remote vectors");
        }
        prune();
        done(log, "1 prune, 2 delta runs");
        reconcile();
        done(log, "3 reconcile");
        reconnect();
        done(log, "3 reconnect");
        write(output);
        done(log, "4 write index");
    }

    private void done(PhaseLog log, String phase) {
        log.phase(phase);
        System.out.printf("MEMORY %-24s at most %d MB reserved, %d MB still%n", phase, budget.takePeak() >> 20, budget.held() >> 20);
    }

    @Override
    public void close() throws IOException {
        ahead.shutdownNow();
        beside.shutdownNow();
        scanners.close();
        workers.close();
        loaders.close();
        sorters.close();
        repairers.shutdownNow();
        for (var s : List.of(runs, requests, remoteCodes, links, visitors, adjacency)) s.close();
        sources.close();
        disk.close();
        try (var files = Files.list(dir)) {
            for (Path p : (Iterable<Path>) files::iterator) Files.delete(p);
        }
        Files.delete(dir);
    }

    // ---- Phase 0 ----

    void train() throws IOException {
        try (var lease = budget.reserve("training", Training.bytes(graphs, options))) {
            training = Training.train(sources, similarity, options, scanners);
        }
    }

    void scan() throws IOException {
        positionLease = budget.reserve("the nodes' positions", (long) Integer.BYTES * layout.nodes);
        idLease = budget.reserve("the nodes' ids by position", (long) Integer.BYTES * layout.nodes);
        keptLease = budget.reserve("the upper layers' vectors", UpperLayers.keptBytes(graphs, layout));
        upperLayers = new UpperLayers(sources, layout);
        SourceScan scan;
        try (var lease = budget.reserve("the scan's buffers", SourceScan.bytes(graphs, layout, options))) {
            scan = SourceScan.run(sources, training, layout, upperLayers, scanFile, disk, scanners);
        }
        // The scan's file and the upper layers' codes are from before the longest vector was known.
        training.extend(scan.extent);
        upperLayers.adjust(training.codes);
        rule = new EdgeRule(training.codes, options.alpha, options.diverse);
        positionOf = scan.positionOf;
        idAt = scan.idAt;
        cells = scan.cells;
        entry = upperLayers.maxLevel() > 0 ? upperLayers.entry() : scan.central();
        entryPosition = positionOf[entry];
    }

    void mergeUpperLayers() throws IOException {
        mergedLease = budget.reserve("the merged upper layers", UpperLayers.mergedBytes(graphs));
        upper = upperLayers.merge(graphs, layout, options, rule, training.clusters.count, dir, disk, loaders, sorters, repairers, budget);
        upperLayers = null;
        keptLease.close();
    }

    /**
     * Turns the scan into sorted runs of working records, whose edges are positions, and asks for the vector of every
     * edge's target outside its node's interval and halo.
     */
    void sortWork() throws IOException {
        try (var ch = Disk.openForRead(scanFile);
             var lease = budget.reserve("the sort's input buffers", (long) BLOCK * (layout.scanBytes + layout.workBytes + layout.degree * Long.BYTES) * scanners.threads)) {
            scanners.forEachBlock(0, layout.nodes, BLOCK, w -> new WorkScratch(), (s, from, to) -> {
                disk.read(ch, (long) from * layout.scanBytes, s.scan, 0, (to - from) * layout.scanBytes);
                int needed = 0;
                Arrays.fill(s.work, (byte) 0);
                for (int id = from; id < to; id++) {
                    int in = (id - from) * layout.scanBytes, out = (id - from) * layout.workBytes, position = positionOf[id];
                    int p = layout.intervalOf(position), lo = layout.haloStart(p), hi = layout.haloEnd(p);
                    int degree = MergeLayout.getInt(s.scan, in + layout.scanDegree);
                    ExternalSorter.putLong(s.work, out, position);
                    MergeLayout.putInt(s.work, out + MergeLayout.WORK_ID, id);
                    MergeLayout.putInt(s.work, out + MergeLayout.WORK_META, degree << 1 | sources.source(id));
                    System.arraycopy(s.scan, in, s.work, out + MergeLayout.WORK_CODE, layout.codeBytes);
                    training.codes.adjust(s.work, out + MergeLayout.WORK_CODE);
                    System.arraycopy(s.scan, in + layout.scanNear, s.work, out + layout.workNear, (layout.probes - 1) * Integer.BYTES);
                    for (int e = 0; e < degree; e++) {
                        int neighbor = MergeLayout.getInt(s.scan, in + layout.scanDegree + 4 + 4 * e), v = positionOf[neighbor];
                        MergeLayout.putInt(s.work, out + layout.workAdjacency + 4 * e, v);
                        if (v < lo || v >= hi) {
                            ExternalSorter.putLong(s.requests, Long.BYTES * needed++, (long) neighbor << REQUEST_INTERVAL_BITS | p);
                        }
                    }
                }
                runs.append(s.work, 0, to - from);
                requests.append(s.requests, 0, needed);
            });
        }
        runs.finish();
        requests.finish();
    }

    private final class WorkScratch {
        final byte[] scan = new byte[BLOCK * layout.scanBytes];
        final byte[] work = new byte[BLOCK * layout.workBytes];
        final byte[] requests = new byte[BLOCK * layout.degree * Long.BYTES];
    }

    /**
     * Joins the requests, by node id, with the scan, which is in id order. Vectors that many intervals want are kept in
     * memory; the others are sorted by interval, a copy for each that wants them.
     */
    void joinRemoteCodes() throws IOException {
        int window = JOIN_WINDOW;
        popularLease = budget.reserve("the popular vectors", PopularVectors.bytes(plan.popularBytes, layout.codeBytes, layout.nodes));
        popular = new PopularVectors(plan.popularBytes, layout.codeBytes, layout.nodes);
        int many = popularFrom();
        try (var ch = Disk.openForRead(scanFile);
             var lease = budget.reserve("the join's buffers", 2L * Math.min(window, layout.nodes) * layout.scanBytes + 256L * layout.remoteBytes * workers.threads)) {
            JoinWindow active = new JoinWindow(window), next = new JoinWindow(window);
            active.load(ch, 0);
            for (int from = 0; from < layout.nodes; from += window) {
                JoinWindow current = active, loading = next;
                int following = from + window;
                Future<?> load = following >= layout.nodes ? null : ahead.submit(() -> {
                    loading.load(ch, following);
                    return null;
                });
                workers.forEachBlock(from, Math.min(layout.nodes, following), 256, w -> new byte[256 * layout.remoteBytes], (out, first, end) -> {
                    int n = 0;
                    int[] intervals = new int[layout.intervals];
                    for (var c = current.wanted.cursor(request(first), request(end)); c.hasNext(); ) {
                        int id = (int) (c.key() >>> REQUEST_INTERVAL_BITS), wanting = wanting(c, id, intervals);
                        int code = (id - current.from) * layout.scanBytes, position = positionOf[id];
                        training.codes.adjust(current.scan, code); // once: a node's requests come together
                        if (wanting >= many && popular.add(position, current.scan, code)) continue;
                        for (int k = 0; k < wanting; k++) {
                            ExternalSorter.putLong(out, n * layout.remoteBytes, (long) intervals[k] << 32 | position);
                            System.arraycopy(current.scan, code, out, n * layout.remoteBytes + MergeLayout.KEYED_CODE, layout.codeBytes);
                            if (++n == 256) {
                                remoteCodes.append(out, 0, n);
                                n = 0;
                            }
                        }
                    }
                    remoteCodes.append(out, 0, n);
                });
                if (load != null) Workers.await(load);
                active = loading;
                next = current;
            }
            active.wanted.close();
            next.wanted.close();
        }
        long records = remoteCodes.finish();
        popular.index();
        requests.close();
        Files.delete(scanFile);
        positionOf = null;
        positionLease.close();
        System.out.printf("STAGE vectors wanted by other intervals: %d kept in memory, those wanted by %d or more; %d copies of the others, %.2f per node%n",
                popular.count(), many, records, (double) records / layout.nodes);
    }

    private static final int JOIN_WINDOW = 16 * BLOCK;

    /** What one window of the join holds. Its requests are at most one per edge. */
    static long joinWindowBytes(MergeLayout layout) {
        return Math.min(JOIN_WINDOW, layout.nodes) * (layout.scanBytes + (long) layout.degree * Long.BYTES) + (1 << 20);
    }

    /** Consumes the requests for {@code id}, leaving the intervals they are from in {@code out}; returns how many. */
    private static int wanting(ExternalSorter.Cursor requests, int id, int[] out) {
        int n = 0;
        for (; requests.hasNext() && (int) (requests.key() >>> REQUEST_INTERVAL_BITS) == id; requests.advance()) {
            int p = (int) requests.key() & (1 << REQUEST_INTERVAL_BITS) - 1;
            if (n == 0 || out[n - 1] != p) out[n++] = p; // several of an interval's nodes may share a neighbour
        }
        return n;
    }

    /** How many intervals must want a vector for it to be popular, so that those that are just fit; from a sample of ids. */
    private int popularFrom() throws IOException {
        int blocks = 16, size = Math.min(BLOCK, layout.nodes / blocks);
        int[] histogram = new int[layout.intervals + 2], intervals = new int[layout.intervals];
        var sample = requests.new Segments();
        for (int b = 0; b < blocks; b++) {
            int first = (int) ((long) b * layout.nodes / blocks);
            sample.load(request(first), request(first + size));
            for (var c = sample.cursor(request(first), request(first + size)); c.hasNext(); ) {
                histogram[wanting(c, (int) (c.key() >>> REQUEST_INTERVAL_BITS), intervals)]++;
            }
        }
        sample.close();
        double room = 0.95 * popular.capacity * blocks * size / layout.nodes; // in the sample
        int from = histogram.length - 1;
        for (long sum = 0; from > 2 && sum + histogram[from - 1] <= room; ) sum += histogram[--from];
        return from;
    }

    private static long request(int id) {
        return (long) id << REQUEST_INTERVAL_BITS;
    }

    private final class JoinWindow {
        final ExternalSorter.Segments wanted = requests.new Segments();
        final byte[] scan;
        final int nodes;
        int from;

        JoinWindow(int nodes) {
            this.nodes = Math.min(nodes, layout.nodes);
            this.scan = new byte[this.nodes * layout.scanBytes];
        }

        void load(FileChannel ch, int from) throws IOException {
            this.from = from;
            int end = Math.min(layout.nodes, from + nodes);
            var batch = disk.new Batch();
            batch.read(ch, (long) from * layout.scanBytes, scan, 0, (end - from) * layout.scanBytes);
            wanted.load(request(from), request(end));
            batch.await();
        }
    }

    // ---- Phases 1 and 2 ----

    Path provisional(int p) {
        return dir.resolve("interval" + p);
    }

    /**
     * The intervals in memory, made to hold the largest that any stage step loads: two, so that one is read while the
     * other is computed, or one if the limit does not leave room for a second.
     */
    private final class Intervals implements AutoCloseable {
        private final ExternalSorter.Segments work = runs.new Segments();
        private final MemoryBudget.Lease lease;
        final Interval[] of;

        /**
         * @param visitors as for {@link Interval}
         * @param more     what the caller needs for each interval besides
         * @param later    what the stage will need that is not reserved yet
         */
        Intervals(ExternalSorter visitors, long more, long later) {
            int n = layout.intervals;
            long remote = remoteCodes.largest(n, p -> (long) p << 32, p -> (long) (p + 1) << 32);
            long sent = visitors == null ? 0 : visitors.largest(n, p -> (long) p << 32, p -> (long) (p + 1) << 32);
            work.makeRoom(runs.largest(n, layout::haloStart, layout::haloEnd));
            long each = Interval.ownBytes(layout) + (visitors == null ? Interval.locationBytes(layout) : 0) + Interval.keyedBytes(layout, remote) + Interval.keyedBytes(layout, sent);
            of = new Interval[Math.min(n, options.intervalsInMemory) > 1 && budget.available() - later >= 2 * (each + more) ? 2 : 1];
            long vectors = (remote + sent) * layout.remoteBytes; // which reserve themselves
            lease = budget.reserve(of.length + " intervals", of.length * (each - vectors));
            for (int i = 0; i < of.length; i++) {
                of[i] = new Interval(layout, work, remoteCodes, visitors, popular);
                of[i].makeRoom(remote, sent);
            }
            System.out.printf("STAGE intervals: %d in memory, of %d MB, for up to %d vectors from other intervals%n", of.length, each + more >> 20, remote + sent);
        }

        @Override
        public void close() {
            work.close();
            for (var i : of) i.close();
            lease.close();
        }
    }

    /** One interval is pruned while the next is read, if there is room for both, and the one before it is written. */
    void prune() throws IOException {
        links.open();
        visitors.open();
        try (var lease = budget.reserve("the pruning threads' buffers", TilePruner.bytes(layout, options) * options.threads + 2 * ProvisionalInterval.bytes(layout));
             var intervals = new Intervals(null, 0, MemoryPlan.newEdgeKeys(layout))) {
            prune(intervals.of);
        }
    }

    private void prune(Interval[] intervals) throws IOException {
        var pruners = new TilePruner[options.threads];
        for (int t = 0; t < pruners.length; t++) pruners[t] = new TilePruner(layout, options, cells, rule, links, visitors);
        var outputs = new ProvisionalInterval[] {new ProvisionalInterval(layout), new ProvisionalInterval(layout)};
        intervals[0].load(0, null, loaders);
        for (int p = 0; p < layout.intervals; p++) {
            Interval current = intervals[p % intervals.length], loading = intervals[(p + 1) % intervals.length];
            int following = p + 1;
            boolean more = following < layout.intervals, meanwhile = loading != current;
            Future<?> load = !more || !meanwhile ? null : ahead.submit(() -> {
                loading.load(following, current, loaders);
                return null;
            });
            if (more && !meanwhile) current.readAhead(following);
            var out = outputs[p & 1];
            out.finishWrite();
            workers.forEachBlock(current.start, current.end, options.tileNodes, w -> pruners[w], (pruner, from, to) ->
                    pruner.prune(current, from, to, out));
            out.startWrite(provisional(p), current.end - current.start, disk);
            if (load != null) Workers.await(load);
            else if (more) current.load(following, null, loaders);
        }
        for (var out : outputs) out.finishWrite();
        long pruned = 0, copied = 0, fresh = 0, cross = 0, candidates = 0, compared = 0, wanted = 0;
        for (var t : pruners) {
            t.flush();
            pruned += t.prunedNodes;
            copied += t.copiedNodes;
            fresh += t.newEdges;
            cross += t.crossIntervalEdges;
            candidates += t.candidates;
            compared += t.compared;
            wanted += t.wantedNodes;
        }
        links.finish();
        long sent = visitors.finish();
        System.out.printf("STAGE pruned: %d nodes, %d copied; %.0f comparisons per node, %.0f%% of its %d nearest cells being in memory; %.0f candidates and %.1f new edges per node, %.0f%% of them across intervals, for which %.1f vectors per node were sent%n",
                pruned, copied, (double) compared / layout.nodes, 100.0 * compared / Math.max(1, wanted), layout.probes, (double) candidates / layout.nodes, (double) fresh / layout.nodes, 100.0 * cross / Math.max(1, fresh), (double) sent / layout.nodes);
    }

    // ---- Phase 3 ----

    /** What Phase 3 needs in memory for one interval. */
    private final class Offers {
        final Interval interval;
        final ProvisionalInterval provisional = new ProvisionalInterval(layout);
        final ExternalSorter.Segments offers = links.new Segments();

        Offers(Interval interval, long most) {
            this.interval = interval;
            offers.makeRoom(most);
        }

        void load(int p, Offers previous) throws IOException {
            offers.start(offersFrom(p), offersTo(p));
            provisional.read(provisional(p), disk);
            interval.load(p, previous == null ? null : previous.interval, loaders);
            offers.finish();
        }
    }

    private long offersFrom(int p) {
        return (long) layout.start(p) << 32;
    }

    private long offersTo(int p) {
        return (long) layout.end(p) << 32;
    }

    void reconcile() throws IOException {
        adjacency.open();
        long most = links.largest(layout.intervals, this::offersFrom, this::offersTo);
        long image = ProvisionalInterval.bytes(layout), keys = ExternalSorter.keyBytes((long) layout.nodes * layout.finalBytes);
        if (options.reconnect) {
            walkLease = budget.reserve("the walk from the entry node", BaseWalk.bytes(layout.nodes));
            walk = new BaseWalk(layout, entryPosition, workers);
        }
        try (var lease = budget.reserve("the reconciling threads' buffers", reconcileScratchBytes(layout, options) * options.threads);
             var merged = budget.reserve("the merged edges", walk == null ? 0 : 2 * image);
             var intervals = new Intervals(visitors, image + most * MergeLayout.LINK_BYTES, keys);
             var images = budget.reserve("the provisional edges", image * intervals.of.length)) {
            var offers = new Offers[intervals.of.length];
            for (int i = 0; i < offers.length; i++) offers[i] = new Offers(intervals.of[i], most);
            reconcile(offers);
            for (var o : offers) o.offers.close();
        }
        links.close();
    }

    Path merged(int p) {
        return dir.resolve("merged" + p);
    }

    /**
     * Finishes the walk that Phase 3 began, reading only the intervals it has yet to expand nodes of, and links the nodes
     * it does not reach, an interval at a time: the graph builder's Tree-Safe Orphan Reconnect. Ends the use of positions.
     */
    void reconnect() throws IOException {
        if (walk != null) {
            long begin = System.nanoTime();
            var lists = new ProvisionalInterval[] {new ProvisionalInterval(layout), new ProvisionalInterval(layout)};
            int reads = 0;
            try (var lease = budget.reserve("the merged edges", 2 * ProvisionalInterval.bytes(layout))) {
                for (boolean again = true; again; ) {
                    again = false;
                    Future<?> load = null;
                    int p = pendingFrom(0), side = 0;
                    if (p < layout.intervals) lists[0].read(merged(p), disk);
                    while (p < layout.intervals) {
                        again = true;
                        reads++;
                        int following = pendingFrom(p + 1);
                        var next = lists[1 - side];
                        if (following < layout.intervals) load = ahead.submit(() -> {
                            next.read(merged(following), disk);
                            return null;
                        });
                        walk.expand(p, lists[side]);
                        if (load != null) Workers.await(load);
                        load = null;
                        side = 1 - side;
                        p = following;
                    }
                }
            }
            int reached = walk.visited.cardinality();
            double walked = (System.nanoTime() - begin) / 1e9;
            begin = System.nanoTime();
            int loads = reached == layout.nodes ? 0 : repair();
            System.out.printf("STAGE reconnected: %d of %d nodes were unreached; the walk read %d of %d intervals' edges again, %.2f s; the repair loaded %d intervals and changed %d lists, %.2f s%n",
                    layout.nodes - reached, layout.nodes, reads, layout.intervals, walked, loads, changed.size(), (System.nanoTime() - begin) / 1e9);
            for (int p = 0; p < layout.intervals; p++) Files.delete(merged(p));
            walk = null;
            walkLease.close();
        }
        for (var s : List.of(runs, remoteCodes, visitors)) s.close();
        idAt = null;
        idLease.close();
        popular = null;
        popularLease.close();
    }

    private int pendingFrom(int p) {
        while (p < layout.intervals && !walk.pending(p)) p++;
        return p;
    }

    private int repair() throws IOException {
        long image = ProvisionalInterval.bytes(layout);
        try (var intervals = new Intervals(visitors, image, 0);
             var lease = budget.reserve("the merged edges", image * intervals.of.length)) {
            var stored = new ProvisionalInterval[intervals.of.length];
            for (int i = 0; i < stored.length; i++) stored[i] = new ProvisionalInterval(layout);
            var graph = new BaseRepair(layout, entryPosition, intervals.of, stored, (p, into) -> into.read(merged(p), disk), loaders, ahead, budget, walk, training.codes);
            try {
                graph.repair(rule, repairers, walk.visited, walk.parent);
            } finally {
                graph.finishReading();
            }
            for (var e : graph.lists.entrySet()) {
                int[] ids = e.getValue().clone();
                for (int i = 0; i < ids.length; i++) ids[i] = idAt[ids[i]];
                changed.put(idAt[e.getKey()], ids);
            }
            return graph.loads;
        } catch (IOException | RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException(e);
        }
    }

    private void reconcile(Offers[] intervals) throws IOException {
        var scratch = new ReconcileScratch[options.threads];
        for (int t = 0; t < scratch.length; t++) scratch[t] = new ReconcileScratch();
        var merged = new ProvisionalInterval[] {walk == null ? null : new ProvisionalInterval(layout), walk == null ? null : new ProvisionalInterval(layout)};
        intervals[0].load(0, null);
        for (int p = 0; p < layout.intervals; p++) {
            var lists = merged[p & 1];
            if (lists != null) lists.finishWrite();
            Offers current = intervals[p % intervals.length], loading = intervals[(p + 1) % intervals.length];
            int following = p + 1;
            boolean more = following < layout.intervals, meanwhile = loading != current;
            Future<?> load = !more || !meanwhile ? null : ahead.submit(() -> {
                loading.load(following, current);
                return null;
            });
            if (more && !meanwhile) current.interval.readAhead(following);
            int start = layout.start(p);
            workers.forEachBlock(start, layout.end(p), RECONCILE_BLOCK, w -> scratch[w], (s, from, to) -> {
                var offers = current.offers.cursor((long) from << 32, (long) to << 32);
                for (int u = from; u < to; u++) {
                    int degree = s.reconciler.reconcile(current.interval, current.provisional, u - start, offers);
                    degree = dropCutOff(s.reconciler.edges, degree);
                    if (lists != null) {
                        lists.setCount(u - start, degree);
                        for (int e = 0; e < degree; e++) lists.setEdge(u - start, e, s.reconciler.edges[e]);
                    }
                    int at = (u - from) * layout.finalBytes;
                    ExternalSorter.putLong(s.records, at, idAt[u]);
                    MergeLayout.putInt(s.records, at + MergeLayout.FINAL_DEGREE, degree);
                    for (int e = 0; e < degree; e++) {
                        MergeLayout.putInt(s.records, at + MergeLayout.FINAL_ADJACENCY + 4 * e, idAt[s.reconciler.edges[e]]);
                    }
                    s.edges += degree;
                }
                adjacency.append(s.records, 0, to - from);
            });
            Files.delete(provisional(p));
            if (lists != null) {
                walk.expand(p, lists);
                lists.startWrite(merged(p), layout.end(p) - start, disk);
            }
            if (load != null) Workers.await(load);
            else if (more) current.load(following, null);
        }
        for (var lists : merged) if (lists != null) lists.finishWrite();
        adjacency.finish();
        long offered = 0, dropped = 0, untouched = 0, edges = 0;
        for (var s : scratch) {
            offered += s.reconciler.offered;
            dropped += s.reconciler.dropped;
            untouched += s.reconciler.untouched;
            edges += s.edges;
        }
        double n = layout.nodes;
        System.out.printf("STAGE reconciled: %.1f offers per node (%d dropped); %.1f%% of nodes had none; average degree %.1f%n",
                offered / n, dropped, 100 * untouched / n, edges / n);
    }

    private int dropCutOff(int[] edges, int degree) {
        int kept = 0;
        for (int e = 0; e < degree; e++) if (!cutOff.test(edges[e])) edges[kept++] = edges[e];
        return kept;
    }

    private static final int RECONCILE_BLOCK = 256;

    static long reconcileScratchBytes(MergeLayout layout, MergeOptions options) {
        return Reconciler.bytes(layout, options) + (long) RECONCILE_BLOCK * layout.finalBytes;
    }

    private final class ReconcileScratch {
        final Reconciler reconciler = new Reconciler(layout, options, rule);
        final byte[] records = new byte[RECONCILE_BLOCK * layout.finalBytes];
        long edges;
    }

    // ---- Phase 4 ----

    /** Records a writer thread gathers before it writes them, by JVector's default. */
    private static final int WRITER_BATCH = 64;
    private static final long LEAST_UNWRITTEN = 8L << 20;

    /** What one writer thread holds, the edges it reads aside: its batch, the copy the write goes through, and what it has announced but not written; and its vectors. */
    static long writerBytes(MemoryPlan.Graphs g) {
        return 3 * WRITER_BATCH * g.outputBytes + BLOCK * g.windowBytes + (long) g.dimension * Float.BYTES + g.encodeBytes;
    }

    void write(Path path) throws IOException {
        Files.deleteIfExists(path);
        // The lists the repair changed are held too, so as a last resort less output may wait to be written.
        long threads = writerBytes(graphs) * options.scanThreads;
        long reading = StreamedGraph.windowBytes(layout, adjacency.runCount()) * options.scanThreads;
        long unwritten = Math.max(LEAST_UNWRITTEN, Math.min(plan.unwrittenBytes, budget.available() - threads - reading));
        try (var graph = new StreamedGraph(layout, sources.dimension, entry, similarity, adjacency, upper, changed);
             var lease = budget.reserve("the index writer's buffers and unwritten output", unwritten + threads);
             var writer = new OnDiskParallelGraphIndexWriter.Builder(graph, path)
                .withParallelWorkerThreads(options.scanThreads)
                .withMapper(new OrdinalMapper.IdentityMapper(layout.nodes - 1))
                .with(output.feature())
                .build();
             var flush = new SteadyFlush(path, unwritten)) {
            var vectors = ThreadLocal.withInitial(() -> new VectorReader(flush));
            writer.write(Feature.singleStateFactory(output.feature().id(), id -> vectors.get().read(id)));
        }
    }

    /** One writer thread's vectors; it asks for consecutive ids. */
    private final class VectorReader {
        final MergeSources.Reader reader = sources.reader();
        final VectorFloat<?> vector = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(sources.dimension);
        final SteadyFlush flush;
        private int announced;

        VectorReader(SteadyFlush flush) {
            this.flush = flush;
            reader.window(BLOCK);
        }

        /** The vector for a record that the thread then writes, once what waits to reach the disk leaves room for it. */
        Feature.State read(int id) {
            try {
                if (announced-- == 0) {
                    flush.handOver(WRITER_BATCH * graphs.outputBytes);
                    announced = WRITER_BATCH - 1;
                }
                reader.vector(id, vector);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            return output.encode(vector);
        }
    }
}
