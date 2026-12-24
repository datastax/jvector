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
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.Closeable;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * Merges two on-disk graphs into one, with sequential I/O and memory bounded by the settings in {@link MergeOptions},
 * apart from 32 bytes per node while the order is computed and 4 to 8 afterwards, and the layers above the base layer,
 * which JVector always keeps in memory: about 560 bytes for each of their nodes, here some 3% of all.
 * Every stage runs on all processors and reads ahead, or writes behind, of its compute.
 * <pre>
 * Phase 0  {@link #train}            fit the AINT8 mean and the clusters to a sample
 *          {@link #scan}             convert both graphs to AINT8 vectors, edges and cells; order the nodes by cell
 *          {@link #mergeUpperLayers} merge the layers above the base layer, in memory
 *          {@link #sortWork}         external sort of (vector, edges) by position
 *          {@link #joinRemoteCodes}  give each interval the vectors of its nodes' neighbours outside it
 * Phase 1  {@link #prune}            merge the runs interval by interval, choosing edges tile by tile;
 * Phase 2                       the new edges are sorted by target into runs meanwhile
 * Phase 3  {@link #reconcile}        offer each node its reverse edges and choose again
 * Phase 4  {@link #write}            write the edges, sorted back to id order, beside the full-precision vectors as a JVector index
 * </pre>
 * Distances are Euclidean between AINT8 vectors, so DOT_PRODUCT and COSINE need unit-length vectors. The output's
 * ordinals are the first graph's, then the second's. The stages run once each, in this order.
 */
final class OutOfCoreGraphMerger implements Closeable {
    private static final int BLOCK = SourceScan.BLOCK;
    private static final int REQUEST_INTERVAL_BITS = 20;

    private final VectorSimilarityFunction similarity;
    private final MergeOptions options;
    private final Path dir;
    private final Disk disk;
    /** For stages whose compute and I/O overlap on their own; for compute; and to unpack what was read ahead. */
    private final Workers scanners, workers, loaders;
    private final ExecutorService ahead = Executors.newSingleThreadExecutor(r -> Workers.daemon(r, "read-ahead"));
    private final ExecutorService beside = Executors.newSingleThreadExecutor(r -> Workers.daemon(r, "upper-layers"));
    final MergeSources sources;
    final MergeLayout layout;

    Training training;
    int[] positionOf, idAt;
    Cells cells;
    /** The node searches start from. */
    int entry;
    private UpperLayers upperLayers;
    PopularVectors popular;
    /** The merged layers above the base layer, the first at index 0. */
    UpperLayers.Layer[] upper;
    final Path scanFile;
    final ExternalSorter runs, requests, remoteCodes, links, visitors, adjacency;

    OutOfCoreGraphMerger(List<Path> graphs, VectorSimilarityFunction similarity, MergeOptions options, Path workDir) throws IOException {
        this.similarity = similarity;
        this.options = options;
        dir = Files.createTempDirectory(workDir, "merge");
        disk = new Disk(options.queueDepth);
        scanners = new Workers("merge-scan", options.scanThreads);
        workers = new Workers("merge-compute", options.threads);
        loaders = new Workers("merge-load", options.threads);
        sources = new MergeSources(disk, graphs);
        layout = new MergeLayout(sources.nodes, sources.degree, Int8Rows.storedBytes(sources.dimension), options.intervalNodes, options.halo, options.probes);
        if (options.poolSize <= layout.degree) throw new IllegalArgumentException("the pool must exceed the degree " + layout.degree);
        if (layout.intervals >= 1 << REQUEST_INTERVAL_BITS) throw new IllegalArgumentException("too many intervals");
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
        return new ExternalSorter(dir, name, recordBytes, options.sortBytes, options.threads, disk);
    }

    void merge(Path output, PhaseLog log) throws IOException {
        train();
        log.phase("0 train");
        scan();
        log.phase("0 scan + order");
        sortWork();
        log.phase("0 sort by position");
        // The join waits for the disk with most processors idle; the upper layers need only processors.
        Future<?> upperLayers = beside.submit(() -> {
            mergeUpperLayers();
            return null;
        });
        joinRemoteCodes();
        Workers.await(upperLayers);
        log.phase("0 remote vectors + upper");
        prune();
        log.phase("1 prune, 2 delta runs");
        reconcile();
        log.phase("3 reconcile");
        write(output);
        log.phase("4 write index");
    }

    @Override
    public void close() throws IOException {
        ahead.shutdownNow();
        beside.shutdownNow();
        scanners.close();
        workers.close();
        loaders.close();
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
        training = Training.train(sources, similarity, options, scanners);
    }

    void scan() throws IOException {
        upperLayers = new UpperLayers(sources, layout);
        var scan = SourceScan.run(sources, training, layout, upperLayers, scanFile, disk, scanners, options.threads);
        positionOf = scan.positionOf;
        idAt = scan.idAt;
        cells = scan.cells;
        entry = upperLayers.maxLevel() > 0 ? upperLayers.entry() : scan.central();
    }

    void mergeUpperLayers() throws IOException {
        upper = upperLayers.merge(options, training.clusters.count, dir, disk, loaders);
        upperLayers = null;
    }

    /**
     * Turns the scan into sorted runs of working records, whose edges are positions, and asks for the vector of every
     * edge's target outside its node's interval and halo.
     */
    void sortWork() throws IOException {
        try (var ch = Disk.openForRead(scanFile)) {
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
        int window = 16 * BLOCK;
        popular = new PopularVectors(options.popularBytes, layout.codeBytes, layout.nodes);
        int many = popularFrom();
        try (var ch = Disk.openForRead(scanFile)) {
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
        }
        long records = remoteCodes.finish();
        popular.index();
        requests.close();
        Files.delete(scanFile);
        positionOf = null;
        System.out.printf("STAGE vectors wanted by other intervals: %d kept in memory, those wanted by %d or more; %d copies of the others, %.2f per node%n",
                popular.count(), many, records, (double) records / layout.nodes);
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

    /** One interval is pruned while the next is read and the one before it is written. */
    void prune() throws IOException {
        var pruners = new TilePruner[options.threads];
        for (int t = 0; t < pruners.length; t++) {
            pruners[t] = new TilePruner(layout, options, cells, sources.dimension, links, visitors);
        }
        Interval active = new Interval(layout, runs, remoteCodes, null, popular), next = new Interval(layout, runs, remoteCodes, null, popular);
        var outputs = new ProvisionalInterval[] {new ProvisionalInterval(layout), new ProvisionalInterval(layout)};
        active.load(0, null, loaders);
        for (int p = 0; p < layout.intervals; p++) {
            Interval current = active, loading = next;
            int following = p + 1;
            Future<?> load = following == layout.intervals ? null : ahead.submit(() -> {
                loading.load(following, current, loaders);
                return null;
            });
            var out = outputs[p & 1];
            out.finishWrite();
            workers.forEachBlock(current.start, current.end, options.tileNodes, w -> pruners[w], (pruner, from, to) ->
                    pruner.prune(current, from, to, out));
            out.startWrite(provisional(p), current.end - current.start, disk);
            if (load != null) Workers.await(load);
            active = loading;
            next = current;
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
        final Interval interval = new Interval(layout, runs, remoteCodes, visitors, popular);
        final ProvisionalInterval provisional = new ProvisionalInterval(layout);
        final ExternalSorter.Segments offers = links.new Segments();

        void load(int p, Offers previous) throws IOException {
            offers.start((long) layout.start(p) << 32, (long) layout.end(p) << 32);
            provisional.read(provisional(p), disk);
            interval.load(p, previous == null ? null : previous.interval, loaders);
            offers.finish();
        }
    }

    void reconcile() throws IOException {
        var scratch = new ReconcileScratch[options.threads];
        for (int t = 0; t < scratch.length; t++) scratch[t] = new ReconcileScratch();
        Offers active = new Offers(), next = new Offers();
        active.load(0, null);
        for (int p = 0; p < layout.intervals; p++) {
            Offers current = active, loading = next;
            int following = p + 1;
            Future<?> load = following == layout.intervals ? null : ahead.submit(() -> {
                loading.load(following, current);
                return null;
            });
            int start = layout.start(p);
            workers.forEachBlock(start, layout.end(p), RECONCILE_BLOCK, w -> scratch[w], (s, from, to) -> {
                var offers = current.offers.cursor((long) from << 32, (long) to << 32);
                for (int u = from; u < to; u++) {
                    int degree = s.reconciler.reconcile(current.interval, current.provisional, u - start, offers);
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
            if (load != null) Workers.await(load);
            active = loading;
            next = current;
        }
        adjacency.finish();
        for (var s : List.of(runs, remoteCodes, links, visitors)) s.close();
        idAt = null;
        popular = null;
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

    private static final int RECONCILE_BLOCK = 256;

    private final class ReconcileScratch {
        final Reconciler reconciler = new Reconciler(layout, options, sources.dimension);
        final byte[] records = new byte[RECONCILE_BLOCK * layout.finalBytes];
        long edges;
    }

    // ---- Phase 4 ----

    void write(Path output) throws IOException {
        Files.deleteIfExists(output);
        var graph = new StreamedGraph(layout, sources.dimension, entry, similarity, adjacency, upper);
        var vectors = ThreadLocal.withInitial(VectorReader::new);
        try (var writer = new OnDiskParallelGraphIndexWriter.Builder(graph, output)
                .withParallelWorkerThreads(options.scanThreads)
                .withMapper(new OrdinalMapper.IdentityMapper(layout.nodes - 1))
                .with(new InlineVectors(sources.dimension))
                .build()) {
            try (var flush = new SteadyFlush(output)) {
                writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, id -> vectors.get().read(id)));
            }
        }
    }

    /** One writer thread's vectors; it asks for consecutive ids. */
    private final class VectorReader {
        final MergeSources.Reader reader = sources.reader();
        final VectorFloat<?> vector = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(sources.dimension);

        VectorReader() {
            reader.window(BLOCK);
        }

        InlineVectors.State read(int id) {
            reader.vector(id, vector);
            return new InlineVectors.State(vector);
        }
    }
}
