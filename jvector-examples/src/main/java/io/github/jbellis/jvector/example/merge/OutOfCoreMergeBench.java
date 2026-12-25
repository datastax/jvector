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

import io.github.jbellis.jvector.disk.ReaderSupplier;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexCompactor;
import io.github.jbellis.jvector.graph.disk.OnDiskParallelGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.LongAdder;
import java.util.stream.IntStream;

/**
 * Command-line driver to evaluate {@link OutOfCoreGraphMerger} against building the whole graph and against
 * {@link OnDiskGraphIndexCompactor}. Each command is one JVM, so its peak memory is its own.
 * <pre>
 * build   --base f.fvecs --from 0 --count 1000000 --out g0         build a graph over a slice of the base file
 * minimum --in g0,g1 [options]                                     the least memory limit the out-of-core merge accepts
 * merge   --in g0,g1 --out merged --work dir --memoryMb m [options]   the out-of-core merge; 0 for the minimum
 * compact --in g0,g1 --out compacted                               the existing compactor; ordinals go to OUT.ids
 * eval    --graph g --query q.fvecs --gt gt.ivecs [--ef 10,20,...] [--split n]   recall@10, speed, reachability
 * </pre>
 */
public final class OutOfCoreMergeBench {
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;
    private static final int TOP_K = 10;

    private final Map<String, String> args = new HashMap<>();

    public static void main(String[] argv) throws Exception {
        if (argv.length == 0) throw new IllegalArgumentException("a command: build, minimum, merge, compact or eval");
        var bench = new OutOfCoreMergeBench();
        for (int i = 1; i < argv.length; i += 2) {
            if (!argv[i].startsWith("--") || i + 1 == argv.length) throw new IllegalArgumentException("expected --name value at " + argv[i]);
            bench.args.put(argv[i].substring(2), argv[i + 1]);
        }
        System.out.println(argv[0] + " " + bench.args + " provider " + VectorizationProvider.getInstance().getClass().getSimpleName());
        switch (argv[0]) {
            case "build": bench.build(); break;
            case "minimum": bench.minimum(); break;
            case "merge": bench.merge(); break;
            case "compact": bench.compact(); break;
            case "eval": bench.eval(); break;
            default: throw new IllegalArgumentException("unknown command " + argv[0]);
        }
    }

    private String required(String name) {
        String v = args.get(name);
        if (v == null) throw new IllegalArgumentException("--" + name + " is required");
        return v;
    }

    private int integer(String name, int otherwise) {
        return args.containsKey(name) ? Integer.parseInt(args.get(name)) : otherwise;
    }

    private float real(String name, float otherwise) {
        return args.containsKey(name) ? Float.parseFloat(args.get(name)) : otherwise;
    }

    private static void writeIds(Path graph, int[] rows) throws IOException {
        var ids = ByteBuffer.allocate(4 * rows.length);
        ids.asIntBuffer().put(rows);
        Files.write(Path.of(graph + ".ids"), ids.array());
    }

    private static int[] readIds(Path graph) throws IOException {
        var ints = ByteBuffer.wrap(Files.readAllBytes(Path.of(graph + ".ids"))).asIntBuffer();
        int[] ids = new int[ints.remaining()];
        ints.get(ids);
        return ids;
    }

    private void build() throws Exception {
        var out = Path.of(required("out"));
        var vectors = readFvecs(Path.of(required("base")), integer("from", 0), integer("count", 0));
        int half = integer("half", -1);
        if (half >= 0) { // of a random split, the same for both halves; the graph's rows go to OUT.ids
            int n = vectors.size();
            int[] order = IntStream.range(0, n).toArray();
            var random = new java.util.Random(integer("seed", 1));
            for (int i = n - 1; i > 0; i--) {
                int j = random.nextInt(i + 1), t = order[i];
                order[i] = order[j];
                order[j] = t;
            }
            int cut = (int) (n * real("share", 0.5f)); // rows in the first part
            int[] rows = Arrays.copyOfRange(order, half == 0 ? 0 : cut, half == 0 ? cut : n);
            Arrays.sort(rows);
            var part = new ArrayList<VectorFloat<?>>(rows.length);
            for (int row : rows) part.add(vectors.get(row));
            vectors = part;
            writeIds(out, rows);
        }
        var rows = vectors;
        var ravv = new ListRandomAccessVectorValues(rows, rows.get(0).length());
        try (var log = log(out.toAbsolutePath().getParent())) {
            ImmutableGraphIndex graph;
            try (var builder = new GraphIndexBuilder(ravv, SIMILARITY, integer("degree", 32), integer("beam", 100),
                                                     real("overflow", 1.2f), real("alpha", 1.2f), true)) {
                graph = builder.build(ravv);
                log.phase("build " + rows.size());
                Files.deleteIfExists(out);
                try (var writer = new OnDiskParallelGraphIndexWriter.Builder(graph, out).with(new InlineVectors(ravv.dimension())).build();
                     var flush = new SteadyFlush(out)) {
                    writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS, node -> new InlineVectors.State(rows.get(node))));
                }
            }
            log.phase("write");
        }
    }

    private static List<VectorFloat<?>> readFvecs(Path path, int from, int count) throws IOException {
        try (var ch = FileChannel.open(path, StandardOpenOption.READ)) {
            var head = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN);
            ch.read(head, 0);
            int dim = head.getInt(0);
            long record = 4 + 4L * dim;
            int n = count > 0 ? count : (int) (ch.size() / record) - from;
            var vectors = new VectorFloat<?>[n];
            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            int block = 1024;
            IntStream.range(0, (n + block - 1) / block).parallel().forEach(b -> {
                int start = b * block, size = Math.min(block, n - start);
                var buf = ByteBuffer.allocate((int) (size * record)).order(ByteOrder.LITTLE_ENDIAN);
                try {
                    while (buf.hasRemaining()) {
                        if (ch.read(buf, (from + start) * record + buf.position()) < 0) throw new IOException("short file " + path);
                    }
                } catch (IOException e) {
                    throw new java.io.UncheckedIOException(e);
                }
                for (int i = 0; i < size; i++) {
                    float[] v = new float[dim];
                    buf.position((int) (i * record) + 4);
                    buf.asFloatBuffer().get(v);
                    vectors[start + i] = vts.createFloatVector(v);
                }
            });
            return Arrays.asList(vectors);
        }
    }

    /** Opens the comma-separated graphs of {@code --in} and closes them when done. */
    private final class Sources implements AutoCloseable {
        final List<ReaderSupplier> suppliers = new ArrayList<>();
        final List<OnDiskGraphIndex> graphs = new ArrayList<>();

        Sources(String paths) throws IOException {
            for (String p : paths.split(",")) {
                var rs = ReaderSupplierFactory.open(Path.of(p));
                suppliers.add(rs);
                graphs.add(OnDiskGraphIndex.load(rs));
            }
        }

        @Override
        public void close() throws Exception {
            for (var g : graphs) g.close();
            for (var s : suppliers) s.close();
        }
    }

    private MergeOptions mergeOptions() {
        var o = new MergeOptions();
        o.trainingVectors = integer("train", o.trainingVectors);
        o.cells = integer("cells", o.cells);
        o.intervalNodes = integer("interval", o.intervalNodes);
        o.halo = integer("halo", o.halo);
        o.probes = integer("probes", o.probes);
        o.tileNodes = integer("tile", o.tileNodes);
        o.seeds = integer("seeds", o.seeds);
        o.rounds = integer("rounds", o.rounds);
        o.poolSize = integer("pool", o.poolSize);
        o.alpha = real("alpha", o.alpha);
        o.popularBytes = (long) integer("popularMb", (int) (o.popularBytes >> 20)) << 20;
        o.sortBytes = (long) integer("sortMb", (int) (o.sortBytes >> 20)) << 20;
        o.threads = integer("threads", o.threads);
        o.diverse = !"false".equals(args.get("diverse"));
        o.reconnect = !"false".equals(args.get("reconnect"));
        return o;
    }

    private List<Path> graphs() {
        List<Path> graphs = new ArrayList<>();
        for (String g : required("in").split(",")) graphs.add(Path.of(g));
        return graphs;
    }

    private void minimum() throws Exception {
        long bytes = OutOfCoreGraphMerger.minimumMemory(graphs(), null, mergeOptions());
        System.out.printf("MINIMUM %d MB%n", bytes + (1 << 20) - 1 >> 20);
    }

    private void merge() throws Exception {
        var work = Path.of(required("work"));
        long mb = Long.parseLong(required("memoryMb"));
        long limit = mb > 0 ? mb << 20 : OutOfCoreGraphMerger.minimumMemory(graphs(), null, mergeOptions());
        try (var log = log(work); var merger = new OutOfCoreGraphMerger(graphs(), null, SIMILARITY, limit, mergeOptions(), work)) {
            int cutEvery = integer("cutEvery", 0); // leaves one node in this many unreached, to try the repair
            if (cutEvery > 0) merger.cutOff = position -> position % cutEvery == 1;
            merger.merge(Path.of(required("out")), log);
            if (Files.exists(Path.of(graphs().get(0) + ".ids"))) { // the merged ordinals are the first graph's, then the second's
                writeIds(Path.of(required("out")), graphs().stream().flatMapToInt(g -> {
                    try {
                        return Arrays.stream(readIds(g));
                    } catch (IOException e) {
                        throw new java.io.UncheckedIOException(e);
                    }
                }).toArray());
            }
        }
    }

    /** The device's sustained bandwidth, for the I/O-bound share, is that of an r7gd.4xlarge unless given. */
    private PhaseLog log(Path dir) {
        return new PhaseLog(dir, integer("readMb", 1259), integer("writeMb", 660));
    }

    private void compact() throws Exception {
        var out = Path.of(required("out"));
        try (var in = new Sources(required("in")); var log = log(out.toAbsolutePath().getParent())) {
            List<FixedBitSet> live = new ArrayList<>();
            int total = 0;
            for (var g : in.graphs) {
                var bits = new FixedBitSet(g.size(0));
                bits.set(0, g.size(0));
                live.add(bits);
                total += g.size(0);
            }
            var compactor = new OnDiskGraphIndexCompactor(in.graphs, live, SIMILARITY, null);
            compactor.compact(out);
            log.phase("compact");
            var ids = ByteBuffer.allocate(4 * total);
            int base = 0;
            for (int s = 0; s < in.graphs.size(); s++) {
                int n = in.graphs.get(s).size(0);
                for (int i = 0; i < n; i++) ids.putInt(4 * compactor.ordinalMappers().get(s).oldToNew(i), base + i);
                base += n;
            }
            Files.write(Path.of(out + ".ids"), ids.array());
        }
    }

    private void eval() throws Exception {
        var path = Path.of(required("graph"));
        var queries = readFvecs(Path.of(required("query")), 0, 0);
        int[][] truth = readIvecs(Path.of(required("gt")), queries.size());
        var idsPath = Path.of(path + ".ids");
        int[] ids = null; // dataset row of each ordinal, where they differ
        if (Files.exists(idsPath)) {
            ids = readIds(path);
        }
        try (var in = new Sources(path.toString())) {
            var graph = in.graphs.get(0);
            describe(graph, ids);
            for (String ef : args.getOrDefault("ef", "10,20,40,80,160,320").split(",")) {
                search(graph, queries, truth, ids, Integer.parseInt(ef));
            }
        }
    }

    private static int[][] readIvecs(Path path, int rows) throws IOException {
        var buf = ByteBuffer.wrap(Files.readAllBytes(path)).order(ByteOrder.LITTLE_ENDIAN);
        int[][] out = new int[rows][];
        for (int i = 0; i < rows; i++) {
            out[i] = new int[buf.getInt()];
            for (int j = 0; j < out[i].length; j++) out[i][j] = buf.getInt();
        }
        return out;
    }

    /** Degrees, edges across the two sources, nodes without in-edges, and nodes no path from the entry reaches. */
    private void describe(OnDiskGraphIndex graph, int[] ids) throws IOException {
        int n = graph.size(0), split = integer("split", n);
        int[] inDegree = new int[n], queue = new int[n];
        long edges = 0, cross = 0;
        var reached = new FixedBitSet(n);
        try (var view = graph.getView()) {
            for (int u = 0; u < n; u++) {
                boolean first = (ids == null ? u : ids[u]) < split;
                for (var it = view.getNeighborsIterator(0, u); it.hasNext(); ) {
                    int v = it.nextInt();
                    edges++;
                    inDegree[v]++;
                    if (first != (ids == null ? v : ids[v]) < split) cross++;
                }
            }
            // Layer by layer from the top, a search enters a layer at a node it reached in the one above.
            int entry = view.entryNode().node, tail = 1;
            queue[0] = entry;
            reached.set(entry);
            for (int level = graph.getMaxLevel(); level >= 0; level--) {
                for (int head = 0; head < tail; ) {
                    for (var it = view.getNeighborsIterator(level, queue[head++]); it.hasNext(); ) {
                        int v = it.nextInt();
                        if (!reached.getAndSet(v)) queue[tail++] = v;
                    }
                }
                if (level > 0) System.out.printf("GRAPH layer %d: %d nodes, unreachable %d%n", level, graph.size(level), graph.size(level) - tail);
            }
            int orphans = 0;
            for (int d : inDegree) if (d == 0) orphans++;
            System.out.printf("GRAPH nodes %d levels %d avg degree %.1f max in-degree %d cross-graph edges %.1f%% no in-edges %d unreachable %d%n",
                    n, graph.getMaxLevel() + 1, (double) edges / n, Arrays.stream(inDegree).max().orElse(0), 100.0 * cross / edges, orphans, n - tail);
        }
    }

    /** One untimed pass over the queries, then a timed one, on every processor. */
    private void search(OnDiskGraphIndex graph, List<VectorFloat<?>> queries, int[][] truth, int[] ids, int ef) throws Exception {
        int threads = integer("threads", Runtime.getRuntime().availableProcessors());
        for (int pass = 0; pass < 2; pass++) {
            var next = new AtomicInteger();
            LongAdder hits = new LongAdder(), visited = new LongAdder();
            List<Thread> workers = new ArrayList<>();
            var failures = new java.util.concurrent.ConcurrentLinkedQueue<Throwable>();
            long start = System.nanoTime();
            for (int t = 0; t < threads; t++) {
                var worker = new Thread(() -> {
                    try (var searcher = new GraphSearcher(graph)) {
                        var view = (ImmutableGraphIndex.ScoringView) searcher.getView();
                        for (int q = next.getAndIncrement(); q < queries.size(); q = next.getAndIncrement()) {
                            var score = view.rerankerFor(queries.get(q), SIMILARITY);
                            var result = searcher.search(new DefaultSearchScoreProvider(score), TOP_K, ef, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                            visited.add(result.getVisitedCount());
                            for (var node : result.getNodes()) {
                                int id = ids == null ? node.node : ids[node.node];
                                for (int k = 0; k < TOP_K; k++) if (truth[q][k] == id) hits.increment();
                            }
                        }
                    } catch (Throwable e) {
                        failures.add(e);
                    }
                });
                worker.start();
                workers.add(worker);
            }
            for (var w : workers) w.join();
            if (!failures.isEmpty()) throw new IllegalStateException(failures.peek());
            if (pass == 1) {
                System.out.printf("SEARCH ef %4d recall@10 %.4f visited %6.0f QPS %7.0f%n", ef,
                        hits.sum() / (double) (TOP_K * queries.size()), visited.sum() / (double) queries.size(),
                        queries.size() / ((System.nanoTime() - start) / 1e9));
            }
        }
    }
}
