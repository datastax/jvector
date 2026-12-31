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
import io.github.jbellis.jvector.graph.disk.merge.GraphMerger;
import io.github.jbellis.jvector.graph.disk.merge.MergeMonitor;
import io.github.jbellis.jvector.graph.disk.merge.MergeOutput;
import io.github.jbellis.jvector.graph.disk.merge.MergeResult;
import io.github.jbellis.jvector.graph.disk.merge.MergeSource;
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
 * Command-line driver to evaluate {@link GraphMerger} against building the whole graph and against
 * {@link OnDiskGraphIndexCompactor}. Each command is one JVM, so its peak memory is its own.
 * <pre>
 * build   --base f.fvecs --from 0 --count 1000000 --out g0         build a graph over a slice of the base file
 *         [--parts p --part i [--share s]]                         or over part i of p of a random split
 * minimum --in g0,g1 [--alpha a]                                   the least memory limit the merge accepts
 * merge   --in g0,g1 --out merged --work dir --memoryMb m [--alpha a] [--reconnect false]   the merge; 0 for the minimum
 *         [--outputs n [--scattered true] [--apart true]]          into OUT-0, OUT-1, ..., by the dataset's rows
 * compact --in g0,g1 --out compacted                               the existing compactor; ordinals go to OUT.ids
 * eval    --graph g --query q.fvecs --gt gt.ivecs [--ef 10,20,...] [--split n] [--base f.fvecs]
 *         recall@10, nodes visited, reachability; with the base file, also speed: new queries on a warm index
 * evalParts --graphs g,h --query q.fvecs [--queries 1000]          the same without speed, on average over graphs of parts of a dataset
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
            case "evalParts": bench.evalParts(); break;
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
        int parts = args.containsKey("half") ? 2 : integer("parts", 1), part = integer("half", integer("part", 0));
        if (parts == 1) writeIds(out, IntStream.range(0, vectors.size()).map(i -> i + integer("from", 0)).toArray());
        if (parts > 1) { // one of a random split, the same for all; the graph's rows go to OUT.ids
            int n = vectors.size();
            int[] order = IntStream.range(0, n).toArray();
            var random = new java.util.Random(integer("seed", 1));
            for (int i = n - 1; i > 0; i--) {
                int j = random.nextInt(i + 1), t = order[i];
                order[i] = order[j];
                order[j] = t;
            }
            // the first part has a share of the rows, and the others the rest
            double share = args.containsKey("share") ? real("share", 0) : 1.0 / parts, other = (1 - share) / (parts - 1);
            int[] rows = Arrays.copyOfRange(order, part == 0 ? 0 : (int) Math.round(n * (share + (part - 1) * other)), (int) Math.round(n * (share + part * other)));
            Arrays.sort(rows);
            var chosen = new ArrayList<VectorFloat<?>>(rows.length);
            for (int row : rows) chosen.add(vectors.get(row));
            vectors = chosen;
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
                try (var writer = new OnDiskParallelGraphIndexWriter.Builder(graph, out).with(new InlineVectors(ravv.dimension())).build()) {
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

    /** The stages as the merge names them, and as earlier results have them. */
    private static final Map<String, String> PHASES = Map.of(
            "train", "0 train", "scan and order", "0 scan + order", "upper layers", "0 upper layers", "sort by position", "0 sort by position",
            "remote vectors", "0 remote vectors", "remote vectors and upper layers", "0 remote vectors + upper", "prune", "1 prune, 2 delta runs",
            "reconcile", "3 reconcile", "reconnect", "3 reconnect", "write", "4 write index");

    private List<Path> graphs() {
        List<Path> graphs = new ArrayList<>();
        for (String g : required("in").split(",")) graphs.add(Path.of(g));
        return graphs;
    }

    private GraphMerger.Builder merger(Sources in, Path work) {
        var builder = GraphMerger.builder(SIMILARITY).workDirectory(work).alpha(real("alpha", 1.2f)).reconnectOrphans(!"false".equals(args.get("reconnect")));
        for (int s = 0; s < in.graphs.size(); s++) builder.source(MergeSource.of(in.graphs.get(s)).withFile(graphs().get(s)));
        return builder;
    }

    private void minimum() throws Exception {
        try (var in = new Sources(required("in"))) {
            System.out.printf("MINIMUM %d MB%n", merger(in, Path.of(".")).minimumMemory() + (1 << 20) - 1 >> 20);
        }
    }

    private void merge() throws Exception {
        var work = Path.of(required("work"));
        var out = Path.of(required("out"));
        long mb = Long.parseLong(required("memoryMb"));
        try (var in = new Sources(required("in")); var log = log(work)) {
            var builder = merger(in, work).monitor(new MergeMonitor() {
                @Override
                public void progress(String stage, long done, long total) {
                    if (done == total) log.phase(PHASES.getOrDefault(stage, stage));
                }
            });
            try (var merger = builder.memoryLimit(mb > 0 ? mb << 20 : builder.minimumMemory()).build()) {
                int outputs = integer("outputs", 1);
                if (outputs > 1) {
                    mergeInto(outputs, out, merger, in.graphs.size());
                    return;
                }
                merger.merge(MergeOutput.to(out));
            }
            if (Files.exists(Path.of(graphs().get(0) + ".ids"))) { // the merged ordinals are the first graph's, then the second's
                var ids = new int[in.graphs.size()][];
                for (int s = 0; s < ids.length; s++) ids[s] = readIds(graphs().get(s));
                writeIds(out, Arrays.stream(ids).flatMapToInt(Arrays::stream).toArray());
            }
        }
    }

    /** Splits the merge by the dataset's rows: a range of them for each output, or with {@code --scattered true} every so many. */
    private void mergeInto(int outputs, Path out, GraphMerger merger, int sources) throws IOException {
        var rows = new int[sources][];
        for (int s = 0; s < sources; s++) rows[s] = readIds(graphs().get(s));
        long n = Arrays.stream(rows).mapToLong(r -> r.length).sum();
        boolean scattered = "true".equals(args.get("scattered"));
        var to = new MergeOutput[outputs];
        for (int o = 0; o < outputs; o++) {
            int output = o;
            to[o] = MergeOutput.to(Path.of(out + "-" + o));
            for (int s = 0; s < sources; s++) {
                int[] of = rows[s];
                to[o] = to[o].withLiveNodes(s, i -> (scattered ? of[i] % outputs : of[i] * (long) outputs / n) == output);
            }
        }
        // One at a time costs what as many separate merges do.
        List<MergeResult> results = new ArrayList<>();
        if ("true".equals(args.get("apart"))) for (var one : to) results.addAll(merger.merge(one));
        else results = merger.merge(to);
        for (int o = 0; o < outputs; o++) {
            int[] ids = new int[results.get(o).nodes()];
            for (int s = 0; s < sources; s++) {
                var ordinals = results.get(o).ordinals(s);
                for (int i = 0; i < rows[s].length; i++) {
                    int ordinal = ordinals.oldToNew(i);
                    if (ordinal >= 0) ids[ordinal] = rows[s][i];
                }
            }
            writeIds(Path.of(out + "-" + o), ids);
        }
    }

    /** Recall and nodes visited on average over graphs that are parts of a dataset, each against its own exact neighbors. */
    private void evalParts() throws Exception {
        var queries = readFvecs(Path.of(required("query")), 0, integer("queries", 1000));
        String[] widths = args.getOrDefault("ef", "10,20,40,80,160,320").split(",");
        double[] recall = new double[widths.length], visited = new double[widths.length];
        try (var in = new Sources(required("graphs"))) {
            for (var graph : in.graphs) {
                int[][] truth = exact(graph, queries);
                for (int w = 0; w < widths.length; w++) {
                    var hits = new LongAdder();
                    visited[w] += search(graph, queries, truth, null, Integer.parseInt(widths[w]), processors(), hits).visited / (double) queries.size() / in.graphs.size();
                    recall[w] += hits.sum() / (double) (TOP_K * queries.size()) / in.graphs.size();
                }
            }
            for (int w = 0; w < widths.length; w++) System.out.printf("PARTS ef %4s recall@10 %.4f visited %6.0f%n", widths[w], recall[w], visited[w]);
        }
    }

    private static int[][] exact(OnDiskGraphIndex graph, List<VectorFloat<?>> queries) {
        int n = graph.size(0), block = 2048;
        var best = new long[queries.size()][TOP_K]; // by score, the smallest first
        for (long[] b : best) Arrays.fill(b, Long.MIN_VALUE);
        IntStream.range(0, (n + block - 1) / block).parallel().forEach(b -> {
            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            int from = b * block, to = Math.min(n, from + block);
            var vectors = new VectorFloat<?>[to - from];
            try (var view = graph.getView()) {
                for (int i = from; i < to; i++) view.getVectorInto(i, vectors[i - from] = vts.createFloatVector(graph.getDimension()), 0);
            } catch (IOException e) {
                throw new java.io.UncheckedIOException(e);
            }
            for (int q = 0; q < best.length; q++) {
                long[] mine = new long[vectors.length];
                for (int i = 0; i < mine.length; i++) mine[i] = (long) (SIMILARITY.compare(queries.get(q), vectors[i]) * (1L << 30)) << 32 | from + i;
                Arrays.sort(mine);
                synchronized (best[q]) {
                    for (int i = mine.length - 1; i >= 0 && mine[i] > best[q][0]; i--) {
                        best[q][0] = mine[i];
                        Arrays.sort(best[q]);
                    }
                }
            }
        });
        return Arrays.stream(best).map(b -> Arrays.stream(b).mapToInt(v -> (int) v).toArray()).toArray(int[][]::new);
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
            boolean timed = args.containsKey("base");
            if (timed) {
                var warm = readFvecs(Path.of(args.get("base")), 0, Math.min(WARM_QUERIES, graph.size(0)));
                search(graph, warm, null, null, 100, processors(), null);
            }
            for (String width : args.getOrDefault("ef", "10,20,40,80,160,320").split(",")) {
                int ef = Integer.parseInt(width);
                if (timed) time(graph, queries, ef);
                var hits = new LongAdder();
                long visited = search(graph, queries, truth, ids, ef, processors(), hits).visited;
                System.out.printf("SEARCH ef %4d recall@10 %.4f visited %6.0f%n", ef, hits.sum() / (double) (TOP_K * queries.size()), visited / (double) queries.size());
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

    /** Base vectors searched for before anything is timed, which warms the index and the JVM but no query. */
    private static final int WARM_QUERIES = 50_000;
    /** How far a query made for timing is from the one it is made from, relative to that one's length. */
    private static final float NOISE = 0.1f;

    private static final int TIMED_QUERIES = 100_000, LATENCY_QUERIES = 2_000;

    private int processors() {
        return integer("threads", Runtime.getRuntime().availableProcessors());
    }

    /** Times queries never searched for before, {@link #LATENCY_QUERIES} on one thread and then {@link #TIMED_QUERIES} on all. */
    private void time(OnDiskGraphIndex graph, List<VectorFloat<?>> queries, int ef) throws Exception {
        long[] nanos = search(graph, variants(queries, LATENCY_QUERIES, 2L * ef), null, null, ef, 1, null).nanos;
        Arrays.sort(nanos);
        double mean = Arrays.stream(nanos).average().orElse(0);
        var many = variants(queries, TIMED_QUERIES, 2L * ef + 1);
        var pass = search(graph, many, null, null, ef, processors(), null);
        Arrays.sort(pass.ends);
        double seconds = pass.seconds, half = pass.ends[many.size() / 2] / 1e9; // equal rates in both halves mean a steady state
        System.out.printf("SPEED ef %4d QPS %7.0f over %6d queries in %.1f s, halves %.0f and %.0f | one thread: mean %.0f us p50 %.0f us p99 %.0f us%n", ef, many.size() / seconds, many.size(), seconds,
                many.size() / 2 / half, (many.size() - many.size() / 2) / (seconds - half), mean / 1e3, nanos[nanos.length / 2] / 1e3, nanos[nanos.length * 99 / 100] / 1e3);
    }

    /** {@code count} new queries: the given ones in turn, each with noise of its own, at the original's length. */
    private static List<VectorFloat<?>> variants(List<VectorFloat<?>> queries, int count, long seed) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var out = new VectorFloat<?>[count];
        IntStream.range(0, count).parallel().forEach(i -> {
            var random = new java.util.Random(new java.util.SplittableRandom(seed << 32 | i).nextLong());
            var q = queries.get(i % queries.size());
            int dim = q.length();
            float[] v = new float[dim], noise = new float[dim];
            double length = 0, noiseLength = 0, made = 0;
            for (int d = 0; d < dim; d++) {
                noise[d] = (float) random.nextGaussian();
                length += q.get(d) * q.get(d);
                noiseLength += noise[d] * noise[d];
            }
            float scale = (float) (NOISE * Math.sqrt(length / noiseLength));
            for (int d = 0; d < dim; d++) {
                v[d] = q.get(d) + scale * noise[d];
                made += v[d] * v[d];
            }
            float back = (float) Math.sqrt(length / made);
            for (int d = 0; d < dim; d++) v[d] *= back;
            out[i] = vts.createFloatVector(v);
        });
        return Arrays.asList(out);
    }

    private static final class Pass {
        double seconds;
        long visited;
        long[] nanos, ends; // per query: how long it took, and when it was done
    }

    /** One pass over the queries. Counts the hits if {@code truth} is given. */
    private static Pass search(OnDiskGraphIndex graph, List<VectorFloat<?>> queries, int[][] truth, int[] ids, int ef, int threads, LongAdder hits) throws Exception {
        var next = new AtomicInteger();
        var visited = new LongAdder();
        var pass = new Pass();
        pass.nanos = new long[queries.size()];
        pass.ends = new long[queries.size()];
        List<Thread> workers = new ArrayList<>();
        var failures = new java.util.concurrent.ConcurrentLinkedQueue<Throwable>();
        long start = System.nanoTime();
        for (int t = 0; t < threads; t++) {
            var worker = new Thread(() -> {
                try (var searcher = new GraphSearcher(graph)) {
                    var view = (ImmutableGraphIndex.ScoringView) searcher.getView();
                    for (int q = next.getAndIncrement(); q < queries.size(); q = next.getAndIncrement()) {
                        long begin = System.nanoTime();
                        var score = view.rerankerFor(queries.get(q), SIMILARITY);
                        var result = searcher.search(new DefaultSearchScoreProvider(score), TOP_K, ef, Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                        long end = System.nanoTime();
                        pass.nanos[q] = end - begin;
                        pass.ends[q] = end - start;
                        visited.add(result.getVisitedCount());
                        if (truth == null) continue;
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
        pass.seconds = (System.nanoTime() - start) / 1e9;
        pass.visited = visited.sum();
        return pass;
    }
}
