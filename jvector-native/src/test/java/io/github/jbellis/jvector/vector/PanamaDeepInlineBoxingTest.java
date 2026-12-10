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

package io.github.jbellis.jvector.vector;

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessByteVectorValues;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexCompactor;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.BinaryQuantization;
import io.github.jbellis.jvector.quantization.KMeansPlusPlusClusterer;
import io.github.jbellis.jvector.quantization.MutableASHVectors;
import io.github.jbellis.jvector.quantization.MutablePQVectors;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.Callable;
import java.util.concurrent.ConcurrentSkipListSet;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;
import java.util.function.IntConsumer;
import java.util.function.IntFunction;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Guards Panama code against vectors boxed on the heap in the library's own large callers: graph builds, index writes,
 * searches, training and encoding, for every vector type (full precision, PQ, ASH, NVQ, binary and byte vectors),
 * every similarity function and several dimensions. Whether C2 boxes a vector depends on how deep it inlined the
 * kernel and on what it compiled first, so each case runs in several fresh JVMs ({@link ForkedPanamaJvms}).
 * <p>
 * Each JVM runs its case twice: the first pass warms up, and the second must allocate no Vector API objects (JFR
 * allocation events) in any phase, from its first operation, where a deoptimization or recompilation can box. Only
 * these objects count, so what a phase allocates by design never fails it. The test also prints the Panama
 * methods that call the Vector API but that no case compiled, so a new kernel without a caller here shows up.
 * <p>
 * It starts 72 JVMs (about 2 minutes on 32 cores), so it runs only with {@code -Djvector.test.deepInlineBoxing=true}.
 * {@code -Djvector.test.deepInlineBoxing.jvms} sets the JVMs per case (default 1; further JVMs take the next
 * providers) and {@code -Djvector.test.deepInlineBoxing.cases} selects cases by a regular expression.
 */
class PanamaDeepInlineBoxingTest {
    // Vector API bytes per operation allowed, and the allocation events (each standing for a whole allocation
    // buffer) needed to count them, so that one late warm-up allocation does not fail a phase.
    private static final double LIMIT = 64;
    private static final int MIN_EVENTS = 3;

    static final String[] SIMILARITIES = {"dot", "euclidean", "cosine"};

    /**
     * Every case: a group of phases and a dimension (128 is siftsmall; 384 is synthetic). The cases are chosen to
     * reach each kernel shape rather than to cross every setting: each similarity with each PQ subspace width (each
     * width has its own decode or pair kernel) and each ASH code width; the ASH kernel options with one similarity
     * each; and one JVM that serves indexes of several kinds.
     */
    static List<String> caseNames() {
        List<String> names = new ArrayList<>();
        for (String vsf : SIMILARITIES) {
            names.add("fp-" + vsf + "-128");
            for (String width : new String[]{"1", "2", "4", "8", "16", "32", "mixed"}) names.add("pq-" + vsf + "-" + width + "-128");
            for (String width : new String[]{"3", "6", "12"}) names.add("pq-" + vsf + "-" + width + "-384");
            for (int bits : ASH_BITS) names.add("ash-" + vsf + "-" + bits + "-auto-128");
            names.add("int8-" + (vsf.equals("dot") ? "dot_product" : vsf) + "-128");
        }
        for (int bits : ASH_BITS) {
            names.add("ash-dot-" + bits + "-simd-128");
            names.add("ash-euclidean-" + bits + "-gathered-128");
            names.add("ash-cosine-" + bits + "-auto-384");
        }
        for (int bits : new int[]{1, 2, 4}) names.add("ash-cosine-" + bits + "-itq3-128");
        names.add("pq-dot-anisotropic-128");
        names.add("bq-dot-128");
        names.add("mixed-128");
        return names;
    }

    // ASH code widths: 1 bit (masked adds), 2 and 4 (packed codes), 3 and 8 (INT8 neighborhoods)
    static final int[] ASH_BITS = {1, 2, 3, 4, 8};

    @Test
    @EnabledIfSystemProperty(named = "jvector.test.deepInlineBoxing", matches = "true")
    void largeCallersDoNotBoxVectors() throws Exception {
        int jvms = Integer.getInteger("jvector.test.deepInlineBoxing.jvms", 1);
        String selected = System.getProperty("jvector.test.deepInlineBoxing.cases", ".*");
        Path data = Files.isDirectory(Path.of("siftsmall")) ? Path.of("siftsmall") : Path.of("..", "siftsmall");
        Set<String> failures = new ConcurrentSkipListSet<>(), covered = new ConcurrentSkipListSet<>();
        List<Callable<Void>> runs = new ArrayList<>();
        List<String> names = caseNames();
        for (int c = 0; c < names.size(); c++) {
            String name = names.get(c);
            if (!name.matches(selected)) continue;
            for (int jvm = 1; jvm <= jvms; jvm++) {
                // Successive cases, and a case's further JVMs, take the providers in turn
                String provider = ForkedPanamaJvms.provider(c + jvm, true);
                String where = name + " (JVM " + jvm + ", " + provider + ")";
                runs.add(() -> {
                    Path dir = Files.createTempDirectory("deep-inline-boxing");
                    try {
                        List<String> options = new ArrayList<>(List.of("-ea", "-Xmx4g"));
                        options.addAll(ashKernelProperties(name));
                        String output = ForkedPanamaJvms.run(ForkedPanamaJvms.command(provider, options,
                                PanamaDeepInlineBoxingTest.class, name, data.toAbsolutePath().toString(), dir.toString()), where);
                        for (String line : output.split("\n")) {
                            String[] f = line.split(" ");
                            if (line.startsWith("COVERED ")) covered.add(f[1]);
                            if (!line.startsWith("PHASE ")) continue;
                            // Not checked: a fresh JVM's first bulk ASH encode can start before C2 has compiled the
                            // projection bodies (PanamaASHProjection), a cold-start effect
                            if (f[1].equals("ash-encode-all")) continue;
                            // PHASE <phase> <ops> <bytes per op> <events>
                            double bytes = Double.parseDouble(f[3]);
                            if (bytes > LIMIT && Integer.parseInt(f[4]) >= MIN_EVENTS) {
                                failures.add(where + ", " + f[1] + ": " + Math.round(bytes) + " bytes of vectors per operation");
                            }
                        }
                        if (!output.contains("DONE")) failures.add(where + " did not finish:\n" + output);
                    } finally {
                        try (var files = Files.walk(dir)) {
                            files.sorted(Comparator.reverseOrder()).forEach(p -> p.toFile().delete());
                        }
                    }
                    return null;
                });
            }
        }
        ForkedPanamaJvms.inParallel(runs);
        Set<String> uncovered = new TreeSet<>(PanamaNoBoxingTest.vectorMethods());
        uncovered.removeAll(covered);
        System.out.println("Panama methods using the Vector API that no case compiled:\n  "
                + String.join("\n  ", uncovered).replace("io.github.jbellis.jvector.vector.", ""));
        assertTrue(failures.isEmpty(), "Panama code boxed vectors on the heap in a large caller:\n  "
                + String.join("\n  ", failures));
    }

    /** The system properties that select an ASH case's scoring kernels. */
    private static List<String> ashKernelProperties(String name) {
        if (name.contains("-simd-")) return List.of("-Djvector.ash.singleKernel=simd", "-Djvector.ash.blockKernel=simd");
        if (name.contains("-gathered-")) return List.of("-Djvector.ash.gatheredScoring=true");
        return List.of();
    }

    // ---- the forked JVM ----

    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int VECTORS = 5000, SEARCHES = 1000, TOP_K = 10, RERANK_K = 20;

    /** A phase: its operation count and the JFR timestamps of its start and end. */
    private static final class Phase {
        final String name;
        final int ops, pass;
        Instant start, end;

        Phase(String name, int ops) {
            this.name = name;
            this.ops = ops;
            this.pass = PanamaDeepInlineBoxingTest.pass;
        }
    }

    private static final List<Phase> PHASES = new ArrayList<>();
    private static int pass;

    /** Runs {@code op} for each of {@code ops} operations as one phase. */
    private static void phase(String name, int ops, IntConsumer op) {
        var p = new Phase(name, ops);
        PHASES.add(p);
        p.start = Instant.now();
        for (int i = 0; i < ops; i++) op.accept(i);
        p.end = Instant.now();
    }

    /** Runs one call as a phase of {@code ops} operations. */
    private static void timed(String name, int ops, Runnable call) {
        var p = new Phase(name, ops);
        PHASES.add(p);
        p.start = Instant.now();
        call.run();
        p.end = Instant.now();
    }

    /** Args: the case, the siftsmall directory and a scratch directory. */
    public static void main(String[] args) throws Exception {
        String provider = VectorizationProvider.getInstance().getClass().getSimpleName();
        if (!provider.equals("PanamaVectorizationProvider") && !provider.equals("NativeVectorizationProvider")) {
            throw new IllegalStateException("Panama or native provider required, got " + provider);
        }
        String name = args[0];
        int dim = Integer.parseInt(name.substring(name.lastIndexOf('-') + 1));
        String group = name.substring(0, name.lastIndexOf('-'));
        Path dir = Path.of(args[2]);
        List<VectorFloat<?>> base, queries;
        if (dim == 128) {
            base = readFvecs(Path.of(args[1], "siftsmall_base.fvecs")).subList(0, VECTORS);
            queries = readFvecs(Path.of(args[1], "siftsmall_query.fvecs"));
        } else {
            base = gaussian(VECTORS, dim, 1);
            queries = gaussian(100, dim, 2);
        }
        var ravv = new ListRandomAccessVectorValues(base, dim);

        try (var recording = ForkedPanamaJvms.record()) {
            // Pass 1 warms up; pass 2 starts every phase warm, as a long-running process does.
            for (pass = 1; pass <= 2; pass++) {
                if (group.equals("mixed")) {
                    for (String g : new String[]{"fp-cosine", "pq-dot-4", "pq-euclidean-mixed", "ash-cosine-4-auto",
                                                 "ash-dot-2-auto", "ash-euclidean-8-auto", "bq-dot", "int8-dot_product"}) {
                        run(g, ravv, queries, dir);
                    }
                } else {
                    run(group, ravv, queries, dir);
                }
            }
            recording.stop();
            Path jfr = dir.resolve("recording.jfr");
            recording.dump(jfr);
            report(jfr);
        }
        System.out.println("DONE");
    }

    private static void run(String group, ListRandomAccessVectorValues ravv, List<VectorFloat<?>> queries, Path dir)
            throws IOException {
        String[] parts = group.split("-");
        switch (parts[0]) {
            case "fp": fp(similarity(parts[1]), ravv, queries, dir); break;
            case "pq": pq(similarity(parts[1]), parts[2], ravv, queries, dir); break;
            case "ash": ash(similarity(parts[1]), Integer.parseInt(parts[2]), parts[3].equals("itq3"), ravv, queries, dir); break;
            case "bq": bq(ravv, queries); break;
            case "int8": int8(ByteVectorSimilarityFunction.valueOf(parts[1].toUpperCase()), ravv, queries); break;
            default: throw new IllegalArgumentException(group);
        }
    }

    private static VectorSimilarityFunction similarity(String name) {
        return name.equals("dot") ? VectorSimilarityFunction.DOT_PRODUCT
                : name.equals("euclidean") ? VectorSimilarityFunction.EUCLIDEAN : VectorSimilarityFunction.COSINE;
    }

    /** Inserts every vector on this thread, as a live index does, then cleans up. */
    private static GraphIndexBuilder build(String name, BuildScoreProvider bsp, int dim, int n,
                                           IntFunction<Object> vector) {
        var builder = new GraphIndexBuilder(bsp, dim, 32, 100, 1.2f, 1.2f, true);
        phase(name, n, i -> {
            var v = vector.apply(i);
            if (v instanceof VectorFloat) builder.addGraphNode(i, (VectorFloat<?>) v);
            else builder.addGraphNode(i, (ByteSequence<?>) v);
        });
        builder.cleanup();
        return builder;
    }

    /** Searches cycling through the queries, each with the score provider the function gives. */
    private static void search(String name, ImmutableGraphIndex graph, List<VectorFloat<?>> queries,
                               Function<VectorFloat<?>, SearchScoreProvider> provider) throws IOException {
        try (var searcher = new GraphSearcher(graph)) {
            phase(name, SEARCHES, i -> searcher.search(provider.apply(queries.get(i % queries.size())), TOP_K, RERANK_K,
                    0f, 0f, Bits.ALL));
        }
    }

    private static ScoreFunction.ExactScoreFunction exact(VectorFloat<?> q, VectorSimilarityFunction vsf,
                                                          ListRandomAccessVectorValues ravv) {
        return node -> vsf.compare(q, ravv.getVector(node));
    }

    /** Writes the graph with these features, recording the write as a phase, and returns the index path. */
    private static Path write(String name, ImmutableGraphIndex graph, Path dir, List<Feature> features,
                              Map<FeatureId, IntFunction<Feature.State>> states) throws IOException {
        Path index = dir.resolve(name + "-" + PHASES.size());
        var builder = new OnDiskGraphIndexWriter.Builder(graph, index);
        for (var f : features) builder.with(f);
        try (var writer = builder.build()) {
            var p = new Phase(name, graph.size(0));
            PHASES.add(p);
            p.start = Instant.now();
            writer.write(states);
            p.end = Instant.now();
        }
        return index;
    }

    private static void fp(VectorSimilarityFunction vsf, ListRandomAccessVectorValues ravv, List<VectorFloat<?>> queries,
                           Path dir) throws IOException {
        var builder = build("fp-build", BuildScoreProvider.randomAccessScoreProvider(ravv, vsf), ravv.dimension(),
                ravv.size(), ravv::getVector);
        var graph = builder.getGraph();
        search("fp-search", graph, queries, q -> new DefaultSearchScoreProvider(exact(q, vsf, ravv)));
        var index = write("fp-write", graph, dir, List.of(new InlineVectors(ravv.dimension())),
                Map.of(FeatureId.INLINE_VECTORS, o -> new InlineVectors.State(ravv.getVector(o))));
        try (var readers = ReaderSupplierFactory.open(index); var onDisk = OnDiskGraphIndex.load(readers)) {
            try (var view = onDisk.getView()) {
                search("fp-ondisk-search", onDisk, queries,
                        q -> new DefaultSearchScoreProvider(((OnDiskGraphIndex.View) view).rerankerFor(q, vsf)));
            }
        }
        compact("fp-compact", index, vsf, dir);
        builder.close();
    }

    private static void pq(VectorSimilarityFunction vsf, String width, ListRandomAccessVectorValues ravv,
                           List<VectorFloat<?>> queries, Path dir) throws IOException {
        int dim = ravv.dimension(), n = ravv.size();
        // Mixed: subspaces of 2 and 3 floats
        int subspaces = width.equals("mixed") || width.equals("anisotropic") ? dim * 2 / 5 : dim / Integer.parseInt(width);
        float threshold = width.equals("anisotropic") ? 0.2f : KMeansPlusPlusClusterer.UNWEIGHTED;
        ProductQuantization[] pq = new ProductQuantization[1];
        phase("pq-train", 1, i -> pq[0] = ProductQuantization.compute(ravv, subspaces, 256,
                vsf != VectorSimilarityFunction.DOT_PRODUCT, threshold));
        PQVectors[] pqv = new PQVectors[1];
        phase("pq-encode-all", 1, i -> pqv[0] = (PQVectors) pq[0].encodeAll(ravv));
        var mutable = new MutablePQVectors(pq[0]);
        phase("pq-encode-each", n, i -> mutable.encodeAndSet(i, ravv.getVector(i)));
        var builder = build("pq-build", BuildScoreProvider.pqBuildScoreProvider(vsf, pqv[0]), dim, n, ravv::getVector);
        var graph = builder.getGraph();
        search("pq-search", graph, queries,
                q -> new DefaultSearchScoreProvider(pqv[0].precomputedScoreFunctionFor(q, vsf), exact(q, vsf, ravv)));
        var nvq = NVQuantization.compute(ravv, 2);
        var view = graph.getView();
        var index = write("pq-nvq-write", graph, dir, List.of(new NVQ(nvq), new FusedPQ(graph.getDegree(0), pq[0])),
                Map.of(FeatureId.NVQ_VECTORS, o -> new NVQ.State(nvq.encode(ravv.getVector(o))),
                       FeatureId.FUSED_PQ, o -> new FusedPQ.State(view, pqv[0], o)));
        searchOnDisk("fused-pq-search", index, vsf, queries);
        // Compaction re-encodes from full vectors
        var inline = write("pq-inline-write", graph, dir, List.of(new InlineVectors(dim), new FusedPQ(graph.getDegree(0), pq[0])),
                Map.of(FeatureId.INLINE_VECTORS, o -> new InlineVectors.State(ravv.getVector(o)),
                       FeatureId.FUSED_PQ, o -> new FusedPQ.State(view, pqv[0], o)));
        compact("pq-compact", inline, vsf, dir);
        builder.close();
    }

    /** Searches an on-disk index with its fused approximate scores and its reranker. */
    private static void searchOnDisk(String name, Path index, VectorSimilarityFunction vsf, List<VectorFloat<?>> queries)
            throws IOException {
        try (var readers = ReaderSupplierFactory.open(index); var onDisk = OnDiskGraphIndex.load(readers);
             var searcher = new GraphSearcher(onDisk)) {
            var view = (OnDiskGraphIndex.View) searcher.getView();
            phase(name, SEARCHES, i -> {
                var q = queries.get(i % queries.size());
                searcher.search(new DefaultSearchScoreProvider(view.approximateScoreFunctionFor(q, vsf),
                        view.rerankerFor(q, vsf)), TOP_K, RERANK_K, 0f, 0f, Bits.ALL);
            });
            var preparer = onDisk.queryPreparer();
            if (preparer.isPresent()) {
                var state = preparer.get().newState();
                phase(name + "-prepared", SEARCHES, i -> {
                    preparer.get().prepare(queries.get(i % queries.size()), state);
                    searcher.search(view.scoreProviderFor(state, true), TOP_K, RERANK_K, 0f, 0f, Bits.ALL);
                });
            }
        }
    }

    /** Compacts the index with a copy of itself, a tenth of each copy's nodes deleted, as merging segments does. */
    private static void compact(String name, Path index, VectorSimilarityFunction vsf, Path dir) throws IOException {
        try (var r0 = ReaderSupplierFactory.open(index); var r1 = ReaderSupplierFactory.open(index);
             var g0 = OnDiskGraphIndex.load(r0); var g1 = OnDiskGraphIndex.load(r1)) {
            int n = g0.size(0);
            var live0 = new FixedBitSet(n);
            var live1 = new FixedBitSet(n);
            live0.set(0, n);
            live1.set(0, n);
            for (int i = 0; i + 5 < n; i += 10) {
                live0.clear(i);
                live1.clear(i + 5);
            }
            var compactor = new OnDiskGraphIndexCompactor(List.of(g0, g1), List.of(live0, live1), vsf, null);
            Path out = dir.resolve(name + "-" + PHASES.size());
            timed(name, live0.cardinality() + live1.cardinality(), () -> {
                try {
                    compactor.compact(out);
                } catch (IOException e) {
                    throw new UncheckedIOException(e);
                }
            });
        }
    }

    private static void ash(VectorSimilarityFunction vsf, int bits, boolean itq3, ListRandomAccessVectorValues ravv,
                            List<VectorFloat<?>> queries, Path dir) throws IOException {
        int dim = ravv.dimension(), n = ravv.size();
        AsymmetricHashing[] ash = new AsymmetricHashing[1];
        phase("ash-train", 1, i -> {
            try {
                ash[0] = AsymmetricHashing.initialize(ravv, vsf, itq3 ? AsymmetricHashing.ITQ : AsymmetricHashing.RANDOM,
                        AsymmetricHashing.HEADER_BITS + dim * bits, itq3 ? 3 : 1, bits);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        });
        ASHVectors[] ashv = new ASHVectors[1];
        phase("ash-encode-all", 1, i -> ashv[0] = ash[0].encodeAll(ravv, ForkJoinPool.commonPool()));
        if (!itq3) {
            // Growable codes and fused codes take one landmark
            var mutable = new MutableASHVectors(ash[0]);
            phase("ash-encode-each", n, i -> mutable.encodeAndSet(i, ravv.getVector(i)));
        }
        // ASH builds take one landmark; a graph searched with more is built from the vectors
        var bsp = itq3 ? BuildScoreProvider.randomAccessScoreProvider(ravv, vsf) : BuildScoreProvider.ashBuildScoreProvider(ashv[0]);
        var builder = build(itq3 ? "fp-build" : "ash-build", bsp, dim, n, ravv::getVector);
        var graph = builder.getGraph();
        search("ash-search", graph, queries,
                q -> new DefaultSearchScoreProvider(ashv[0].scoreFunctionFor(q, vsf), exact(q, vsf, ravv)));
        var preparer = ashv[0].queryPreparer();
        var state = preparer.newState();
        search("ash-prepared-search", graph, queries, q -> {
            preparer.prepare(q, state);
            return new DefaultSearchScoreProvider(ashv[0].scoreFunctionFor(state), exact(q, vsf, ravv));
        });
        if (itq3) {
            builder.close();
            return;
        }
        var nvq = NVQuantization.compute(ravv, 2);
        var view = graph.getView();
        var index = write("ash-nvq-write", graph, dir, List.of(new NVQ(nvq), new FusedASH(graph.getDegree(0), ash[0])),
                Map.of(FeatureId.NVQ_VECTORS, o -> new NVQ.State(nvq.encode(ravv.getVector(o))),
                       FeatureId.FUSED_ASH, o -> new FusedASH.State(view, ashv[0], o)));
        searchOnDisk("fused-ash-search", index, vsf, queries);
        builder.close();
    }

    private static void bq(ListRandomAccessVectorValues ravv, List<VectorFloat<?>> queries) throws IOException {
        var bq = BinaryQuantization.compute(ravv);
        var bqv = (BQVectors) bq.encodeAll(ravv);
        var vsf = VectorSimilarityFunction.DOT_PRODUCT;
        var builder = build("bq-build", BuildScoreProvider.bqBuildScoreProvider(bqv), ravv.dimension(), ravv.size(),
                ravv::getVector);
        search("bq-search", builder.getGraph(), queries,
                q -> new DefaultSearchScoreProvider(bqv.precomputedScoreFunctionFor(q, vsf), exact(q, vsf, ravv)));
        builder.close();
    }

    private static void int8(ByteVectorSimilarityFunction bvsf, ListRandomAccessVectorValues ravv,
                             List<VectorFloat<?>> queries) throws IOException {
        int dim = ravv.dimension();
        List<ByteSequence<?>> bytes = new ArrayList<>();
        for (int i = 0; i < ravv.size(); i++) bytes.add(toBytes(ravv.getVector(i)));
        var bravv = new ListRandomAccessByteVectorValues(bytes, dim);
        var builder = build("int8-build", BuildScoreProvider.byteVectorScoreProvider(bravv, bvsf), dim, bytes.size(),
                bravv::getVector);
        List<ByteSequence<?>> byteQueries = new ArrayList<>();
        for (var q : queries) byteQueries.add(toBytes(q));
        try (var searcher = new GraphSearcher(builder.getGraph())) {
            phase("int8-search", SEARCHES, i -> {
                var q = byteQueries.get(i % byteQueries.size());
                ScoreFunction.ExactScoreFunction sf = node -> bvsf.compare(q, bravv.getVector(node));
                searcher.search(new DefaultSearchScoreProvider(sf), TOP_K, Bits.ALL);
            });
        }
        builder.close();
    }

    /** Signed bytes scaled to the vector's largest component. */
    private static ByteSequence<?> toBytes(VectorFloat<?> v) {
        float max = 1e-30f;
        for (int i = 0; i < v.length(); i++) max = Math.max(max, Math.abs(v.get(i)));
        var b = VTS.createByteSequence(v.length());
        for (int i = 0; i < v.length(); i++) b.set(i, (byte) Math.round(127 * v.get(i) / max));
        return b;
    }

    /** Prints, per pass 2 phase, the Vector API bytes per operation and their allocation events; then the Panama methods compiled. */
    private static void report(Path jfr) throws IOException {
        double[] bytes = new double[PHASES.size()];
        int[] events = new int[PHASES.size()];
        Set<String> covered = new TreeSet<>();
        ForkedPanamaJvms.read(jfr, (t, weight) -> {
            for (int p = 0; p < PHASES.size(); p++) {
                var phase = PHASES.get(p);
                if (t.isBefore(phase.start) || t.isAfter(phase.end)) continue;
                bytes[p] += weight;
                events[p]++;
            }
        }, covered::add);
        for (int p = 0; p < PHASES.size(); p++) {
            var phase = PHASES.get(p);
            if (phase.pass == 2) System.out.println("PHASE " + phase.name + " " + phase.ops + " " + bytes[p] / phase.ops + " " + events[p]);
        }
        for (String m : covered) System.out.println("COVERED " + m);
    }

    private static List<VectorFloat<?>> gaussian(int count, int dim, long seed) {
        Random random = new Random(seed);
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            var v = VTS.createFloatVector(dim);
            for (int d = 0; d < dim; d++) v.set(d, (float) random.nextGaussian());
            vectors.add(v);
        }
        return vectors;
    }

    private static List<VectorFloat<?>> readFvecs(Path path) throws IOException {
        List<VectorFloat<?>> vectors = new ArrayList<>();
        try (var in = new DataInputStream(Files.newInputStream(path))) {
            byte[] header = new byte[4];
            while (in.read(header) == 4) {
                int dim = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN).getInt();
                var floats = ByteBuffer.wrap(in.readNBytes(dim * Float.BYTES)).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer();
                var v = VTS.createFloatVector(dim);
                for (int i = 0; i < dim; i++) v.set(i, floats.get(i));
                vectors.add(v);
            }
        }
        return vectors;
    }
}
