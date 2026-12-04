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

package io.github.jbellis.jvector.graph;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.BufferedRandomAccessWriter;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.function.Function;
import java.util.function.IntFunction;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * A streaming index's graph written at on-disk versions 4 through 7, for each live type, in every layout the version
 * supports for it, reads back as the same graph and searches as well as it did in memory. FP and the trained types
 * write inline FP or NVQ vectors from the caller's vectors at every version; PQ also writes its live codes fused (6 and
 * later), ASH its live codes fused (7); INT8 writes its vectors inline (7), and older versions reject them. AINT8
 * also writes its live rows beside the graph, which search the graph read back and rerank from its inline vectors;
 * and inline AINT8 rows (7) rerank fused PQ and ASH codes, while older versions reject them.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestStreamingFlushRoundTrip extends RandomizedTest {
    private static final int DIM = 32, SIZE = 3000, QUERIES = 20, TOP_K = 10, RERANK_K = 60;
    private static final int[] VERSIONS = {4, 5, 6, 7};
    private static final VectorSimilarityFunction VSF = VectorSimilarityFunction.DOT_PRODUCT;

    private enum Layout { INLINE, NVQ, AINT8, FUSED_PQ, FUSED_ASH }

    @Test
    public void floatAndTrainedIndexesRoundTripAtEveryVersion() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(SIZE, 11);
        var queries = TestStreamingTrainedIndexes.vectors(QUERIES, 12);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        var truth = queries.stream().map(q -> TestStreamingTrainedIndexes.exactTop(data, q, TOP_K, VSF, Bits.ALL))
                .collect(Collectors.toList());

        for (boolean hierarchy : new boolean[]{false, true}) {
            var builders = TestStreamingTrainedIndexes.builders(hierarchy);
            try (var fp = StreamingExactIndex.forFloats(vectors, VSF, builders);
                 var pq = StreamingPQIndex.coldStart(vectors, VSF, 8, 256, builders, pqOptions());
                 var ash = StreamingASHIndex.coldStart(vectors, VSF, AsymmetricHashing.HEADER_BITS + 24 * 4, 4,
                         builders, ashOptions());
                 var aint8 = StreamingAffineInt8Index.coldStart(vectors, VSF, builders, aint8Options())) {
                for (StreamingIndex<?> index : List.<StreamingIndex<?>>of(fp, pq, ash, aint8)) {
                    IntStream.range(0, SIZE).parallel().forEach(index::add);
                    index.prepareForFlush();
                    index.builder().cleanup();
                }
                assertTrue("PQ trained before the flush", pq.hasModel());
                assertTrue("ASH trained before the flush", ash.hasModel());
                assertTrue("AINT8 trained before the flush", aint8.hasModel());

                for (int version : VERSIONS) {
                    String where = (hierarchy ? "hierarchy" : "flat") + " v" + version;
                    roundTrip("FP " + where, fp.graph(), version, Layout.INLINE, vectors, null, null, null, queries, truth);
                    roundTrip("FP " + where, fp.graph(), version, Layout.NVQ, vectors, null, null, null, queries, truth);
                    roundTrip("PQ " + where, pq.graph(), version, Layout.INLINE, vectors, null, null, null, queries, truth);
                    if (version >= 6) {
                        roundTrip("PQ " + where, pq.graph(), version, Layout.FUSED_PQ, vectors,
                                new FusedPQ(pq.graph().maxDegree(), pq.model().codebooks()),
                                n -> new FusedPQ.State(pq.graph().getView(), pq.codes(), n), pq, queries, truth);
                    }
                    roundTrip("ASH " + where, ash.graph(), version, Layout.NVQ, vectors, null, null, null, queries, truth);
                    if (version >= 7) {
                        roundTrip("ASH " + where, ash.graph(), version, Layout.FUSED_ASH, vectors,
                                new FusedASH(ash.graph().maxDegree(), ash.model()),
                                n -> new FusedASH.State(ash.graph().getView(), ash.codes()::get, n), ash, queries,
                                truth);
                        roundTrip("PQ " + where, pq.graph(), version, Layout.AINT8, vectors,
                                new FusedPQ(pq.graph().maxDegree(), pq.model()),
                                n -> new FusedPQ.State(pq.graph().getView(), pq.codes(), n), pq, queries, truth);
                        roundTrip("ASH " + where, ash.graph(), version, Layout.AINT8, vectors,
                                new FusedASH(ash.graph().maxDegree(), ash.model()),
                                n -> new FusedASH.State(ash.graph().getView(), ash.codes()::get, n), ash, queries,
                                truth);
                    } else {
                        Path path = Files.createTempFile("streaming-aint8-rows-v" + version, ".graph");
                        // the test owns the output, so it is closed when the writer is rejected
                        try (var out = new BufferedRandomAccessWriter(path)) {
                            var rejected = new OnDiskGraphIndexWriter.Builder(ash.graph(), out).withVersion(version)
                                    .with(new InlineAffineInt8Vectors(aint8.codes().getCompressor()));
                            assertThrows("AINT8 rows at v" + version, IllegalArgumentException.class, rejected::build);
                        } finally {
                            Files.deleteIfExists(path);
                        }
                    }
                    roundTrip("AINT8 " + where, aint8.graph(), version, Layout.INLINE, vectors, null, null, null,
                            queries, truth);
                    roundTrip("AINT8 " + where, aint8.graph(), version, Layout.NVQ, vectors, null, null, null,
                            queries, truth);
                    rowsBesideTheGraph("AINT8 " + where, aint8, version, vectors, queries, truth);
                }
                // The fused features read the live codes, which must be the ones the graph was built with.
                var pqCodes = pq.codes();
                var ashCodes = ash.codes();
                for (int n = 0; n < SIZE; n += 97) {
                    assertTrue(pqCodes.get(n).equalTo(pq.model().codebooks().encode(data.get(n))));
                    assertEquals(ash.model().encode(data.get(n)), ashCodes.get(n));
                }
            }
        }
    }

    @Test
    public void byteIndexesRoundTripAtVersion7AndOlderVersionsRejectThem() throws Exception {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(13);
        List<ByteSequence<?>> data = new ArrayList<>();
        for (int i = 0; i < SIZE + QUERIES; i++) {
            var v = vts.createByteSequence(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (byte) (random.nextInt(255) - 127));
            data.add(v);
        }
        var stored = data.subList(0, SIZE);
        var queries = data.subList(SIZE, SIZE + QUERIES);
        var bvsf = ByteVectorSimilarityFunction.DOT_PRODUCT;

        for (boolean hierarchy : new boolean[]{false, true}) {
            try (var index = StreamingExactIndex.forBytes(new ListRandomAccessByteVectorValues(stored, DIM), bvsf,
                    TestStreamingTrainedIndexes.builders(hierarchy))) {
                IntStream.range(0, SIZE).parallel().forEach(index::add);
                index.prepareForFlush();
                index.builder().cleanup();
                var graph = index.graph();
                for (int version : VERSIONS) {
                    String what = "INT8 " + (hierarchy ? "hierarchy" : "flat") + " v" + version;
                    Path path = Files.createTempFile("streaming-int8-v" + version, ".graph");
                    try {
                        if (version < 7) {
                            // the test owns the output, so it is closed when the writer is rejected
                            try (var out = new BufferedRandomAccessWriter(path)) {
                                var rejected = new OnDiskGraphIndexWriter.Builder(graph, out).withVersion(version)
                                        .with(new InlineByteVectors(DIM));
                                assertThrows(what, IllegalArgumentException.class, rejected::build);
                            }
                            continue;
                        }
                        var builder = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version)
                                .with(new InlineByteVectors(DIM));
                        try (var writer = builder.build()) {
                            var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
                            states.put(FeatureId.INLINE_BYTE_VECTORS, n -> new InlineByteVectors.State(stored.get(n)));
                            writer.write(states);
                        }
                        try (var readers = new SimpleMappedReader.Supplier(path);
                             var onDisk = OnDiskGraphIndex.load(readers);
                             var view = onDisk.getView();
                             var searcher = new GraphSearcher(onDisk)) {
                            TestUtil.assertGraphEquals(graph, onDisk);
                            int memoryHits = 0, diskHits = 0;
                            for (var q : queries) {
                                var input = bvsf.similarityInput(q);
                                Set<Integer> truth = IntStream.range(0, SIZE).boxed()
                                        .sorted((a, b) -> Float.compare(bvsf.compare(input, stored.get(b)),
                                                bvsf.compare(input, stored.get(a))))
                                        .limit(TOP_K).collect(Collectors.toSet());
                                memoryHits += hits(index.search(q, TOP_K, RERANK_K, Bits.ALL), truth);
                                var ssp = new DefaultSearchScoreProvider(view.byteVectorRerankerFor(q, bvsf));
                                diskHits += hits(searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                                        Float.NEGATIVE_INFINITY, Bits.ALL), truth);
                            }
                            assertEquals(what + ": on-disk recall equals in-memory recall", memoryHits, diskHits);
                        }
                    } finally {
                        Files.deleteIfExists(path);
                    }
                }
            }
        }
    }

    /**
     * Writes {@code graph} at {@code version} in {@code layout}, with {@code fused} and its per-node states from the live
     * codes when given, reads it back, checks the graph, and that
     * on-disk search recall is within 0.05 of the in-memory graph's: searched exactly, or for fused codes by the live
     * index, which searches with the same codes and reranks.
     */
    private static void roundTrip(String what, OnHeapGraphIndex graph, int version, Layout layout,
                                  RandomAccessVectorValues vectors, Feature fused, IntFunction<Feature.State> fusedStates,
                                  StreamingIndex<VectorFloat<?>> live, List<VectorFloat<?>> queries,
                                  List<Set<Integer>> truth) throws Exception {
        what += " " + layout;
        Path path = Files.createTempFile("streaming-" + layout + "-v" + version, ".graph");
        try {
            var builder = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version);
            var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            if (layout == Layout.NVQ) {
                var nvq = NVQuantization.compute(vectors, 2);
                builder.with(new NVQ(nvq));
                states.put(FeatureId.NVQ_VECTORS, n -> new NVQ.State(nvq.encode(vectors.getVector(n))));
            } else if (layout == Layout.AINT8) {
                var aint8 = new AffineInt8Quantization(DIM, VSF, AffineInt8Quantization.meanOf(vectors,
                        IntStream.range(0, vectors.size()).toArray(), VSF));
                builder.with(new InlineAffineInt8Vectors(aint8));
                states.put(FeatureId.INLINE_AINT8_VECTORS,
                        n -> new InlineAffineInt8Vectors.State(aint8.encode(vectors.getVector(n))));
            } else {
                builder.with(new InlineVectors(DIM));
                states.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)));
            }
            if (fused != null) {
                builder.with(fused);
                states.put(fused.id(), fusedStates);
            }
            try (var writer = builder.build()) {
                writer.write(states);
            }

            try (var readers = new SimpleMappedReader.Supplier(path);
                 var onDisk = OnDiskGraphIndex.load(readers);
                 var view = onDisk.getView();
                 var searcher = new GraphSearcher(onDisk);
                 var memory = new GraphSearcher(graph)) {
                TestUtil.assertGraphEquals(graph, onDisk);
                int memoryHits = 0, diskHits = 0;
                for (int i = 0; i < queries.size(); i++) {
                    var q = queries.get(i);
                    var inMemory = live != null ? live.search(q, TOP_K, RERANK_K, Bits.ALL)
                            : memory.search(DefaultSearchScoreProvider.exact(q, VSF, vectors), TOP_K, RERANK_K,
                                    Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                    memoryHits += hits(inMemory, truth.get(i));
                    SearchScoreProvider ssp = fused == null
                            ? new DefaultSearchScoreProvider(view.rerankerFor(q, VSF))
                            : new DefaultSearchScoreProvider(view.approximateScoreFunctionFor(q, VSF),
                                    view.rerankerFor(q, VSF));
                    diskHits += hits(searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                            Float.NEGATIVE_INFINITY, Bits.ALL), truth.get(i));
                }
                double scale = TOP_K * queries.size();
                assertTrue(what + ": on-disk recall " + diskHits / scale + " vs in-memory " + memoryHits / scale,
                        diskHits >= memoryHits - 0.05 * scale);
            }
        } finally {
            Files.deleteIfExists(path);
        }
    }

    /**
     * Writes the graph of {@code index} at {@code version} with inline vectors and its live AINT8 rows to a file of
     * their own, loads both, and checks that a search of the graph read back, scored with the rows loaded and reranked
     * from the inline vectors, finds what the live index finds.
     */
    private static void rowsBesideTheGraph(String what, StreamingAffineInt8Index index, int version,
                                           RandomAccessVectorValues vectors, List<VectorFloat<?>> queries,
                                           List<Set<Integer>> truth) throws Exception {
        what += " rows beside the graph";
        var graph = index.graph();
        Path graphPath = Files.createTempFile("streaming-aint8-v" + version, ".graph");
        Path rowsPath = Files.createTempFile("streaming-aint8-v" + version, ".rows");
        try {
            try (var writer = new OnDiskGraphIndexWriter.Builder(graph, graphPath).withVersion(version)
                    .with(new InlineVectors(DIM)).build()) {
                var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
                states.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)));
                writer.write(states);
            }
            try (var out = TestUtil.openBufferedWriter(rowsPath)) {
                index.codes().write(out, version);
            }
            try (var graphReaders = new SimpleMappedReader.Supplier(graphPath);
                 var rowsReaders = new SimpleMappedReader.Supplier(rowsPath);
                 var rowsReader = rowsReaders.get();
                 var onDisk = OnDiskGraphIndex.load(graphReaders);
                 var view = onDisk.getView();
                 var searcher = new GraphSearcher(onDisk)) {
                TestUtil.assertGraphEquals(graph, onDisk);
                var rows = AffineInt8Vectors.load(rowsReader);
                int memoryHits = 0, diskHits = 0;
                for (int i = 0; i < queries.size(); i++) {
                    var q = queries.get(i);
                    memoryHits += hits(index.search(q, TOP_K, RERANK_K, Bits.ALL), truth.get(i));
                    var ssp = new DefaultSearchScoreProvider(rows.precomputedScoreFunctionFor(q, VSF),
                            view.rerankerFor(q, VSF));
                    diskHits += hits(searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                            Float.NEGATIVE_INFINITY, Bits.ALL), truth.get(i));
                }
                double scale = TOP_K * queries.size();
                assertTrue(what + ": on-disk recall " + diskHits / scale + " vs in-memory " + memoryHits / scale,
                        diskHits >= memoryHits - 0.05 * scale);
            }
        } finally {
            Files.deleteIfExists(graphPath);
            Files.deleteIfExists(rowsPath);
        }
    }

    private static int hits(SearchResult result, Set<Integer> truth) {
        int hits = 0;
        for (var ns : result.getNodes()) if (truth.contains(ns.node)) hits++;
        return hits;
    }

    private static StreamingPQIndex.Options pqOptions() {
        var options = new StreamingPQIndex.Options();
        options.trainingCount = 1000;
        return options;
    }

    private static StreamingAffineInt8Index.Options aint8Options() {
        var options = new StreamingAffineInt8Index.Options();
        options.trainingCount = 1000;
        return options;
    }

    private static StreamingASHIndex.Options ashOptions() {
        var options = new StreamingASHIndex.Options();
        options.trainingCount = 1000;
        return options;
    }
}
