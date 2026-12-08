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
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OnDiskParallelGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OnDiskSequentialGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.RandomAccessOnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedNVQ;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.quantization.ASHVectors;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.quantization.AffineInt8Vectors;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.BQVectors;
import io.github.jbellis.jvector.quantization.BinaryQuantization;
import io.github.jbellis.jvector.quantization.NVQVectors;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.ForkJoinPool;
import java.util.function.Function;
import java.util.function.IntFunction;
import java.util.function.IntPredicate;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * A streaming index's graph written at on-disk versions 4 through 7, for each live type, in every layout the version
 * supports for it, reads back as the same graph and searches as well as it did in memory. FP and the trained types
 * write inline FP or NVQ vectors from the caller's vectors at every version; PQ also writes its live codes fused (6 and
 * later), ASH its live codes fused (7); INT8 writes its vectors inline (7), and older versions reject them. AINT8
 * also writes its live rows beside the graph, which search the graph read back and rerank from its inline vectors;
 * and inline AINT8 rows (7) rerank fused PQ and ASH codes, while older versions reject them. After deletes, the live
 * PQ, ASH and AINT8 codes are written in the renumbered graph's order.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestStreamingFlushRoundTrip extends RandomizedTest {
    private static final int DIM = 32, SIZE = 3000, QUERIES = 20, TOP_K = 10, RERANK_K = 60;
    private static final int[] VERSIONS = {4, 5, 6, 7};
    private static final VectorSimilarityFunction VSF = VectorSimilarityFunction.DOT_PRODUCT;

    private enum Layout { INLINE, NVQ, AINT8, FUSED_PQ, FUSED_ASH, SEPARATED, SEPARATED_NVQ, PAGE_ALIGNED }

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
                                new FusedPQ(pq.graph().maxDegree(), pq.model().codebooks()),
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
        roundTrip(what, graph, version, layout, vectors, fused, fusedStates, live, queries, truth, null);
    }

    /** As above, written through {@code mapper} when given, whose gaps then must read back as gaps. */
    private static void roundTrip(String what, OnHeapGraphIndex graph, int version, Layout layout,
                                  RandomAccessVectorValues vectors, Feature fused, IntFunction<Feature.State> fusedStates,
                                  StreamingIndex<VectorFloat<?>> live, List<VectorFloat<?>> queries,
                                  List<Set<Integer>> truth, OrdinalMapper mapper) throws Exception {
        what += " " + layout;
        Path path = Files.createTempFile("streaming-" + layout + "-v" + version, ".graph");
        try {
            var builder = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version);
            if (mapper != null) builder.withMapper(mapper);
            var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            NVQuantization nvq = null;
            if (layout == Layout.NVQ || layout == Layout.SEPARATED_NVQ) {
                nvq = NVQuantization.compute(vectors, 2);
                FeatureId id = layout == Layout.NVQ ? FeatureId.NVQ_VECTORS : FeatureId.SEPARATED_NVQ;
                var model = nvq;
                builder.with(layout == Layout.NVQ ? new NVQ(model) : new SeparatedNVQ(model, 0L));
                states.put(id, n -> new NVQ.State(model.encode(vectors.getVector(n))));
            } else if (layout == Layout.SEPARATED) {
                builder.with(new SeparatedVectors(DIM, 0L));
                states.put(FeatureId.SEPARATED_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)));
            } else if (layout == Layout.AINT8) {
                var aint8 = new AffineInt8Quantization(DIM, VSF, AffineInt8Quantization.meanOf(vectors,
                        IntStream.range(0, vectors.size()).toArray(), VSF));
                builder.with(new InlineAffineInt8Vectors(aint8));
                states.put(FeatureId.INLINE_AINT8_VECTORS,
                        n -> new InlineAffineInt8Vectors.State(aint8.encode(vectors.getVector(n))));
            } else {
                builder.with(new InlineVectors(DIM));
                if (layout == Layout.PAGE_ALIGNED) builder.withPageAlignment(4096);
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
                assertSameGraph(what, graph, onDisk, mapper);
                if (mapper != null) assertGaps(what, onDisk, mapper);
                if (layout == Layout.SEPARATED_NVQ) {
                    // nothing reranks separated NVQ vectors from a view; check each node's stored vector instead
                    for (var it = onDisk.getNodes(0); it.hasNext(); ) {
                        int node = it.nextInt();
                        try (var reader = view.featureReaderForNode(node, FeatureId.SEPARATED_NVQ)) {
                            assertEquals(what + " node " + node, nvq.encode(vectors.getVector(built(mapper, node))),
                                    NVQuantization.QuantizedVector.load(reader));
                        }
                    }
                    return;
                }
                int memoryHits = 0, diskHits = 0;
                for (int i = 0; i < queries.size(); i++) {
                    var q = queries.get(i);
                    var inMemory = live != null ? live.search(q, TOP_K, RERANK_K, Bits.ALL)
                            : memory.search(DefaultSearchScoreProvider.exact(q, VSF, vectors), TOP_K, RERANK_K,
                                    Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
                    memoryHits += hits(inMemory, truth.get(i));
                    SearchScoreProvider ssp = layout == Layout.SEPARATED
                            ? DefaultSearchScoreProvider.exact(q, VSF, view)
                            : fused == null
                            ? new DefaultSearchScoreProvider(view.rerankerFor(q, VSF))
                            : new DefaultSearchScoreProvider(view.approximateScoreFunctionFor(q, VSF),
                                    view.rerankerFor(q, VSF));
                    diskHits += hits(searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                            Float.NEGATIVE_INFINITY, Bits.ALL), truth.get(i), mapper);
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
     * After deletes and cleanup the writer renumbers the remaining nodes. Each index's live codes, written in the new
     * order without encoding again, are the codes of the nodes read back at each position; and a search of the AINT8
     * graph read back, scored with its rows, finds what the live index finds.
     */
    @Test
    public void codesBesideTheGraphFollowTheRenumberingAfterDeletes() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(SIZE, 11);
        var queries = TestStreamingTrainedIndexes.vectors(QUERIES, 12);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        Set<Integer> deleted = new HashSet<>();
        for (int n = 0; n < SIZE; n += 7) deleted.add(n);
        var truth = queries.stream()
                .map(q -> TestStreamingTrainedIndexes.exactTop(data, q, TOP_K, VSF, n -> !deleted.contains(n)))
                .collect(Collectors.toList());
        var builders = TestStreamingTrainedIndexes.builders(false);
        int version = OnDiskGraphIndex.CURRENT_VERSION;
        try (var pq = StreamingPQIndex.coldStart(vectors, VSF, 8, 256, builders, pqOptions());
             var ash = StreamingASHIndex.coldStart(vectors, VSF, AsymmetricHashing.HEADER_BITS + 24 * 4, 4,
                     builders, ashOptions());
             var aint8 = StreamingAffineInt8Index.coldStart(vectors, VSF, builders, aint8Options())) {
            for (StreamingIndex<?> index : List.<StreamingIndex<?>>of(pq, ash, aint8)) {
                IntStream.range(0, SIZE).parallel().forEach(index::add);
                deleted.forEach(index::markDeleted);
                index.prepareForFlush();
                index.builder().cleanup();
            }
            int[] pqOrder = newToOld(pq.graph());
            assertEquals(SIZE - deleted.size(), pqOrder.length);
            writeAndLoad(out -> pq.codes().write(out, version, pqOrder), in -> {
                var loaded = PQVectors.load(in);
                for (int i = 0; i < pqOrder.length; i++) {
                    assertTrue("code " + i, pq.codes().get(pqOrder[i]).equalTo(loaded.get(i)));
                }
            });
            int[] ashOrder = newToOld(ash.graph());
            writeAndLoad(out -> ash.codes().write(out, version, ashOrder), in -> {
                var loaded = ASHVectors.load(in);
                for (int i = 0; i < ashOrder.length; i++) assertEquals(ash.codes().get(ashOrder[i]), loaded.get(i));
            });
            int[] aint8Order = newToOld(aint8.graph());
            writeAndLoad(out -> aint8.codes().write(out, version, aint8Order), in -> {
                var loaded = AffineInt8Vectors.load(in);
                byte[] expected = new byte[loaded.getCompressedSize()], actual = new byte[expected.length];
                for (int i = 0; i < aint8Order.length; i++) {
                    aint8.codes().getRow(aint8Order[i], expected, 0);
                    loaded.getRow(i, actual, 0);
                    assertArrayEquals("row " + i, expected, actual);
                }
            });
            rowsBesideTheGraph("AINT8 after deletes", aint8, version, vectors, queries, truth);
        }
    }

    /** How a test writes a graph's nodes: where each built node lands, and whether ordinals are left as gaps. */
    private enum Numbering {
        /** each node at its own ordinal; the ordinals the graph has no node for, and 40 past its last, are gaps */
        OWN_WITH_GAPS,
        /** the same ordinals and gaps, the nodes shuffled among them */
        SHUFFLED_WITH_GAPS,
        /** the nodes shuffled into {@code [0, count)}, no gaps */
        SHUFFLED_DENSE
    }

    /**
     * Gaps and renumbering: each streaming index (FP, PQ, ASH, AINT8; flat and hierarchical) leaves out ordinals at
     * the start, every fifth one, and is written in each {@link Numbering}. At every version, in every layout the
     * version supports, the graph reads back as the built graph through the numbering, gaps are not nodes, and it
     * searches as well as in memory; every writer writes it the same way, page-aligned too; and every type's codes,
     * written beside the graph in its order, read back at each node.
     */
    @Test
    public void numberingsWithAndWithoutGapsRoundTripInEveryVersionLayoutWriterAndType() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(SIZE, 21);
        var queries = TestStreamingTrainedIndexes.vectors(QUERIES, 22);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        IntPredicate isNode = n -> n >= 2 && n < SIZE && n % 5 != 3;
        int[] nodes = IntStream.range(0, SIZE).filter(isNode).toArray();
        var truth = queries.stream().map(q -> TestStreamingTrainedIndexes.exactTop(data, q, TOP_K, VSF, isNode::test))
                .collect(Collectors.toList());

        for (boolean hierarchy : new boolean[]{false, true}) {
            var builders = TestStreamingTrainedIndexes.builders(hierarchy);
            try (var fp = StreamingExactIndex.forFloats(vectors, VSF, builders);
                 var pq = StreamingPQIndex.coldStart(vectors, VSF, 8, 256, builders, pqOptions());
                 var ash = StreamingASHIndex.coldStart(vectors, VSF, AsymmetricHashing.HEADER_BITS + 24 * 4, 4,
                         builders, ashOptions());
                 var aint8 = StreamingAffineInt8Index.coldStart(vectors, VSF, builders, aint8Options())) {
                for (StreamingIndex<?> index : List.<StreamingIndex<?>>of(fp, pq, ash, aint8)) {
                    IntStream.range(0, SIZE).filter(isNode).parallel().forEach(index::add);
                    if (index != fp) awaitModel(index);
                    index.prepareForFlush();
                    index.builder().cleanup();
                }
                for (Numbering numbering : Numbering.values()) {
                    var mapper = numbering(numbering, nodes, SIZE - 1 + 40, 31 + numbering.ordinal());
                    for (int version : VERSIONS) {
                        String where = numbering + " " + (hierarchy ? "hierarchy" : "flat") + " v" + version;
                        for (Layout layout : List.of(Layout.INLINE, Layout.NVQ, Layout.SEPARATED, Layout.SEPARATED_NVQ)) {
                            roundTrip("FP " + where, fp.graph(), version, layout, vectors, null, null, null, queries,
                                    truth, mapper);
                        }
                        roundTrip("PQ " + where, pq.graph(), version, Layout.INLINE, vectors, null, null, null,
                                queries, truth, mapper);
                        roundTrip("ASH " + where, ash.graph(), version, Layout.NVQ, vectors, null, null, null,
                                queries, truth, mapper);
                        roundTrip("AINT8 " + where, aint8.graph(), version, Layout.INLINE, vectors, null, null, null,
                                queries, truth, mapper);
                        if (version >= 6) {
                            roundTrip("PQ " + where, pq.graph(), version, Layout.FUSED_PQ, vectors,
                                    new FusedPQ(pq.graph().maxDegree(), pq.model().codebooks()),
                                    n -> new FusedPQ.State(pq.graph().getView(), pq.codes(), n), pq, queries, truth,
                                    mapper);
                        }
                        if (version >= 7) {
                            roundTrip("FP " + where, fp.graph(), version, Layout.PAGE_ALIGNED, vectors, null, null,
                                    null, queries, truth, mapper);
                            roundTrip("ASH " + where, ash.graph(), version, Layout.FUSED_ASH, vectors,
                                    new FusedASH(ash.graph().maxDegree(), ash.model()),
                                    n -> new FusedASH.State(ash.graph().getView(), ash.codes()::get, n), ash, queries,
                                    truth, mapper);
                            roundTrip("PQ " + where, pq.graph(), version, Layout.AINT8, vectors,
                                    new FusedPQ(pq.graph().maxDegree(), pq.model().codebooks()),
                                    n -> new FusedPQ.State(pq.graph().getView(), pq.codes(), n), pq, queries, truth,
                                    mapper);
                        }
                        everyWriterWritesTheNumbering(where, fp.graph(), version, vectors, mapper);
                    }
                    if (!hierarchy) codesBesideTheGraphFollowTheNumbering(numbering.toString(), pq, ash, aint8,
                            vectors, mapper);
                }
            }
        }
    }

    /** Every type's codes, written in a numbering's order, read back at each node; gaps keep their place. */
    private static void codesBesideTheGraphFollowTheNumbering(String what, StreamingPQIndex pq, StreamingASHIndex ash,
                                                             StreamingAffineInt8Index aint8,
                                                             RandomAccessVectorValues vectors,
                                                             OrdinalMapper mapper) throws Exception {
        int version = OnDiskGraphIndex.CURRENT_VERSION;
        int[] order = new int[mapper.maxOrdinal() + 1];
        for (int i = 0; i < order.length; i++) order[i] = mapper.newToOld(i);
        var pool = ForkJoinPool.commonPool();
        var pqCodes = pq.codes();
        var ashCodes = ash.codes();
        var immutablePQ = pq.model().codebooks().encodeAll(vectors, pool);
        var immutableASH = ash.model().encodeAll(vectors, pool);
        var bq = (BQVectors) BinaryQuantization.compute(vectors).encodeAll(vectors, pool);
        var nvq = NVQuantization.compute(vectors, 2).encodeAll(vectors, pool);
        writeAndLoad(out -> pqCodes.write(out, version, order), in -> {
            var loaded = PQVectors.load(in);
            assertEquals(what, order.length, loaded.count());
            for (int i = 0; i < order.length; i++) if (order[i] >= 0) assertTrue(what, pqCodes.get(order[i]).equalTo(loaded.get(i)));
        });
        writeAndLoad(out -> immutablePQ.write(out, version, order), in -> {
            var loaded = PQVectors.load(in);
            assertEquals(what, order.length, loaded.count());
            for (int i = 0; i < order.length; i++) if (order[i] >= 0) assertTrue(what, immutablePQ.get(order[i]).equalTo(loaded.get(i)));
        });
        writeAndLoad(out -> ashCodes.write(out, version, order), in -> {
            var loaded = ASHVectors.load(in);
            assertEquals(what, order.length, loaded.count());
            for (int i = 0; i < order.length; i++) if (order[i] >= 0) assertEquals(what, ashCodes.get(order[i]), loaded.get(i));
        });
        writeAndLoad(out -> immutableASH.write(out, version, order), in -> {
            var loaded = ASHVectors.load(in);
            assertEquals(what, order.length, loaded.count());
            for (int i = 0; i < order.length; i++) if (order[i] >= 0) assertEquals(what, immutableASH.get(order[i]), loaded.get(i));
        });
        writeAndLoad(out -> aint8.codes().write(out, version, order), in -> {
            var loaded = AffineInt8Vectors.load(in);
            assertEquals(what, order.length, loaded.count());
            byte[] expected = new byte[loaded.getCompressedSize()], actual = new byte[expected.length];
            for (int i = 0; i < order.length; i++) {
                if (order[i] < 0) continue;
                aint8.codes().getRow(order[i], expected, 0);
                loaded.getRow(i, actual, 0);
                assertArrayEquals(what + " row " + i, expected, actual);
            }
        });
        writeAndLoad(out -> bq.write(out, version, order), in -> {
            var loaded = BQVectors.load(in, 0);
            assertEquals(what, order.length, loaded.count());
            for (int i = 0; i < order.length; i++) if (order[i] >= 0) assertArrayEquals(what, bq.get(order[i]), loaded.get(i));
        });
        writeAndLoad(out -> nvq.write(out, version, order), in -> {
            var loaded = NVQVectors.load(in);
            assertEquals(what, order.length, loaded.count());
            for (int i = 0; i < order.length; i++) if (order[i] >= 0) assertEquals(what, nvq.get(order[i]), loaded.get(i));
        });
    }

    /**
     * The edges of a renumbered write, for every type: an empty order writes no vectors (and reads back empty where
     * the type loads an empty set); an ordinal outside the vectors is rejected before anything is written; the
     * identity order writes exactly what the type's own write does; and a type outside JVector that does not
     * implement it says so.
     */
    @Test
    public void renumberedWritesRejectBadOrdinalsAndWriteEmptyOrders() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(1500, 23);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        var pool = ForkJoinPool.commonPool();
        int version = OnDiskGraphIndex.CURRENT_VERSION;
        var builders = TestStreamingTrainedIndexes.builders(false);
        try (var pq = StreamingPQIndex.coldStart(vectors, VSF, 8, 256, builders, pqOptions());
             var ash = StreamingASHIndex.coldStart(vectors, VSF, AsymmetricHashing.HEADER_BITS + 24 * 4, 4, builders,
                     ashOptions());
             var aint8 = StreamingAffineInt8Index.coldStart(vectors, VSF, builders, aint8Options())) {
            for (StreamingIndex<?> index : List.<StreamingIndex<?>>of(pq, ash, aint8)) {
                IntStream.range(0, data.size()).parallel().forEach(index::add);
                awaitModel(index);
                index.prepareForFlush();
            }
            var all = new ArrayList<io.github.jbellis.jvector.quantization.CompressedVectors>();
            all.add(pq.codes());
            all.add(ash.codes());
            all.add(aint8.codes());
            all.add(pq.model().codebooks().encodeAll(vectors, pool));
            all.add(ash.model().encodeAll(vectors, pool));
            all.add(BinaryQuantization.compute(vectors).encodeAll(vectors, pool));
            all.add(NVQuantization.compute(vectors, 2).encodeAll(vectors, pool));
            for (var codes : all) {
                String what = codes.getClass().getSimpleName();
                writeAndLoad(out -> codes.write(out, version, new int[0]), in -> {
                    // PQVectors.load rejects an empty set, as it does for any PQ write; the others read back empty
                    if (codes instanceof PQVectors) return;
                    var loaded = load(codes, in);
                    assertEquals(what + " empty", 0, loaded.count());
                });
                // a bad ordinal anywhere in the order is rejected before anything is written
                for (int[] bad : new int[][]{{0, 1, codes.count()}, {-5}, {0, OrdinalMapper.OMITTED, codes.count() + 7}}) {
                    var out = new io.github.jbellis.jvector.disk.ByteBufferIndexWriter(ByteBuffer.allocate(1 << 20));
                    assertThrows(what, IndexOutOfBoundsException.class, () -> codes.write(out, version, bad));
                    assertEquals(what + " wrote nothing", 0, out.position());
                }
                // the identity order writes exactly what the type's own write does
                int[] identity = IntStream.range(0, codes.count()).toArray();
                assertArrayEquals(what + " identity order", bytesOf(out -> codes.write(out, version)),
                        bytesOf(out -> codes.write(out, version, identity)));
            }
        }
        var outside = new io.github.jbellis.jvector.quantization.CompressedVectors() {
            @Override public void write(IndexWriter out, int version) { }
            @Override public int getOriginalSize() { return 0; }
            @Override public int getCompressedSize() { return 0; }
            @Override public io.github.jbellis.jvector.quantization.VectorCompressor<?> getCompressor() { return null; }
            @Override public io.github.jbellis.jvector.graph.similarity.ScoreFunction.ApproximateScoreFunction precomputedScoreFunctionFor(VectorFloat<?> q, VectorSimilarityFunction vsf) { return null; }
            @Override public io.github.jbellis.jvector.graph.similarity.ScoreFunction.ApproximateScoreFunction diversityFunctionFor(int node, VectorSimilarityFunction vsf) { return null; }
            @Override public io.github.jbellis.jvector.graph.similarity.ScoreFunction.ApproximateScoreFunction scoreFunctionFor(VectorFloat<?> q, VectorSimilarityFunction vsf) { return null; }
            @Override public int count() { return 0; }
            @Override public long ramBytesUsed() { return 0; }
        };
        assertThrows(UnsupportedOperationException.class,
                () -> writeAndLoad(out -> outside.write(out, version, new int[0]), in -> { }));
    }

    /** The bytes {@code writer} writes. */
    private static byte[] bytesOf(CodesWriter writer) throws IOException {
        var out = new io.github.jbellis.jvector.disk.ByteBufferIndexWriter(ByteBuffer.allocate(64 << 20));
        writer.write(out);
        ByteBuffer written = out.getWrittenData();
        byte[] bytes = new byte[written.remaining()];
        written.get(bytes);
        return bytes;
    }

    /** Reads back codes written by {@code codes}' type. */
    private static io.github.jbellis.jvector.quantization.CompressedVectors load(
            io.github.jbellis.jvector.quantization.CompressedVectors codes, RandomAccessReader in) throws IOException {
        if (codes instanceof ASHVectors || codes instanceof io.github.jbellis.jvector.quantization.MutableASHVectors) {
            return ASHVectors.load(in);
        }
        if (codes instanceof AffineInt8Vectors) return AffineInt8Vectors.load(in);
        if (codes instanceof BQVectors) return BQVectors.load(in, 0);
        if (codes instanceof NVQVectors) return NVQVectors.load(in);
        throw new AssertionError(codes.getClass());
    }

    /**
     * INT8 indexes, which store byte vectors (version 7): built with gaps, written in each numbering with inline and
     * separated byte vectors, they read back as built, gaps are not nodes, and they search as well as in memory.
     */
    @Test
    public void byteIndexesWithGapsRoundTripInEveryNumbering() throws Exception {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(24);
        List<ByteSequence<?>> data = new ArrayList<>();
        for (int i = 0; i < SIZE + QUERIES; i++) {
            var v = vts.createByteSequence(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (byte) (random.nextInt(255) - 127));
            data.add(v);
        }
        var stored = data.subList(0, SIZE);
        var queries = data.subList(SIZE, SIZE + QUERIES);
        var bvsf = ByteVectorSimilarityFunction.DOT_PRODUCT;
        IntPredicate isNode = n -> n >= 2 && n < SIZE && n % 5 != 3;
        int[] nodes = IntStream.range(0, SIZE).filter(isNode).toArray();

        try (var index = StreamingExactIndex.forBytes(new ListRandomAccessByteVectorValues(stored, DIM), bvsf,
                TestStreamingTrainedIndexes.builders(false))) {
            IntStream.of(nodes).parallel().forEach(index::add);
            index.prepareForFlush();
            index.builder().cleanup();
            var graph = index.graph();
            for (Numbering numbering : Numbering.values()) {
                var mapper = numbering(numbering, nodes, SIZE - 1 + 40, 41 + numbering.ordinal());
                for (boolean separated : new boolean[]{false, true}) {
                    String what = "INT8 " + numbering + (separated ? " separated" : " inline");
                    Path path = Files.createTempFile("gaps-int8", ".graph");
                    try {
                        var builder = new OnDiskGraphIndexWriter.Builder(graph, path).withMapper(mapper);
                        var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
                        if (separated) {
                            builder.with(new io.github.jbellis.jvector.graph.disk.feature.SeparatedByteVectors(DIM, 0L));
                            states.put(FeatureId.SEPARATED_BYTE_VECTORS, n -> new InlineByteVectors.State(stored.get(n)));
                        } else {
                            builder.with(new InlineByteVectors(DIM));
                            states.put(FeatureId.INLINE_BYTE_VECTORS, n -> new InlineByteVectors.State(stored.get(n)));
                        }
                        try (var writer = builder.build()) {
                            writer.write(states);
                        }
                        try (var readers = new SimpleMappedReader.Supplier(path);
                             var onDisk = OnDiskGraphIndex.load(readers);
                             var view = onDisk.getView();
                             var searcher = new GraphSearcher(onDisk)) {
                            assertSameGraph(what, graph, onDisk, mapper);
                            assertGaps(what, onDisk, mapper);
                            for (int node : nodes) {
                                assertTrue(what, stored.get(node).equalTo(view.getByteVector(mapper.oldToNew(node))));
                            }
                            int memoryHits = 0, diskHits = 0;
                            for (var q : queries) {
                                var input = bvsf.similarityInput(q);
                                Set<Integer> truth = IntStream.of(nodes).boxed()
                                        .sorted((a, b) -> Float.compare(bvsf.compare(input, stored.get(b)),
                                                bvsf.compare(input, stored.get(a))))
                                        .limit(TOP_K).collect(Collectors.toSet());
                                memoryHits += hits(index.search(q, TOP_K, RERANK_K, Bits.ALL), truth);
                                // the byte reranker reads inline vectors only; separated ones are scored through the view
                                var ssp = separated
                                        ? new DefaultSearchScoreProvider((io.github.jbellis.jvector.graph.similarity.ScoreFunction.ExactScoreFunction)
                                                n -> bvsf.compare(input, view.getByteVector(n)))
                                        : new DefaultSearchScoreProvider(view.byteVectorRerankerFor(q, bvsf));
                                diskHits += hits(searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                                        Float.NEGATIVE_INFINITY, Bits.ALL), truth, mapper);
                            }
                            double scale = TOP_K * queries.size();
                            assertTrue(what + ": on-disk recall " + diskHits / scale + " vs in-memory " + memoryHits / scale,
                                    diskHits >= memoryHits - 0.05 * scale);
                        }
                    } finally {
                        Files.deleteIfExists(path);
                    }
                }
            }
        }
    }

    /**
     * A graph built over every ordinal, with no gaps of its own, written with gaps the numbering adds: it reads back
     * as built and searches as well as in memory, through every writer.
     */
    @Test
    public void aDenseGraphWrittenWithGapsRoundTrips() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(SIZE, 25);
        var queries = TestStreamingTrainedIndexes.vectors(QUERIES, 26);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        var truth = queries.stream().map(q -> TestStreamingTrainedIndexes.exactTop(data, q, TOP_K, VSF, n -> true))
                .collect(Collectors.toList());
        var graph = (OnHeapGraphIndex) new GraphIndexBuilder(vectors, VSF, 16, 100, 1.2f, 1.2f, true).build(vectors);
        int[] nodes = IntStream.range(0, SIZE).toArray();
        // positions: three leading gaps, then a gap before every fourth node, and seven trailing gaps
        int[] positions = new int[SIZE];
        for (int i = 0, p = 3; i < SIZE; i++, p++) {
            if (i % 4 == 0) p++;
            positions[i] = p;
        }
        var mapper = shuffled(nodes, positions, positions[SIZE - 1] + 7, 27);
        for (int version : VERSIONS) {
            String where = "bulk v" + version;
            roundTrip("FP " + where, graph, version, Layout.INLINE, vectors, null, null, null, queries, truth, mapper);
            roundTrip("FP " + where, graph, version, Layout.SEPARATED, vectors, null, null, null, queries, truth, mapper);
            everyWriterWritesTheNumbering(where, graph, version, vectors, mapper);
        }
    }

    /**
     * Versions 2 and 3 record no id upper bound, so every writer refuses a numbering with gaps there, before writing,
     * and still writes a shuffled numbering without gaps. A builder given a path opens no file when it refuses.
     */
    @Test
    public void versionsBeforeFourRejectGaps() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(SIZE, 29);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        var graph = (OnHeapGraphIndex) new GraphIndexBuilder(vectors, VSF, 16, 100, 1.2f, 1.2f, false).build(vectors);
        int[] nodes = IntStream.range(0, SIZE).toArray();
        int[] gapped = IntStream.range(0, SIZE).map(i -> 2 * i).toArray();
        var withGaps = shuffled(nodes, gapped, 2 * (SIZE - 1), 30);
        var dense = shuffled(nodes, nodes.clone(), SIZE - 1, 31);
        Path path = Files.createTempFile("pre-v4-gaps", ".graph");
        try {
            for (int version : new int[]{2, 3}) {
                String where = "v" + version + " ";
                Path never = path.resolveSibling(path.getFileName() + ".never");
                assertThrows(where + "random-access", IllegalArgumentException.class,
                        new OnDiskGraphIndexWriter.Builder(graph, never).withVersion(version)
                                .withMapper(withGaps).with(new InlineVectors(DIM))::build);
                assertThrows(where + "parallel", IllegalArgumentException.class,
                        new OnDiskParallelGraphIndexWriter.Builder(graph, never).withVersion(version)
                                .withMapper(withGaps).with(new InlineVectors(DIM))::build);
                assertThrows(where + "either", IllegalArgumentException.class,
                        new RandomAccessOnDiskGraphIndexWriter.Builder(graph, never).withVersion(version)
                                .withMapper(withGaps).with(new InlineVectors(DIM))::build);
                assertFalse(where + "no file opened", Files.exists(never));
                try (var out = new BufferedRandomAccessWriter(path)) {
                    assertThrows(where + "sequential", IllegalArgumentException.class,
                            new OnDiskSequentialGraphIndexWriter.Builder(graph, out).withVersion(version)
                                    .withMapper(withGaps).with(new InlineVectors(DIM))::build);
                    assertEquals(where + "sequential wrote nothing", 0, out.position());
                }
                everyWriterWritesTheNumbering("dense v" + version, graph, version, vectors, dense);
            }
        } finally {
            Files.deleteIfExists(path);
        }
    }

    /**
     * Fused PQ graphs written with gaps compact into one graph of their real nodes, even when the live-node bits
     * mark the gaps live, and each output node keeps its vector.
     */
    @Test
    public void gappedFusedSourcesCompactToTheirNodes() throws Exception {
        var data = TestStreamingTrainedIndexes.vectors(SIZE, 28);
        var vectors = new ListRandomAccessVectorValues(data, DIM);
        IntPredicate isNode = n -> n >= 2 && n < SIZE && n % 5 != 3;
        int[] nodes = IntStream.range(0, SIZE).filter(isNode).toArray();
        int version = OnDiskGraphIndex.CURRENT_VERSION;
        try (var pq = StreamingPQIndex.coldStart(vectors, VSF, 8, 256, TestStreamingTrainedIndexes.builders(true),
                pqOptions())) {
            IntStream.of(nodes).parallel().forEach(pq::add);
            awaitModel(pq);
            pq.prepareForFlush();
            pq.builder().cleanup();
            var graph = pq.graph();
            List<OrdinalMapper> mappers = List.of(numbering(Numbering.OWN_WITH_GAPS, nodes, SIZE - 1 + 40, 51),
                    numbering(Numbering.SHUFFLED_WITH_GAPS, nodes, SIZE - 1 + 40, 52));
            List<Path> paths = new ArrayList<>();
            List<SimpleMappedReader.Supplier> readers = new ArrayList<>();
            List<OnDiskGraphIndex> sources = new ArrayList<>();
            List<io.github.jbellis.jvector.util.FixedBitSet> live = new ArrayList<>();
            try {
                for (var mapper : mappers) {
                    Path path = Files.createTempFile("gaps-fused-source", ".graph");
                    paths.add(path);
                    try (var writer = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version)
                            .withMapper(mapper).with(new InlineVectors(DIM))
                            .with(new FusedPQ(graph.maxDegree(), pq.model().codebooks())).build()) {
                        var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
                        states.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)));
                        states.put(FeatureId.FUSED_PQ, n -> new FusedPQ.State(graph.getView(), pq.codes(), n));
                        writer.write(states);
                    }
                    var supplier = new SimpleMappedReader.Supplier(path);
                    readers.add(supplier);
                    var source = OnDiskGraphIndex.load(supplier);
                    sources.add(source);
                    var bits = new io.github.jbellis.jvector.util.FixedBitSet(source.getIdUpperBound());
                    bits.set(0, source.getIdUpperBound()); // the gaps too
                    live.add(bits);
                }
                Path out = Files.createTempFile("gaps-fused-compacted", ".graph");
                paths.add(out);
                var compactor = new io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexCompactor(sources, live, VSF, null);
                compactor.compact(out);
                try (var mergedReaders = new SimpleMappedReader.Supplier(out);
                     var merged = OnDiskGraphIndex.load(mergedReaders);
                     var view = merged.getView()) {
                    assertEquals(2 * nodes.length, merged.size(0));
                    assertEquals(2 * nodes.length, merged.getIdUpperBound());
                    for (int s = 0; s < sources.size(); s++) {
                        var outMapper = compactor.ordinalMappers().get(s);
                        for (int o = 0; o <= mappers.get(s).maxOrdinal(); o++) {
                            int built = mappers.get(s).newToOld(o);
                            int m = outMapper.oldToNew(o);
                            if (built == OrdinalMapper.OMITTED) {
                                assertEquals("source " + s + " gap " + o, OrdinalMapper.OMITTED, m);
                            } else {
                                assertEquals("source " + s + " ordinal " + o, vectors.getVector(built), view.getVector(m));
                            }
                        }
                    }
                }
            } finally {
                for (var source : sources) source.close();
                for (var supplier : readers) supplier.close();
                for (var path : paths) Files.deleteIfExists(path);
            }
        }
    }

    /**
     * Waits for a trained index to train and switch to its codes, which it does in the background once it has its
     * training count; a flush before that starts would drop the training.
     */
    private static void awaitModel(StreamingIndex<?> index) {
        long deadline = System.nanoTime() + 120_000_000_000L;
        while (!index.hasModel() && System.nanoTime() < deadline) java.util.concurrent.locks.LockSupport.parkNanos(1_000_000);
        assertTrue("trained in time", index.hasModel());
    }

    /** A numbering of {@code nodes}, the graph's built ordinals, as {@link Numbering} describes. */
    private static OrdinalMapper numbering(Numbering numbering, int[] nodes, int maxOrdinalWithGaps, long seed) {
        switch (numbering) {
            case OWN_WITH_GAPS:
                return mapping(nodes, nodes.clone(), maxOrdinalWithGaps);
            case SHUFFLED_WITH_GAPS:
                return shuffled(nodes, nodes.clone(), maxOrdinalWithGaps, seed);
            default:
                return shuffled(nodes, IntStream.range(0, nodes.length).toArray(), nodes.length - 1, seed);
        }
    }

    /** Built node {@code nodes[k]} at a shuffled one of {@code positions}; every other ordinal up to the maximum is a gap. */
    private static OrdinalMapper shuffled(int[] nodes, int[] positions, int maxOrdinal, long seed) {
        int[] shuffledPositions = positions.clone();
        var random = new Random(seed);
        for (int i = shuffledPositions.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int t = shuffledPositions[i]; shuffledPositions[i] = shuffledPositions[j]; shuffledPositions[j] = t;
        }
        return mapping(nodes, shuffledPositions, maxOrdinal);
    }

    /** Built node {@code nodes[k]} at ordinal {@code positions[k]}; every other ordinal up to the maximum is a gap. */
    private static OrdinalMapper mapping(int[] nodes, int[] positions, int maxOrdinal) {
        int[] oldToNew = new int[IntStream.of(nodes).max().orElse(-1) + 1];
        java.util.Arrays.fill(oldToNew, OrdinalMapper.OMITTED);
        int[] newToOld = new int[maxOrdinal + 1];
        java.util.Arrays.fill(newToOld, OrdinalMapper.OMITTED);
        for (int k = 0; k < nodes.length; k++) {
            oldToNew[nodes[k]] = positions[k];
            newToOld[positions[k]] = nodes[k];
        }
        return new OrdinalMapper() {
            @Override public int maxOrdinal() { return maxOrdinal; }
            @Override public int oldToNew(int oldOrdinal) { return oldToNew[oldOrdinal]; }
            @Override public int newToOld(int newOrdinal) { return newToOld[newOrdinal]; }
        };
    }

    /** The built ordinal of written node {@code node}: itself when the graph was written without a mapper. */
    private static int built(OrdinalMapper mapper, int node) {
        return mapper == null ? node : mapper.newToOld(node);
    }

    /** {@code onDisk} is {@code graph} written through {@code mapper}: the same nodes, edges and entry, renumbered. */
    private static void assertSameGraph(String what, ImmutableGraphIndex graph, OnDiskGraphIndex onDisk,
                                        OrdinalMapper mapper) throws IOException {
        if (mapper == null) {
            TestUtil.assertGraphEquals(graph, onDisk);
            return;
        }
        assertEquals(what, graph.size(0), onDisk.size(0));
        assertEquals(what, graph.getMaxLevel(), onDisk.getMaxLevel());
        try (var gv = graph.getView(); var hv = onDisk.getView()) {
            assertEquals(what + " entry", mapper.oldToNew(gv.entryNode().node), hv.entryNode().node);
            assertEquals(what + " entry level", gv.entryNode().level, hv.entryNode().level);
            for (int level = 0; level <= graph.getMaxLevel(); level++) {
                Set<Integer> expected = new HashSet<>(), actual = new HashSet<>();
                for (var it = graph.getNodes(level); it.hasNext(); ) expected.add(mapper.oldToNew(it.nextInt()));
                for (var it = onDisk.getNodes(level); it.hasNext(); ) actual.add(it.nextInt());
                assertEquals(what + " nodes at level " + level, expected, actual);
                for (var it = graph.getNodes(level); it.hasNext(); ) {
                    int node = it.nextInt();
                    Set<Integer> neighbors = new HashSet<>();
                    for (var n = gv.getNeighborsIterator(level, node); n.hasNext(); ) neighbors.add(mapper.oldToNew(n.nextInt()));
                    assertEquals(what + " neighbors of " + node + " at level " + level, neighbors,
                            TestUtil.getNeighborNodes(hv, level, mapper.oldToNew(node)));
                }
            }
        }
    }

    /**
     * Ordinals in {@code [0, maxOrdinal]} are nodes exactly where {@code mapper} puts one: {@code containsNode} and
     * {@code View.contains} agree, and are false outside the range; the entry is a node.
     */
    private static void assertGaps(String what, OnDiskGraphIndex onDisk, OrdinalMapper mapper) throws IOException {
        assertEquals(what, mapper.maxOrdinal() + 1, onDisk.getIdUpperBound());
        try (var view = onDisk.getView()) {
            for (int o = 0; o <= mapper.maxOrdinal(); o++) {
                boolean node = mapper.newToOld(o) != OrdinalMapper.OMITTED;
                assertEquals(what + " ordinal " + o, node, onDisk.containsNode(o));
                assertEquals(what + " ordinal " + o, node, view.contains(0, o));
            }
            for (int o : new int[]{-1, mapper.maxOrdinal() + 1}) {
                assertTrue(what + " ordinal " + o, !onDisk.containsNode(o) && !view.contains(0, o));
            }
            assertTrue(what, mapper.newToOld(view.entryNode().node) != OrdinalMapper.OMITTED);
        }
    }

    /**
     * The random-access, parallel and sequential writers write {@code graph} through {@code mapper} the same way, and
     * page-aligned at version 7: each reads back as built, with each node's vector at its new ordinal.
     */
    private static void everyWriterWritesTheNumbering(String what, OnHeapGraphIndex graph, int version,
                                                      RandomAccessVectorValues vectors, OrdinalMapper mapper) throws Exception {
        var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
        states.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)));
        for (boolean aligned : version >= 7 ? new boolean[]{false, true} : new boolean[]{false}) {
            for (String writer : List.of("random-access", "parallel", "sequential")) {
                Path path = Files.createTempFile("numbering-" + writer, ".graph");
                try {
                    switch (writer) {
                        case "random-access": {
                            var b = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version)
                                    .withMapper(mapper).with(new InlineVectors(DIM));
                            if (aligned) b.withPageAlignment(4096);
                            try (var w = b.build()) { w.write(states); }
                            break;
                        }
                        case "parallel": {
                            var b = new OnDiskParallelGraphIndexWriter.Builder(graph, path).withVersion(version)
                                    .withMapper(mapper).with(new InlineVectors(DIM));
                            if (aligned) b.withPageAlignment(4096);
                            try (var w = b.build()) { w.write(states); }
                            break;
                        }
                        default:
                            try (var out = new BufferedRandomAccessWriter(path)) {
                                var b = new OnDiskSequentialGraphIndexWriter.Builder(graph, out).withVersion(version)
                                        .withMapper(mapper).with(new InlineVectors(DIM));
                                if (aligned) b.withPageAlignment(4096);
                                try (var w = b.build()) { w.write(states); }
                            }
                    }
                    try (var readers = new SimpleMappedReader.Supplier(path);
                         var onDisk = OnDiskGraphIndex.load(readers);
                         var view = onDisk.getView()) {
                        String where = what + " " + writer + (aligned ? " page-aligned" : "");
                        assertSameGraph(where, graph, onDisk, mapper);
                        assertGaps(where, onDisk, mapper);
                        for (int o = 0; o <= mapper.maxOrdinal(); o++) {
                            int built = mapper.newToOld(o);
                            if (built != OrdinalMapper.OMITTED) assertEquals(where, vectors.getVector(built), view.getVector(o));
                        }
                    }
                } finally {
                    Files.deleteIfExists(path);
                }
            }
        }
    }

    /** For each new ordinal the writer gives {@code graph}'s nodes by default, the node's ordinal in {@code graph}. */
    private static int[] newToOld(ImmutableGraphIndex graph) {
        var oldToNew = OnDiskGraphIndexWriter.sequentialRenumbering(graph);
        int[] newToOld = new int[oldToNew.size()];
        oldToNew.forEach((oldOrdinal, newOrdinal) -> newToOld[newOrdinal] = oldOrdinal);
        return newToOld;
    }

    private interface CodesWriter { void write(IndexWriter out) throws IOException; }

    private interface CodesReader { void read(RandomAccessReader in) throws IOException; }

    /** Writes codes with {@code writer} to a temporary file and reads them back with {@code reader}. */
    private static void writeAndLoad(CodesWriter writer, CodesReader reader) throws Exception {
        Path path = Files.createTempFile("streaming-codes", ".codes");
        try {
            try (var out = TestUtil.openBufferedWriter(path)) {
                writer.write(out);
            }
            try (var readers = new SimpleMappedReader.Supplier(path); var in = readers.get()) {
                reader.read(in);
            }
        } finally {
            Files.deleteIfExists(path);
        }
    }

    /**
     * Writes the graph of {@code index} at {@code version} with inline vectors, renumbered as the writer numbers it,
     * and its live AINT8 rows in that order to a file of their own, loads both, and checks that a search of the graph
     * read back, scored with the rows loaded and reranked from the inline vectors, finds what the live index finds.
     */
    private static void rowsBesideTheGraph(String what, StreamingAffineInt8Index index, int version,
                                           RandomAccessVectorValues vectors, List<VectorFloat<?>> queries,
                                           List<Set<Integer>> truth) throws Exception {
        what += " rows beside the graph";
        var graph = index.graph();
        var oldToNew = OnDiskGraphIndexWriter.sequentialRenumbering(graph);
        int[] newToOld = newToOld(graph);
        Path graphPath = Files.createTempFile("streaming-aint8-v" + version, ".graph");
        Path rowsPath = Files.createTempFile("streaming-aint8-v" + version, ".rows");
        try {
            try (var writer = new OnDiskGraphIndexWriter.Builder(graph, graphPath).withVersion(version)
                    .withMapper(new OrdinalMapper.MapMapper(oldToNew)).with(new InlineVectors(DIM)).build()) {
                var states = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
                states.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)));
                writer.write(states);
            }
            try (var out = TestUtil.openBufferedWriter(rowsPath)) {
                index.codes().write(out, version, newToOld);
            }
            try (var graphReaders = new SimpleMappedReader.Supplier(graphPath);
                 var rowsReaders = new SimpleMappedReader.Supplier(rowsPath);
                 var rowsReader = rowsReaders.get();
                 var onDisk = OnDiskGraphIndex.load(graphReaders);
                 var view = onDisk.getView();
                 var searcher = new GraphSearcher(onDisk)) {
                if (newToOld.length == graph.getIdUpperBound()) TestUtil.assertGraphEquals(graph, onDisk);
                else assertEquals(what, newToOld.length, onDisk.size(0));
                var rows = AffineInt8Vectors.load(rowsReader);
                int memoryHits = 0, diskHits = 0;
                for (int i = 0; i < queries.size(); i++) {
                    var q = queries.get(i);
                    memoryHits += hits(index.search(q, TOP_K, RERANK_K, Bits.ALL), truth.get(i));
                    var ssp = new DefaultSearchScoreProvider(rows.precomputedScoreFunctionFor(q, VSF),
                            view.rerankerFor(q, VSF));
                    var result = searcher.search(ssp, TOP_K, RERANK_K, Float.NEGATIVE_INFINITY,
                            Float.NEGATIVE_INFINITY, Bits.ALL);
                    for (var ns : result.getNodes()) if (truth.get(i).contains(newToOld[ns.node])) diskHits++;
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
        return hits(result, truth, null);
    }

    /** Hits among the result's nodes, translated back to built ordinals through {@code mapper} when given. */
    private static int hits(SearchResult result, Set<Integer> truth, OrdinalMapper mapper) {
        int hits = 0;
        for (var ns : result.getNodes()) if (truth.contains(built(mapper, ns.node))) hits++;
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
