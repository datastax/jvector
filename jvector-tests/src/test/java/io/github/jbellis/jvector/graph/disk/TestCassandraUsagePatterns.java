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

package io.github.jbellis.jvector.graph.disk;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.disk.SimpleWriter;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.quantization.MutablePQVectors;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.PQVectors;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;
import java.util.function.IntFunction;
import java.util.zip.CRC32;

import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertMappedGraph;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertRecall;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.assertVectors;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.byNewOrdinal;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.fused;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.recall;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.reranker;
import static io.github.jbellis.jvector.graph.disk.FormatCompatibility.testedVersions;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/**
 * The way Cassandra's SAI vector index writes and reads JVector indexes (CassandraOnHeapGraph, CompactionGraph and
 * CassandraDiskAnn in datastax/cassandra, as its upgrade to JVector 4.1, datastax/cassandra#2906, leaves them), at
 * every format version from
 * {@link FormatCompatibility#OLDEST_TESTED_VERSION} to {@link OnDiskGraphIndex#CURRENT_VERSION}. Cassandra writes format
 * 4 (SAI version ec, the default) or 6 (fa and later); the later versions are what it would write after moving to a
 * newer format.
 *
 * <ul>
 *   <li>Several segments share one terms file: each index starts after the previous one and a header Cassandra writes
 *       itself through the writer's output, and is followed by a footer with the writer's checksum.</li>
 *   <li>Memtable flush: a graph built from the vectors, written by {@link OnDiskGraphIndexWriter}, or by
 *       {@link OnDiskParallelGraphIndexWriter} on an executor every flush shares, with inline vectors or NVQ,
 *       renumbered with gaps; PQ codes in a sidecar, or fused PQ (from format 6) with the codebook alone in the
 *       sidecar.</li>
 *   <li>Compaction: a graph built from PQ codes ({@link BuildScoreProvider#pqBuildScoreProvider}), whose codebook is
 *       refined part way through with {@link GraphIndexBuilder#rescore} (with no workaround for the nodes it copies),
 *       written by
 *       {@link OnDiskParallelGraphIndexWriter} or {@link OnDiskGraphIndexWriter}.</li>
 *   <li>Reading: every segment opened from its header ({@code useFooter} false), and searched as Cassandra searches:
 *       through the searcher's own view, by fused PQ or by the sidecar's codes, reranked; by threshold, with no
 *       rerank floor; filtered; resumed.</li>
 * </ul>
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestCassandraUsagePatterns extends RandomizedTest {
    private static final int N = 1200;
    private static final int DIM = 48;
    /** The size of the header Cassandra writes before each index (SAICodecUtils.headerSize()). */
    private static final int SAI_HEADER = 21;
    /** Cassandra's PQ subspaces for this dimension, and its NVQ subvectors (SAI_VECTOR_NVQ_NUM_SUB_VECTORS). */
    private static final int PQ_SUBSPACES = 12;
    private static final int NVQ_SUB_VECTORS = 2;

    private Path dir;

    @Before
    public void setup() throws IOException {
        dir = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(dir);
    }

    /** One index in a terms file: where it starts, how long it is, and what it was written from. */
    private static final class Segment {
        final String what;
        final long offset;
        final long length;
        final long checksum;
        final ImmutableGraphIndex graph;
        final List<VectorFloat<?>> vectors;
        final OrdinalMapper mapper;
        final boolean nvq;
        final boolean fusedPQ;
        final Path pqFile;
        /** The PQ codes by graph ordinal, for searching the graph in memory. */
        final PQVectors codes;

        Segment(String what, long offset, long length, long checksum, ImmutableGraphIndex graph,
                List<VectorFloat<?>> vectors, OrdinalMapper mapper, boolean nvq, boolean fusedPQ, Path pqFile,
                PQVectors codes) {
            this.what = what;
            this.offset = offset;
            this.length = length;
            this.checksum = checksum;
            this.graph = graph;
            this.vectors = vectors;
            this.mapper = mapper;
            this.nvq = nvq;
            this.fusedPQ = fusedPQ;
            this.pqFile = pqFile;
            this.codes = codes;
        }
    }

    /**
     * Flushed and compacted segments, with and without NVQ and fused PQ, written one after another into one terms
     * file at each version, then each opened and searched as Cassandra does.
     */
    @Test
    public void testSegmentsInOneTermsFile() throws Exception {
        for (var vsf : List.of(VectorSimilarityFunction.COSINE, VectorSimilarityFunction.DOT_PRODUCT,
                VectorSimilarityFunction.EUCLIDEAN)) {
            for (int version : testedVersions()) {
                boolean fusedSupported = GraphIndexFormatFactory.forVersion(version).supportsFeature(FeatureId.FUSED_PQ);
                Path terms = dir.resolve("terms_" + vsf + "_v" + version);
                var segments = new ArrayList<Segment>();
                long seed = vsf.ordinal() * 100L + version;
                for (boolean nvq : new boolean[]{false, true}) {
                    for (boolean fusedPQ : fusedSupported ? new boolean[]{false, true} : new boolean[]{false}) {
                        String what = vsf + " v" + version + (nvq ? " NVQ" : " inline") + (fusedPQ ? " fused PQ" : " PQ sidecar");
                        segments.add(flush(what + " flushed", terms, vsf, version, nvq, fusedPQ, seed++));
                        segments.add(flush(what + " flushed (parallel writer)", terms, vsf, version, nvq, fusedPQ, seed++, SHARED_FLUSH_POOL));
                        segments.add(compact(what + " compacted (parallel writer)", terms, vsf, version, nvq, fusedPQ, true, seed++));
                        segments.add(compact(what + " compacted", terms, vsf, version, nvq, fusedPQ, false, seed++));
                    }
                }
                // Every segment is read after all are written, as Cassandra reads a finished terms file.
                for (var segment : segments) {
                    read(segment, terms, vsf, version);
                }
            }
        }
    }

    /** One executor for every parallel flush, as Cassandra's VectorFlushGraphWriter pool. */
    private static final java.util.concurrent.ExecutorService SHARED_FLUSH_POOL =
            java.util.concurrent.Executors.newFixedThreadPool(2);

    /**
     * Memtable flushes of several indexes at once, each to its own terms file, all with the parallel writer on the one
     * shared executor, as Cassandra flushes several vector indexes concurrently; each reads back as written.
     */
    @Test
    public void testConcurrentFlushesShareOneExecutor() throws Exception {
        var vsf = VectorSimilarityFunction.COSINE;
        for (int version : testedVersions()) {
            boolean fusedPQ = GraphIndexFormatFactory.forVersion(version).supportsFeature(FeatureId.FUSED_PQ);
            var flushes = new ArrayList<java.util.concurrent.Future<Segment>>();
            var callers = java.util.concurrent.Executors.newFixedThreadPool(4);
            try {
                for (int i = 0; i < 4; i++) {
                    int index = i;
                    Path terms = dir.resolve("concurrent_v" + version + "_" + i);
                    flushes.add(callers.submit(() -> flush("v" + version + " concurrent flush " + index, terms, vsf,
                            version, index % 2 == 1, fusedPQ, 1000L * version + index, SHARED_FLUSH_POOL)));
                }
                for (int i = 0; i < flushes.size(); i++) {
                    read(flushes.get(i).get(), dir.resolve("concurrent_v" + version + "_" + i), vsf, version);
                }
            } finally {
                callers.shutdownNow();
            }
        }
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Writing, as CassandraOnHeapGraph.writeData and CompactionGraph.flush do

    private Segment flush(String what, Path terms, VectorSimilarityFunction vsf, int version, boolean nvq, boolean fusedPQ,
                          long seed) throws IOException {
        return flush(what, terms, vsf, version, nvq, fusedPQ, seed, null);
    }

    /**
     * A memtable flush. With {@code pool}, the parallel writer on that executor, as Cassandra's upgrade to 4.1 writes
     * flushes (one pool shared by every flush); without, {@link OnDiskGraphIndexWriter}.
     */
    private Segment flush(String what, Path terms, VectorSimilarityFunction vsf, int version, boolean nvq, boolean fusedPQ,
                          long seed, java.util.concurrent.ExecutorService pool) throws IOException {
        var vectors = vectors(seed, vsf);
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        // CassandraOnHeapGraph: no overflow, hierarchy from format 4.
        var builder = new GraphIndexBuilder(ravv, vsf, 16, 100, 1.0f, 1.2f, true);
        var graph = builder.build(ravv);
        var pq = ProductQuantization.compute(ravv, PQ_SUBSPACES, 256, false);
        var mapper = FormatCompatibility.gaps(N);
        var nvqModel = nvq ? NVQuantization.compute(ravv, NVQ_SUB_VECTORS) : null;
        var pqVectors = (PQVectors) pq.encodeAll(ravv);   // by graph ordinal, as Cassandra encodes for fused PQ
        Path pqFile = dir.resolve(what.replace(' ', '_') + ".pq");
        writePQ(pqFile, pq, fusedPQ ? null : pqVectors, mapper, version);

        long start = Files.exists(terms) ? Files.size(terms) : 0;
        long offset = start + SAI_HEADER;
        AbstractGraphIndexWriter.Builder<? extends RandomAccessOnDiskGraphIndexWriter, ?> writerBuilder = pool != null
                ? new OnDiskParallelGraphIndexWriter.Builder(graph, terms).withStartOffset(offset)
                        .withParallelWorkerThreads(2).withExecutor(pool).withParallelDirectBuffers(false)
                : new OnDiskGraphIndexWriter.Builder(graph, terms).withStartOffset(offset);
        writerBuilder.withVersion(version)
                .withMapper(mapper)
                .with(nvqModel != null ? new NVQ(nvqModel) : new InlineVectors(DIM));
        if (fusedPQ) writerBuilder.with(new FusedPQ(16, pq));
        try (var writer = writerBuilder.build(); var view = graph.getView()) {
            var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            if (nvqModel != null) {
                suppliers.put(FeatureId.NVQ_VECTORS, n -> new NVQ.State(nvqModel.encode(ravv.getVector(n))));
            } else {
                suppliers.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(ravv.getVector(n)));
            }
            if (fusedPQ) suppliers.put(FeatureId.FUSED_PQ, n -> new FusedPQ.State(view, pqVectors::get, n));
            return writeSegment(what, writer, start, offset, suppliers, graph, vectors, mapper, nvq, fusedPQ, pqFile, pqVectors);
        }
    }

    private Segment compact(String what, Path terms, VectorSimilarityFunction vsf, int version, boolean nvq,
                            boolean fusedPQ, boolean parallel, long seed) throws IOException {
        var vectors = vectors(seed, vsf);
        var ravv = new ListRandomAccessVectorValues(vectors, DIM);
        // CompactionGraph: the graph is built from PQ codes; the codebook is refined once part of the vectors are in,
        // the codes re-encoded, and the graph rescored, keeping its edges.
        var initial = ProductQuantization.compute(new ListRandomAccessVectorValues(vectors.subList(0, N / 4), DIM),
                PQ_SUBSPACES, 256, false);
        var codes = new MutablePQVectors(initial);
        var builder = new GraphIndexBuilder(BuildScoreProvider.pqBuildScoreProvider(vsf, codes), DIM, 16, 100,
                1.2f, 1.2f, true, true, PhysicalCoreExecutor.pool(), ForkJoinPool.commonPool());
        int refineAt = N / 2;
        for (int i = 0; i < N; i++) {
            if (i == refineAt) {
                var refined = initial.refine(new ListRandomAccessVectorValues(vectors.subList(0, refineAt), DIM));
                codes = new MutablePQVectors(refined);
                for (int j = 0; j < refineAt; j++) codes.encodeAndSet(j, vectors.get(j));
                // Cassandra main marked the copied nodes complete itself (CompactionGraph.markCopiedNodesComplete);
                // the upgrade to 4.1 (datastax/cassandra#2906) drops that and relies on rescore doing it. A rescore
                // that did not would leave the graph unnavigable, which read() rejects (in-memory recall below 0.8).
                builder = GraphIndexBuilder.rescore(builder, BuildScoreProvider.pqBuildScoreProvider(vsf, codes));
            }
            codes.encodeAndSet(i, vectors.get(i));
            builder.addGraphNode(i, vectors.get(i));
        }
        builder.cleanup();
        var graph = builder.getGraph();
        var pq = codes.getCompressor();
        var mapper = FormatCompatibility.reversed(N);
        Path pqFile = dir.resolve(what.replace(' ', '_') + ".pq");
        writePQ(pqFile, pq, fusedPQ ? null : codes, mapper, version);

        // CompactionGraph.createNVQ: NVQ from the mean of the vectors.
        NVQuantization nvqModel = null;
        if (nvq) {
            var mean = vectors.get(0).copy();
            for (int i = 1; i < N; i++) VectorUtil.addInPlace(mean, vectors.get(i));
            VectorUtil.scale(mean, 1.0f / N);
            nvqModel = NVQuantization.create(mean, NVQ_SUB_VECTORS);
        }
        long start = Files.exists(terms) ? Files.size(terms) : 0;
        long offset = start + SAI_HEADER;
        AbstractGraphIndexWriter.Builder<? extends RandomAccessOnDiskGraphIndexWriter, ?> writerBuilder = parallel
                ? new OnDiskParallelGraphIndexWriter.Builder(graph, terms).withStartOffset(offset)
                        .withParallelWorkerThreads(2).withParallelDirectBuffers(true)
                : new OnDiskGraphIndexWriter.Builder(graph, terms).withStartOffset(offset);
        writerBuilder.with(nvqModel != null ? new NVQ(nvqModel) : new InlineVectors(DIM))
                .withVersion(version)
                .withMapper(mapper);
        if (fusedPQ) writerBuilder.with(new FusedPQ(16, pq));
        var finalCodes = codes;
        var finalNvq = nvqModel;
        try (var writer = writerBuilder.build(); var view = graph.getView()) {
            var suppliers = new EnumMap<FeatureId, IntFunction<Feature.State>>(FeatureId.class);
            if (finalNvq != null) {
                suppliers.put(FeatureId.NVQ_VECTORS, n -> new NVQ.State(finalNvq.encode(ravv.getVector(n))));
            } else {
                suppliers.put(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(ravv.getVector(n)));
            }
            if (writer.getFeatureSet().contains(FeatureId.FUSED_PQ)) {
                suppliers.put(FeatureId.FUSED_PQ, n -> new FusedPQ.State(view, finalCodes, n));
            }
            return writeSegment(what, writer, start, offset, suppliers, graph, vectors, mapper, nvq, fusedPQ, pqFile, finalCodes);
        }
    }

    /**
     * Writes Cassandra's header through the writer's output where the previous segment ends, the index, and a footer
     * with the writer's checksum, as Cassandra does with SAICodecUtils.writeHeader and writeFooter.
     */
    private static Segment writeSegment(String what, RandomAccessOnDiskGraphIndexWriter writer, long start, long offset,
                                        Map<FeatureId, IntFunction<Feature.State>> suppliers, ImmutableGraphIndex graph,
                                        List<VectorFloat<?>> vectors, OrdinalMapper mapper, boolean nvq, boolean fusedPQ,
                                        Path pqFile, PQVectors codes) throws IOException {
        var out = writer.getOutput();
        out.seek(start);
        for (int i = 0; i < SAI_HEADER; i++) out.writeByte(0x3F);
        assertEquals(what + ": header ends where the index starts", offset, out.position());
        writer.write(suppliers);
        long end = out.position();
        long checksum = writer.checksum();
        out.writeLong(checksum);
        out.flush();
        return new Segment(what, offset, end - offset, checksum, graph, vectors, mapper, nvq, fusedPQ, pqFile, codes);
    }

    /**
     * The PQ component: Cassandra's own header, then the PQ codes renumbered as the index (the renumbered write that
     * replaced Cassandra's RemappedPQVectors), or, beside fused PQ, the codebook alone.
     */
    private static void writePQ(Path path, ProductQuantization pq, PQVectors codes, OrdinalMapper mapper, int version)
            throws IOException {
        try (var out = new SimpleWriter(path)) {
            writeCassandraPQHeader(out);
            if (codes == null) {
                pq.write(out, version);
            } else {
                int[] newToOld = new int[mapper.maxOrdinal() + 1];
                for (int n = 0; n < newToOld.length; n++) newToOld[n] = mapper.newToOld(n);
                codes.write(out, version, newToOld);
            }
        }
    }

    /** CassandraOnHeapGraph.writePqHeader: magic, PQ version, unit vectors, compression type. */
    private static void writeCassandraPQHeader(IndexWriter out) throws IOException {
        out.writeInt(0x75EC4012);
        out.writeInt(1);
        out.writeBoolean(false);
        out.writeByte(1);
    }

    // ---------------------------------------------------------------------------------------------------------------
    // Reading, as CassandraDiskAnn does

    private void read(Segment s, Path terms, VectorSimilarityFunction vsf, int version) throws IOException {
        // The footer's checksum covers the index from its start offset.
        var bytes = Files.readAllBytes(terms);
        var crc = new CRC32();
        crc.update(bytes, (int) s.offset, (int) s.length);
        assertEquals(s.what + ": checksum", crc.getValue(), s.checksum);

        boolean recordsSimilarity = GraphIndexFormatFactory.forVersion(version).supportsFeature(FeatureId.SIMILARITY);
        try (var rs = ReaderSupplierFactory.open(terms); var pqReaders = ReaderSupplierFactory.open(s.pqFile);
             var pqReader = pqReaders.get()) {
            var index = OnDiskGraphIndex.load(rs, s.offset, false);
            assertEquals(s.what + ": version", version, index.version);
            assertEquals(s.what + ": similarity", recordsSimilarity ? vsf : null, index.similarityFunction());
            var expected = java.util.EnumSet.of(s.nvq ? FeatureId.NVQ_VECTORS : FeatureId.INLINE_VECTORS);
            if (s.fusedPQ) expected.add(FeatureId.FUSED_PQ);
            assertEquals(s.what + ": features", expected, index.getFeatureSet());
            assertMappedGraph(s.what, s.graph, s.mapper, index);
            var byOrdinal = byNewOrdinal(s.vectors, s.mapper);
            if (!s.nvq) {
                try (var view = index.getView()) {
                    assertVectors(s.what, view, byOrdinal);
                }
            }
            // Searching the index must find what searching the graph it was written from finds, with the same
            // queries and scoring: the graph's own quality is not what is tested here. Full-precision vectors score
            // exactly as in memory; NVQ approximates them.
            var queries = vectors(s.what.hashCode(), vsf).subList(0, 20);
            var ravv = new ListRandomAccessVectorValues(s.vectors, DIM);
            double inMemoryExact = inMemoryRecall(s, queries, vsf, q -> DefaultSearchScoreProvider.exact(q, vsf, ravv));
            assertTrue(s.what + ": the graph itself finds too little to compare with (" + inMemoryExact + ")",
                    inMemoryExact >= 0.8);
            double tolerance = s.nvq ? 0.1 : 0.01;
            assertRecall(s.what + " reranker vs in memory " + inMemoryExact,
                    recall(s.what, index, byOrdinal, queries, vsf, reranker(vsf)), inMemoryExact - tolerance);

            // CassandraDiskAnn: Cassandra's PQ header, then the codebook (fused) or the codes.
            pqReader.seek(0);
            assertEquals(s.what + ": PQ magic", 0x75EC4012, pqReader.readInt());
            pqReader.readInt();
            pqReader.readByte(); // unit vectors
            pqReader.readByte();
            FormatCompatibility.Scoring approximate;
            if (s.fusedPQ) {
                var pq = ProductQuantization.load(pqReader);
                assertEquals(s.what + ": codebook", ((FusedPQ) index.getFeatures().get(FeatureId.FUSED_PQ)).getPQ(), pq);
                approximate = fused(vsf);
            } else {
                var codes = PQVectors.load(pqReader, pqReader.getPosition());
                assertEquals(s.what + ": PQ codes", s.mapper.maxOrdinal() + 1, codes.count());
                approximate = FormatCompatibility.sidecar(codes, vsf);
            }
            double inMemoryPQ = inMemoryRecall(s, queries, vsf, q -> new DefaultSearchScoreProvider(
                    s.codes.precomputedScoreFunctionFor(q, vsf), ravv.rerankerFor(q, vsf)));
            assertRecall(s.what + " approximate vs in memory " + inMemoryPQ,
                    recall(s.what, index, byOrdinal, queries, vsf, approximate), inMemoryPQ - (s.nvq ? 0.1 : 0.03));
            assertThresholdAndFilter(s, index, byOrdinal, queries, vsf, approximate);
        }
    }

    /** Recall of searching the graph in memory, by graph ordinal, as {@link FormatCompatibility#recall} counts it. */
    private static double inMemoryRecall(Segment s, List<VectorFloat<?>> queries, VectorSimilarityFunction vsf,
                                         java.util.function.Function<VectorFloat<?>, io.github.jbellis.jvector.graph.similarity.SearchScoreProvider> scoring) {
        double total = 0;
        try (var searcher = new GraphSearcher(s.graph)) {
            for (var q : queries) {
                float[] scores = new float[s.vectors.size()];
                for (int i = 0; i < scores.length; i++) scores[i] = vsf.compare(q, s.vectors.get(i));
                java.util.Arrays.sort(scores);
                float kth = scores[scores.length - FormatCompatibility.TOP_K];
                int hits = 0;
                for (var ns : searcher.search(scoring.apply(q), FormatCompatibility.TOP_K, FormatCompatibility.RERANK_K,
                        Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL).getNodes()) {
                    if (vsf.compare(q, s.vectors.get(ns.node)) >= kth) hits++;
                }
                total += (double) hits / FormatCompatibility.TOP_K;
            }
        } catch (IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
        return total / queries.size();
    }

    /**
     * A threshold search returns only nodes at least that similar, and a filtered search only accepted nodes, as
     * Cassandra searches with a rerank floor and its ordinals map's accepted rows.
     */
    private static void assertThresholdAndFilter(Segment s, OnDiskGraphIndex index, Map<Integer, VectorFloat<?>> vectors,
                                                 List<VectorFloat<?>> queries, VectorSimilarityFunction vsf,
                                                 FormatCompatibility.Scoring scoring) throws IOException {
        var query = queries.get(0);
        float threshold = vectors.values().stream().map(v -> vsf.compare(query, v)).sorted((a, b) -> Float.compare(b, a))
                .skip(24).findFirst().orElseThrow();
        try (var searcher = new GraphSearcher(index)) {
            var view = (OnDiskGraphIndex.View) searcher.getView();
            var result = searcher.search(scoring.scoreProvider(view, query), 10, 40, threshold, Float.NEGATIVE_INFINITY, Bits.ALL);
            for (var ns : result.getNodes()) {
                assertTrue(s.what + ": threshold result " + ns.node + " below the threshold",
                        vsf.compare(query, vectors.get(ns.node)) >= threshold - 1e-6f);
            }
            assertTrue(s.what + ": threshold search found nothing", result.getNodes().length > 0);

            Bits evens = node -> node % 4 == 0;
            var filtered = searcher.search(scoring.scoreProvider(view, query), 10, 40, Float.NEGATIVE_INFINITY,
                    Float.NEGATIVE_INFINITY, evens);
            assertTrue(s.what + ": filtered search found nothing", filtered.getNodes().length > 0);
            for (var ns : filtered.getNodes()) {
                assertTrue(s.what + ": filtered result " + ns.node + " not accepted", evens.get(ns.node));
                assertTrue(s.what + ": filtered result " + ns.node + " is not a node", vectors.containsKey(ns.node));
            }
        }
    }

    private static List<VectorFloat<?>> vectors(long seed, VectorSimilarityFunction vsf) {
        var rnd = new Random(seed);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < N; i++) {
            var v = TestUtil.randomVector(rnd, DIM);
            if (vsf == VectorSimilarityFunction.DOT_PRODUCT) VectorUtil.l2normalize(v);
            list.add(v);
        }
        return list;
    }
}
