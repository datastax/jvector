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
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.GraphSearcher;
import io.github.jbellis.jvector.graph.GraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessByteVectorValues;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;
import static org.junit.Assert.assertTrue;

/**
 * The similarity is a property of an index: a graph knows the one it was built with, a version 7 index records it in
 * its header, and an index written before version 7 takes it when it is opened. Every score of an index uses it.
 */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestIndexSimilarity extends RandomizedTest {
    private static final int DIM = 16, SIZE = 200;

    private Path directory;

    @Before
    public void setUp() throws IOException {
        directory = Files.createTempDirectory(getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(directory);
    }

    @Test
    public void aGraphKnowsTheSimilarityItWasBuiltWith() {
        var vectors = vectors(1);
        for (var vsf : VectorSimilarityFunction.values()) {
            assertEquals(vsf, build(vectors, vsf).similarityFunction());
        }
        var bytes = byteVectors();
        try (var builder = GraphIndexBuilder.builder(bytes, ByteVectorSimilarityFunction.DOT_PRODUCT, 8).withBeamWidth(30).withNeighborOverflow(1.2f).withAlpha(1.2f).build()) {
            var graph = builder.build(bytes);
            assertNull(graph.similarityFunction());
            assertEquals(ByteVectorSimilarityFunction.DOT_PRODUCT, graph.byteSimilarityFunction());
        } catch (IOException e) {
            throw new AssertionError(e);
        }
    }

    @Test
    public void aVersion7IndexRecordsItsSimilarityAndScoresByIt() throws Exception {
        var vectors = vectors(2);
        for (var vsf : VectorSimilarityFunction.values()) {
            var graph = build(vectors, vsf);
            Path path = write(graph, vectors, OnDiskGraphIndex.CURRENT_VERSION, null);
            try (var readers = new SimpleMappedReader.Supplier(path); var index = OnDiskGraphIndex.load(readers);
                 var view = index.getView()) {
                assertEquals(vsf, index.similarityFunction());
                assertEquals(vsf, view.similarityFunction());
                // The similarity is a property of the index, not one of its features.
                assertFalse(index.getFeatureSet().contains(FeatureId.SIMILARITY));
                var query = vectors.getVector(0);
                assertEquals(vsf.compare(query, vectors.getVector(1)), view.rerankerFor(query).similarityTo(1), 1e-6f);
                // Another similarity is scored by, with a warning, not refused (#770): some mismatches are deliberate.
                var other = other(vsf);
                assertEquals(other.compare(query, vectors.getVector(1)), view.rerankerFor(query, other).similarityTo(1), 1e-6f);
                for (var ns : GraphSearcher.search(query, 5, vectors, other, index, Bits.ALL).getNodes()) {
                    assertEquals(other.compare(query, vectors.getVector(ns.node)), ns.score, 1e-6f);
                }
                assertEquals(5, GraphSearcher.search(query, 5, vectors, index, Bits.ALL).getNodes().length);
            }
            // The one given at open must be the one the index records.
            try (var readers = new SimpleMappedReader.Supplier(path)) {
                assertEquals(vsf, OnDiskGraphIndex.load(readers, vsf).similarityFunction());
                assertThrows(IllegalArgumentException.class, () -> OnDiskGraphIndex.load(readers, other(vsf)));
            }
        }
    }

    @Test
    public void anIndexBeforeVersion7TakesItsSimilarityWhenOpened() throws Exception {
        var vectors = vectors(3);
        var graph = build(vectors, VectorSimilarityFunction.COSINE);
        for (int version = 2; version < 7; version++) {
            Path path = write(graph, vectors, version, null);
            try (var readers = new SimpleMappedReader.Supplier(path)) {
                try (var index = OnDiskGraphIndex.load(readers); var view = index.getView()) {
                    assertNull("version " + version, index.similarityFunction());
                    var query = vectors.getVector(0);
                    assertThrows(IllegalStateException.class, () -> view.rerankerFor(query));
                    // An index that does not know its similarity is scored by the one each call gives.
                    view.rerankerFor(query, VectorSimilarityFunction.EUCLIDEAN);
                }
                try (var index = OnDiskGraphIndex.load(readers, VectorSimilarityFunction.COSINE);
                     var view = index.getView()) {
                    assertEquals(VectorSimilarityFunction.COSINE, index.similarityFunction());
                    // Another similarity is scored by, with a warning (#770).
                    var query = vectors.getVector(0);
                    assertEquals(VectorSimilarityFunction.EUCLIDEAN.compare(query, vectors.getVector(1)),
                            view.rerankerFor(query, VectorSimilarityFunction.EUCLIDEAN).similarityTo(1), 1e-6f);
                }
            }
        }
    }

    @Test
    public void aGraphThatDoesNotKnowItsSimilarityMustBeGivenOneToWriteVersion7() throws Exception {
        var vectors = vectors(4);
        var graph = new TestUtil.RandomlyConnectedGraphIndex(SIZE, 8, new Random(4)).withSimilarity(null);
        assertThrows(IllegalArgumentException.class, () -> write(graph, vectors, 7, null));
        Path path = write(graph, vectors, 7, VectorSimilarityFunction.DOT_PRODUCT);
        try (var readers = new SimpleMappedReader.Supplier(path); var index = OnDiskGraphIndex.load(readers)) {
            assertEquals(VectorSimilarityFunction.DOT_PRODUCT, index.similarityFunction());
        }
        // A graph that knows its similarity records it; a different one is rejected.
        var built = build(vectors, VectorSimilarityFunction.EUCLIDEAN);
        assertThrows(IllegalArgumentException.class,
                () -> write(built, vectors, 7, VectorSimilarityFunction.DOT_PRODUCT));
        // Version 6 records none and needs none.
        write(graph, vectors, 6, null);
    }

    @Test
    public void anInt8IndexRecordsItsInt8Similarity() throws Exception {
        var bytes = byteVectors();
        try (var builder = GraphIndexBuilder.builder(bytes, ByteVectorSimilarityFunction.COSINE, 8).withBeamWidth(30).withNeighborOverflow(1.2f).withAlpha(1.2f).build()) {
            var graph = builder.build(bytes);
            Path path = directory.resolve("int8");
            try (var writer = new OnDiskGraphIndexWriter.Builder(graph, path).with(new InlineByteVectors(DIM)).build()) {
                writer.write(Feature.singleStateFactory(FeatureId.INLINE_BYTE_VECTORS,
                        n -> new InlineByteVectors.State(bytes.getVector(n))));
            }
            try (var readers = new SimpleMappedReader.Supplier(path); var index = OnDiskGraphIndex.load(readers);
                 var view = index.getView()) {
                assertNull(index.similarityFunction());
                assertEquals(ByteVectorSimilarityFunction.COSINE, index.byteSimilarityFunction());
                var query = bytes.getVector(0);
                assertEquals(ByteVectorSimilarityFunction.COSINE.compare(query, bytes.getVector(1)),
                        view.byteVectorRerankerFor(query).similarityTo(1), 1e-6f);
                // Another similarity is scored by, with a warning (#770).
                assertEquals(ByteVectorSimilarityFunction.EUCLIDEAN.compare(
                                ByteVectorSimilarityFunction.EUCLIDEAN.similarityInput(query), bytes.getVector(1)),
                        view.byteVectorRerankerFor(query, ByteVectorSimilarityFunction.EUCLIDEAN).similarityTo(1), 1e-6f);
            }
            // A float similarity cannot be recorded for int8 vectors.
            var fixture = new TestUtil.RandomlyConnectedGraphIndex(SIZE, 8, new Random(5));
            assertThrows(IllegalArgumentException.class,
                    () -> new OnDiskGraphIndexWriter.Builder(fixture, directory.resolve("mixed"))
                            .with(new InlineByteVectors(DIM)).build());
        }
    }

    @Test
    public void aFusedASHModelMustBeTrainedForTheIndexSimilarity() throws Exception {
        var vectors = vectors(6);
        var ash = AsymmetricHashing.initialize(vectors, VectorSimilarityFunction.DOT_PRODUCT, AsymmetricHashing.RANDOM,
                AsymmetricHashing.HEADER_BITS + 2 * DIM, 1, 2);
        var graph = build(vectors, VectorSimilarityFunction.EUCLIDEAN);
        var builder = new OnDiskGraphIndexWriter.Builder(graph, directory.resolve("fused"))
                .with(new FusedASH(graph.maxDegree(), ash)).with(new InlineVectors(DIM));
        assertThrows(IllegalArgumentException.class, builder::build);
    }

    @Test
    public void compactionRecordsItsSimilarityAndWarnsAboutSourcesThatDiffer() throws Exception {
        var vectors = vectors(7);
        var graph = build(vectors, VectorSimilarityFunction.COSINE);
        var older = write(graph, vectors, 6, null);
        var newer = write(graph, vectors, 7, null);
        var live = new FixedBitSet(SIZE);
        live.set(0, SIZE);
        try (var olderReaders = new SimpleMappedReader.Supplier(older);
             var newerReaders = new SimpleMappedReader.Supplier(newer);
             var olderIndex = OnDiskGraphIndex.load(olderReaders);
             var newerIndex = OnDiskGraphIndex.load(newerReaders)) {
            var sources = List.of(olderIndex, newerIndex);
            var out = directory.resolve("compacted");
            new OnDiskGraphIndexCompactor(sources, List.of(live, live), VectorSimilarityFunction.COSINE,
                    ForkJoinPool.commonPool()).compact(out);
            try (var readers = new SimpleMappedReader.Supplier(out); var merged = OnDiskGraphIndex.load(readers)) {
                assertEquals(VectorSimilarityFunction.COSINE, merged.similarityFunction());
                assertEquals(2 * SIZE, merged.size(0));
            }
            // A source that records another similarity is compacted by the compactor's, with a warning (#770).
            var euclidean = directory.resolve("compacted-euclidean");
            new OnDiskGraphIndexCompactor(sources, List.of(live, live), VectorSimilarityFunction.EUCLIDEAN,
                    ForkJoinPool.commonPool()).compact(euclidean);
            try (var readers = new SimpleMappedReader.Supplier(euclidean); var merged = OnDiskGraphIndex.load(readers)) {
                assertEquals(VectorSimilarityFunction.EUCLIDEAN, merged.similarityFunction());
            }
            // Without a function, sources must agree on the one they record; the older one records none.
            assertThrows(IllegalArgumentException.class, () -> new OnDiskGraphIndexCompactor(sources,
                    List.of(live, live), ForkJoinPool.commonPool()));
        }
    }

    @Test
    public void aCustomScoreProviderThatDoesNotSayLeavesTheSimilarityUnknown() {
        var vectors = vectors(8);
        var exact = BuildScoreProvider.randomAccessScoreProvider(vectors, VectorSimilarityFunction.COSINE);
        assertEquals(VectorSimilarityFunction.COSINE, exact.similarityFunction());
        var silent = new BuildScoreProvider() {
            @Override public boolean isExact() { return exact.isExact(); }
            @Override public VectorFloat<?> approximateCentroid() { return exact.approximateCentroid(); }
            @Override public io.github.jbellis.jvector.graph.similarity.SearchScoreProvider searchProviderFor(VectorFloat<?> v) { return exact.searchProviderFor(v); }
            @Override public io.github.jbellis.jvector.graph.similarity.SearchScoreProvider searchProviderFor(int node) { return exact.searchProviderFor(node); }
            @Override public io.github.jbellis.jvector.graph.similarity.SearchScoreProvider diversityProviderFor(int node) { return exact.diversityProviderFor(node); }
        };
        try (var builder = new GraphIndexBuilder(silent, DIM, 8, 30, 1.2f, 1.2f, false)) {
            assertNull(builder.build(vectors).similarityFunction());
        } catch (IOException e) {
            throw new AssertionError(e);
        }
    }

    private static GraphIndex build(RandomAccessVectorValues vectors, VectorSimilarityFunction vsf) {
        var builder = new GraphIndexBuilder(vectors, vsf, 8, 30, 1.2f, 1.2f, false);
        return TestUtil.buildSequentially(builder, vectors);
    }

    private Path write(GraphIndex graph, RandomAccessVectorValues vectors, int version,
                       VectorSimilarityFunction given) throws IOException {
        Path path = Files.createTempFile(directory, "index-v" + version, ".graph");
        var builder = new OnDiskGraphIndexWriter.Builder(graph, path).withVersion(version).with(new InlineVectors(DIM));
        if (given != null) builder.withSimilarity(given);
        try (var writer = builder.build()) {
            writer.write(Feature.singleStateFactory(FeatureId.INLINE_VECTORS,
                    n -> new InlineVectors.State(vectors.getVector(n))));
        }
        return path;
    }

    private static VectorSimilarityFunction other(VectorSimilarityFunction vsf) {
        return vsf == VectorSimilarityFunction.EUCLIDEAN ? VectorSimilarityFunction.DOT_PRODUCT
                : VectorSimilarityFunction.EUCLIDEAN;
    }

    private static RandomAccessVectorValues vectors(int seed) {
        var random = new Random(seed);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < SIZE; i++) list.add(TestUtil.randomVector(random, DIM));
        return new ListRandomAccessVectorValues(list, DIM);
    }

    private static ListRandomAccessByteVectorValues byteVectors() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(11);
        var list = new ArrayList<ByteSequence<?>>();
        for (int i = 0; i < SIZE; i++) {
            var v = vts.createByteSequence(DIM);
            for (int d = 0; d < DIM; d++) v.set(d, (byte) (random.nextInt(255) - 127));
            list.add(v);
        }
        return new ListRandomAccessByteVectorValues(list, DIM);
    }
}
