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

import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.quantization.AsymmetricHashing;
import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.BeforeClass;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.nio.file.Files;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.function.IntFunction;
import java.util.stream.IntStream;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** {@link DiskFootprint} against the sizes of files the writer produces. */
public class DiskFootprintTest {
    private static final int SIZE = 3000, DIMENSION = 64;
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;

    private static RandomAccessVectorValues vectors;

    @Rule
    public TemporaryFolder folder = new TemporaryFolder();

    @BeforeClass
    public static void createVectors() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(7);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < SIZE; i++) {
            var v = vts.createFloatVector(DIMENSION);
            for (int d = 0; d < DIMENSION; d++) v.set(d, (float) random.nextGaussian());
            list.add(v);
        }
        vectors = new ListRandomAccessVectorValues(list, DIMENSION);
    }

    @Test
    public void inlineVectorsWithHierarchy() throws Exception {
        var graph = build(List.of(8), true);
        var inline = new InlineVectors(DIMENSION);
        assertExact(graph, Map.of(FeatureId.INLINE_VECTORS, inline),
                Map.of(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n))), 0);
    }

    @Test
    public void flatGraphWithPageAlignment() throws Exception {
        var graph = build(List.of(16), false);
        var inline = new InlineVectors(DIMENSION);
        assertExact(graph, Map.of(FeatureId.INLINE_VECTORS, inline),
                Map.of(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n))), 4096);
    }

    @Test
    public void nvqWithFusedPQAndWiderUpperLayers() throws Exception {
        var graph = build(List.of(8, 16), true);
        var nvq = NVQuantization.compute(vectors, 2);
        var pq = ProductQuantization.compute(vectors, 16, 256, false);
        var codes = pq.encodeAll(vectors, PhysicalCoreExecutor.pool());
        try (var view = graph.getView()) {
            assertExact(graph, Map.of(FeatureId.NVQ_VECTORS, new NVQ(nvq), FeatureId.FUSED_PQ, new FusedPQ(graph.maxDegree(), pq)),
                    Map.of(FeatureId.NVQ_VECTORS, n -> new NVQ.State(nvq.encode(vectors.getVector(n))),
                            FeatureId.FUSED_PQ, n -> new FusedPQ.State(view, codes, n)), 0);
        }
    }

    @Test
    public void nvqWithFusedASHPageAligned() throws Exception {
        var graph = build(List.of(8), true);
        var nvq = NVQuantization.compute(vectors, 2);
        var ash = AsymmetricHashing.initialize(vectors, SIMILARITY, AsymmetricHashing.ITQ,
                AsymmetricHashing.HEADER_BITS + 2 * 32, 1, 2);
        var codes = ash.encodeAll(vectors, PhysicalCoreExecutor.pool());
        try (var view = graph.getView()) {
            assertExact(graph, Map.of(FeatureId.NVQ_VECTORS, new NVQ(nvq), FeatureId.FUSED_ASH, new FusedASH(graph.maxDegree(), ash)),
                    Map.of(FeatureId.NVQ_VECTORS, n -> new NVQ.State(nvq.encode(vectors.getVector(n))),
                            FeatureId.FUSED_ASH, n -> new FusedASH.State(view, codes, n)), 4096);
        }
    }

    /** Expected layer sizes are close to a built graph's; the base layer is exact. */
    @Test
    public void expectedLayersMatchBuiltGraph() throws Exception {
        var graph = build(List.of(8), true);
        var expected = DiskFootprint.expectedLayers(SIZE, List.of(8), true);
        assertEquals(graph.size(0), expected.get(0).size);
        long actualUpper = IntStream.rangeClosed(1, graph.getMaxLevel()).mapToLong(graph::size).sum();
        long expectedUpper = expected.stream().skip(1).mapToLong(l -> l.size).sum();
        // levels are random; at 3,000 nodes and degree 8 about 430 nodes sit above the base layer
        assertTrue(actualUpper + " vs " + expectedUpper, Math.abs(actualUpper - expectedUpper) < 0.25 * expectedUpper);
        assertTrue(DiskFootprint.expectedLayers(SIZE, List.of(8), false).size() == 1);
    }

    private static ImmutableGraphIndex build(List<Integer> degrees, boolean hierarchy) throws Exception {
        var scores = BuildScoreProvider.randomAccessScoreProvider(vectors, SIMILARITY);
        var builder = new GraphIndexBuilder(scores, DIMENSION, degrees, 50, 1.2f, 1.2f, hierarchy, true);
        builder.build(vectors);
        return builder.getGraph();
    }

    private void assertExact(ImmutableGraphIndex graph, Map<FeatureId, Feature> features,
                             Map<FeatureId, IntFunction<Feature.State>> suppliers, int pageBytes) throws Exception {
        var path = folder.newFile().toPath();
        var builder = new OnDiskGraphIndexWriter.Builder(graph, path);
        features.values().forEach(builder::with);
        if (pageBytes > 0) builder.withPageAlignment(pageBytes);
        try (var writer = builder.build()) {
            writer.write(suppliers);
        }
        var estimate = DiskFootprint.of(OnDiskGraphIndex.CURRENT_VERSION, new EnumMap<>(features),
                CommonHeader.LayerInfo.fromGraph(graph, null), pageBytes);
        assertEquals(estimate.recordLayout, Files.size(path), estimate.totalBytes());
    }
}
