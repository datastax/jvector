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

package io.github.jbellis.jvector.example;

import io.github.jbellis.jvector.disk.ReaderSupplierFactory;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.CommonHeader;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.util.PhysicalCoreExecutor;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.BeforeClass;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import java.lang.management.ManagementFactory;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.Assert.assertTrue;

/**
 * {@link RamFootprint} against heap measured around real objects: the retained heap after a full GC, before
 * the object is created and while it is still reachable. Each measurement follows a warm-up, so classes and
 * metadata loaded on first use are not counted.
 */
public class RamFootprintTest {
    private static final int SIZE = 40_000, DIMENSION = 16, DEGREE = 16;
    private static final float OVERFLOW = 1.2f;
    /** Measured heap is noisy at these sizes; the estimate must land within this fraction of it. */
    private static final double TOLERANCE = 0.15;

    private static RandomAccessVectorValues vectors;

    @Rule
    public TemporaryFolder folder = new TemporaryFolder();

    @BeforeClass
    public static void createVectors() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(3);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < SIZE; i++) {
            var v = vts.createFloatVector(DIMENSION);
            for (int d = 0; d < DIMENSION; d++) v.set(d, (float) random.nextGaussian());
            list.add(v);
        }
        vectors = new ListRandomAccessVectorValues(list, DIMENSION);
    }

    @Test
    public void onHeapGraphMatchesMeasuredHeap() throws Exception {
        var scores = BuildScoreProvider.randomAccessScoreProvider(vectors, VectorSimilarityFunction.EUCLIDEAN);
        // The first build loads classes and metadata that stay on the heap. It stays reachable while the second
        // is measured, so the measurement holds only the second graph.
        var first = new GraphIndexBuilder(scores, DIMENSION, List.of(DEGREE), 40, OVERFLOW, 1.2f, true, false);
        first.build(vectors);
        long before = retainedHeap();
        var builder = new GraphIndexBuilder(scores, DIMENSION, List.of(DEGREE), 40, OVERFLOW, 1.2f, true, false);
        var graph = builder.build(vectors);
        long measured = retainedHeap() - before;
        first.close();

        long estimated = RamFootprint.onHeapGraphBytes(CommonHeader.LayerInfo.fromGraph(graph, null), OVERFLOW);
        report("on-heap graph", estimated, measured);
        assertWithin(estimated, measured);
        builder.close();
    }

    @Test
    public void onDiskIndexMatchesMeasuredHeap() throws Exception {
        var scores = BuildScoreProvider.randomAccessScoreProvider(vectors, VectorSimilarityFunction.EUCLIDEAN);
        var builder = new GraphIndexBuilder(scores, DIMENSION, List.of(DEGREE), 40, OVERFLOW, 1.2f, true, false);
        var graph = builder.build(vectors);
        var pq = ProductQuantization.compute(vectors, 8, 256, false);
        var codes = pq.encodeAll(vectors, PhysicalCoreExecutor.pool());
        var features = new EnumMap<FeatureId, Feature>(FeatureId.class);
        features.put(FeatureId.INLINE_VECTORS, new InlineVectors(DIMENSION));
        features.put(FeatureId.FUSED_PQ, new FusedPQ(graph.maxDegree(), pq));
        var path = folder.newFile().toPath();
        try (var view = graph.getView();
             var writer = new OnDiskGraphIndexWriter.Builder(graph, path)
                     .with(features.get(FeatureId.INLINE_VECTORS)).with(features.get(FeatureId.FUSED_PQ)).build()) {
            writer.write(Map.of(FeatureId.INLINE_VECTORS, n -> new InlineVectors.State(vectors.getVector(n)),
                    FeatureId.FUSED_PQ, n -> new FusedPQ.State(view, codes, n)));
        }
        var layers = CommonHeader.LayerInfo.fromGraph(graph, null);
        builder.close();

        long estimated = RamFootprint.onDiskIndexBytes(features, layers, pq.compressedVectorSize());
        try (var readers = ReaderSupplierFactory.open(path)) {
            // The first load initializes classes whose static state stays on the heap (about 70 KB), so it is not
            // measured.
            OnDiskGraphIndex.load(readers).close();
            long before = retainedHeap();
            var index = OnDiskGraphIndex.load(readers);
            long measured = retainedHeap() - before;
            report("on-disk index", estimated, measured);
            assertWithin(estimated, measured);
            index.close();
        }
    }

    private static void report(String what, long estimated, long measured) {
        System.out.printf("%s: estimated %,d, measured %,d (%+.1f%%)%n",
                what, estimated, measured, 100.0 * (estimated - measured) / measured);
    }

    private static void assertWithin(long estimated, long measured) {
        assertTrue(estimated + " vs measured " + measured, Math.abs(estimated - measured) <= TOLERANCE * measured);
    }

    /** Heap still reachable after repeated full collections. */
    private static long retainedHeap() throws InterruptedException {
        var memory = ManagementFactory.getMemoryMXBean();
        long previous = Long.MAX_VALUE;
        for (int i = 0; i < 10; i++) {
            System.gc();
            Thread.sleep(50);
            long used = memory.getHeapMemoryUsage().getUsed();
            if (used >= previous) return used;
            previous = used;
        }
        return previous;
    }
}
