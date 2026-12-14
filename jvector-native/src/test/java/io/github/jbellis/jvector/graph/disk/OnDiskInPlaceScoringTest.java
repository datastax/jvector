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

import io.github.jbellis.jvector.disk.MemorySegmentReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedVectors;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * A memory-mapped on-disk graph's view scores its full-resolution vectors where they sit in the file (as an
 * {@link io.github.jbellis.jvector.graph.InPlaceVectorValues}), and gets the scores of the same vectors on the heap:
 * inline vectors with unaligned and page-aligned records (several records per page, and records larger than a page),
 * and separated vectors; through bulk scoring and through the inline reranker, one node and a batch at a time.
 */
class OnDiskInPlaceScoringTest {
    private static final VectorTypeSupport VTS = VectorizationProvider.getInstance().getVectorTypeSupport();
    private static final int N = 300;
    private static final int[] DIMENSIONS = {3, 37, 130, 768, 1100};
    private static final VectorSimilarityFunction BUILD_SIMILARITY = VectorSimilarityFunction.EUCLIDEAN;

    @TempDir
    Path directory;

    @Test
    void inlineUnaligned() throws Exception {
        for (int dim : DIMENSIONS) check(dim, Layout.INLINE, null);
    }

    @Test
    void inlinePageAligned() throws Exception {
        for (int dim : DIMENSIONS) check(dim, Layout.INLINE, 4096);
    }

    @Test
    void separated() throws Exception {
        for (int dim : DIMENSIONS) check(dim, Layout.SEPARATED, null);
    }

    private enum Layout { INLINE, SEPARATED }

    private void check(int dim, Layout layout, Integer pageBytes) throws Exception {
        assumeTrue(VectorUtil.supportsInPlaceScoring(), "the vector provider does not score in place");
        var random = new Random(dim * 31L + layout.ordinal());
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < N; i++) vectors.add(randomVector(random, dim));
        var ravv = new ListRandomAccessVectorValues(vectors, dim);
        Path path = directory.resolve(layout + "-" + dim + "-" + pageBytes);
        try (var builder = new GraphIndexBuilder(ravv, BUILD_SIMILARITY, 8, 30, 1.2f, 1.2f, false)) {
            var graph = builder.build(ravv);
            var writerBuilder = new OnDiskGraphIndexWriter.Builder(graph, path);
            if (pageBytes != null) writerBuilder.withPageAlignment(pageBytes);
            FeatureId id = layout == Layout.INLINE ? FeatureId.INLINE_VECTORS : FeatureId.SEPARATED_VECTORS;
            writerBuilder.with(layout == Layout.INLINE ? new InlineVectors(dim) : new SeparatedVectors(dim, 0L));
            try (var writer = writerBuilder.build()) {
                writer.write(Feature.singleStateFactory(id, node -> new InlineVectors.State(ravv.getVector(node))));
            }
        }

        String where = layout + ", dimension " + dim + ", pageBytes " + pageBytes;
        try (var readers = new MemorySegmentReader.Supplier(path);
             var index = OnDiskGraphIndex.load(readers);
             var view = (OnDiskGraphIndex.View) index.getView()) {
            for (int node : new int[]{0, N / 2, N - 1}) {
                assertTrue(view.storedAddress(node) > 0, where + ": node " + node + " is not scored in place");
            }

            int[] nodes = new int[40];
            float[] got = new float[nodes.length];
            for (var vsf : VectorSimilarityFunction.values()) {
                for (int trial = 0; trial < 20; trial++) {
                    var q = randomVector(random, dim);
                    int count = random.nextInt(nodes.length + 1);
                    for (int i = 0; i < count; i++) nodes[i] = random.nextInt(N);
                    if (trial == 0) { count = 2; nodes[0] = 0; nodes[1] = N - 1; }   // the first and last records
                    Arrays.fill(got, Float.NaN);
                    view.similarityTo(q, vsf, nodes, count, got);
                    for (int i = 0; i < count; i++) {
                        assertClose(vsf.compare(q, vectors.get(nodes[i])), got[i], where + ", bulk " + vsf + ", node " + nodes[i]);
                    }
                }
            }

            if (layout == Layout.INLINE) {
                // the reranker scores by the index's similarity
                for (int trial = 0; trial < 20; trial++) {
                    var q = randomVector(random, dim);
                    var reranker = view.rerankerFor(q, BUILD_SIMILARITY);
                    assertTrue(reranker.supportsBatchScoring(), where + ": the inline reranker does not score in batches");
                    int count = random.nextInt(nodes.length + 1);
                    for (int i = 0; i < count; i++) nodes[i] = random.nextInt(N);
                    Arrays.fill(got, Float.NaN);
                    reranker.similarityTo(nodes, count, got);
                    for (int i = 0; i < count; i++) {
                        float want = BUILD_SIMILARITY.compare(q, vectors.get(nodes[i]));
                        assertClose(want, reranker.similarityTo(nodes[i]), where + ", reranker, node " + nodes[i]);
                        assertClose(want, got[i], where + ", reranker batch, node " + nodes[i]);
                    }
                }
            }
        }
    }

    private static void assertClose(float want, float got, String message) {
        assertEquals(want, got, 1e-5f * Math.max(1f, Math.abs(want)), message);
    }

    private static VectorFloat<?> randomVector(Random random, int length) {
        var v = VTS.createFloatVector(length);
        for (int i = 0; i < length; i++) v.set(i, (float) (random.nextGaussian() * Math.pow(10, random.nextInt(5) - 2)));
        return v;
    }
}
