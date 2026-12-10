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

import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.quantization.ProductQuantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.Assert.assertTrue;

public class ScratchProbeTest {
    private static final VectorSimilarityFunction SIMILARITY = VectorSimilarityFunction.DOT_PRODUCT;

    /** A PQ search thread holds its query's lookup table: one float per subspace and cluster. */
    @Test
    public void pqSearchScratchIncludesTheLookupTable() {
        var sample = sample(128, 1024);
        var pq = ProductQuantization.compute(sample, 32, 256, false);
        var probe = new ScratchProbe();
        long perThread = probe.searchBytesPerThread(build(16, 100), search(10), pq, pq.encodeAll(sample), sample, SIMILARITY);
        assertTrue(perThread + " bytes", perThread >= 32L * 256 * Float.BYTES);
    }

    /**
     * A PQ build thread holds its insertion's lookup table and a decoded vector, not the megabytes of boxes
     * interpreted Vector API code allocates before the scorer is compiled.
     */
    @Test
    public void pqBuildScratchIsWhatThreadsRetain() {
        var sample = sample(128, 1024);
        var pq = ProductQuantization.compute(sample, 32, 256, false);
        long perThread = new ScratchProbe().buildBytesPerThread(build(16, 100), pq.encodeAll(sample), sample, SIMILARITY);
        long table = 32L * 256 * Float.BYTES;
        assertTrue(perThread + " bytes", perThread >= table && perThread < 4 * table);
    }

    /** Wider searches keep larger queues and visited sets. */
    @Test
    public void searcherScratchGrowsWithSearchWidth() {
        var sample = sample(16, 1024);
        var probe = new ScratchProbe();
        long narrow = probe.searchBytesPerThread(build(16, 100), search(10), null, null, sample, SIMILARITY);
        long wide = probe.searchBytesPerThread(build(16, 100), search(500), null, null, sample, SIMILARITY);
        assertTrue(narrow + " vs " + wide, narrow > 0 && wide > narrow);
    }

    private static BuildConfig build(int degree, int efConstruction) {
        return BuildConfig.builder().M(degree).efConstruction(efConstruction).neighborOverflow(1.2f)
                .addHierarchy(true).refineFinalGraph(false).build();
    }

    private static SearchConfig search(int topK) {
        return SearchConfig.builder().topKGrid(Map.of(topK, List.of(1.0))).usePruningGrid(List.of(false))
                .searchCompressors(List.of(__ -> CompressorParameters.NONE)).build();
    }

    private static ListRandomAccessVectorValues sample(int dimension, int size) {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var random = new Random(9);
        var list = new ArrayList<VectorFloat<?>>();
        for (int i = 0; i < size; i++) {
            var v = vts.createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) v.set(d, (float) random.nextGaussian());
            list.add(v);
        }
        return new ListRandomAccessVectorValues(list, dimension);
    }
}
