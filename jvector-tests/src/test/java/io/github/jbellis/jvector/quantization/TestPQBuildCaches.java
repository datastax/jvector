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

package io.github.jbellis.jvector.quantization;

import com.carrotsearch.randomizedtesting.RandomizedTest;
import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** The centroid-pair tables a PQ build creates for diversity scoring are released when the build's cleanup runs. */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestPQBuildCaches extends RandomizedTest {
    @Test
    public void cleanupReleasesPairTables() throws Exception {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        Random random = new Random(1902);
        int dimension = 64, count = 600;
        List<VectorFloat<?>> vectors = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            var v = vts.createFloatVector(dimension);
            for (int j = 0; j < dimension; j++) v.set(j, (float) random.nextGaussian());
            vectors.add(v);
        }
        var ravv = new ListRandomAccessVectorValues(vectors, dimension);
        // 16-float subspaces, where providers that score pairs by table use one
        var pq = ProductQuantization.compute(ravv, dimension / 16, 256, false);
        PQVectors pqv = (PQVectors) pq.encodeAll(ravv, ForkJoinPool.commonPool());
        // the vectors' own bytes: the model keeps its scoring layouts by design
        long before = pqv.ramBytesUsed() - pq.ramBytesUsed();
        var vsf = VectorSimilarityFunction.EUCLIDEAN;
        try (var builder = new GraphIndexBuilder(BuildScoreProvider.pqBuildScoreProvider(vsf, pqv), dimension, 8, 30, 1.2f, 1.2f, false)) {
            for (int i = 0; i < count; i++) builder.addGraphNode(i, ravv.getVector(i));
            if (pq.scoresPairsByTable()) {
                assertTrue("the build made a pair table", pqv.pairTable(vsf) != null && pqv.ramBytesUsed() - pq.ramBytesUsed() > before);
            }
            builder.cleanup();
            assertEquals("cleanup released the build caches", before, pqv.ramBytesUsed() - pq.ramBytesUsed());
        }
    }
}
