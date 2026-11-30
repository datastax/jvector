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
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.management.GraphIndexBuilderConfig;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ForkJoinPool;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertThrows;

/** The PQ pair-scoring mode chooses table or codebook scoring for new models; both give the same diversity scores. */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestPQPairScoring extends RandomizedTest {
    @Test
    public void modesChooseTheScorerAndAgree() {
        var config = GraphIndexBuilderConfig.getInstance();
        String original = config.getPqPairScoring();
        try {
            assertThrows(IllegalArgumentException.class, () -> config.setPqPairScoring("sometimes"));
            config.setPqPairScoring("DIRECT");
            assertEquals("direct", config.getPqPairScoring());

            var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
            Random random = new Random(1903);
            int dimension = 64, count = 400;
            List<VectorFloat<?>> vectors = new ArrayList<>();
            for (int i = 0; i < count; i++) {
                var v = vts.createFloatVector(dimension);
                for (int j = 0; j < dimension; j++) v.set(j, (float) random.nextGaussian());
                vectors.add(v);
            }
            var ravv = new ListRandomAccessVectorValues(vectors, dimension);
            // narrow (4-float) and wide (16-float) subspaces, on either side of the auto threshold
            for (int subspaces : new int[]{16, 4}) {
                int width = dimension / subspaces;
                for (String mode : new String[]{"auto", "table", "direct"}) {
                    config.setPqPairScoring(mode);
                    var pq = ProductQuantization.compute(ravv, subspaces, 256, false);
                    boolean expected = mode.equals("table") || (mode.equals("auto") && VectorUtil.pqCodePairUsesTable(width));
                    assertEquals(mode + " width=" + width, expected, pq.scoresPairsByTable());
                    PQVectors pqv = (PQVectors) pq.encodeAll(ravv, ForkJoinPool.commonPool());
                    var vsf = VectorSimilarityFunction.EUCLIDEAN;
                    var diversity = pqv.diversityFunctionFor(7, vsf);
                    if (!expected) assertNull("no table in " + mode, pqv.pairTable(vsf));
                    // either scorer matches the similarity of the two decoded vectors
                    var a = vts.createFloatVector(dimension);
                    var b = vts.createFloatVector(dimension);
                    pq.decode(pqv.get(7), a);
                    for (int n = 0; n < 50; n++) {
                        int node = n * 7 + 3;
                        pq.decode(pqv.get(node), b);
                        assertEquals(mode + " width=" + width + " node=" + node, vsf.compare(a, b), diversity.similarityTo(node), 1e-5f);
                    }
                }
            }
        } finally {
            config.setPqPairScoring(original);
        }
    }
}
