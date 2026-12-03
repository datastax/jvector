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
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.Test;

import java.util.Arrays;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** The compactor's diversity selection over candidate vectors: duplicates, order and the degree bound. */
@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestDiversitySelection extends RandomizedTest {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();

    private static VectorFloat<?> unit(float... coords) {
        float norm = 0;
        for (float c : coords) norm += c * c;
        var v = vts.createFloatVector(coords.length);
        for (int i = 0; i < coords.length; i++) v.set(i, coords[i] / (float) Math.sqrt(norm));
        return v;
    }

    /**
     * A (source, node) gathered more than once is kept once, with its best score, before pruning: the join and the
     * reverse offers can both surface the same neighbour, and the old provider rejected the later copy only after the
     * first was selected, so a duplicate with a better score could be lost.
     */
    @Test
    public void duplicatesAreKeptOnceWithTheirBestScore() {
        VectorFloat<?>[] candVec = new VectorFloat<?>[4];
        var query = unit(1, 0, 0, 0);
        candVec[0] = unit(1, 0.3f, 0, 0);    // node A, first copy
        candVec[1] = unit(0, 0, 1, 0);       // node B, far from A
        candVec[2] = unit(1, 0.3f, 0, 0);    // node A again, offered with a better score
        candVec[3] = unit(0, 0, 0, 1);       // node C
        int[] candSrc = {0, 1, 0, 1}, candNode = {7, 9, 7, 11};
        float[] candScore = {0.80f, 0.60f, 0.95f, 0.50f};
        var selection = new DiversitySelection(VectorSimilarityFunction.DOT_PRODUCT, 1.2f, candVec);
        int[] out = new int[4];
        int k = selection.select(candSrc, candNode, candScore, null, query, 4, 8, out);
        assertEquals("three distinct candidates survive", 3, k);
        // the kept copy of node A is the better-scored one, and it leads since it has the best score
        assertEquals(2, out[0]);
        int copiesOfA = 0;
        for (int i = 0; i < k; i++) if (candNode[out[i]] == 7) copiesOfA++;
        assertEquals("node A kept once", 1, copiesOfA);
        // the rest follow in score order
        assertEquals(1, out[1]);
        assertEquals(3, out[2]);
    }

    /** A candidate nearer a kept candidate than the query is pruned; the degree bounds what is kept. */
    @Test
    public void prunesTheCloseAndStopsAtTheDegree() {
        int dim = 6, n = 7;
        var query = unit(1, 1, 1, 1, 1, 1);
        VectorFloat<?>[] candVec = new VectorFloat<?>[n];
        for (int i = 0; i < dim; i++) {        // six mutually orthogonal candidates: none prunes another
            float[] c = new float[dim];
            c[i] = 1;
            candVec[i] = unit(c);
        }
        candVec[6] = unit(1, 0.05f, 0, 0, 0, 0);  // nearly candidate 0's direction: one of the two must go
        int[] candSrc = new int[n], candNode = new int[n];
        for (int i = 0; i < n; i++) candNode[i] = 100 + i;
        float[] candScore = new float[n];
        for (int i = 0; i < n; i++) candScore[i] = VectorSimilarityFunction.DOT_PRODUCT.compare(query, candVec[i]);
        var selection = new DiversitySelection(VectorSimilarityFunction.DOT_PRODUCT, 1.0f, candVec);
        int[] out = new int[n];
        int k = selection.select(candSrc, candNode, candScore, null, query, n, 8, out);
        assertEquals("the near-duplicate direction is pruned, the orthogonal ones all kept", 6, k);
        int fromThePair = 0;
        for (int i = 0; i < k; i++) if (out[i] == 0 || out[i] == 6) fromThePair++;
        assertEquals("exactly one of the two near-identical candidates survives", 1, fromThePair);
        k = selection.select(candSrc, candNode, candScore, null, query, n, 3, out);
        assertEquals("the degree bounds the selection", 3, k);
        int[] sorted = Arrays.copyOf(out, 3);
        Arrays.sort(sorted);
        assertTrue("distinct candidates", sorted[0] != sorted[1] && sorted[1] != sorted[2]);
    }
}
