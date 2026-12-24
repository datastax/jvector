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

package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.junit.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class TestDiversitySelector {
    /** Against the rule written out with JVector's own scores of the vectors. */
    @Test
    public void choosesWhatTheRuleSaysOnScores() {
        var vts = VectorizationProvider.getInstance().getVectorTypeSupport();
        var dot = VectorSimilarityFunction.DOT_PRODUCT;
        Random r = new Random(11);
        int full = 0;
        for (int trial = 0; trial < 300; trial++) {
            int n = 20 + r.nextInt(100), degree = 16;
            var v = new VectorFloat<?>[n + 1]; // the last is the node
            for (int i = 0; i <= n; i++) {
                float[] x = new float[24];
                for (int d = 0; d < 24; d++) x[d] = (d < 6 ? 1 : 0) + 0.5f * (float) r.nextGaussian();
                v[i] = vts.createFloatVector(x);
                VectorUtil.l2normalize(v[i]);
            }
            Integer[] order = new Integer[n];
            for (int i = 0; i < n; i++) order[i] = i;
            Arrays.sort(order, (a, b) -> Float.compare(dot.compare(v[n], v[b]), dot.compare(v[n], v[a])));
            List<Integer> expected = new ArrayList<>();
            for (float alpha : new float[] {1f, 1.2f}) {
                for (int c : order) {
                    if (expected.size() == degree || expected.contains(c)) continue;
                    if (expected.stream().allMatch(j -> dot.compare(v[c], v[j]) <= dot.compare(v[n], v[c]) * alpha)) expected.add(c);
                }
            }
            float[] d2 = new float[n];
            for (int i = 0; i < n; i++) d2[i] = VectorUtil.squareL2Distance(v[n], v[i]);
            var selector = new DiversitySelector(degree, n, 1.2f);
            int m = selector.select(d2, n, new DiversitySelector.Pool() {
                final int[] chosen = new int[degree];
                @Override public void choose(int candidate, int nth) { chosen[nth] = candidate; }
                @Override public float nearestChosen(int candidate, int count) {
                    float best = Float.MAX_VALUE;
                    for (int j = 0; j < count; j++) best = Math.min(best, VectorUtil.squareL2Distance(v[candidate], v[chosen[j]]));
                    return best;
                }
            });
            var actual = new ArrayList<Integer>();
            for (int e = 0; e < m; e++) actual.add(selector.edges[e]);
            assertEquals(expected, actual);
            if (m == degree) full++;
        }
        assertTrue(full > 50);
    }

    @Test
    public void smallestFirstPartitions() {
        Random r = new Random(5);
        for (int trial = 0; trial < 2000; trial++) {
            int n = 1 + r.nextInt(300), k = 1 + r.nextInt(n), range = trial % 2 == 0 ? 5 : 1_000_000; // many equal keys, or few
            long[] a = r.longs(n, 0, range).toArray(), sorted = a.clone();
            Arrays.sort(sorted);
            DiversitySelector.smallestFirst(a, n, k);
            assertEquals(sorted[k - 1], a[k - 1]);
            Arrays.sort(a, 0, k);
            for (int i = 0; i < k; i++) assertEquals(sorted[i], a[i]);
            Arrays.sort(a);
            for (int i = 0; i < n; i++) assertEquals(sorted[i], a[i]);
        }
    }
}
