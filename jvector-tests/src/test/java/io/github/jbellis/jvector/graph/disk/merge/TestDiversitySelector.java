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

package io.github.jbellis.jvector.graph.disk.merge;

import org.junit.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

public class TestDiversitySelector {
    /** Against the rule written out on the vectors: drop a candidate that a chosen edge is alpha times closer to than the node is. */
    @Test
    public void choosesWhatTheRuleSays() {
        Random r = new Random(11);
        for (float alpha : new float[] {0.9f, 1f, 1.1f, 1.2f, 1.5f, 2f}) {
            int full = 0, dropped = 0;
            for (int trial = 0; trial < 100; trial++) {
                int n = 20 + r.nextInt(100), degree = 16;
                double[][] v = new double[n + 1][24]; // the last is the node
                for (double[] x : v) for (int d = 0; d < 24; d++) x[d] = (d < 6 ? 1 : 0) + 0.5 * r.nextGaussian();
                Integer[] order = new Integer[n];
                for (int i = 0; i < n; i++) order[i] = i;
                Arrays.sort(order, (a, b) -> Double.compare(distance(v[n], v[a]), distance(v[n], v[b])));
                List<Integer> expected = new ArrayList<>();
                List<Double> rounds = new ArrayList<>(List.of(1.0));
                for (double a = 1.2; a < alpha - 1e-3; a += 0.2) rounds.add(a);
                if (alpha > 1) rounds.add((double) alpha);
                for (double a : rounds) {
                    for (int c : order) {
                        if (expected.size() == degree || expected.contains(c)) continue;
                        if (expected.stream().noneMatch(j -> a * distance(v[c], v[j]) < distance(v[n], v[c]))) expected.add(c);
                    }
                }
                float[] d2 = new float[n];
                for (int i = 0; i < n; i++) d2[i] = squared(v[n], v[i]);
                var selector = new DiversitySelector(degree, n, new EdgeRule(null, alpha, true));
                int m = selector.select(d2, n, new DiversitySelector.Pool() {
                    final int[] chosen = new int[degree];
                    @Override public void choose(int candidate, int nth) { chosen[nth] = candidate; }
                    @Override public float nearestChosen(int candidate, int count) {
                        float best = Float.MAX_VALUE;
                        for (int j = 0; j < count; j++) best = Math.min(best, squared(v[candidate], v[chosen[j]]));
                        return best;
                    }
                });
                var actual = new ArrayList<Integer>();
                for (int e = 0; e < m; e++) actual.add(selector.edges[e]);
                assertEquals("alpha " + alpha, expected, actual);
                if (m == degree) full++;
                if (m < degree) dropped++;
            }
            assertTrue(alpha + ": " + full + " full, " + dropped + " not", alpha < 1.2f ? dropped > 0 : full > 0);
        }
    }

    private static double distance(double[] a, double[] b) {
        double sum = 0;
        for (int d = 0; d < a.length; d++) sum += (a[d] - b[d]) * (a[d] - b[d]);
        return Math.sqrt(sum);
    }

    private static float squared(double[] a, double[] b) {
        double d = distance(a, b);
        return (float) (d * d);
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
