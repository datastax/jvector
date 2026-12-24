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

import java.util.Arrays;

/**
 * Chooses a node's edges from a pool of candidates, given only squared distances, by JVector's diversity rule, as
 * {@link io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider} applies it
 * when it builds a graph: candidates are taken nearest first, skipping one that an edge already chosen is more similar
 * to than the node is; then again, with the node's similarity scaled up by 0.2 more, up to {@code alpha}, until the
 * node has its full degree. Similarity is JVector's score of the dot product of unit vectors, (1 + a.b) / 2, which is
 * 1 - d&sup2;/4.
 * <p>
 * One instance per thread.
 */
final class DiversitySelector {
    /** The candidates' vectors, of which the chosen are kept together so that one call compares a candidate with all. */
    interface Pool {
        /** Records {@code candidate} as the edge chosen {@code nth}. */
        void choose(int candidate, int nth);

        /** The squared distance from {@code candidate} to the nearest of the {@code chosen} edges, at least one. */
        float nearestChosen(int candidate, int chosen);
    }

    private final int maxDegree;
    private final float alpha;
    private final long[] order;
    private final boolean[] chosen;
    /** The candidates {@link #select} chose, as indexes into the pool. */
    final int[] edges;

    DiversitySelector(int maxDegree, int maxPool, float alpha) {
        this.maxDegree = maxDegree;
        this.alpha = alpha;
        order = new long[maxPool];
        chosen = new boolean[maxPool];
        edges = new int[maxDegree];
    }

    private static float similarity(float d2) {
        return 1 - d2 / 4;
    }

    /**
     * @param d2u squared distances from the node to each of the {@code n} candidates
     * @return the number of edges chosen, left in {@link #edges}
     */
    int select(float[] d2u, int n, Pool pool) {
        // Non-negative floats order as their bits do.
        for (int i = 0; i < n; i++) order[i] = (long) Float.floatToRawIntBits(d2u[i]) << 32 | i;
        Arrays.sort(order, 0, n);
        Arrays.fill(chosen, 0, n, false);
        int m = 0;
        for (float a = 1f; a <= alpha + 1e-6f && m < maxDegree; a += 0.2f) {
            for (int o = 0; o < n && m < maxDegree; o++) {
                int c = (int) order[o];
                if (chosen[c]) continue;
                if (m > 0 && similarity(pool.nearestChosen(c, m)) > similarity(d2u[c]) * a) continue;
                chosen[c] = true;
                pool.choose(c, m);
                edges[m++] = c;
            }
        }
        return m;
    }

    /** Reorders {@code a[0, n)} so that its {@code k} smallest come first and the largest of them is at k - 1. */
    static void smallestFirst(long[] a, int n, int k) {
        int lo = 0, hi = n - 1, target = k - 1;
        while (lo < hi) {
            // The median of three as pivot, then Hoare's partition
            int mid = (lo + hi) >>> 1;
            long x = a[lo], y = a[mid], z = a[hi];
            long pivot = Math.max(Math.min(x, y), Math.min(Math.max(x, y), z));
            int i = lo, j = hi;
            while (i <= j) {
                while (a[i] < pivot) i++;
                while (a[j] > pivot) j--;
                if (i <= j) {
                    long t = a[i];
                    a[i++] = a[j];
                    a[j--] = t;
                }
            }
            if (target <= j) hi = j;
            else if (target >= i) lo = i;
            else return;
        }
    }
}
