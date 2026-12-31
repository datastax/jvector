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

import java.util.Arrays;

/**
 * Chooses a node's edges from a pool of candidates, given only squared distances, by an {@link EdgeRule}: candidates are
 * taken nearest first, skipping those the rule drops; then again in each of its later, looser rounds, until the node has
 * its full degree.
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
    private final EdgeRule rule;
    private final long[] order;
    private final boolean[] chosen;
    /** The candidates {@link #select} chose, as indexes into the pool. */
    final int[] edges;

    DiversitySelector(int maxDegree, int maxPool, EdgeRule rule) {
        this.maxDegree = maxDegree;
        this.rule = rule;
        order = new long[maxPool];
        chosen = new boolean[maxPool];
        edges = new int[maxDegree];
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
        for (float a = 1; a > 0 && m < maxDegree; a = rule.next(a)) {
            for (int o = 0; o < n && m < maxDegree; o++) {
                int c = (int) order[o];
                if (chosen[c]) continue;
                if (m > 0 && rule.drops(pool.nearestChosen(c, m), d2u[c], a)) continue;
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
