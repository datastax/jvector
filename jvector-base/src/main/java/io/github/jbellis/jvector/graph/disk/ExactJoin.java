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

import io.github.jbellis.jvector.util.RamUsageEstimator;
import java.util.*;
import java.util.concurrent.*;
import io.github.jbellis.jvector.graph.*;
import io.github.jbellis.jvector.util.*;
import static java.lang.Math.*;

/**
 * Scan results of a full-precision merge for one range of a searching source's new ordinals:
 * per larger target and node, the best {@code k} scanned ordinals with their scores, as packed
 * {@code (sortable score << 32 | ordinal)} min-heaps in one flat array.
 */
final class ExactJoin {
    final int src, lo, n, k;
    final int[] targetIndex;           // source -> index among this range's targets, or -1
    final int targets;
    final long[] heaps;                // [(targetIndex * n + i) * k + j]
    final int[] sizes;                 // [targetIndex * n + i]
    final float[] thresholds;          // score of the k-th best so far, -inf until the heap is full
    long pairsWalked;                  // (cell, node) pairs the walk scored, all targets; sizes the next range
    long maxTargetPairs;               // the busiest target's share of them
    final long[] targetPairs;          // per target index: its share, so the next range sizes each table from its own rate
    final Object[] locks = new Object[1024];

    private final int numSources;
    private final int[] sizeRank;

    /**
     * @param selfTarget whether the searching source is also scanned for its own nodes (a sparse
     *                   source, whose retained same-source edges mostly point at dead nodes)
     */
    ExactJoin(int src, int lo, int hi, int k, int numSources, int[] sizeRank, boolean selfTarget) {
        this.numSources = numSources;
        this.sizeRank = sizeRank;
        this.src = src;
        this.lo = lo;
        this.n = hi - lo;
        this.k = k;
        targetIndex = new int[numSources];
        Arrays.fill(targetIndex, -1);
        int t = 0;
        for (int i = 0; i < numSources; i++) {
            if (i == src ? selfTarget : sizeRank[i] > sizeRank[src]) targetIndex[i] = t++;
        }
        targets = t;
        targetPairs = new long[targets];
        heaps = new long[Math.multiplyExact(Math.multiplyExact(targets, n), k)];
        sizes = new int[targets * n];
        thresholds = new float[targets * n];
        Arrays.fill(thresholds, Float.NEGATIVE_INFINITY);
        for (int i = 0; i < locks.length; i++) locks[i] = new Object();
    }

    int slot(int target, int newOrdinal) {
        return targetIndex[target] * n + (newOrdinal - lo);
    }

    /** Offers (newOrd, score) to the slot's heap of the k best; the heap's keys order like the scores, negative ones too. */
    void offer(int slot, int newOrd, float score) {
        // the score in the high bits as a sortable int (NumericUtils), so keys order like the floats for negative
        // scores too (DOT_PRODUCT scores of non-unit vectors can be negative since #848); the ordinal in the low bits
        long key = ((long) NumericUtils.floatToSortableInt(score) << 32) | (newOrd & 0xFFFFFFFFL);
        synchronized (locks[slot & (locks.length - 1)]) {
            int base = slot * k, size = sizes[slot];
            long[] h = heaps;
            if (size < k) {
                int i = size;
                while (i > 0) {
                    int parent = (i - 1) >>> 1;
                    if (h[base + parent] <= key) break;
                    h[base + i] = h[base + parent];
                    i = parent;
                }
                h[base + i] = key;
                sizes[slot] = ++size;
            } else if (key > h[base]) {
                int i = 0;
                while (true) {
                    int l = 2 * i + 1;
                    if (l >= size) break;
                    int r = l + 1;
                    int c = r < size && h[base + r] < h[base + l] ? r : l;
                    if (h[base + c] >= key) break;
                    h[base + i] = h[base + c];
                    i = c;
                }
                h[base + i] = key;
            } else {
                return;
            }
            if (size == k) {
                thresholds[slot] = NumericUtils.sortableIntToFloat((int) (h[base] >>> 32));
            }
        }
    }

    /** Heap the join holds: the heaps, their sizes and thresholds, and the target tables. */
    /** Pairs per node this range measured, per target index, rounded up: what the next range sizes each table from. */
    long[] pairsPerNodeByTarget() {
        long[] rates = new long[targets];
        for (int t = 0; t < targets; t++) rates[t] = (targetPairs[t] + n - 1) / Math.max(1, n);
        return rates;
    }

    long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOf(this) + RamUsageEstimator.sizeOf(heaps) + RamUsageEstimator.sizeOf(sizes)
                + RamUsageEstimator.sizeOf(thresholds) + RamUsageEstimator.sizeOf(targetIndex) + RamUsageEstimator.sizeOf(targetPairs)
                + RamUsageEstimator.shallowSizeOf(locks);   // sizeRank is the compactor's, counted there
    }
}
