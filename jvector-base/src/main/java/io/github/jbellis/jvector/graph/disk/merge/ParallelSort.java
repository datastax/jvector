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

/**
 * An in-memory parallel merge sort of (key, index) pairs with non-negative keys. Equal slices are radix-sorted in
 * parallel; then the key range is split at sampled keys and each part of it is merged from all slices by its own
 * thread, which knows from the slices alone at which rank its output starts.
 * <p>
 * Fill {@link #keys}, then {@link #sort}, then {@link #forEach}. The arrays are reused from sort to sort.
 */
final class ParallelSort {
    /** Receives element {@code index} at its rank in key order; ranks of one part ascend, parts run concurrently. */
    interface Sink {
        void accept(int rank, int index);
    }

    final long[] keys;
    private final long[] keysTmp;
    private final int[] index, indexTmp;
    private final Workers workers;
    private final int slices;
    private int count;

    /** @param workers sort and merge a slice each */
    ParallelSort(int capacity, Workers workers) {
        keys = new long[capacity];
        keysTmp = new long[capacity];
        index = new int[capacity];
        indexTmp = new int[capacity];
        this.workers = workers;
        slices = workers.threads;
    }

    private int sliceStart(int s) {
        return (int) ((long) count * s / slices);
    }

    /** Sorts each slice of {@code keys[0, n)}. */
    void sort(int n) {
        count = n;
        workers.forEach(slices, s -> {
            int from = sliceStart(s), to = sliceStart(s + 1);
            for (int i = from; i < to; i++) index[i] = i;
            radixSort(keys, index, keysTmp, indexTmp, from, to);
        });
    }

    /** Merges the slices into {@code sink}; elements with equal keys come out in index order. */
    void forEach(Sink sink) {
        // Splitters: the quantiles of a regular sample of every slice.
        int perSlice = 64;
        long[] sample = new long[slices * perSlice];
        int sampled = 0;
        for (int s = 0; s < slices; s++) {
            int from = sliceStart(s), n = sliceStart(s + 1) - from;
            for (int i = 0; i < perSlice && n > 0; i++) sample[sampled++] = keys[from + (int) ((long) n * i / perSlice)];
        }
        java.util.Arrays.sort(sample, 0, sampled);
        int total = sampled;
        workers.forEach(slices, part -> {
            int[] at = new int[slices], end = new int[slices];
            int rank = 0;
            for (int s = 0; s < slices; s++) {
                int from = sliceStart(s), to = sliceStart(s + 1);
                at[s] = part == 0 ? from : lowerBound(keys, from, to, sample[(int) ((long) total * part / slices)]);
                end[s] = part == slices - 1 ? to : lowerBound(keys, from, to, sample[(int) ((long) total * (part + 1) / slices)]);
                rank += at[s] - from;
            }
            var heap = new MinHeap(slices);
            for (int s = 0; s < slices; s++) if (at[s] < end[s]) heap.add(keys[at[s]], s);
            while (heap.size > 0) {
                int s = heap.topSource();
                sink.accept(rank++, index[at[s]]);
                if (++at[s] < end[s]) heap.replaceTop(keys[at[s]]);
                else heap.removeTop();
            }
        });
    }

    /** The first position in sorted {@code keys[from, to)} whose key is at least {@code key}, or {@code to}. */
    static int lowerBound(long[] keys, int from, int to, long key) {
        while (from < to) {
            int mid = (from + to) >>> 1;
            if (keys[mid] < key) from = mid + 1;
            else to = mid;
        }
        return from;
    }

    /** Sorts {@code [from, to)} of the pairs by key: least significant byte first, skipping bytes that never vary. */
    static void radixSort(long[] keys, int[] index, long[] keysTmp, int[] indexTmp, int from, int to) {
        int n = to - from;
        if (n < 2) return;
        int[][] counts = new int[Long.BYTES][256];
        for (int i = from; i < to; i++) {
            long k = keys[i];
            for (int b = 0; b < Long.BYTES; b++) counts[b][(int) (k >>> (8 * b)) & 0xff]++;
        }
        long[] srcK = keys, dstK = keysTmp;
        int[] srcI = index, dstI = indexTmp;
        for (int b = 0; b < Long.BYTES; b++) {
            int[] count = counts[b];
            int shift = 8 * b;
            if (count[(int) (srcK[from] >>> shift) & 0xff] == n) continue;
            int sum = from;
            for (int v = 0; v < 256; v++) {
                int c = count[v];
                count[v] = sum;
                sum += c;
            }
            for (int i = from; i < to; i++) {
                int at = count[(int) (srcK[i] >>> shift) & 0xff]++;
                dstK[at] = srcK[i];
                dstI[at] = srcI[i];
            }
            long[] k = srcK; srcK = dstK; dstK = k;
            int[] x = srcI; srcI = dstI; dstI = x;
        }
        if (srcK != keys) {
            System.arraycopy(srcK, from, keys, from, n);
            System.arraycopy(srcI, from, index, from, n);
        }
    }
}
