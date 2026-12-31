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

/** A binary min-heap of (key, source); equal keys come out in source order. */
final class MinHeap {
    final long[] keys;
    final int[] sources;
    int size;

    MinHeap(int capacity) {
        keys = new long[capacity];
        sources = new int[capacity];
    }

    long topKey() {
        return keys[0];
    }

    int topSource() {
        return sources[0];
    }

    private boolean less(long k1, int s1, long k2, int s2) {
        return k1 < k2 || (k1 == k2 && s1 < s2);
    }

    void add(long key, int source) {
        int i = size++;
        while (i > 0) {
            int p = (i - 1) >>> 1;
            if (!less(key, source, keys[p], sources[p])) break;
            keys[i] = keys[p];
            sources[i] = sources[p];
            i = p;
        }
        keys[i] = key;
        sources[i] = source;
    }

    void replaceTop(long key) {
        siftDown(key, sources[0]);
    }

    void removeTop() {
        size--;
        if (size > 0) siftDown(keys[size], sources[size]);
    }

    private void siftDown(long key, int source) {
        int i = 0;
        while (true) {
            int c = 2 * i + 1;
            if (c >= size) break;
            if (c + 1 < size && less(keys[c + 1], sources[c + 1], keys[c], sources[c])) c++;
            if (!less(keys[c], sources[c], key, source)) break;
            keys[i] = keys[c];
            sources[i] = sources[c];
            i = c;
        }
        keys[i] = key;
        sources[i] = source;
    }
}
