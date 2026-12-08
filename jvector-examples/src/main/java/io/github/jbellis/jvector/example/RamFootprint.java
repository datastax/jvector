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

package io.github.jbellis.jvector.example;

import io.github.jbellis.jvector.graph.ConcurrentNeighborMap;
import io.github.jbellis.jvector.graph.disk.CommonHeader;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorizationProvider;

import java.util.List;
import java.util.Map;

/**
 * Estimated heap of one index: while it is built, and while it is searched.
 *
 * <p>Graph terms follow the library's own accounting ({@code OnHeapGraphIndex.ramBytesUsed} and
 * {@code OnDiskGraphIndex.ramBytesUsed}) and add the map containers that accounting leaves out. Code and model
 * terms come from {@code ramBytesUsed()} of real objects, measured by the caller. Per-thread scratch is measured
 * by {@link ScratchProbe}. The JVM's own overhead is not included.</p>
 */
final class RamFootprint {
    private static final int REF = RamUsageEstimator.NUM_BYTES_OBJECT_REF;
    private static final int OH = RamUsageEstimator.NUM_BYTES_OBJECT_HEADER;
    private static final int AH = RamUsageEstimator.NUM_BYTES_ARRAY_HEADER;

    /** Source vectors held in memory during the build; 0 when they are read from disk. */
    final long rawVectorBytes;
    /** Codes the graph is built with, including their model; 0 for a full-precision build. */
    final long buildCodeBytes;
    /** The graph under construction. */
    final long buildGraphBytes;
    /** Models the writer adds, such as NVQ's, when not already counted with the codes. */
    final long writerModelBytes;

    /** The open index: models in its header, cached upper layers and fused upper-layer codes. */
    final long indexBytes;
    /** Compressed vectors search scores with when they are not fused into the graph. */
    final long searchCodeBytes;
    /** For an in-memory index, the graph and vectors it searches; 0 for an on-disk index. */
    final long inMemoryIndexBytes;
    /** Page cache that keeps the whole index resident: graph file plus stored codes. */
    final long pageCacheBytes;

    /** Peak heap of training the largest model, beyond the source vectors; see {@link TrainingProbe}. */
    long trainingBytes;
    /** Native memory of that training, outside the heap; see {@link NativeTrainingProbe}. */
    long nativeTrainingBytes;
    /** Scratch one construction thread holds; see {@link ScratchProbe}. */
    long buildScratchPerThread;
    /** Construction threads. */
    int buildThreads;
    /** Scratch one search thread holds for the widest query; see {@link ScratchProbe}. */
    long searchScratchPerThread;
    /** Search threads: the largest worker count the config searches with. */
    int searchThreads;

    RamFootprint(long rawVectorBytes, long buildCodeBytes, long buildGraphBytes, long writerModelBytes,
                 long indexBytes, long searchCodeBytes, long inMemoryIndexBytes, long pageCacheBytes) {
        this.rawVectorBytes = rawVectorBytes;
        this.buildCodeBytes = buildCodeBytes;
        this.buildGraphBytes = buildGraphBytes;
        this.writerModelBytes = writerModelBytes;
        this.indexBytes = indexBytes;
        this.searchCodeBytes = searchCodeBytes;
        this.inMemoryIndexBytes = inMemoryIndexBytes;
        this.pageCacheBytes = pageCacheBytes;
    }

    /** Memory while models are trained, before the graph exists: source vectors and training state, heap and native. */
    long trainingPhaseBytes() {
        return rawVectorBytes + trainingBytes + nativeTrainingBytes;
    }

    /** Heap while the graph is built and written: everything construction holds at once. */
    long constructionPhaseBytes() {
        return rawVectorBytes + buildCodeBytes + buildGraphBytes + writerModelBytes + buildScratchPerThread * buildThreads;
    }

    /** Peak heap of the whole build: training, then construction. */
    long buildPeakBytes() {
        return Math.max(trainingPhaseBytes(), constructionPhaseBytes());
    }

    /** Heap while the finished index is searched by every search thread at once. */
    long searchHeapBytes() {
        return indexBytes + searchCodeBytes + inMemoryIndexBytes + searchScratchPerThread * searchThreads;
    }

    /**
     * Heap of an {@code OnHeapGraphIndex} with these layers: per node the library's neighbor accounting
     * ({@code ramBytesUsedOneNode}), arrays sized for {@code degree * overflow + 1} neighbors, plus each node's
     * slot in its layer's map and in the completion tracker.
     */
    static long onHeapGraphBytes(List<CommonHeader.LayerInfo> layers, float neighborOverflow) {
        long bytes = 0;
        for (int level = 0; level < layers.size(); level++) {
            var layer = layers.get(level);
            int arrayLength = (int) (layer.degree * neighborOverflow) + 1;
            long perNode = REF + ConcurrentNeighborMap.Neighbors.ramBytesUsed(arrayLength);
            // base layer: a paged array of references; upper layers: ConcurrentHashMap entries with boxed keys
            perNode += level == 0 ? REF : concurrentHashMapEntryBytes();
            bytes += OH + 2L * REF + AH + perNode * layer.size;
        }
        // completion times: an int per node, in an array that grows to (node + 1) * 2 from 1024
        long capacity = 1024;
        while (capacity < layers.get(0).size) capacity = capacity * 2 + 2;
        return bytes + OH + 2L * REF + Integer.BYTES + AH + Integer.BYTES * capacity;
    }

    /**
     * Heap of an {@code OnDiskGraphIndex} with these layers, following its {@code ramBytesUsed}: header features'
     * models, each upper layer's adjacency in an Agrona map, and for fused graphs the layer-1 nodes' own codes.
     *
     * @param sourceCodeBytes bytes of one stored code for fused graphs, or 0
     */
    static long onDiskIndexBytes(Map<?, Feature> features, List<CommonHeader.LayerInfo> layers, int sourceCodeBytes) {
        long bytes = 0;
        for (var feature : features.values()) bytes += feature.ramBytesUsed();
        for (int level = 1; level < layers.size(); level++) {
            var layer = layers.get(level);
            // neighbor arrays hold each node's actual neighbors; the maximum degree bounds them
            bytes += agronaMapBytes(layer.size) + layer.size * RamUsageEstimator.alignObjectSize(AH + (long) Integer.BYTES * layer.degree);
        }
        if (sourceCodeBytes > 0) {
            int nodes = layers.size() > 1 ? layers.get(1).size : 1;
            // a holder and its code, as the running provider creates them: the native provider's codes are heap
            // memory segments, about 80 bytes larger than the arrays of the others
            long perSource = new FusedPQ.FusedPQInlineSource(
                    VectorizationProvider.getInstance().getVectorTypeSupport().createByteSequence(sourceCodeBytes))
                    .ramBytesUsed();
            bytes += agronaMapBytes(nodes) + nodes * perSource;
        }
        return bytes;
    }

    /** A ConcurrentHashMap node, its boxed Integer key and its share of the table at load factor 0.75. */
    private static long concurrentHashMapEntryBytes() {
        long node = RamUsageEstimator.alignObjectSize(OH + Integer.BYTES + 3L * REF);
        long key = RamUsageEstimator.alignObjectSize(OH + Integer.BYTES);
        return node + key + (long) Math.ceil(REF / 0.75);
    }

    /** An Agrona Int2ObjectHashMap of {@code size} entries: int keys and references, capacity doubling at 0.65. */
    private static long agronaMapBytes(int size) {
        long capacity = 8;
        while (size > (long) (capacity * 0.65)) capacity *= 2;
        return RamUsageEstimator.alignObjectSize(AH + Integer.BYTES * capacity)
                + RamUsageEstimator.alignObjectSize(AH + (long) REF * capacity);
    }
}
