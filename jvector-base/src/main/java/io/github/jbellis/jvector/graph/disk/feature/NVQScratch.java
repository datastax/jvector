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

package io.github.jbellis.jvector.graph.disk.feature;

import io.github.jbellis.jvector.quantization.NVQuantization;
import io.github.jbellis.jvector.quantization.NVQuantization.QuantizedVector;

import java.util.Arrays;

/**
 * The quantized vector an NVQ reranker reads one node into. It is filled and scored within a single call, so one per
 * thread serves every index; it is replaced only when an index needs another shape.
 */
final class NVQScratch {
    // a ThreadLocal is enough: rerankers run on the searching thread, and a pool that erases it costs one small vector
    // per task
    private static final ThreadLocal<NVQScratch> PER_THREAD = ThreadLocal.withInitial(NVQScratch::new);

    private int[][] shape;
    private NVQuantization.BitsPerDimension bits;
    private QuantizedVector vector;

    private NVQScratch() {
    }

    /** This thread's quantized vector for {@code nvq}'s shape; valid until this thread's next call. */
    static QuantizedVector forShape(NVQuantization nvq) {
        NVQScratch scratch = PER_THREAD.get();
        // called per reranked node: kept small so it inlines, with the rare shape change out of line
        return scratch.shape == nvq.subvectorSizesAndOffsets && scratch.bits == nvq.bitsPerDimension
               ? scratch.vector : scratch.reshape(nvq);
    }

    private QuantizedVector reshape(NVQuantization nvq) {
        if (vector == null || bits != nvq.bitsPerDimension || !Arrays.deepEquals(shape, nvq.subvectorSizesAndOffsets)) {
            vector = QuantizedVector.createEmpty(nvq.subvectorSizesAndOffsets, nvq.bitsPerDimension);
        }
        shape = nvq.subvectorSizesAndOffsets;
        bits = nvq.bitsPerDimension;
        return vector;
    }
}
