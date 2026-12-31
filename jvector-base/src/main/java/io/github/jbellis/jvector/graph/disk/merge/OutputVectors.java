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

import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.vector.types.VectorFloat;

/**
 * The vectors the merged index stores for reranking, made from the full-precision ones as the index is written. They
 * have no part in choosing edges. Codes fused into the edges are not supported.
 */
interface OutputVectors {
    Feature feature();

    /** For many threads; the state may refer to {@code vector}. */
    Feature.State encode(VectorFloat<?> vector);

    /** What one thread holds to encode, besides the vector. */
    long scratchBytes();

    static OutputVectors fullPrecision(int dimension) {
        var feature = new InlineVectors(dimension);
        return new OutputVectors() {
            @Override public Feature feature() { return feature; }
            @Override public Feature.State encode(VectorFloat<?> vector) { return new InlineVectors.State(vector); }
            @Override public long scratchBytes() { return 0; }
        };
    }
}
