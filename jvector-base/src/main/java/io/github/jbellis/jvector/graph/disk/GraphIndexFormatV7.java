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

import io.github.jbellis.jvector.graph.disk.feature.FeatureId;

import java.util.EnumSet;
import java.util.Set;

/**
 * Version 7 adds ASH feature payloads while retaining the V6 graph record layout.
 * Feature headers describe the quantizer and the fused source representation.
 * It also adds int8 vectors, one byte per dimension, inline in each node record or separated, inline Affine INT8
 * (AINT8) rows for reranking, and records the index's similarity in the header.
 */
final class GraphIndexFormatV7 extends GraphIndexFormatV6 {
    GraphIndexFormatV7() {
        super(7, supportedFeatures());
    }

    /** The extension is restricted to V7; earlier formats retain their feature sets. */
    private static Set<FeatureId> supportedFeatures() {
        var features = EnumSet.copyOf(allFeatures());
        features.add(FeatureId.FUSED_ASH);
        features.add(FeatureId.PAGE_ALIGNMENT);
        features.add(FeatureId.INLINE_BYTE_VECTORS);
        features.add(FeatureId.SEPARATED_BYTE_VECTORS);
        features.add(FeatureId.SIMILARITY);
        features.add(FeatureId.INLINE_AINT8_VECTORS);
        return features;
    }
}
