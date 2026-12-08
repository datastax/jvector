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

import io.github.jbellis.jvector.example.util.CompressorParameters;
import io.github.jbellis.jvector.graph.StreamingAffineInt8Index;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;

/** Affine INT8 (AINT8) rows stored inline with each node, used for reranking. */
final class AINT8Provider implements FeatureProvider {
    /** Vectors whose mean centers the rows. */
    private static final int MEAN_SAMPLE = StreamingAffineInt8Index.DEFAULT_TRAINING_COUNT;

    @Override
    public FeatureId id() {
        return FeatureId.INLINE_AINT8_VECTORS;
    }

    @Override
    public void configure(FeatureWriteContext ctx) {
        var quantization = CompressorParameters.AINT8Parameters.quantization(ctx.vectors(), ctx.similarity(),
                MEAN_SAMPLE);
        ctx.add(new InlineAffineInt8Vectors(quantization));
        ctx.supplyFromVector(FeatureId.INLINE_AINT8_VECTORS,
                vector -> new InlineAffineInt8Vectors.State(quantization.encode(vector)));
    }

    /** The rows are quantized for the search similarity, which only compressed on-disk builds supply. */
    @Override
    public boolean supportsInMemoryBuild() {
        return false;
    }

    @Override
    public boolean providesRerankVectors() {
        return true;
    }
}
