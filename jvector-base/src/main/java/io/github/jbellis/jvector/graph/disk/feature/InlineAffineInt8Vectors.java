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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.disk.CommonHeader;
import io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.io.UncheckedIOException;

/**
 * Stores each node's Affine INT8 (AINT8) row (see {@link AffineInt8Quantization}) inline in an on-disk graph, to
 * rerank searches scored by other codes, such as PQ or ASH codes, as {@link NVQ} vectors do. The header holds the
 * quantization, whose similarity every score estimates; each node record holds its row, {@code dimension + 16} bytes.
 */
@Experimental
public class InlineAffineInt8Vectors extends AbstractFeature {
    private final AffineInt8Quantization quantization;

    public InlineAffineInt8Vectors(AffineInt8Quantization quantization) {
        this.quantization = quantization;
    }

    @Override
    public FeatureId id() {
        return FeatureId.INLINE_AINT8_VECTORS;
    }

    @Override
    public int headerSize() {
        return quantization.compressorSize();
    }

    @Override
    public int featureSize() {
        return quantization.rowBytes();
    }

    public int dimension() {
        return quantization.dimension();
    }

    public AffineInt8Quantization getQuantization() {
        return quantization;
    }

    @Override
    public long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOf(this) + quantization.ramBytesUsed();
    }

    static InlineAffineInt8Vectors load(CommonHeader header, RandomAccessReader reader) {
        try {
            return new InlineAffineInt8Vectors(AffineInt8Quantization.load(reader));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Deprecated
    @Override
    public void writeHeader(IndexWriter out) throws IOException {
        writeHeader(out, OnDiskGraphIndex.CURRENT_VERSION);
    }

    @Override
    public void writeHeader(IndexWriter out, int version) throws IOException {
        quantization.write(out, version);
    }

    @Override
    public void writeInline(IndexWriter out, Feature.State state) throws IOException {
        out.write(((State) state).row.row);
    }

    /** A node's row, as {@link AffineInt8Quantization#encode} makes it. */
    public static class State implements Feature.State {
        public final AffineInt8Quantization.Encoded row;

        public State(AffineInt8Quantization.Encoded row) {
            this.row = row;
        }
    }

    /**
     * Scores of {@code queryVector} against the stored rows, read from {@code source}; for one search on one thread.
     *
     * @throws IllegalArgumentException when {@code vsf} is not the quantization's similarity
     */
    public ScoreFunction.ExactScoreFunction rerankerFor(VectorFloat<?> queryVector, VectorSimilarityFunction vsf,
                                                        FeatureSource source) {
        if (vsf != quantization.similarityFunction()) {
            throw new IllegalArgumentException("The index's AINT8 rows were quantized for "
                    + quantization.similarityFunction() + "; requested reranking by " + vsf);
        }
        byte[] query = quantization.encode(queryVector).row;
        byte[] row = new byte[quantization.rowBytes()];
        return node -> {
            try {
                source.featureReaderForNode(node, FeatureId.INLINE_AINT8_VECTORS).readFully(row);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
            return quantization.similarity(query, 0, row, 0);
        };
    }
}
