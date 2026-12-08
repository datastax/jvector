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
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Objects;

/**
 * The similarity an index was built for and is searched with, recorded in its header so that it is a property of
 * the index: a {@link VectorSimilarityFunction} for float vectors, or a {@link ByteVectorSimilarityFunction} for int8
 * vectors. The header holds the kind and the similarity's ordinal; node records hold nothing. Every index written at
 * format version 7 records it; earlier versions cannot.
 */
@Experimental
public final class IndexSimilarity extends AbstractFeature {
    private static final int FLOAT = 0;
    private static final int BYTE = 1;

    private final VectorSimilarityFunction similarity;
    private final ByteVectorSimilarityFunction byteSimilarity;

    /** The similarity of an index over float vectors. */
    public IndexSimilarity(VectorSimilarityFunction similarity) {
        this.similarity = Objects.requireNonNull(similarity, "similarity");
        this.byteSimilarity = null;
    }

    /** The similarity of an index over int8 vectors. */
    public IndexSimilarity(ByteVectorSimilarityFunction similarity) {
        this.similarity = null;
        this.byteSimilarity = Objects.requireNonNull(similarity, "similarity");
    }

    /** The similarity of an index over float vectors, or null for an int8 index. */
    public VectorSimilarityFunction similarityFunction() {
        return similarity;
    }

    /** The similarity of an index over int8 vectors, or null for a float index. */
    public ByteVectorSimilarityFunction byteSimilarityFunction() {
        return byteSimilarity;
    }

    @Override
    public FeatureId id() {
        return FeatureId.SIMILARITY;
    }

    @Override
    public int headerSize() {
        return 2 * Integer.BYTES;
    }

    @Override
    public int featureSize() {
        return 0;
    }

    @Override
    @Deprecated
    public void writeHeader(IndexWriter out) throws IOException {
        if (similarity != null) {
            out.writeInt(FLOAT);
            out.writeInt(similarity.ordinal());
        } else {
            out.writeInt(BYTE);
            out.writeInt(byteSimilarity.ordinal());
        }
    }

    @Override
    public long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOf(this);
    }

    @Override
    public boolean equals(Object o) {
        if (!(o instanceof IndexSimilarity)) return false;
        var that = (IndexSimilarity) o;
        return similarity == that.similarity && byteSimilarity == that.byteSimilarity;
    }

    @Override
    public int hashCode() {
        return Objects.hash(similarity, byteSimilarity);
    }

    @Override
    public String toString() {
        return similarity != null ? similarity.toString() : byteSimilarity.toString();
    }

    static IndexSimilarity load(CommonHeader header, RandomAccessReader in) {
        try {
            int kind = in.readInt();
            int ordinal = in.readInt();
            if (kind == FLOAT && ordinal >= 0 && ordinal < VectorSimilarityFunction.values().length) {
                return new IndexSimilarity(VectorSimilarityFunction.values()[ordinal]);
            }
            if (kind == BYTE && ordinal >= 0 && ordinal < ByteVectorSimilarityFunction.values().length) {
                return new IndexSimilarity(ByteVectorSimilarityFunction.values()[ordinal]);
            }
            throw new IOException("Invalid index similarity: kind " + kind + ", ordinal " + ordinal);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
