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
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.io.IOException;
import java.io.UncheckedIOException;

/**
 * Stores signed int8 (byte) vectors in one block outside the node records of an
 * {@link io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex}, as {@link SeparatedVectors} does for float32 vectors.
 * <p>
 * Each vector occupies exactly {@code dimension} bytes, in the layout {@link InlineByteVectors} uses inline. Writers
 * supply the vectors through {@link InlineByteVectors.State}. Separated vectors are not a reranking source; use
 * {@link io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex.View#getByteVector(int)} to retrieve a stored vector.
 */
@Experimental
public class SeparatedByteVectors extends AbstractSeparatedFeature {
    private static final VectorTypeSupport vts = VectorizationProvider.getInstance().getVectorTypeSupport();
    private final int dimension;
    private long offset;
    // The largest length of the vectors this feature has written, for the header.
    private final MaxVectorNorm written = new MaxVectorNorm();
    // The largest length stored in a loaded index's header; NaN when unknown.
    private final float stored;

    public SeparatedByteVectors(int dimension, long offset) {
        this(dimension, offset, Float.NaN);
    }

    private SeparatedByteVectors(int dimension, long offset, float stored) {
        this.dimension = dimension;
        this.offset = offset;
        this.stored = stored;
    }

    /**
     * The largest length of the stored vectors: from the header of a loaded index, or of the vectors written so far.
     * NaN when unknown. It is measured and reserved as {@link InlineByteVectors#maxVectorNorm()} describes.
     */
    public float maxVectorNorm() {
        return Float.isNaN(stored) ? written.get() : stored;
    }

    /** This feature and its record of the largest vector length; the vectors stay on disk. */
    @Override
    public long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOf(this) + written.ramBytesUsed();
    }

    @Override
    public void setOffset(long offset) {
        this.offset = offset;
    }

    @Override
    public long getOffset() {
        return offset;
    }

    @Override
    public FeatureId id() {
        return FeatureId.SEPARATED_BYTE_VECTORS;
    }

    @Override
    public int headerSize() {
        return headerSize(OnDiskGraphIndex.CURRENT_VERSION);
    }

    @Override
    public int headerSize(int version) {
        return Long.BYTES + MaxVectorNorm.headerSize(version);
    }

    /** One byte per component. */
    @Override
    public int featureSize() {
        return dimension;
    }

    @Deprecated
    @Override
    public void writeHeader(IndexWriter out) throws IOException {
        writeHeader(out, OnDiskGraphIndex.CURRENT_VERSION);
    }

    @Override
    public void writeHeader(IndexWriter out, int version) throws IOException {
        out.writeLong(offset);
        written.write(out, version);
    }

    @Override
    public void writeSeparately(IndexWriter out, State state_) throws IOException {
        var state = (InlineByteVectors.State) state_;
        if (state.vector != null) {
            written.record(state.vector);
            vts.writeByteSequence(out, state.vector);
        } else {
            // Write zeros for missing vector
            for (int j = 0; j < dimension; j++) {
                out.writeByte(0);
            }
        }
    }

    // Using InlineByteVectors.State

    static SeparatedByteVectors load(CommonHeader header, RandomAccessReader reader) {
        try {
            long offset = reader.readLong();
            return new SeparatedByteVectors(header.dimension, offset, MaxVectorNorm.read(reader, header.version));
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    public int dimension() {
        return dimension;
    }
}
