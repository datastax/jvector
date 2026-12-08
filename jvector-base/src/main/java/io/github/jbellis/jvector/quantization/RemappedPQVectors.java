/*
 * Copyright IBM Corp.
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

package io.github.jbellis.jvector.quantization;

import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.io.IOException;
import java.util.Objects;
import java.util.concurrent.ForkJoinPool;

/**
 * A lazy remapped view over an existing {@link PQVectors} instance.
 * Ordinals are translated from new ordinals to old ordinals in the source
 * {@link PQVectors} instance using the provided {@link OrdinalMapper}.
 * No vectors are copied; this is a zero-allocation wrapper.
 * <p>
 * Holes in the new ordinal space (positions where {@link OrdinalMapper#newToOld}
 * returns {@link OrdinalMapper#OMITTED}) are treated as zero-filled vectors,
 * consistent with how {@link PQVectors#encodeAndBuild(ProductQuantization, int, RandomAccessVectorValues, ForkJoinPool)}
 * handles missing vectors.
 */
public final class RemappedPQVectors extends PQVectors {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private final PQVectors source;
    private final OrdinalMapper mapper;
    /** Shared zeroed code for OMITTED ordinals. */
    private final ByteSequence<?> zeroCode;

    /**
     * Creates a remapped view of {@code source} where ordinals are translated
     * through {@code mapper}.
     *
     * @param source the underlying PQVectors whose compressed data is reused
     * @param mapper maps new (view) ordinals to old (source) ordinals
     */
    public RemappedPQVectors(PQVectors source, OrdinalMapper mapper) {
        super(source.getCompressor());
        this.source = Objects.requireNonNull(source, "source");
        this.mapper = Objects.requireNonNull(mapper, "mapper");
        this.zeroCode = vectorTypeSupport.createByteSequence(source.getCompressor().getSubspaceCount());
    }

    @Override
    public int count() {
        return mapper.maxOrdinal() + 1;
    }

    @Override
    protected int validChunkCount() {
        return source.validChunkCount();
    }

    @Override
    ByteSequence<?> getChunk(int ordinal) {
        checkInputOrdinalInRange(ordinal);
        int oldOrdinal = mapper.newToOld(ordinal);
        if (oldOrdinal == OrdinalMapper.OMITTED)
            return zeroCode;
        checkMappedOrdinalInRange(ordinal, oldOrdinal);
        return source.getChunk(oldOrdinal);
    }

    @Override
    int getOffsetInChunk(int ordinal) {
        checkInputOrdinalInRange(ordinal);
        int oldOrdinal = mapper.newToOld(ordinal);
        if (oldOrdinal == OrdinalMapper.OMITTED)
            return 0;
        checkMappedOrdinalInRange(ordinal, oldOrdinal);
        return source.getOffsetInChunk(oldOrdinal);
    }

    @Override
    public ByteSequence<?> get(int ordinal) {
        checkInputOrdinalInRange(ordinal);
        int oldOrdinal = mapper.newToOld(ordinal);
        if (oldOrdinal == OrdinalMapper.OMITTED)
            return zeroCode;
        checkMappedOrdinalInRange(ordinal, oldOrdinal);
        return source.get(oldOrdinal);
    }

    @Override
    public void write(IndexWriter out, int version) throws IOException {
        ProductQuantization pq = getCompressor();

        // pq codebooks
        pq.write(out, version);

        // compressed vectors
        int totalCount = count();
        out.writeInt(totalCount);
        int sc = pq.getSubspaceCount();
        out.writeInt(sc);

        // Batch writes: gather codes into a ~1 MiB reusable buffer to avoid per-vector I/O overhead.
        int batchSize = Math.max(1, (1 << 20) / sc);
        ByteSequence<?> buf = vectorTypeSupport.createByteSequence(batchSize * sc);
        for (int start = 0; start < totalCount; start += batchSize) {
            int n = Math.min(batchSize, totalCount - start);
            for (int j = 0; j < n; j++) {
                int oldOrdinal = mapper.newToOld(start + j);
                boolean omitted = oldOrdinal == OrdinalMapper.OMITTED;
                ByteSequence<?> src = omitted ? zeroCode : source.get(oldOrdinal);
                buf.copyFrom(src, 0, j * sc, sc);
            }
            vectorTypeSupport.writeByteSequence(out, n == batchSize ? buf : buf.slice(0, n * sc));
        }
    }

    @Override
    public long ramBytesUsed() {
        return source.ramBytesUsed();
    }


    private void checkInputOrdinalInRange(int ordinal) {
        if (ordinal < 0 || ordinal >= count())
            throw new IndexOutOfBoundsException("Ordinal " + ordinal + " out of bounds for vector count " + count());
    }

    private void checkMappedOrdinalInRange(int ordinal, int oldOrdinal) {
        if (oldOrdinal < 0 && oldOrdinal != OrdinalMapper.OMITTED || oldOrdinal >= source.count())
            throw new ArrayIndexOutOfBoundsException(
                    "Mapped vector " + ordinal + " to " + oldOrdinal +
                    " which is out of range for source vector count " + source.count());
    }
}
