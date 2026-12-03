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

package io.github.jbellis.jvector.quantization;

import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.annotations.Experimental;
import java.util.Objects;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

/**
 * PQ codes a store holds elsewhere, read one at a time: a {@link CodeReader} copies the code of an ordinal into a
 * per-thread sequence on each access, so {@link PQVectors}' query scoring and decode-once diversity run over codes
 * that are not resident in the provider's own memory (a memory-mapped section, say). The vector kernels read codes
 * from the provider's sequence type, which is what the copy supplies. One code per thread is live at a time, which
 * the query decoders and {@link PQDiversityDecoder} satisfy; pair scoring, which holds one node's code while it reads
 * others, is not supported: {@link #diversityFunctionFor} refuses it.
 */
@Experimental
public final class SuppliedPQVectors extends PQVectors {
    /** Copies the code of {@code ordinal} into {@code dst}, an array of the model's code length. */
    @FunctionalInterface
    public interface CodeReader {
        void read(int ordinal, byte[] dst);
    }

    /** A thread's code buffer: the array the reader fills and the provider's sequence over it (no copy between them). */
    private static final class Code {
        final byte[] bytes;
        final ByteSequence<?> sequence;

        Code(int size) {
            bytes = new byte[size];
            sequence = vectorTypeSupport.createByteSequence(bytes);
        }
    }

    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private final int count;
    private final CodeReader reader;
    private final ThreadLocal<Code> code;

    public SuppliedPQVectors(ProductQuantization pq, int count, CodeReader reader) {
        super(pq);
        this.count = count;
        this.reader = reader;
        final int codeSize = pq.getSubspaceCount();
        this.code = ThreadLocal.withInitial(() -> new Code(codeSize));
        this.compressedDataChunks = new ByteSequence<?>[0];
        this.vectorsPerChunk = 1;
    }

    /**
     * Pair scoring that works from a table over one node's code holds that code while reading others, which one
     * sequence per thread cannot do; the decode-once path, which copies the first node's code out, can.
     */
    @Override
    public ScoreFunction.ApproximateScoreFunction diversityFunctionFor(int node1, VectorSimilarityFunction similarityFunction) {
        if (pq.scoresPairsByTable() || diversityDecoder(similarityFunction) == null) {
            // by table, or code against code without a decoder: both hold one node's code while reading others
            throw new UnsupportedOperationException("pair scoring holds one node's code while reading others, which one sequence per thread cannot serve");
        }
        return super.diversityFunctionFor(node1, similarityFunction);
    }

    /** The codes live in the supplying store: there is nothing of them here to write. */
    @Override
    public void write(IndexWriter out, int version) {
        throw new UnsupportedOperationException("the codes live in the supplying store");
    }

    @Override
    ByteSequence<?> getChunk(int ordinal) {
        Objects.checkIndex(ordinal, count);
        Code dst = code.get();
        reader.read(ordinal, dst.bytes);
        return dst.sequence;
    }

    @Override
    int getOffsetInChunk(int ordinal) {
        return 0;
    }

    @Override
    public ByteSequence<?> get(int ordinal) {
        return getChunk(ordinal).copy();
    }

    @Override
    public int count() {
        return count;
    }

    @Override
    protected int validChunkCount() {
        return 0;
    }

    @Override
    protected long storageBytes() {
        return RamUsageEstimator.shallowSizeOf(this);
    }
}
