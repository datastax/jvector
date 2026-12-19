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

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Vectors quantized by an {@link AffineInt8Quantization}, growing as vectors are added: the compressed vectors of an
 * Affine INT8 (AINT8) graph. Vectors may be added from many threads, each ordinal once, and scored while others are
 * added.
 * <p>
 * Each vector is one row of {@link AffineInt8Quantization#rowBytes} bytes, its codes followed by its terms, so a score
 * reads one contiguous row. Scores are approximate: graphs are built and searched with them, and searches rerank their
 * best candidates with exact scores (see {@link DefaultSearchScoreProvider}). Score functions report {@link
 * ScoreFunction#supportsBatchScoring()}: a search gathers a node's unvisited neighbors and scores them in one call.
 */
@Experimental
public final class AffineInt8Vectors implements MutableCompressedVectors<VectorFloat<?>> {
    private static final int CHUNK_SHIFT = 10;
    private static final int CHUNK_SIZE = 1 << CHUNK_SHIFT;
    private static final int CHUNK_MASK = CHUNK_SIZE - 1;
    private static final int INITIAL_CHUNKS = 16;

    /** Per-thread buffers for gathering a batch of rows' codes and receiving their dot products. */
    private static final class Scratch {
        byte[] codes = new byte[0];
        int[] dots = new int[0];
    }

    private static final ThreadLocal<Scratch> SCRATCH = ThreadLocal.withInitial(Scratch::new);

    private final AffineInt8Quantization quantization;
    private final int dimension;
    private final int rowBytes;
    private final AtomicInteger count = new AtomicInteger();
    /** The chunks of rows; replaced, never changed in place, when it grows, so readers need no lock. */
    private volatile byte[][] chunks;
    private int allocatedChunks; // guarded by this
    private volatile long chunkBytes;

    public AffineInt8Vectors(AffineInt8Quantization quantization) {
        this.quantization = Objects.requireNonNull(quantization);
        this.dimension = quantization.dimension();
        this.rowBytes = quantization.rowBytes();
        this.chunks = new byte[INITIAL_CHUNKS][];
    }

    // ---------------------------------------------------------------------------------------------
    // Adding vectors

    @Override
    public long encodeAndSet(int ordinal, VectorFloat<?> vector) {
        if (ordinal < 0) throw new IllegalArgumentException("negative ordinal " + ordinal);
        int chunk = ordinal >>> CHUNK_SHIFT;
        byte[][] c = chunks;
        long growth = 0;
        if (chunk >= c.length || c[chunk] == null) {
            growth = grow(chunk);
            c = chunks;
        }
        quantization.quantize(vector, c[chunk], (ordinal & CHUNK_MASK) * rowBytes);
        count.accumulateAndGet(ordinal + 1, Math::max);
        return growth;
    }

    /**
     * Stores an already quantized vector at {@code ordinal}.
     *
     * @return the estimated increase in retained vector storage attributable to this invocation, in bytes,
     *         as {@link #encodeAndSet} reports it. Returns {@code 0} when existing storage is reused.
     */
    public long set(int ordinal, AffineInt8Quantization.Encoded encoded) {
        if (encoded.row.length != rowBytes) {
            throw new IllegalArgumentException("row length " + encoded.row.length + " != " + rowBytes);
        }
        if (ordinal < 0) throw new IllegalArgumentException("negative ordinal " + ordinal);
        int chunk = ordinal >>> CHUNK_SHIFT;
        byte[][] c = chunks;
        long growth = 0;
        if (chunk >= c.length || c[chunk] == null) {
            growth = grow(chunk);
            c = chunks;
        }
        System.arraycopy(encoded.row, 0, c[chunk], (ordinal & CHUNK_MASK) * rowBytes, rowBytes);
        count.accumulateAndGet(ordinal + 1, Math::max);
        return growth;
    }

    @Override
    public long setZero(int ordinal) {
        if (ordinal < 0) throw new IllegalArgumentException("negative ordinal " + ordinal);
        int chunk = ordinal >>> CHUNK_SHIFT;
        byte[][] c = chunks;
        long growth = 0;
        if (chunk >= c.length || c[chunk] == null) {
            growth = grow(chunk);
            c = chunks;
        }
        quantization.quantizeZero(c[chunk], (ordinal & CHUNK_MASK) * rowBytes);
        count.accumulateAndGet(ordinal + 1, Math::max);
        return growth;
    }

    /**
     * Allocates chunks up to {@code chunk} in a new array, published only once complete: a published array is never
     * changed, so a reader that finds a chunk finds all of its rows' storage. Returns the retained byte growth.
     */
    private synchronized long grow(int chunk) {
        byte[][] c = chunks;
        if (chunk < allocatedChunks) return 0;
        // the array of chunks grows by half, but chunks are allocated only as needed, so memory follows the vectors
        int length = chunk < c.length ? c.length : Math.max(chunk + 1, c.length * 3 / 2);
        var bigger = new byte[length][];
        System.arraycopy(c, 0, bigger, 0, allocatedChunks);
        long bytes = 0;
        while (allocatedChunks <= chunk) {
            bigger[allocatedChunks] = new byte[CHUNK_SIZE * rowBytes];
            bytes += RamUsageEstimator.sizeOfArray(CHUNK_SIZE * rowBytes, 1);
            allocatedChunks++;
        }
        long arrayGrowth = RamUsageEstimator.shallowSizeOf(bigger) - RamUsageEstimator.shallowSizeOf(c);
        chunkBytes += bytes;
        chunks = bigger; // publishes the new chunks
        return bytes + arrayGrowth;
    }

    // ---------------------------------------------------------------------------------------------
    // Scoring

    /** Approximate scores against the row (a stored vector's or a query's) at {@code row[offset, ...)}. */
    private final class AffineInt8ScoreFunction implements ScoreFunction.ApproximateScoreFunction {
        private final byte[] row;
        private final int offset;

        AffineInt8ScoreFunction(byte[] row, int offset) {
            this.row = row;
            this.offset = offset;
        }

        @Override
        public float similarityTo(int node) {
            byte[] chunk = chunks[node >>> CHUNK_SHIFT];
            int at = (node & CHUNK_MASK) * rowBytes;
            int dot = VectorUtil.int8DotProduct(row, offset, chunk, at, dimension);
            return quantization.score(dot, row, offset, chunk, at);
        }

        @Override
        public boolean supportsBatchScoring() {
            return true;
        }

        /** Gathers the nodes' codes into one buffer and takes their dot products in one call. */
        @Override
        public void similarityTo(int[] nodes, int count, float[] scores) {
            // shared by every index this thread scores, whatever its dimension, so each array is sized on its own
            Scratch s = SCRATCH.get();
            if (s.dots.length < count) s.dots = new int[Math.max(count, 2 * s.dots.length)];
            if (s.codes.length < count * dimension) s.codes = new byte[Math.max(count * dimension, 2 * s.codes.length)];
            byte[] codes = s.codes;
            byte[][] c = chunks;
            for (int i = 0; i < count; i++) {
                int node = nodes[i];
                System.arraycopy(c[node >>> CHUNK_SHIFT], (node & CHUNK_MASK) * rowBytes, codes, i * dimension, dimension);
            }
            int[] dots = s.dots;
            VectorUtil.int8DotProducts(row, offset, codes, dimension, count, dimension, dots);
            for (int i = 0; i < count; i++) {
                int node = nodes[i];
                scores[i] = quantization.score(dots[i], row, offset, c[node >>> CHUNK_SHIFT], (node & CHUNK_MASK) * rowBytes);
            }
        }
    }

    private void checkSimilarity(VectorSimilarityFunction similarityFunction) {
        if (similarityFunction != quantization.similarityFunction()) {
            throw new IllegalArgumentException("AINT8 vectors quantized for " + quantization.similarityFunction()
                                               + " cannot be scored with " + similarityFunction);
        }
    }

    /** Approximate scores of the query {@code q} against these vectors. */
    @Override
    public ScoreFunction.ApproximateScoreFunction scoreFunctionFor(VectorFloat<?> q, VectorSimilarityFunction similarityFunction) {
        checkSimilarity(similarityFunction);
        byte[] row = new byte[rowBytes];
        quantization.quantize(q, row, 0);
        return new AffineInt8ScoreFunction(row, 0);
    }

    @Override
    public ScoreFunction.ApproximateScoreFunction precomputedScoreFunctionFor(VectorFloat<?> q, VectorSimilarityFunction similarityFunction) {
        return scoreFunctionFor(q, similarityFunction);
    }

    /** Approximate scores of the stored vector at {@code node} against the others; reads its row in place. */
    @Override
    public ScoreFunction.ApproximateScoreFunction diversityFunctionFor(int node, VectorSimilarityFunction similarityFunction) {
        checkSimilarity(similarityFunction);
        return nodeScoreFunction(node);
    }

    private AffineInt8ScoreFunction nodeScoreFunction(int node) {
        return new AffineInt8ScoreFunction(chunks[node >>> CHUNK_SHIFT], (node & CHUNK_MASK) * rowBytes);
    }

    /**
     * A build score provider that scores every comparison with these vectors, as an AINT8 graph is built: an inserted
     * vector must be added here (see {@link #encodeAndSet}) before it is added to the graph.
     */
    public BuildScoreProvider buildScoreProvider() {
        return new BuildScoreProvider() {
            @Override
            public boolean isExact() {
                return false;
            }

            @Override
            public VectorSimilarityFunction similarityFunction() {
                return quantization.similarityFunction();
            }

            @Override
            public VectorFloat<?> approximateCentroid() {
                // the mean the rows are centered on: no pass over rows, which may arrive in any ordinal order
                return quantization.mean();
            }

            @Override
            public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
                return new DefaultSearchScoreProvider(scoreFunctionFor(vector, quantization.similarityFunction()));
            }

            @Override
            public SearchScoreProvider searchProviderFor(int node) {
                return new DefaultSearchScoreProvider(nodeScoreFunction(node));
            }

            @Override
            public SearchScoreProvider diversityProviderFor(int node) {
                return searchProviderFor(node);
            }

            @Override
            public ScoreFunction diversityScoreFunctionFor(int node) {
                return nodeScoreFunction(node);
            }
        };
    }

    // ---------------------------------------------------------------------------------------------
    // Reading stored vectors

    /** The row (codes and terms) of the vector at {@code node}, copied into {@code dest}. */
    public void getRow(int node, byte[] dest, int destOffset) {
        System.arraycopy(chunks[node >>> CHUNK_SHIFT], (node & CHUNK_MASK) * rowBytes, dest, destOffset, rowBytes);
    }

    // ---------------------------------------------------------------------------------------------
    // Serialization and accounting

    @Override
    public void write(IndexWriter out, int version) throws IOException {
        quantization.write(out, version);
        int n = count();
        out.writeInt(n);
        byte[][] c = chunks;
        for (int node = 0; node < n; node++) {
            out.write(c[node >>> CHUNK_SHIFT], (node & CHUNK_MASK) * rowBytes, rowBytes);
        }
    }

    /**
     * Writes as {@link #write(IndexWriter, int)} does, with the row at ordinal {@code newToOld[i]} at position
     * {@code i}, for an index whose ordinals were renumbered as it was written. An entry of
     * {@link OrdinalMapper#OMITTED} marks a hole and gets the zero vector's row, as {@link #setZero} stores.
     */
    @Override
    public void write(IndexWriter out, int version, int[] newToOld) throws IOException {
        int n = count();
        RenumberedOrder.check(newToOld, n);
        quantization.write(out, version);
        out.writeInt(newToOld.length);
        byte[] zero = null;
        byte[][] c = chunks;
        for (int old : newToOld) {
            if (old == OrdinalMapper.OMITTED) {
                if (zero == null) {
                    zero = new byte[rowBytes];
                    quantization.quantizeZero(zero, 0);
                }
                out.write(zero, 0, rowBytes);
            } else {
                out.write(c[old >>> CHUNK_SHIFT], (old & CHUNK_MASK) * rowBytes, rowBytes);
            }
        }
    }

    public static AffineInt8Vectors load(RandomAccessReader in) throws IOException {
        var quantization = AffineInt8Quantization.load(in);
        int n = in.readInt();
        if (n < 0) throw new IOException("invalid vector count " + n);
        var vectors = new AffineInt8Vectors(quantization);
        for (int node = 0; node < n; node++) {
            byte[] row = new byte[quantization.rowBytes()];
            in.readFully(row);
            vectors.set(node, new AffineInt8Quantization.Encoded(row));
        }
        return vectors;
    }

    @Override
    public int getOriginalSize() {
        return dimension * Float.BYTES;
    }

    @Override
    public int getCompressedSize() {
        return rowBytes;
    }

    @Override
    public AffineInt8Quantization getCompressor() {
        return quantization;
    }

    @Override
    public VectorSimilarityFunction similarityFunction() {
        return quantization.similarityFunction();
    }

    @Override
    public int count() {
        return count.get();
    }

    @Override
    public long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOfInstance(AffineInt8Vectors.class) + AffineInt8Quantization.shallowBytes(dimension)
               + RamUsageEstimator.shallowSizeOf(count) + RamUsageEstimator.shallowSizeOf(chunks) + chunkBytes;
    }

    @Override
    public String toString() {
        return "AffineInt8Vectors(" + quantization + ", " + count() + " vectors)";
    }
}
