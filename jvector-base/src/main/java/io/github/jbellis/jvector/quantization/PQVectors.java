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

import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.graph.BatchedVectorValues;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.VectorAccess;
import io.github.jbellis.jvector.graph.disk.CompactionContext;
import io.github.jbellis.jvector.graph.disk.OrdinalMapper;
import io.github.jbellis.jvector.graph.disk.QuantizationCompactionStrategy;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.util.Arrays;
import java.util.Objects;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.atomic.AtomicReferenceArray;
import java.util.function.IntUnaryOperator;
import java.util.stream.IntStream;

public abstract class PQVectors implements CompressedVectors {
    private static final Logger log = LoggerFactory.getLogger(PQVectors.class);
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();
    // Off by default: outside builds, scoreFunctionFor reads the transposed codebooks strided, with no extra memory.
    // -Djvector.pq.rowMajorScoreFunction=true has it read the model's row-major copy, made when needed, at the cost of
    // about dimension * clusterCount floats per model. Enable only if it is hot; prefer precomputedScoreFunctionFor.
    private static final boolean ROW_MAJOR_SCORE_FUNCTION = Boolean.getBoolean("jvector.pq.rowMajorScoreFunction");

    final ProductQuantization pq;
    protected ByteSequence<?>[] compressedDataChunks;
    protected int vectorsPerChunk;
    // Centroid-pair tables for diversity scoring in builds, where the model scores pairs by table: index 0 serves dot
    // product and cosine, index 1 squared distance. Created on first use and kept with these vectors, not the model,
    // so a model shared with searchers does not keep a build's tables.
    private final AtomicReferenceArray<VectorFloat<?>> pairTables = new AtomicReferenceArray<>(2);
    // Decode-once diversity scorers (see PQDiversityDecoder) by similarity, created on first use; a set bit in
    // noDiversityDecoder marks a similarity whose codes the pair kernel scores instead.
    private final AtomicReferenceArray<PQDiversityDecoder> diversityDecoders = new AtomicReferenceArray<>(VectorSimilarityFunction.values().length);
    private volatile int noDiversityDecoder;

    protected PQVectors(ProductQuantization pq) {
        this.pq = pq;
    }

    /**
     * The centroid-pair table for this similarity ({@link ProductQuantization#createCodebookPartialSums}), built on
     * first use, or null when the model scores pairs from its codebooks.
     */
    VectorFloat<?> pairTable(VectorSimilarityFunction similarityFunction) {
        if (!pq.scoresPairsByTable()) return null;
        int slot = similarityFunction == VectorSimilarityFunction.EUCLIDEAN ? 1 : 0;
        VectorFloat<?> table = pairTables.get(slot);
        if (table != null) return table;
        // Built once; concurrent first callers wait for it.
        synchronized (pairTables) {
            table = pairTables.get(slot);
            if (table == null) {
                table = pq.createCodebookPartialSums(similarityFunction);
                pairTables.set(slot, table);
            }
            return table;
        }
    }

    /**
     * Drops the build-time caches (the centroid-pair tables, the decode-once diversity scorers and the model's padded
     * codebook copy), which only diversity scoring during a build reads, so vectors kept for search after a build do
     * not hold them. They are created again if diversity is scored later. Call only when no diversity scoring runs
     * concurrently: builds that run at the same time may share a model, but not one PQVectors.
     */
    public void releaseBuildCaches() {
        synchronized (pairTables) {
            for (int i = 0; i < pairTables.length(); i++) pairTables.set(i, null);
        }
        for (int i = 0; i < diversityDecoders.length(); i++) diversityDecoders.set(i, null);
        pq.releaseBuildCaches();
    }

    /**
     * Decodes vector {@code ordinal} into {@code target} during a build: from the model's row-major codebook copy, a
     * build cache made here if diversity scoring has not made it yet and dropped by {@link #releaseBuildCaches}, so a
     * build's per-node decodes read each centroid in one piece.
     */
    public void decodeForBuild(int ordinal, VectorFloat<?> target) {
        pq.codebookLayout();
        pq.decode(get(ordinal), target);
    }

    /** The centroid-pair tables created so far, with their holder. Allocates nothing. */
    protected long pairTableBytes() {
        long bytes = RamUsageEstimator.shallowSizeOf(pairTables)
                + RamUsageEstimator.sizeOfArray(pairTables.length(), RamUsageEstimator.NUM_BYTES_OBJECT_REF);
        for (int i = 0; i < pairTables.length(); i++) {
            VectorFloat<?> table = pairTables.get(i);
            if (table != null) bytes += table.ramBytesUsed();
        }
        return bytes;
    }

    /**
     * The largest length of any stored vector's reconstruction, relative to the global centroid if any, or more:
     * the PQ model's {@link ProductQuantization#maxEncodedNorm}, which counts every code it encoded or holds. With the
     * centered query's length it bounds every dot product PQ scores. NaN when unknown.
     */
    public float maxReconstructedNorm() {
        return pq.maxEncodedNorm();
    }

    public static ImmutablePQVectors load(RandomAccessReader in) throws IOException {
        // pq codebooks
        var pq = ProductQuantization.load(in);

        // read the vectors
        int vectorCount = in.readInt();
        int compressedDimension = in.readInt();

        PQLayout layout = new PQLayout(vectorCount,compressedDimension);
        ByteSequence<?>[] chunks = new ByteSequence<?>[layout.totalChunks];

        for (int i = 0; i < layout.fullSizeChunks; i++) {
            chunks[i] = vectorTypeSupport.readByteSequence(in, layout.fullChunkBytes);
        }

        // Last chunk might be smaller
        if (layout.totalChunks > layout.fullSizeChunks) {
            chunks[layout.fullSizeChunks] = vectorTypeSupport.readByteSequence(in, layout.lastChunkBytes);
        }

        return new ImmutablePQVectors(pq, chunks, vectorCount, layout.fullChunkVectors, false);
    }

    public static PQVectors load(RandomAccessReader in, long offset) throws IOException {
        in.seek(offset);
        return load(in);
    }

    /**
     * Build a PQVectors instance from the given RandomAccessVectorValues. The vectors are encoded in parallel
     * and split into chunks to avoid exceeding the maximum array size.
     * <p>
     * This is a helper method for the special case where the ordinals mapping in the graph and the RAVV/PQVectors are the same.
     *
     * @param pq           the ProductQuantization to use
     * @param vectorCount  the number of vectors to encode
     * @param ravv         the RandomAccessVectorValues to encode
     * @param simdExecutor the ForkJoinPool to use for SIMD operations
     * @return the PQVectors instance
     */
    public static ImmutablePQVectors encodeAndBuild(ProductQuantization pq, int vectorCount, RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
        return encodeAndBuild(pq, vectorCount, IntUnaryOperator.identity(), ravv, simdExecutor, true);
    }

    /**
     * Build a PQVectors instance from the given RandomAccessVectorValues. The vectors are encoded in parallel
     * and split into chunks to avoid exceeding the maximum array size.
     *
     * @param pq           the ProductQuantization to use
     * @param vectorCount  the number of vectors to encode
     * @param ordinalsMapping the graph ordinals to RAVV mapping, the function should be defined in [0, vectorCount)
     * @param ravv         the RandomAccessVectorValues to encode
     * @param simdExecutor the ForkJoinPool to use for SIMD operations
     * @return the PQVectors instance
     */
    public static ImmutablePQVectors encodeAndBuild(ProductQuantization pq, int vectorCount, IntUnaryOperator ordinalsMapping, RandomAccessVectorValues ravv, ForkJoinPool simdExecutor) {
        return encodeAndBuild(pq, vectorCount, ordinalsMapping, ravv, simdExecutor, false);
    }

    private static ImmutablePQVectors encodeAndBuild(ProductQuantization pq, int vectorCount,
            IntUnaryOperator ordinalsMapping, RandomAccessVectorValues ravv, ForkJoinPool simdExecutor,
            boolean identityMapping) {
        // Validate input ordinals, not output positions; mappings may select or repeat vectors.
        if (log.isDebugEnabled() || System.getProperties().containsKey("VECTOR_DEBUG")) {
            IntStream.range(0, vectorCount).forEach(i ->
                    Objects.checkIndex(ordinalsMapping.applyAsInt(i), ravv.size()));
            log.info("Range check completed for encodeAndBuild with vectorCount={}", vectorCount);
        }

        int compressedDimension = pq.compressedVectorSize();
        PQLayout layout = new PQLayout(vectorCount, compressedDimension);
        final ByteSequence<?>[] chunks = new ByteSequence<?>[layout.totalChunks];
        for (int i = 0; i < layout.fullSizeChunks; i++) {
            chunks[i] = vectorTypeSupport.createByteSequence(layout.fullChunkBytes);
        }
        if (layout.lastChunkVectors > 0) {
            chunks[layout.fullSizeChunks] = vectorTypeSupport.createByteSequence(layout.lastChunkBytes);
        }

        // Encode the vectors in parallel into the compressed data chunks
        // The changes are concurrent, but because they are coordinated and do not overlap, we can use parallel streams
        // and then we are guaranteed safe publication because we join the thread after completion.
        if (!(ravv instanceof BatchedVectorValues) && !ravv.isValueShared()) {
            // In-memory vectors can be held a block at a time without copies, so encode them in blocks: one
            // subspace at a time with the vectors in SIMD lanes.
            var local = ravv.threadLocalSupplier();
            int blocks = (vectorCount + ProductQuantization.ENCODE_BLOCK - 1) / ProductQuantization.ENCODE_BLOCK;
            // row-major codebooks for the block kernel, copied once for this encode and shared by its threads;
            // anisotropic models encode one vector at a time and do not read them
            VectorFloat<?>[] codebooks = pq.anisotropicThreshold > KMeansPlusPlusClusterer.UNWEIGHTED
                                         ? null : pq.rowMajorCodebooks();
            simdExecutor.submit(() -> IntStream.range(0, blocks).parallel().forEach(b -> {
                var values = local.get();
                int first = b * ProductQuantization.ENCODE_BLOCK;
                int count = Math.min(ProductQuantization.ENCODE_BLOCK, vectorCount - first);
                var vectors = new VectorFloat<?>[count];
                var codes = new ByteSequence<?>[count];
                for (int i = 0; i < count; i++) {
                    vectors[i] = values.getVector(ordinalsMapping.applyAsInt(first + i));
                    codes[i] = PQVectors.get(chunks, first + i, layout.fullChunkVectors, pq.getSubspaceCount());
                }
                pq.encodeBlock(vectors, count, codes, codebooks);
            })).join();
            return new ImmutablePQVectors(pq, chunks, vectorCount, layout.fullChunkVectors, false);
        }

        VectorAccess.VectorConsumer encode = (ordinal, vector) -> {
            var slice = PQVectors.get(chunks, ordinal, layout.fullChunkVectors, pq.getSubspaceCount());
            if (vector != null)
                pq.encodeTo(vector, slice);
            else
                slice.zero();
        };
        if (identityMapping)
            VectorAccess.forEach(ravv, vectorCount, simdExecutor, encode);
        else
            VectorAccess.forEach(ravv, vectorCount, ordinalsMapping, simdExecutor, encode);

        return new ImmutablePQVectors(pq, chunks, vectorCount, layout.fullChunkVectors, false);
    }

    @Override
    public void write(IndexWriter out, int version) throws IOException
    {
        // pq codebooks
        pq.write(out, version);

        // compressed vectors: exactly count() codes, so nothing follows them that the header does not count
        int n = count();
        int subspaces = pq.getSubspaceCount();
        out.writeInt(n);
        out.writeInt(subspaces);
        long remaining = (long) n * subspaces;
        for (int i = 0; i < validChunkCount() && remaining > 0; i++) {
            ByteSequence<?> chunk = compressedDataChunks[i];
            if (chunk.length() <= remaining) {
                vectorTypeSupport.writeByteSequence(out, chunk);
                remaining -= chunk.length();
            } else {
                // a growing collection's last chunk has room past its codes: write the codes only, in one call
                writePrefix(out, chunk, (int) remaining);
                remaining = 0;
            }
        }
    }

    /** Writes the first {@code length} bytes of {@code chunk} from its own storage, without copying them. */
    private static void writePrefix(IndexWriter out, ByteSequence<?> chunk, int length) throws IOException {
        Object backing = chunk.get();
        if (backing instanceof byte[]) {
            out.write((byte[]) backing, chunk.offset(), length);
        } else {
            vectorTypeSupport.writeByteSequence(out, chunk.slice(0, length));
        }
    }

    /**
     * Writes as {@link #write(IndexWriter, int)} does, with the code at ordinal {@code newToOld[i]} at position
     * {@code i}, for an index whose ordinals were renumbered as it was written. An entry of
     * {@link OrdinalMapper#OMITTED} marks a hole and gets the all-zero code.
     */
    @Override
    public void write(IndexWriter out, int version, int[] newToOld) throws IOException {
        RenumberedOrder.check(newToOld, count());
        pq.write(out, version);
        int subspaces = pq.getSubspaceCount();
        out.writeInt(newToOld.length);
        out.writeInt(subspaces);
        // Codes are gathered into about 1 MB and written a batch at a time, as the chunks of write(out, version) are,
        // so an unbuffered writer is not called once per code.
        int perBatch = Math.max(1, (1 << 20) / subspaces);
        byte[] batch = new byte[Math.min(newToOld.length, perBatch) * subspaces];
        int filled = 0;
        for (int old : newToOld) {
            int at = filled * subspaces;
            if (old == OrdinalMapper.OMITTED) {
                Arrays.fill(batch, at, at + subspaces, (byte) 0);
            } else {
                ByteSequence<?> chunk = getChunk(old);
                int offset = getOffsetInChunk(old);
                Object backing = chunk.get();
                if (backing instanceof byte[]) {
                    System.arraycopy(backing, chunk.offset() + offset, batch, at, subspaces);
                } else {
                    for (int j = 0; j < subspaces; j++) batch[at + j] = chunk.get(offset + j);
                }
            }
            if (++filled == perBatch) {
                out.write(batch, 0, filled * subspaces);
                filled = 0;
            }
        }
        if (filled > 0) out.write(batch, 0, filled * subspaces);
    }

    /**
     * @return the number of chunks that have actually been allocated ({@code <= compressedDataChunks.length})
     */
    protected abstract int validChunkCount();

    /**
     * We consider two PQVectors equal when their PQs are equal and their compressed data is equal. We ignore the
     * chunking strategy in the comparison since this is an implementation detail.
     * @param o the object to check for equality
     * @return true if the objects are equal, false otherwise
     */
    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;

        PQVectors that = (PQVectors) o;
        if (!Objects.equals(pq, that.pq)) return false;
        if (this.count() != that.count()) return false;
        for (int i = 0; i < this.count(); i++) {
            var thisNode = this.get(i);
            var thatNode = that.get(i);
            if (!thisNode.equals(thatNode)) return false;
        }
        return true;
    }

    @Override
    public int hashCode() {
        int result = 1;
        result = 31 * result + pq.hashCode();
        result = 31 * result + count();

        // We don't use the array structure in the hash code calculation because we allow for different chunking
        // strategies. Instead, we use the first entry in the first chunk to provide a stable hash code.
        for (int i = 0; i < count(); i++)
            result = 31 * result + get(i).hashCode();

        return result;
    }

    @Override
    public ScoreFunction.ApproximateScoreFunction precomputedScoreFunctionFor(VectorFloat<?> q, VectorSimilarityFunction similarityFunction) {
        switch (similarityFunction) {
            case DOT_PRODUCT:
                return new PQDecoder.DotProductDecoder(this, q);
            case EUCLIDEAN:
                return new PQDecoder.EuclideanDecoder(this, q);
            case COSINE:
                return new PQDecoder.CosineDecoder(this, q);
            default:
                throw new IllegalArgumentException("Unsupported similarity function " + similarityFunction);
        }
    }

    /**
     * Reads centroids strided outside builds unless {@code jvector.pq.rowMajorScoreFunction} is set; for many scores
     * per query, use {@link #precomputedScoreFunctionFor}.
     */
    public ScoreFunction.ApproximateScoreFunction scoreFunctionFor(VectorFloat<?> q, VectorSimilarityFunction similarityFunction) {
        VectorFloat<?> centeredQuery = pq.globalCentroid == null ? q : VectorUtil.sub(q, pq.globalCentroid);
        // the row-major codebooks, so each centroid is read in one piece: a build's if live, or made here if enabled
        var layout = ROW_MAJOR_SCORE_FUNCTION ? pq.codebookLayout() : pq.liveCodebookLayout();

        final int subspaceCount = pq.getSubspaceCount();
        switch (similarityFunction) {
            case DOT_PRODUCT:
                return (node2) -> {
                    var encodedChunk = getChunk(node2);
                    var encodedOffset = getOffsetInChunk(node2);
                    // compute the dot product of the query and the codebook centroids corresponding to the encoded points
                    float dp = 0;
                    for (int m = 0; m < subspaceCount; m++) {
                        int centroidIndex = Byte.toUnsignedInt(encodedChunk.get(m + encodedOffset));
                        dp += pq.centroidDotProduct(layout, m, centroidIndex, centeredQuery);
                    }
                    // scale to [0, 1]
                    return (1 + dp) / 2;
                };
            case COSINE:
                float norm1 = VectorUtil.dotProduct(centeredQuery, centeredQuery);
                return (node2) -> {
                    var encodedChunk = getChunk(node2);
                    var encodedOffset = getOffsetInChunk(node2);
                    // compute the dot product of the query and the codebook centroids corresponding to the encoded points
                    float sum = 0;
                    float norm2 = 0;
                    for (int m = 0; m < subspaceCount; m++) {
                        int centroidIndex = Byte.toUnsignedInt(encodedChunk.get(m + encodedOffset));
                        sum += pq.centroidDotProduct(layout, m, centroidIndex, centeredQuery);
                        norm2 += pq.centroidNormSquared(m, centroidIndex);
                    }
                    float cosine = sum / (float) Math.sqrt(norm1 * norm2);
                    // scale to [0, 1]
                    return (1 + cosine) / 2;
                };
            case EUCLIDEAN:
                return (node2) -> {
                    var encodedChunk = getChunk(node2);
                    var encodedOffset = getOffsetInChunk(node2);
                    // compute the euclidean distance between the query and the codebook centroids corresponding to the encoded points
                    float sum = 0;
                    for (int m = 0; m < subspaceCount; m++) {
                        int centroidIndex = Byte.toUnsignedInt(encodedChunk.get(m + encodedOffset));
                        sum += pq.centroidSquareDistance(layout, m, centroidIndex, centeredQuery);
                    }
                    // scale to [0, 1]
                    return 1 / (1 + sum);
                };
            default:
                throw new IllegalArgumentException("Unsupported similarity function " + similarityFunction);
        }
    }

    /**
     * Starts a new diversity prune on this thread: {@link #diversityFunctionFor} may reuse the vectors it decoded
     * within a prune, never across prunes.
     */
    public void beginDiversityPrune() {
        for (int i = 0; i < diversityDecoders.length(); i++) {
            var decoder = diversityDecoders.get(i);
            if (decoder != null) decoder.reset();
        }
    }

    /** The decoder for the similarity, or null when the pair kernel scores these codes. */
    PQDiversityDecoder diversityDecoder(VectorSimilarityFunction similarityFunction) {
        int i = similarityFunction.ordinal();
        var decoder = diversityDecoders.get(i);
        if (decoder != null || (noDiversityDecoder & (1 << i)) != 0) return decoder;
        decoder = PQDiversityDecoder.create(this, similarityFunction);
        if (decoder == null) {
            synchronized (diversityDecoders) {
                noDiversityDecoder |= 1 << i;
            }
        } else if (!diversityDecoders.compareAndSet(i, null, decoder)) {
            // Another thread created one first: share it, so the threads' rows keep one owner.
            decoder = diversityDecoders.get(i);
        }
        return decoder;
    }

    /**
     * {@inheritDoc}
     * <p>
     * <b>May return a function the thread reuses:</b> the thread's next call can repoint it to the new node, so never
     * hold two at once. For example, after {@code a = diversityFunctionFor(5, vsf); b = diversityFunctionFor(9, vsf)},
     * {@code a} may score node 9.
     * <p>
     * For graph construction, which calls it through {@code GraphIndexBuilder} and {@code BuildScoreProvider}: the
     * returned function may reuse vectors decoded earlier in the same diversity prune (see {@link #beginDiversityPrune}).
     * Use it only on the thread that created it, within the current prune, and only until that thread's next call (which
     * may reuse it), and don't change codes ({@code encodeAndSet}, {@code setZero}) during the prune.
     */
    @Override
    public ScoreFunction.ApproximateScoreFunction diversityFunctionFor(int node1, VectorSimilarityFunction similarityFunction) {
        // A build makes one of these per candidate for a few comparisons, so it does no setup: each comparison
        // reads these vectors' centroid-pair table (wide subspaces), rows decoded once per prune (PQDiversityDecoder),
        // or the model's codebooks.
        // The table path is a separate copy of the switch below, so each lambda calls one scorer and stays small
        // enough for the JIT to inline.
        var table = pairTable(similarityFunction);
        if (table != null) {
            return tableDiversityFunctionFor(getChunk(node1), getOffsetInChunk(node1), similarityFunction, table);
        }
        var decoder = diversityDecoder(similarityFunction);
        if (decoder != null) return decoder.scoreFunctionFor(node1);
        var node1Chunk = getChunk(node1);
        var node1Offset = getOffsetInChunk(node1);
        var layout = pq.codebookLayout();
        int clusterCount = pq.getClusterCount();

        switch (similarityFunction) {
            case DOT_PRODUCT:
                return (node2) -> {
                    float dp = VectorUtil.pqCodePairSimilarity(true, layout.codebooks, clusterCount,
                            layout.subspaceOffsets, layout.subspaceWidths, layout.minWidth, layout.maxWidth, layout.dimBase,
                            node1Chunk, node1Offset, getChunk(node2), getOffsetInChunk(node2));
                    // scale to [0, 1]
                    return (1 + dp) / 2;
                };
            case COSINE:
                float norm1 = pq.reconstructedSquaredNorm(node1Chunk, node1Offset);
                return (node2) -> {
                    var node2Chunk = getChunk(node2);
                    var node2Offset = getOffsetInChunk(node2);
                    float sum = VectorUtil.pqCodePairSimilarity(true, layout.codebooks, clusterCount,
                            layout.subspaceOffsets, layout.subspaceWidths, layout.minWidth, layout.maxWidth, layout.dimBase,
                            node1Chunk, node1Offset, node2Chunk, node2Offset);
                    float norm2 = pq.reconstructedSquaredNorm(node2Chunk, node2Offset);
                    float cosine = sum / (float) Math.sqrt(norm1 * norm2);
                    // scale to [0, 1]
                    return (1 + cosine) / 2;
                };
            case EUCLIDEAN:
                return (node2) -> {
                    float sum = VectorUtil.pqCodePairSimilarity(false, layout.codebooks, clusterCount,
                            layout.subspaceOffsets, layout.subspaceWidths, layout.minWidth, layout.maxWidth, layout.dimBase,
                            node1Chunk, node1Offset, getChunk(node2), getOffsetInChunk(node2));
                    // scale to [0, 1]
                    return 1 / (1 + sum);
                };
            default:
                throw new IllegalArgumentException("Unsupported similarity function " + similarityFunction);
        }
    }

    /** The same scores from a centroid-pair table: one lookup per subspace for each pair. */
    private ScoreFunction.ApproximateScoreFunction tableDiversityFunctionFor(ByteSequence<?> node1Chunk, int node1Offset,
                                                                             VectorSimilarityFunction similarityFunction,
                                                                             VectorFloat<?> table) {
        int subspaceCount = pq.getSubspaceCount();
        int clusterCount = pq.getClusterCount();
        switch (similarityFunction) {
            case DOT_PRODUCT:
                return (node2) -> {
                    float dp = VectorUtil.assembleAndSumPQ(table, subspaceCount, node1Chunk, node1Offset,
                            getChunk(node2), getOffsetInChunk(node2), clusterCount);
                    // scale to [0, 1]
                    return (1 + dp) / 2;
                };
            case COSINE:
                // Norms come from the model's centroid norms, as on the codebook path, not from extra table lookups.
                float norm1 = pq.reconstructedSquaredNorm(node1Chunk, node1Offset);
                return (node2) -> {
                    var node2Chunk = getChunk(node2);
                    var node2Offset = getOffsetInChunk(node2);
                    float sum = VectorUtil.assembleAndSumPQ(table, subspaceCount, node1Chunk, node1Offset,
                            node2Chunk, node2Offset, clusterCount);
                    float norm2 = pq.reconstructedSquaredNorm(node2Chunk, node2Offset);
                    float cosine = sum / (float) Math.sqrt(norm1 * norm2);
                    // scale to [0, 1]
                    return (1 + cosine) / 2;
                };
            case EUCLIDEAN:
                return (node2) -> {
                    float sum = VectorUtil.assembleAndSumPQ(table, subspaceCount, node1Chunk, node1Offset,
                            getChunk(node2), getOffsetInChunk(node2), clusterCount);
                    // scale to [0, 1]
                    return 1 / (1 + sum);
                };
            default:
                throw new IllegalArgumentException("Unsupported similarity function " + similarityFunction);
        }
    }

    /**
     * Returns a {@link ByteSequence} for the given ordinal.
     * @param ordinal the vector's ordinal
     * @return the {@link ByteSequence}
     */
    public ByteSequence<?> get(int ordinal) {
        if (ordinal < 0 || ordinal >= count())
            throw new IndexOutOfBoundsException("Ordinal " + ordinal + " out of bounds for vector count " + count());
        return get(compressedDataChunks, ordinal, vectorsPerChunk, pq.getSubspaceCount());
    }

    static ByteSequence<?> get(ByteSequence<?>[] chunks, int ordinal, int vectorsPerChunk, int subspaceCount) {
        int vectorIndexInChunk = ordinal % vectorsPerChunk;
        int start = vectorIndexInChunk * subspaceCount;
        return getChunk(chunks, ordinal, vectorsPerChunk).slice(start, subspaceCount);
    }

    /**
     * Returns a reference to the {@link ByteSequence} containing for the given ordinal. Only intended for use where
     * the caller wants to avoid an allocation for the slice object. After getting the chunk, callers should use the
     * {@link #getOffsetInChunk(int)} method to get the offset of the vector within the chunk and then use the pq's
     * {@link ProductQuantization#getSubspaceCount()} to get the length of the vector.
     * @param ordinal the vector's ordinal
     * @return the {@link ByteSequence} chunk containing the vector
     */
    ByteSequence<?> getChunk(int ordinal) {
        if (ordinal < 0 || ordinal >= count())
            throw new IndexOutOfBoundsException("Ordinal " + ordinal + " out of bounds for vector count " + count());

        return getChunk(compressedDataChunks, ordinal, vectorsPerChunk);
    }

    int getOffsetInChunk(int ordinal) {
        if (ordinal < 0 || ordinal >= count())
            throw new IndexOutOfBoundsException("Ordinal " + ordinal + " out of bounds for vector count " + count());

        int vectorIndexInChunk = ordinal % vectorsPerChunk;
        return vectorIndexInChunk * pq.getSubspaceCount();
    }

    static ByteSequence<?> getChunk(ByteSequence<?>[] chunks, int ordinal, int vectorsPerChunk) {
        int chunkIndex = ordinal / vectorsPerChunk;
        return chunks[chunkIndex];
    }


    VectorFloat<?> borrowPartialSums() {
        return pq.borrowPartialSums();
    }

    VectorFloat<?> partialSquaredMagnitudes() {
        return pq.partialSquaredMagnitudes();
    }

    @Override
    public int getOriginalSize() {
        return pq.originalDimension * Float.BYTES;
    }

    @Override
    public int getCompressedSize() {
        return pq.compressedVectorSize();
    }

    @Override
    public ProductQuantization getCompressor() {
        return pq;
    }

    /** For compaction use. See {@link CompressedVectors#createCompactionStrategy}. */
    @Override
    public QuantizationCompactionStrategy createCompactionStrategy(CompactionContext ctx) {
        ProductQuantization basePQ = this.pq;
        // The merged PQ keeps this threshold, and formats before 3 cannot store one: fail before any work.
        if (ctx.version < 3 && basePQ.getAnisotropicThreshold() != KMeansPlusPlusClusterer.UNWEIGHTED) {
            throw new IllegalArgumentException("A PQ sidecar with an anisotropic threshold needs output version 3 or above, not "
                    + ctx.version);
        }
        io.github.jbellis.jvector.graph.disk.VectorCompressorRetrainer retrainer =
                vsf -> new io.github.jbellis.jvector.graph.disk.PQRetrainer(ctx.sources, ctx.liveNodes, ctx.dimension)
                        .retrain(vsf, basePQ);
        return new io.github.jbellis.jvector.graph.disk.SidecarCompactionStrategy(ctx, this, retrainer);
    }

    /** For compaction use. See {@link CompressedVectors#writeSidecarHeader(IndexWriter, VectorCompressor, int)}. */
    @Override
    @Deprecated
    public void writeSidecarHeader(IndexWriter out, VectorCompressor<?> mergedCompressor, int count) throws IOException {
        writeSidecarHeader(out, mergedCompressor, count, io.github.jbellis.jvector.graph.disk.OnDiskGraphIndex.CURRENT_VERSION);
    }

    /**
     * For compaction use. See {@link CompressedVectors#writeSidecarHeader(IndexWriter, VectorCompressor, int, int)}:
     * the merged PQ is serialized at {@code version}, the output's format version, so a sidecar reads back with the
     * layout of the graph it belongs to (versions 3 and above carry the PQ magic and version; 2 writes the older
     * layout, which cannot hold an anisotropic threshold).
     */
    @Override
    public void writeSidecarHeader(IndexWriter out, VectorCompressor<?> mergedCompressor, int count, int version) throws IOException {
        if (!(mergedCompressor instanceof ProductQuantization)) {
            throw new IllegalArgumentException(
                    "PQVectors sidecar header requires ProductQuantization; got "
                            + mergedCompressor.getClass().getSimpleName());
        }
        ProductQuantization mergedPQ = (ProductQuantization) mergedCompressor;
        mergedPQ.write(out, version);
        out.writeInt(count);
        out.writeInt(mergedPQ.getSubspaceCount());
    }

    /** For compaction use. See {@link CompressedVectors#sidecarVectorsPerChunk}. */
    @Override
    public int sidecarVectorsPerChunk() {
        // Match MutablePQVectors so the on-disk layout is identical to what PQVectors.load reconstructs.
        return 1024;
    }

    /**
     * Retained vector storage, the centroid-pair tables created so far and the compressor's model
     * ({@link ProductQuantization#ramBytesUsed()}). Built-in subclasses cache the storage part.
     */
    @Override
    public long ramBytesUsed() {
        return pq.ramBytesUsed() + storageBytes() + pairTableBytes() + diversityDecoderBytes();
    }

    /** The decode-once diversity scorers' slots and the scorers themselves (their scratch is per thread, not here). */
    protected long diversityDecoderBytes() {
        long bytes = RamUsageEstimator.shallowSizeOf(diversityDecoders)
                + RamUsageEstimator.sizeOfArray(diversityDecoders.length(), RamUsageEstimator.NUM_BYTES_OBJECT_REF);
        for (int i = 0; i < diversityDecoders.length(); i++) {
            var decoder = diversityDecoders.get(i);
            if (decoder != null) bytes += decoder.ramBytesUsed();
        }
        return bytes;
    }

    /**
     * This object, the chunk array and each chunk's {@link ByteSequence#ramBytesUsed()}. Chunks that
     * share backing storage are each charged for it.
     */
    protected long storageBytes() {
        long bytes = RamUsageEstimator.shallowSizeOf(this) + RamUsageEstimator.shallowSizeOf(compressedDataChunks);
        for (var chunk : compressedDataChunks) {
            if (chunk != null) bytes += chunk.ramBytesUsed();
        }
        return bytes;
    }

    @Override
    public String toString() {
        return "PQVectors{" +
                "pq=" + pq +
                ", count=" + count() +
                '}';
    }

    /**
     * Chunk Dimensions and Layout
     * This is emulative of modern Java records, but keeps to J11 standards.
     * This class consolidates the layout calculations for PQ data into one place
     */
    public static class PQLayout {

        /**
         * total number of vectors
         **/
        public final int vectorCount;
        /**
         * total number of chunks, including any partial
         **/
        public final int totalChunks;
        /**
         * total number of fully-filled chunks
         **/
        public final int fullSizeChunks;
        /**
         * number of vectors per fullSize chunk
         **/
        public final int fullChunkVectors;
        /**
         * number of vectors in last partially filled chunk, if any
         **/
        public final int lastChunkVectors;
        /**
         * compressed dimension of vectors
         **/
        public final int compressedDimension;
        /**
         * number of bytes in each fully-filled chunk
         **/
        public final int fullChunkBytes;
        /**
         * number of bytes in the last partially-filled chunk, if any
         **/
        public final int lastChunkBytes;

        public PQLayout(int vectorCount, int compressedDimension) {
            if (vectorCount <= 0) {
                throw new IllegalArgumentException("Invalid vector count " + vectorCount);
            }
            this.vectorCount = vectorCount;

            if (compressedDimension <= 0) {
                throw new IllegalArgumentException("Invalid compressed dimension " + compressedDimension);
            }
            this.compressedDimension = compressedDimension;

            // Get the aligned number of bytes needed to hold a given dimension
            // purely for overflow prevention
            int layoutBytesPerVector = compressedDimension == 1 ? 1 : Integer.highestOneBit(compressedDimension - 1) << 1;
            // truncation welcome here, biasing for smaller chunks
            int addressableVectorsPerChunk = Integer.MAX_VALUE / layoutBytesPerVector;

            fullChunkVectors = Math.min(vectorCount, addressableVectorsPerChunk);
            lastChunkVectors = vectorCount % fullChunkVectors;

            fullChunkBytes = fullChunkVectors * compressedDimension;
            lastChunkBytes = lastChunkVectors * compressedDimension;

            fullSizeChunks = vectorCount / fullChunkVectors;
            totalChunks = fullSizeChunks + (lastChunkVectors == 0 ? 0 : 1);
        }

    }
}
