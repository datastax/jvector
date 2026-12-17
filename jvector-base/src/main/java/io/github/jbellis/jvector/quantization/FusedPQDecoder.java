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

import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.FusedFeature;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.ScratchBuffers;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.agrona.collections.Int2ObjectHashMap;

/**
 * Performs similarity comparisons with compressed vectors without decoding them.
 * These decoders use vectors fused into a graph.
 */
public abstract class FusedPQDecoder implements ScoreFunction.ApproximateScoreFunction {
    protected final ProductQuantization pq;
    Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures;
    protected final VectorFloat<?> query;
    protected final ExactScoreFunction esf;
    // connected to the Graph View by caller
    protected final FusedPQ.PackedNeighbors packedNeighbors;
    // the caller's buffer, or one borrowed for this search when the caller passes none; null once released
    protected ByteSequence<?> neighborCodes;
    private final boolean borrowedNeighborCodes;
    // decoder state: the caller's table, or one borrowed for this search when the caller passes none; null once released
    protected VectorFloat<?> partialSums;
    private final boolean borrowedPartialSums;
    // gather scratch for the decode kernels, borrowed with the table: a search may resume on another thread
    protected int[] gatherScratch = ScratchBuffers.borrowInts(VectorUtil.gatherScratchLength());
    private final Thread owner = Thread.currentThread(); // the thread that borrowed them
    protected final VectorSimilarityFunction vsf;
    protected int origin;

    protected FusedPQDecoder(ProductQuantization pq,
                             Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures,
                             VectorFloat<?> query, FusedPQ.PackedNeighbors packedNeighbors,
                             ByteSequence<?> neighborCodes, VectorFloat<?> partialSums, boolean borrowedPartialSums,
                             ExactScoreFunction esf, VectorSimilarityFunction vsf) {
        this.pq = pq;
        this.hierarchyCachedFeatures = hierarchyCachedFeatures;
        this.query = query;
        this.esf = esf;
        this.packedNeighbors = packedNeighbors;
        this.borrowedNeighborCodes = neighborCodes == null;
        this.neighborCodes = neighborCodes != null ? neighborCodes
                             : ScratchBuffers.borrowBytes(pq.compressedVectorSize() * packedNeighbors.maxDegree());
        this.partialSums = partialSums;
        this.borrowedPartialSums = borrowedPartialSums;
        this.vsf = vsf;
        this.origin = -1;
    }

    /**
     * Fills {@code partialSums} with {@code query}'s per-subspace scores against every codebook entry, the table a
     * decoder for {@code vsf} sums. COSINE fills the dot products, and needs the query's squared magnitude as
     * well, which this returns; for the other functions it returns 0.
     *
     * @param partialSums {@code pq.getSubspaceCount() * pq.getClusterCount()} elements
     */
    public static float fillPartialSums(ProductQuantization pq, VectorFloat<?> query, VectorSimilarityFunction vsf,
                                        VectorFloat<?> partialSums) {
        if (vsf != VectorSimilarityFunction.COSINE) {
            pq.calculateCenteredPartialSums(query, vsf, partialSums);
            return 0.0f;
        }
        VectorFloat<?> center = pq.globalCentroid;
        // the cosine numerator is the same partial sums as DOT_PRODUCT's
        pq.calculateCenteredPartialSums(query, VectorSimilarityFunction.DOT_PRODUCT, partialSums);
        // the subspaces cover the whole vector, so this is the sum of their squared magnitudes
        return center == null ? VectorUtil.dotProduct(query, query) : VectorUtil.squareL2Distance(query, center);
    }

    @Override
    public void release() {
        VectorFloat<?> table = partialSums;
        if (table == null) return;
        partialSums = null;
        ByteSequence<?> codes = neighborCodes;
        neighborCodes = null;
        int[] scratch = gatherScratch;
        gatherScratch = null;
        origin = -1;
        // only to the borrower's free buffers: a thread that closes others' searches would keep their buffers for good
        if (Thread.currentThread() != owner) return;
        if (borrowedPartialSums) ScratchBuffers.giveBack(table);
        ScratchBuffers.giveBack(scratch);
        if (borrowedNeighborCodes) ScratchBuffers.giveBack(codes);
    }

    @Override
    public boolean isReleased() {
        return partialSums == null;
    }

    @Override
    public boolean supportsSimilarityToNeighbors() {
        return true;
    }

    @Override
    public void enableSimilarityToNeighbors(int origin) {
        if (this.origin != origin) {
            this.origin = origin;
            packedNeighbors.readInto(origin, neighborCodes);
        }
    }

    @Override
    public float similarityTo(int node2) {
        if (!hierarchyCachedFeatures.containsKey(node2)) {
            throw new IllegalArgumentException("Node " + node2 + " is not in the hierarchy");
        }

        var code2 = (FusedPQ.FusedPQInlineSource) hierarchyCachedFeatures.get(node2);
        float sim = VectorUtil.assembleAndSum(partialSums, pq.getClusterCount(), code2.getCode(), 0, code2.getCode().length(), gatherScratch);
        return distanceToScore(sim);
    }

    @Override
    public float similarityToNeighbor(int origin, int neighborIndex) {
        if (this.origin != origin) {
            throw new IllegalArgumentException("origin must be the same as the origin used to enable similarityToNeighbor");
        }
        int position = neighborIndex * pq.getSubspaceCount();
        float sim = VectorUtil.assembleAndSum(partialSums, pq.getClusterCount(), neighborCodes, position, pq.getSubspaceCount(), gatherScratch);
        return distanceToScore(sim);
    }

    protected abstract float distanceToScore(float distance);

    static class DotProductDecoder extends FusedPQDecoder {
        public DotProductDecoder(FusedPQ.PackedNeighbors neighbors, ProductQuantization pq,
                                 Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures,
                                 VectorFloat<?> query, ByteSequence<?> neighborCodes, VectorFloat<?> partialSums,
                                 boolean borrowedPartialSums, ExactScoreFunction esf) {
            super(pq, hierarchyCachedFeatures, query, neighbors, neighborCodes, partialSums, borrowedPartialSums, esf,
                    VectorSimilarityFunction.DOT_PRODUCT);
        }

        @Override
        protected float distanceToScore(float distance) {
            return (distance + 1) / 2;
        }

        /** PQ scores the centered query against centered reconstructions, so their lengths bound the score. */
        @Override
        public float dotProductBound() {
            var center = pq.globalCentroid;
            double squared = VectorUtil.dotProduct(query, query);
            if (center != null) {
                squared += VectorUtil.dotProduct(center, center) - 2.0 * VectorUtil.dotProduct(query, center);
            }
            return (float) Math.sqrt(Math.max(0.0, squared)) * pq.maxEncodedNorm();
        }
    }

    static class EuclideanDecoder extends FusedPQDecoder {
        public EuclideanDecoder(FusedPQ.PackedNeighbors neighbors, ProductQuantization pq,
                                Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures,
                                VectorFloat<?> query, ByteSequence<?> neighborCodes, VectorFloat<?> partialSums,
                                boolean borrowedPartialSums, ExactScoreFunction esf) {
            super(pq, hierarchyCachedFeatures, query, neighbors, neighborCodes, partialSums, borrowedPartialSums, esf,
                    VectorSimilarityFunction.EUCLIDEAN);
        }

        @Override
        protected float distanceToScore(float distance) {
            return 1 / (1 + distance);
        }
    }


    // CosineDecoder differs from DotProductDecoder/EuclideanDecoder because there are two different tables of fragments to sum: query to codebook entry dot products,
    // and codebook entry to codebook entry dot products. The latter can be calculated once per ProductQuantization.
    static class CosineDecoder extends FusedPQDecoder {
        private final float queryMagnitudeSquared;
        private final VectorFloat<?> partialSquaredMagnitudes;

        protected CosineDecoder(FusedPQ.PackedNeighbors neighbors, ProductQuantization pq,
                                Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures,
                                VectorFloat<?> query, ByteSequence<?> neighborCodes, VectorFloat<?> partialSums,
                                boolean borrowedPartialSums, float queryMagnitudeSquared, ExactScoreFunction esf) {
            super(pq, hierarchyCachedFeatures, query, neighbors, neighborCodes, partialSums, borrowedPartialSums, esf,
                    VectorSimilarityFunction.COSINE);

            // this part is not query-dependent: the model keeps it
            partialSquaredMagnitudes = pq.partialSquaredMagnitudes();

            this.queryMagnitudeSquared = queryMagnitudeSquared;
        }

        @Override
        public float similarityTo(int node2) {
            if (!hierarchyCachedFeatures.containsKey(node2)) {
                throw new IllegalArgumentException("Node " + node2 + " is not in the hierarchy");
            }

            var code2 = (FusedPQ.FusedPQInlineSource) hierarchyCachedFeatures.get(node2);
            float cos = VectorUtil.pqDecodedCosineSimilarity(code2.getCode(), 0, pq.getSubspaceCount(), pq.getClusterCount(), partialSums, partialSquaredMagnitudes, queryMagnitudeSquared, gatherScratch);
            return distanceToScore(cos);
        }

        @Override
        public float similarityToNeighbor(int origin, int neighborIndex) {
            if (this.origin != origin) {
                throw new IllegalArgumentException("origin must be the same as the origin used to enable similarityToNeighbor");
            }
            int position = neighborIndex * pq.getSubspaceCount();
            float cos = VectorUtil.pqDecodedCosineSimilarity(neighborCodes, position, pq.getSubspaceCount(), pq.getClusterCount(), partialSums, partialSquaredMagnitudes, queryMagnitudeSquared, gatherScratch);
            return distanceToScore(cos);
        }


        protected float distanceToScore(float distance) {
            return (1 + distance) / 2;
        };
    }

    /**
     * A decoder for {@code query}, filling a table borrowed for this search; {@link #release()} gives it back.
     *
     * @param results unused
     */
    public static FusedPQDecoder newDecoder(FusedPQ.PackedNeighbors neighbors, ProductQuantization pq,
                                            Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures, VectorFloat<?> query,
                                            ByteSequence<?> reusableNeighborCodes, VectorFloat<?> results,
                                            VectorSimilarityFunction similarityFunction, ExactScoreFunction esf) {
        var partialSums = pq.borrowPartialSums();
        float queryMagnitudeSquared = fillPartialSums(pq, query, similarityFunction, partialSums);
        return create(neighbors, pq, hierarchyCachedFeatures, query, partialSums, true, queryMagnitudeSquared,
                reusableNeighborCodes, similarityFunction, esf);
    }

    /**
     * A decoder over a table {@link #fillPartialSums} filled for {@code query} and {@code similarityFunction}. The
     * decoder reads the table and the query as they are, so they must stay unchanged while it is in use; the table
     * stays the caller's.
     */
    public static FusedPQDecoder newDecoder(FusedPQ.PackedNeighbors neighbors, ProductQuantization pq,
                                            Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures, VectorFloat<?> query,
                                            VectorFloat<?> partialSums, float queryMagnitudeSquared,
                                            ByteSequence<?> reusableNeighborCodes,
                                            VectorSimilarityFunction similarityFunction, ExactScoreFunction esf) {
        return create(neighbors, pq, hierarchyCachedFeatures, query, partialSums, false, queryMagnitudeSquared,
                reusableNeighborCodes, similarityFunction, esf);
    }

    private static FusedPQDecoder create(FusedPQ.PackedNeighbors neighbors, ProductQuantization pq,
                                         Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyCachedFeatures,
                                         VectorFloat<?> query, VectorFloat<?> partialSums, boolean borrowedPartialSums,
                                         float queryMagnitudeSquared, ByteSequence<?> reusableNeighborCodes,
                                         VectorSimilarityFunction similarityFunction, ExactScoreFunction esf) {
        switch (similarityFunction) {
            case DOT_PRODUCT:
                return new DotProductDecoder(neighbors, pq, hierarchyCachedFeatures, query, reusableNeighborCodes,
                        partialSums, borrowedPartialSums, esf);
            case EUCLIDEAN:
                return new EuclideanDecoder(neighbors, pq, hierarchyCachedFeatures, query, reusableNeighborCodes,
                        partialSums, borrowedPartialSums, esf);
            case COSINE:
                return new CosineDecoder(neighbors, pq, hierarchyCachedFeatures, query, reusableNeighborCodes, partialSums,
                        borrowedPartialSums, queryMagnitudeSquared, esf);
            default:
                throw new IllegalArgumentException("Unsupported similarity function: " + similarityFunction);
        }
    }
}
