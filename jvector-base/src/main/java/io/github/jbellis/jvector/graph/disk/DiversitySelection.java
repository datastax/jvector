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

import io.github.jbellis.jvector.graph.NodeArray;
import io.github.jbellis.jvector.graph.diversity.VamanaDiversityProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.DocIdSetIterator;
import io.github.jbellis.jvector.util.FixedBitSet;
import io.github.jbellis.jvector.util.NumericUtils;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import org.agrona.collections.LongHashSet;

import java.util.Arrays;

/**
 * The merge's diversity selection, run through the graph builder's {@link VamanaDiversityProvider} over a node's
 * gathered candidates: the candidates, ordered by their exact scores and with duplicates of one (source, node)
 * dropped, are the provider's node array; its score function compares the candidates' vectors; the pruning rule, its
 * alpha ladder and its sign-aware threshold are the builder's. One departure, kept from the merge's own rule: a
 * candidate whose vector was decoded from its wide code is thresholded with its decoded score (the reconstruction,
 * centroid included, against the base vector) rather than its exact one, so both sides of the pruning inequality
 * carry the code's bias (symmetric quantization reads similarities low, and an exact threshold would under-prune).
 * The selected candidates come out in score order, as the builder keeps them. One instance per thread; the candidate
 * arrays are the caller's.
 */
final class DiversitySelection {
    private final VectorSimilarityFunction vsf;
    private final VectorFloat<?>[] candVec;
    private final VamanaDiversityProvider onVectors;
    private final NodeArray candidates;
    private final FixedBitSet chosen;
    private final LongHashSet seen = new LongHashSet();
    private final float[] thresholds;
    private final float[] thresholdsByCandidate;
    private final long[] order;     // candidates by descending score: (sortable -score) << 32 | index; then the survivors' indexes

    DiversitySelection(VectorSimilarityFunction vsf, float alpha, VectorFloat<?>[] candVec) {
        this.vsf = vsf;
        this.candVec = candVec;
        // one score function per candidate slot, made once: the provider asks for a candidate's function on every
        // diversity test, and a function made per ask was a few thousand allocations per node
        ScoreFunction.ExactScoreFunction[] scorers = new ScoreFunction.ExactScoreFunction[candVec.length];
        for (int ci = 0; ci < scorers.length; ci++) {
            final int c = ci;
            scorers[ci] = other -> vsf.compare(candVec[c], candVec[other]);
        }
        this.onVectors = new VamanaDiversityProvider(ci -> scorers[ci], alpha);
        this.candidates = new NodeArray(candVec.length);
        this.chosen = new FixedBitSet(candVec.length);
        this.thresholds = new float[candVec.length];
        this.thresholdsByCandidate = new float[candVec.length];
        this.order = new long[candVec.length];
    }

    /**
     * Selects up to {@code maxDegree} diverse candidates among the first {@code candSize} (vectors in candVec,
     * identities in candSrc/candNode, exact scores in candScore; {@code decoded[i]}, when given, marks a vector
     * decoded from a code, thresholded with its score against {@code query}). Writes the selected candidate indexes,
     * in score order, to {@code out} and returns how many.
     */
    int select(int[] candSrc, int[] candNode, float[] candScore, boolean[] decoded, VectorFloat<?> query,
               int candSize, int maxDegree, int[] out) {
        if (candSize == 0) return 0;
        float[] byCandidate = null;
        if (decoded != null) {
            byCandidate = thresholdsByCandidate;
            for (int ci = 0; ci < candSize; ci++) {
                byCandidate[ci] = decoded[ci] ? vsf.compare(candVec[ci], query) : candScore[ci];
            }
        }
        return select(candSrc, candNode, candScore, byCandidate, onVectors, candSize, maxDegree, out);
    }

    /**
     * The selection with the caller's provider and thresholds: {@code provider} compares candidates by index (its
     * score function for candidate i scores the other candidates), {@code thresholdByCandidate[i]} is candidate i's
     * pruning threshold (null: its score). The compactor's ASH path passes the symmetric scorer over the candidates'
     * codes and the asymmetric scores of the node against them.
     */
    int select(int[] candSrc, int[] candNode, float[] candScore, float[] thresholdByCandidate, VamanaDiversityProvider provider,
               int candSize, int maxDegree, int[] out) {
        if (candSize == 0) return 0;
        for (int i = 0; i < candSize; i++) {
            order[i] = ((long) NumericUtils.floatToSortableInt(-candScore[i]) << 32) | i;
        }
        Arrays.sort(order, 0, candSize);
        candidates.clear();
        seen.clear();
        int n = 0;
        for (int i = 0; i < candSize; i++) {
            int ci = (int) order[i];
            if (!seen.add(((long) candSrc[ci] << 32) | (candNode[ci] & 0xFFFFFFFFL))) continue;
            candidates.addInOrder(ci, candScore[ci]);
            thresholds[n] = thresholdByCandidate == null ? candScore[ci] : thresholdByCandidate[ci];
            order[n++] = ci;
        }
        chosen.clear(0, chosen.length());
        provider.retainDiverse(candidates, thresholdByCandidate == null ? null : thresholds, maxDegree, 0, chosen);
        int k = 0;
        for (int i = chosen.nextSetBit(0); i != DocIdSetIterator.NO_MORE_DOCS && i < n; i = chosen.nextSetBit(i + 1)) {
            out[k++] = (int) order[i];
        }
        return k;
    }

    long ramBytesUsed() {
        return RamUsageEstimator.shallowSizeOf(this) + NodeArray.ramBytesUsed(candVec.length) + chosen.ramBytesUsed()
                + RamUsageEstimator.sizeOf(thresholds) + RamUsageEstimator.sizeOf(thresholdsByCandidate) + RamUsageEstimator.sizeOf(order);
    }
}
