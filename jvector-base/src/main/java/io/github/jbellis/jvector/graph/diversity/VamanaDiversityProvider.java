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

package io.github.jbellis.jvector.graph.diversity;

import io.github.jbellis.jvector.annotations.VisibleForTesting;
import io.github.jbellis.jvector.graph.NodeArray;
import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.util.BitSet;
import io.github.jbellis.jvector.util.DocIdSetIterator;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;

import static java.lang.Math.min;

public class VamanaDiversityProvider implements DiversityProvider {
    /** System property enabling single-pass pruning at {@link #alpha} instead of multi-pass relaxation from 1.0. */
    public static final String SINGLE_PASS_PROPERTY = "jvector.diversity.singlePass";

    /** the diversity threshold; 1.0 is equivalent to HNSW; Vamana uses 1.2 or more */
    public final float alpha;

    /** used to compute diversity */
    public final BuildScoreProvider scoreProvider;

    private final boolean singlePass;
    private final VectorSimilarityFunction vsf;
    private final ByteVectorSimilarityFunction bvsf;

    /** Create a new diversity provider */
    public VamanaDiversityProvider(BuildScoreProvider scoreProvider, float alpha) {
        this(scoreProvider, alpha, Boolean.getBoolean(SINGLE_PASS_PROPERTY));
    }

    /** Create a new diversity provider, optionally pruning in a single pass at {@code alpha}. */
    public VamanaDiversityProvider(BuildScoreProvider scoreProvider, float alpha, boolean singlePass) {
        this.scoreProvider = scoreProvider;
        this.alpha = alpha;
        this.singlePass = singlePass;
        this.vsf = scoreProvider.similarityFunction();
        this.bvsf = scoreProvider.byteSimilarityFunction();
    }

    /**
     * Update `selected` with the diverse members of `neighbors`.  `neighbors` is not modified
     * It assumes that the i-th neighbor with 0 {@literal <=} i {@literal <} diverseBefore is already diverse.
     * @return the fraction of short edges (neighbors within alpha=1.0)
     */
    public double retainDiverse(NodeArray neighbors, int maxDegree, int diverseBefore, BitSet selected) {
        scoreProvider.beginDiversityPrune();
        for (int i = 0; i < min(diverseBefore, maxDegree); i++) {
            selected.set(i);
        }

        int nSelected = diverseBefore;
        double shortEdges = Double.NaN;
        // add diverse candidates, gradually increasing alpha to the threshold
        // (so that the nearest candidates are prioritized), unless singlePass is set
        float currentAlpha = singlePass ? alpha : 1.0f;
        while (nSelected < maxDegree) {
            for (int i = diverseBefore; i < neighbors.size() && nSelected < maxDegree; i++) {
                if (selected.get(i)) {
                    continue;
                }

                int cNode = neighbors.getNode(i);
                float cScore = neighbors.getScore(i);
                var sf = scoreProvider.diversityScoreFunctionFor(cNode);
                if (isDiverse(cNode, cScore, neighbors, sf, selected, currentAlpha)) {
                    selected.set(i);
                    nSelected++;
                }
            }

            if (currentAlpha == 1.0f) {
                // this isn't threadsafe, but (for now) we only care about the result after calling cleanup(),
                // when we don't have to worry about concurrent changes
                shortEdges = nSelected / (float) maxDegree;
            }

            if (!(currentAlpha < alpha - 1e-6f)) {
                break;
            }
            currentAlpha = min(alpha, currentAlpha + 0.2f);
        }
        return shortEdges;
    }

    /**
     * The similarity to a selected neighbor above which a candidate scoring {@code score} is pruned under
     * {@link VectorSimilarityFunction#DOT_PRODUCT}. Public so tests and callers without a provider can share it.
     */
    @VisibleForTesting
    public static float diversityThreshold(float score, float alpha) {
        return diversityThreshold(score, alpha, VectorSimilarityFunction.DOT_PRODUCT, null);
    }

    /** Metric-aware diversity threshold for float similarity {@code vsf} (defaults to {@code DOT_PRODUCT} if null). */
    public static float diversityThreshold(float score, float alpha, VectorSimilarityFunction vsf) {
        return diversityThreshold(score, alpha, vsf, null);
    }

    /** Metric-aware diversity threshold for {@code scoreProvider} (float or int8 similarity). */
    public static float diversityThreshold(float score, float alpha, BuildScoreProvider scoreProvider) {
        return diversityThreshold(score, alpha, scoreProvider.similarityFunction(), scoreProvider.byteSimilarityFunction());
    }

    private static float diversityThreshold(float score, float alpha,
                                            VectorSimilarityFunction vsf, ByteVectorSimilarityFunction bvsf) {
        if (!(alpha > 1.0f) || Float.isNaN(score)) {
            return score;
        }
        if (vsf == VectorSimilarityFunction.EUCLIDEAN || bvsf == ByteVectorSimilarityFunction.EUCLIDEAN) {
            return (score > 0.0f && score < 1.0f)
                    ? score / (score + (1.0f - score) / (alpha * alpha))
                    : score;
        }
        if (bvsf == ByteVectorSimilarityFunction.DOT_PRODUCT) {
            if (score >= 1.0f) {
                return 1.0f + (score - 1.0f) * alpha;
            }
            return score > 0.0f ? score / (score + (1.0f - score) / alpha) : score;
        }
        if (vsf == VectorSimilarityFunction.COSINE || bvsf == ByteVectorSimilarityFunction.COSINE) {
            return score < 1.0f ? score + (1.0f - 1.0f / (alpha * alpha)) * (1.0f - score) : score;
        }
        // DOT_PRODUCT (or unspecified): [0, 1] maps to unit-sphere chord distance; outside [0, 1] is non-unit dot
        if (score < 0.0f) {
            return score / alpha;
        }
        return score <= 1.0f
                ? score + (1.0f - 1.0f / (alpha * alpha)) * (1.0f - score)
                : score * alpha;
    }

    // is the candidate node with the given score closer to the base node than it is to any of the
    // already-selected neighbors
    private boolean isDiverse(int node, float score, NodeArray others, ScoreFunction sf, BitSet selected, float alpha) {
        assert others.size() > 0;

        float threshold = diversityThreshold(score, alpha, vsf, bvsf);
        for (int i = selected.nextSetBit(0); i != DocIdSetIterator.NO_MORE_DOCS; i = selected.nextSetBit(i + 1)) {
            int otherNode = others.getNode(i);
            if (node == otherNode) {
                break;
            }
            if (sf.similarityTo(otherNode) > threshold) {
                return false;
            }
        }
        return true;
    }
}
