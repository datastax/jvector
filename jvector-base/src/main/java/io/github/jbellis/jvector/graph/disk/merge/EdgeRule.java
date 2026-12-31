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

package io.github.jbellis.jvector.graph.disk.merge;

/**
 * Which candidates may become a node's edges: the diversity rule of RobustPrune, on distances. A candidate is dropped if
 * an edge already chosen is closer to it than the node is by more than a factor of alpha, since a search gets to it
 * through that edge. {@link WorkingCodes} give distances for every similarity, so there is one rule for all.
 */
final class EdgeRule {
    private static final float STEP = 0.2f;

    final WorkingCodes codes;
    private final float alpha;
    private final boolean diverse;

    /** @param diverse false to keep the nearest candidates whatever their direction, to measure what the rule is worth */
    EdgeRule(WorkingCodes codes, float alpha, boolean diverse) {
        if (!(alpha > 0)) throw new IllegalArgumentException("alpha must be positive: " + alpha);
        this.codes = codes;
        this.alpha = alpha;
        this.diverse = diverse;
    }

    /**
     * Whether to drop a candidate at squared distance {@code toNode} from the node and {@code toChosen} from the nearest
     * edge chosen, in the round for {@code a}.
     */
    boolean drops(float toChosen, float toNode, float a) {
        return diverse && toChosen * a * a < toNode;
    }

    /** The next round after {@code a}, the first being 1, or 0 after the last: alpha is raised by steps, so that nearer candidates come first. */
    float next(float a) {
        return a < alpha - 1e-6f ? Math.min(alpha, a + STEP) : 0;
    }

    /** The largest a. */
    float last() {
        return Math.max(1, alpha);
    }

    /** {@link #drops} for scores: the score with an edge above which a candidate that scores {@code score} with the node is dropped. */
    float threshold(float score, float a) {
        return diverse ? codes.score(codes.distance(score) / (a * a)) : Float.POSITIVE_INFINITY;
    }
}
