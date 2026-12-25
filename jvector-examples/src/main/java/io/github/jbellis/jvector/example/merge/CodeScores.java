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
package io.github.jbellis.jvector.example.merge;

import io.github.jbellis.jvector.graph.similarity.BuildScoreProvider;
import io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.graph.similarity.SearchScoreProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

/** Scores nodes by their {@link WorkingCodes}, on the scale {@link DiversitySelector} uses. A score function is for one thread. */
final class CodeScores implements BuildScoreProvider {
    interface Codes {
        /** The array that holds the code of {@code node}, which must be in memory. */
        byte[] array(int node);

        int offset(int node);
    }

    private final WorkingCodes working;
    private final Codes codes;

    CodeScores(WorkingCodes working, Codes codes) {
        this.working = working;
        this.codes = codes;
    }

    ScoreFunction.ExactScoreFunction scoreFunctionFor(int node) {
        var one = working.rows(1);
        one.set(0, codes.array(node), codes.offset(node));
        return other -> DiversitySelector.similarity(one.distance(0, codes.array(other), codes.offset(other)));
    }

    @Override
    public boolean isExact() {
        return true;
    }

    @Override
    public SearchScoreProvider searchProviderFor(int node) {
        return new DefaultSearchScoreProvider(scoreFunctionFor(node));
    }

    @Override
    public SearchScoreProvider diversityProviderFor(int node) {
        return searchProviderFor(node);
    }

    @Override
    public ScoreFunction diversityScoreFunctionFor(int node) {
        return scoreFunctionFor(node);
    }

    @Override
    public SearchScoreProvider searchProviderFor(VectorFloat<?> vector) {
        throw new UnsupportedOperationException();
    }

    @Override
    public VectorFloat<?> approximateCentroid() {
        throw new UnsupportedOperationException();
    }
}
