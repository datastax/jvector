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

package io.github.jbellis.jvector.graph.similarity;

import io.github.jbellis.jvector.graph.InPlaceVectorValues;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.ByteOrder;

/**
 * {@link VectorValuesScoreFunction} for an {@link InPlaceVectorValues}: each node's vector is read in place at its
 * stored address, or through {@link InPlaceVectorValues#getVector} when it has none. A batch of nodes is scored by
 * the source's {@link InPlaceVectorValues#similarityTo(VectorFloat, VectorSimilarityFunction, int[], int, float[])}.
 * <p>
 * Threadsafe, as the source's {@code storedAddress} and {@code getVector} are.
 */
final class InPlaceValuesScoreFunction implements ScoreFunction.ExactScoreFunction {
    final VectorFloat<?> vector;
    final VectorSimilarityFunction similarityFunction;
    final InPlaceVectorValues values;
    final ByteOrder order;

    InPlaceValuesScoreFunction(VectorFloat<?> vector, VectorSimilarityFunction similarityFunction,
                               InPlaceVectorValues values, ByteOrder order) {
        this.vector = vector;
        this.similarityFunction = similarityFunction;
        this.values = values;
        this.order = order;
    }

    @Override
    public float similarityTo(int node2) {
        long address = values.storedAddress(node2);
        if (address <= 0) return copied(node2);
        return similarityFunction.compare(vector, address, order);
    }

    // A vector without an address: VectorValuesScoreFunction's read, kept out of the hot method.
    private float copied(int node2) {
        return similarityFunction.compare(vector, values.getVector(node2));
    }

    @Override
    public boolean supportsBatchScoring() {
        return true;
    }

    @Override
    public void similarityTo(int[] nodes, int count, float[] results) {
        values.similarityTo(vector, similarityFunction, nodes, count, results);
    }
}
