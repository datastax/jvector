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

import java.nio.ByteOrder;

/**
 * Exact scores against a node whose vector is stored in place, for a diversity check: the node and each other node
 * with an address are both read where they are stored, so a check copies no vector. A node without an address (for
 * example one still being inserted) is read through the source and scored against the stored node in place; the
 * similarities are symmetric, so the score is the one the copy path would give.
 */
final class InPlacePairScoreFunction implements ScoreFunction.ExactScoreFunction {
    private final long address1;
    private final InPlaceVectorValues values;
    private final VectorSimilarityFunction similarityFunction;
    private final ByteOrder order;
    private final int dimension;

    InPlacePairScoreFunction(long address1, InPlaceVectorValues values, VectorSimilarityFunction similarityFunction,
                             ByteOrder order) {
        this.address1 = address1;
        this.values = values;
        this.similarityFunction = similarityFunction;
        this.order = order;
        this.dimension = values.dimension();
    }

    @Override
    public float similarityTo(int node2) {
        long address2 = values.storedAddress(node2);
        if (address2 <= 0) return unstored(node2);
        return similarityFunction.compare(address1, address2, order, dimension);
    }

    // A node2 without an address: its vector from the source against the stored node, kept out of the hot method.
    private float unstored(int node2) {
        return similarityFunction.compare(values.getVector(node2), address1, order);
    }
}
