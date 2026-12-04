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
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.ByteOrder;

/**
 * Exact scores against a node whose vector is stored in place, for a diversity check: the node and each other node
 * with an address are both read where they are stored, so a check copies no vector. A node without an address is
 * scored against a copy of the first node's vector, read once from a separate view of the source (as the value-shared
 * build score functions do), so the two reads cannot overwrite each other.
 */
final class InPlacePairScoreFunction implements ScoreFunction.ExactScoreFunction {
    private final long address1;
    private final int node1;
    private final InPlaceVectorValues values;
    private final RandomAccessVectorValues anchorSource;
    private final VectorSimilarityFunction similarityFunction;
    private final ByteOrder order;
    private final int dimension;
    private VectorFloat<?> anchorCopy;

    InPlacePairScoreFunction(int node1, long address1, InPlaceVectorValues values, RandomAccessVectorValues anchorSource,
                             VectorSimilarityFunction similarityFunction, ByteOrder order) {
        this.node1 = node1;
        this.address1 = address1;
        this.values = values;
        this.anchorSource = anchorSource;
        this.similarityFunction = similarityFunction;
        this.order = order;
        this.dimension = values.dimension();
    }

    @Override
    public float similarityTo(int node2) {
        long address2 = values.storedAddress(node2);
        if (address2 <= 0) return copied(node2);
        return similarityFunction.compare(address1, address2, order, dimension);
    }

    // A node2 without an address: the copy path, kept out of the hot method.
    private float copied(int node2) {
        var anchor = anchorCopy;
        if (anchor == null) {
            anchorCopy = anchor = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(dimension);
            anchorSource.getVectorInto(node1, anchor, 0);
        }
        return similarityFunction.compare(anchor, values.getVector(node2));
    }
}
