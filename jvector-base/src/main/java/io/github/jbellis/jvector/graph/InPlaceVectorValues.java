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

package io.github.jbellis.jvector.graph;

import io.github.jbellis.jvector.annotations.Experimental;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.nio.ByteOrder;

/**
 * Float vectors that can be scored where they are stored, in native memory, without copying them out first.
 * <p>
 * Where the vector provider scores stored vectors
 * ({@link io.github.jbellis.jvector.vector.VectorUtil#supportsInPlaceScoring()}: the Panama and native providers on
 * Java 22 and later, with native access enabled), exact score functions over this source read each vector at
 * {@link #storedAddress}. A vector without an address, and every vector on other providers, is read with
 * {@link #getVector} or {@link #getVectorInto} as for any other source.
 * <p>
 * {@link #storedByteOrder} and {@link #storedAddress} must be safe to call from any thread, on this source and on
 * its copies, while other threads read vectors.
 */
@Experimental
public interface InPlaceVectorValues extends RandomAccessVectorValues {
    /**
     * The byte order of every stored vector's floats. Score functions read it once, when they are created, so it
     * must not change.
     */
    ByteOrder storedByteOrder();

    /**
     * The native address of the first float of {@code node}'s vector: {@code 4 * dimension()} contiguous bytes in
     * {@link #storedByteOrder}, with no alignment required. Returns 0 (or any value of 0 or less) when this vector
     * must be read with {@link #getVector} or {@link #getVectorInto} instead, for example because it is not yet in
     * native memory.
     * <p>
     * Lifetime: an address must stay valid, with the same contents, until every score function and every background
     * task using this source has finished. Score functions never outlive the search or insertion that created them,
     * so the caller may free or reuse the memory once the builds and searches over this source have completed.
     *
     * @param node a valid ordinal, &ge; 0 and &lt; {@link #size()}
     */
    long storedAddress(int node);

    /** Copies are in-place sources too, so the score functions of thread-local copies read in place. */
    @Override
    InPlaceVectorValues copy();

    /**
     * {@link RandomAccessVectorValues#similarityTo}, with each node's vector read in place where it has an address and
     * the provider scores in place; otherwise exactly that method.
     */
    @Override
    default void similarityTo(VectorFloat<?> query, VectorSimilarityFunction vsf, int[] nodes, int count, float[] results) {
        if (!VectorUtil.supportsInPlaceScoring()) {
            RandomAccessVectorValues.super.similarityTo(query, vsf, nodes, count, results);
            return;
        }
        InPlaceBulkScoring.score(this, query, vsf, nodes, count, results);
    }

    /**
     * {@link RandomAccessVectorValues#rerankerFor}, with each node's vector read in place where it has an address and
     * the provider scores in place; otherwise exactly that method's function. The resulting function is NOT
     * thread-safe.
     */
    @Override
    default ScoreFunction.ExactScoreFunction rerankerFor(VectorFloat<?> queryVector, VectorSimilarityFunction vsf) {
        if (!VectorUtil.supportsInPlaceScoring()) {
            return RandomAccessVectorValues.super.rerankerFor(queryVector, vsf);
        }
        ByteOrder order = storedByteOrder();
        return new ScoreFunction.ExactScoreFunction() {
            private final VectorFloat<?> scratch = vts.createFloatVector(dimension());

            @Override
            public float similarityTo(int node2) {
                long address = storedAddress(node2);
                if (address <= 0) return copied(node2);
                return vsf.compare(queryVector, address, order);
            }

            // A vector without an address: today's copy path, kept out of the hot method.
            private float copied(int node2) {
                getVectorInto(node2, scratch, 0);
                return vsf.compare(queryVector, scratch);
            }
        };
    }
}
