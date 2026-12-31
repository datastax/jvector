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

import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;

/**
 * The compact code of a vector that the merge works on, fitted to a sample. The merge stores codes in its records,
 * copies them from interval to interval and chooses every edge by their distances, and knows nothing else about them.
 * It need not be a code the merged index stores.
 * <p>
 * A distance is an estimate of a squared Euclidean distance, and orders pairs as the index's similarity does, reversed:
 * of the vectors themselves for EUCLIDEAN, and of the vectors at unit length for COSINE. For DOT_PRODUCT it is that of the
 * vectors with a coordinate added that gives all of them the length M of the longest, which is 2 (M&sup2; - a.b); for unit
 * vectors nothing is added. So whatever the similarity, and whether or not the vectors are normalized, rules on distances apply.
 */
interface WorkingCodes {
    /** A sort of code before it is fitted, which is all that planning a merge's memory needs. */
    interface Kind {
        /** The size of every code. */
        int bytes(int dimension);

        /** What {@link #fit} holds, the sample's blocks aside, and what the fitted code then keeps. */
        long fitBytes(int dimension, int sample);

        long modelBytes(int dimension);

        WorkingCodes fit(Sample sample, VectorSimilarityFunction similarity) throws IOException;
    }

    /** Full-precision vectors that are read again for each scan, never all held. */
    interface Sample {
        /** Vectors per block; the last may have fewer. */
        int BLOCK = 256;

        interface Consumer {
            /** Receives a block whose first vector is number {@code first} of the sample; the vectors are reused after. */
            void accept(int first, VectorFloat<?>[] vectors, int count);
        }

        int size();

        int dimension();

        /** Passes every block to {@code consumer}, several at once. */
        void scan(Consumer consumer) throws IOException;
    }

    int bytes();

    /** The index's similarity score of two vectors at {@code distance}, on JVector's scale. */
    float score(float distance);

    /** The distance that has {@code score}. */
    float distance(float score);

    /**
     * The codes to cluster the vectors by, of the same size. They are others where these are for dot products of vectors
     * of different lengths: then clusters are of directions, or the long vectors would be nearest to everything.
     */
    default WorkingCodes placing() {
        return this;
    }

    /**
     * What a code may need to know the largest of over all vectors, not only the sample's: for dot products, the squared
     * length. 0 if nothing.
     */
    default float extent(VectorFloat<?> vector) {
        return 0;
    }

    /** These codes for when the largest {@link #extent} is known. Codes written before have to be {@link #adjust adjusted}, once each. */
    default WorkingCodes extended(float largest) {
        return this;
    }

    /** Turns the code at {@code codes[at]}, written before these codes were {@link #extended}, into one of these. */
    default void adjust(byte[] codes, int at) {
    }

    /** Writes the code of {@code vector}; for many threads. */
    void encode(VectorFloat<?> vector, byte[] to, int at);

    /** An estimate of the squared distance of the vector coded at {@code from[at]} to the mean of the sample. */
    float distanceToMean(byte[] from, int at);

    /** Adds the vector coded at {@code from[at]}, less the sample's mean, to {@code sum}. */
    void addTo(byte[] from, int at, float[] sum);

    /** Writes the code of the sample's mean plus {@code offset}, which this overwrites. */
    void encodeFromMean(float[] offset, byte[] to);

    /** The most rows {@link #nearest} takes. */
    int maxRows();

    /**
     * Compares codes with a block of others and reports only those nearer than each one's bar.
     *
     * @param vectors, vectorStride codes, and the bytes from one to the next
     * @param queries      the indexes in {@code vectors} of the {@code queryCount} codes to compare
     * @param rows, stride the others, which may be the same array
     * @param first        the first of the {@code count} rows to compare them with
     * @param bars         per query, the distance a hit must be below
     * @param hitCounts    receives each query's number of hits
     * @param hitRows      receives query i's hits, as indexes in {@code rows} in ascending order, from {@code i * count}
     * @param hitDistances receives their distances, in the same places
     */
    void nearest(byte[] vectors, int vectorStride, int[] queries, int queryCount, byte[] rows, int stride, int first, int count,
                 float[] bars, int[] hitCounts, int[] hitRows, float[] hitDistances);

    /**
     * Sets {@code distances[i]} to the distance of the code at {@code from[at]} to the one at {@code where[i]}, for i below
     * {@code count}: an offset in one of the four {@code arrays}, times four, plus that array's index.
     *
     * @param next where {@code nextCount} codes are that will be needed soon, which may be fetched into the cache meanwhile
     */
    void distances(byte[] from, int at, byte[][] arrays, long[] where, int count, long[] next, int nextCount, float[] distances);

    Rows rows(int capacity);

    /** Codes gathered from many places, to compare one with all of them. For one thread; a row of another object is of the same code. */
    interface Rows {
        /** Copies the code at {@code from[at]} into row {@code row}. */
        void set(int row, byte[] from, int at);

        void set(int row, Rows from, int r);

        /** The distance of row {@code row} to the code at {@code other[at]}, compared where it is. */
        float distance(int row, byte[] other, int at);

        /** Sets {@code out[i]} to the distance of row {@code q} of {@code from} to row i, for i &lt; n. */
        void distances(Rows from, int q, int n, float[] out);

        /** The smallest of {@link #distances}, for n &gt; 0. */
        default float nearest(Rows from, int q, int n, float[] scratch) {
            distances(from, q, n, scratch);
            float best = scratch[0];
            for (int i = 1; i < n; i++) best = Math.min(best, scratch[i]);
            return best;
        }
    }
}
