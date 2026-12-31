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

import io.github.jbellis.jvector.quantization.AffineInt8Quantization;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorUtil;
import io.github.jbellis.jvector.vector.VectorUtilSupport;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorFloat;

import java.io.IOException;

/** AINT8 as {@link AffineInt8Quantization} makes it for EUCLIDEAN, whose rows carry what {@link Int8Rows} needs. */
final class Int8Codes implements WorkingCodes {
    static final Kind KIND = new Kind() {
        @Override
        public int bytes(int dimension) {
            return Int8Rows.storedBytes(dimension);
        }

        @Override
        public long fitBytes(int dimension, int sample) {
            return (sample / Sample.BLOCK + 2L) * 2 * dimension * Double.BYTES;
        }

        @Override
        public long modelBytes(int dimension) {
            return 8L * dimension * Float.BYTES;
        }

        @Override
        public WorkingCodes fit(Sample sample, VectorSimilarityFunction similarity) throws IOException {
            // Sums per block, of the vectors and of their directions, added in order, so that the means do not depend on
            // which thread read what; and each block's largest and smallest squared length.
            int dimension = sample.dimension(), blocks = (sample.size() + Sample.BLOCK - 1) / Sample.BLOCK;
            var sums = new double[blocks][];
            var longest = new float[blocks];
            var shortest = new float[blocks];
            sample.scan((first, vectors, count) -> {
                double[] sum = new double[2 * dimension];
                float most = 0, least = Float.POSITIVE_INFINITY;
                for (int i = 0; i < count; i++) {
                    float squared = VectorUtil.dotProduct(vectors[i], vectors[i]);
                    most = Math.max(most, squared);
                    least = Math.min(least, squared);
                    double unit = squared > 0 ? 1 / Math.sqrt(squared) : 0;
                    for (int d = 0; d < dimension; d++) {
                        float x = vectors[i].get(d);
                        sum[d] += x;
                        sum[dimension + d] += x * unit;
                    }
                }
                sums[first / Sample.BLOCK] = sum;
                longest[first / Sample.BLOCK] = most;
                shortest[first / Sample.BLOCK] = least;
            });
            float most = 0, least = Float.POSITIVE_INFINITY;
            for (int b = 0; b < blocks; b++) {
                most = Math.max(most, longest[b]);
                least = Math.min(least, shortest[b]);
            }
            var plain = meanOf(sums, 0, dimension, sample.size());
            if (similarity == VectorSimilarityFunction.EUCLIDEAN) return new Int8Codes(plain, Geometry.PLAIN, 0, null);
            boolean unit = least > 1 - UNIT && most < 1 + UNIT;
            if (unit && similarity == VectorSimilarityFunction.DOT_PRODUCT) return new Int8Codes(plain, Geometry.LIFTED, 1, null);
            var directions = new Int8Codes(meanOf(sums, dimension, dimension, sample.size()), Geometry.DIRECTION, 1, null);
            return similarity == VectorSimilarityFunction.COSINE ? directions : new Int8Codes(plain, Geometry.LIFTED, most, directions);
        }
    };

    private static VectorFloat<?> meanOf(double[][] sums, int from, int dimension, int count) {
        var mean = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(dimension);
        for (int d = 0; d < dimension; d++) {
            double total = 0;
            for (double[] sum : sums) total += sum[from + d];
            mean.set(d, (float) (total / count));
        }
        return mean;
    }

    /** What the distances are between: the vectors, their directions, or the vectors lifted to one length, for dot products. */
    private enum Geometry { PLAIN, DIRECTION, LIFTED }

    /** How far from 1 a unit vector's squared length may be. */
    private static final float UNIT = 1e-2f;

    final AffineInt8Quantization quantization;
    private final int dimension;
    private final Geometry geometry;
    private final float squaredLength; // of the lifted vectors, or 1
    private final WorkingCodes placing;
    private final VectorFloat<?> mean;
    private final float meanSquared;
    private final float added; // to the squared length since the codes to adjust were written

    private Int8Codes(VectorFloat<?> mean, Geometry geometry, float squaredLength, WorkingCodes placing) {
        this(mean, geometry, squaredLength, placing, 0);
    }

    private Int8Codes(VectorFloat<?> mean, Geometry geometry, float squaredLength, WorkingCodes placing, float added) {
        quantization = new AffineInt8Quantization(mean.length(), VectorSimilarityFunction.EUCLIDEAN, mean);
        dimension = mean.length();
        this.geometry = geometry;
        this.squaredLength = squaredLength;
        this.placing = placing == null ? this : placing;
        this.mean = mean;
        this.added = added;
        meanSquared = VectorUtil.dotProduct(mean, mean);
    }

    @Override
    public int bytes() {
        return Int8Rows.storedBytes(dimension);
    }

    @Override
    public WorkingCodes placing() {
        return placing;
    }

    @Override
    public float score(float distance) {
        return geometry == Geometry.PLAIN ? 1 / (1 + distance) : (1 + squaredLength - distance / 2) / 2;
    }

    @Override
    public float distance(float score) {
        return geometry == Geometry.PLAIN ? 1 / score - 1 : 2 * (1 + squaredLength - 2 * score);
    }

    @Override
    public float extent(VectorFloat<?> vector) {
        return geometry == Geometry.LIFTED ? VectorUtil.dotProduct(vector, vector) : 0;
    }

    /** No two vectors have a product above the longest one's squared length, so with it no distance is negative. */
    @Override
    public WorkingCodes extended(float largest) {
        if (geometry != Geometry.LIFTED || largest <= squaredLength || squaredLength == 1 && largest < 1 + UNIT) return this;
        return new Int8Codes(mean, geometry, largest, placing, largest - squaredLength);
    }

    @Override
    public void adjust(byte[] codes, int at) {
        if (added == 0) return;
        int length = at + dimension + 12;
        MergeLayout.putFloat(codes, length, MergeLayout.getFloat(codes, length) + added);
    }

    /**
     * A code ends with its vector's squared length, relative to the mean, and a distance is the two lengths' sum less
     * twice the vectors' product. With M&sup2; - 2 m.a + m.m in place of the length, where m is the mean, the same sum
     * is 2 (M&sup2; - a.b). For a unit vector and M = 1 the two are equal, and the length, which is
     * that of the vector as coded, is more accurate.
     */
    @Override
    public void encode(VectorFloat<?> vector, byte[] to, int at) {
        if (geometry == Geometry.PLAIN) {
            encodeAsIs(vector, to, at);
            return;
        }
        float squared = VectorUtil.dotProduct(vector, vector);
        boolean unit = Math.abs(squared - 1) < UNIT;
        if (geometry == Geometry.DIRECTION && squared > 0 && squared != 1) {
            vector = vector.copy();
            VectorUtil.scale(vector, (float) (1 / Math.sqrt(squared)));
        }
        encodeAsIs(vector, to, at);
        if (geometry == Geometry.LIFTED && !(unit && squaredLength == 1)) {
            MergeLayout.putFloat(to, at + dimension + 12, squaredLength - 2 * VectorUtil.dotProduct(vector, mean) + meanSquared);
        }
    }

    private void encodeAsIs(VectorFloat<?> vector, byte[] to, int at) {
        System.arraycopy(quantization.encode(vector).row, 0, to, at, bytes());
    }

    @Override
    public float distanceToMean(byte[] from, int at) {
        return MergeLayout.getFloat(from, at + dimension + 12);
    }

    @Override
    public void addTo(byte[] from, int at, float[] sum) {
        float t = MergeLayout.getFloat(from, at + dimension), o = MergeLayout.getFloat(from, at + dimension + 4);
        for (int d = 0; d < dimension; d++) sum[d] += o + t * from[at + d];
    }

    @Override
    public void encodeFromMean(float[] offset, byte[] to) {
        for (int d = 0; d < dimension; d++) offset[d] += mean.get(d);
        encodeAsIs(VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(offset), to, 0);
    }

    @Override
    public int maxRows() {
        return VectorUtilSupport.NEAREST_AFFINE_INT8_ROWS;
    }

    @Override
    public void nearest(byte[] vectors, int vectorStride, int[] queries, int queryCount, byte[] rows, int stride, int first, int count,
                        float[] bars, int[] hitCounts, int[] hitRows, float[] hitDistances) {
        VectorUtil.nearestAffineInt8(vectors, vectorStride, queries, queryCount, rows, stride, dimension, first, count, bars, hitCounts, hitRows, hitDistances);
    }

    @Override
    public void distances(byte[] from, int at, byte[][] arrays, long[] where, int count, long[] next, int nextCount, float[] distances) {
        VectorUtil.affineInt8Distances(from, at, arrays, where, count, dimension, next, nextCount, distances);
    }

    @Override
    public Rows rows(int capacity) {
        return new Int8Rows(capacity, dimension);
    }
}
