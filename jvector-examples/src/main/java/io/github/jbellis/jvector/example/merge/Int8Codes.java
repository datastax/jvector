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
            return (sample / Sample.BLOCK + 2L) * dimension * Double.BYTES;
        }

        @Override
        public long modelBytes(int dimension) {
            return 4L * dimension * Float.BYTES;
        }

        @Override
        public WorkingCodes fit(Sample sample) throws IOException {
            // A sum per block, added in order, so that the mean does not depend on which thread read what.
            int dimension = sample.dimension();
            var sums = new double[(sample.size() + Sample.BLOCK - 1) / Sample.BLOCK][];
            sample.scan((first, vectors, count) -> {
                double[] sum = new double[dimension];
                for (int i = 0; i < count; i++) for (int d = 0; d < dimension; d++) sum[d] += vectors[i].get(d);
                sums[first / Sample.BLOCK] = sum;
            });
            var mean = VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(dimension);
            for (int d = 0; d < dimension; d++) {
                double total = 0;
                for (double[] sum : sums) total += sum[d];
                mean.set(d, (float) (total / sample.size()));
            }
            return new Int8Codes(new AffineInt8Quantization(dimension, VectorSimilarityFunction.EUCLIDEAN, mean));
        }
    };

    final AffineInt8Quantization quantization;
    private final int dimension;

    Int8Codes(AffineInt8Quantization quantization) {
        this.quantization = quantization;
        dimension = quantization.dimension();
    }

    @Override
    public int bytes() {
        return Int8Rows.storedBytes(dimension);
    }

    @Override
    public void encode(VectorFloat<?> vector, byte[] to, int at) {
        System.arraycopy(quantization.encode(vector).row, 0, to, at, bytes());
    }

    @Override
    public float distanceToMean(byte[] from, int at) {
        return MergeLayout.getFloat(from, at + dimension + 12); // the squared length
    }

    @Override
    public void addTo(byte[] from, int at, float[] sum) {
        float t = MergeLayout.getFloat(from, at + dimension), o = MergeLayout.getFloat(from, at + dimension + 4);
        for (int d = 0; d < dimension; d++) sum[d] += o + t * from[at + d];
    }

    @Override
    public void encodeFromMean(float[] offset, byte[] to) {
        var mean = quantization.mean();
        for (int d = 0; d < dimension; d++) offset[d] += mean.get(d);
        encode(VectorizationProvider.getInstance().getVectorTypeSupport().createFloatVector(offset), to, 0);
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
    public Rows rows(int capacity) {
        return new Int8Rows(capacity, dimension);
    }
}
