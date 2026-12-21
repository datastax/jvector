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

package io.github.jbellis.jvector.quantization;

import org.netlib.util.intW;

import io.github.jbellis.jvector.util.BlasThreads;
import io.github.jbellis.jvector.util.LinearAlgebra;

import java.util.Objects;

/**
 * Reusable FP32 thin-SVD workspace for the polar factor U * VT.
 * FP64 caller buffers keep the rest of the trainer independent of this choice.
 *
 * <p>One instance belongs to one trainer. It is not thread-safe and retains no
 * caller buffers. Input is copied only for the destructive decomposition; the
 * workspace query is performed once, using internal scratch. Its scratch is held
 * in {@link LinearAlgebra} buffers until it is closed.</p>
 */
final class ASHFloatOrthogonalizer implements AutoCloseable {
    private final int rows;
    private final int cols;
    private final int rank;
    private final int elements;
    private final LinearAlgebra linearAlgebra;
    private final LinearAlgebra.Buffers buffers;
    private final LinearAlgebra.Floats input;
    private final LinearAlgebra.Floats u;
    private final LinearAlgebra.Floats vt;
    private final LinearAlgebra.Floats singularValues;
    private final LinearAlgebra.Ints iwork;
    private final LinearAlgebra.Floats work;
    private final intW info = new intW(0);

    ASHFloatOrthogonalizer(LinearAlgebra linearAlgebra, int rows, int cols) {
        if (rows <= 0 || cols <= 0 || (long) rows * cols > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Invalid ASH orthogonalization dimensions");
        }
        this.rows = rows;
        this.cols = cols;
        this.linearAlgebra = Objects.requireNonNull(linearAlgebra, "linearAlgebra");
        rank = Math.min(rows, cols);
        elements = rows * cols;
        buffers = linearAlgebra.buffers();
        try {
            input = buffers.floats(elements);
            u = buffers.floats(Math.multiplyExact(rows, rank));
            vt = buffers.floats(Math.multiplyExact(rank, cols));
            singularValues = buffers.floats(rank);
            iwork = buffers.ints(Math.multiplyExact(8, rank));
            LinearAlgebra.Floats query = buffers.floats(1);
            linearAlgebra.sgesdd("S", rows, cols, input, rows, singularValues, u, rows,
                    vt, rank, query, -1, iwork, info);
            if (info.val != 0) {
                throw new IllegalStateException("FP32 ASH SVD workspace query failed with info=" + info.val);
            }
            float size = query.get(0);
            if (!Float.isFinite(size) || size < 1 || (double) size > Integer.MAX_VALUE) {
                throw new IllegalStateException("Invalid FP32 ASH SVD workspace size: " + size);
            }
            // A FP32 query may round a large integer workspace size downward.
            // One representable step rounds it conservatively upward.
            double required = Math.nextUp(size);
            if (required > Integer.MAX_VALUE) {
                throw new IllegalStateException("FP32 ASH SVD workspace exceeds the Java array limit");
            }
            work = buffers.floats((int) Math.ceil(required));
        } catch (RuntimeException | Error e) {
            buffers.close();
            throw e;
        }
    }

    /**
     * Writes the polar factor in column-major order. Buffers must have the
     * constructor's shape and must be distinct. The source is never modified,
     * including on failure; every successful call overwrites the whole output.
     */
    void orthogonalize(LinearAlgebra.Doubles source, LinearAlgebra.Doubles destination) {
        try (var blas = BlasThreads.singleUnlessLimited()) {
            orthogonalizeInScope(source, destination);
        }
    }

    private void orthogonalizeInScope(LinearAlgebra.Doubles source, LinearAlgebra.Doubles destination) {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(destination, "destination");
        if (source.length() != elements || destination.length() != elements || source == destination) {
            throw new IllegalArgumentException("Invalid ASH orthogonalization buffers");
        }
        for (int i = 0; i < elements; i++) {
            float value = (float) source.get(i);
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException("ASH orthogonalization input must be finite and representable in FP32");
            }
            input.set(i, value);
        }
        info.val = 0;
        linearAlgebra.sgesdd("S", rows, cols, input, rows, singularValues, u, rows,
                vt, rank, work, work.length(), iwork, info);
        if (info.val != 0) {
            throw new IllegalStateException("FP32 ASH SVD failed with info=" + info.val);
        }
        for (int i = 0; i < rank; i++) {
            float value = singularValues.get(i);
            if (!Float.isFinite(value) || value < 0) {
                throw new IllegalStateException("FP32 ASH SVD returned an invalid singular value");
            }
        }
        // The destructive SVD input is dead and can hold the FP32 polar factor.
        linearAlgebra.sgemm("N", "N", rows, cols, rank, 1.0f, u, rows,
                vt, rank, 0.0f, input, rows);
        for (int i = 0; i < elements; i++) {
            float value = input.get(i);
            if (!Float.isFinite(value)) {
                throw new IllegalStateException("FP32 ASH polar factor contains a non-finite value");
            }
            destination.set(i, value);
        }
    }

    /** Frees the scratch buffers. */
    @Override
    public void close() {
        buffers.close();
    }
}
