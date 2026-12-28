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
 * Reusable FP64 thin-SVD workspace for the polar factor U * VT.
 *
 * <p>One instance belongs to one trainer. It is not thread-safe and retains no
 * caller buffers. Input is copied only for the destructive decomposition; the
 * workspace query is performed once, using internal scratch. Its scratch is held
 * in {@link LinearAlgebra} buffers until it is closed.</p>
 */
final class ASHOrthogonalizer implements AutoCloseable {
    private final int rows;
    private final int cols;
    private final int rank;
    private final int elements;
    private final LinearAlgebra linearAlgebra;
    private final LinearAlgebra.Buffers buffers;
    private final LinearAlgebra.Doubles input;
    private final LinearAlgebra.Doubles u;
    private final LinearAlgebra.Doubles vt;
    private final LinearAlgebra.Doubles singularValues;
    private final LinearAlgebra.Ints iwork;
    private final LinearAlgebra.Doubles work;
    private final intW info = new intW(0);

    ASHOrthogonalizer(LinearAlgebra linearAlgebra, int rows, int cols) {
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
            input = buffers.doubles(elements);
            u = buffers.doubles(Math.multiplyExact(rows, rank));
            vt = buffers.doubles(Math.multiplyExact(rank, cols));
            singularValues = buffers.doubles(rank);
            iwork = buffers.ints(Math.multiplyExact(8, rank));
            LinearAlgebra.Doubles query = buffers.doubles(1);
            linearAlgebra.dgesdd("S", rows, cols, input, rows, singularValues, u, rows,
                    vt, rank, query, -1, iwork, info);
            if (info.val != 0) {
                throw new IllegalStateException("ASH SVD workspace query failed with info=" + info.val);
            }
            if (!Double.isFinite(query.get(0)) || query.get(0) < 1 || query.get(0) > Integer.MAX_VALUE) {
                throw new IllegalStateException("Invalid ASH SVD workspace size: " + query.get(0));
            }
            work = buffers.doubles((int) Math.ceil(query.get(0)));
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
            double value = source.get(i);
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException("ASH orthogonalization input must be finite");
            }
            input.set(i, value);
        }
        info.val = 0;
        linearAlgebra.dgesdd("S", rows, cols, input, rows, singularValues, u, rows,
                vt, rank, work, work.length(), iwork, info);
        if (info.val != 0) {
            throw new IllegalStateException("ASH SVD failed with info=" + info.val);
        }
        for (int i = 0; i < rank; i++) {
            double value = singularValues.get(i);
            if (!Double.isFinite(value) || value < 0) {
                throw new IllegalStateException("ASH SVD returned an invalid singular value");
            }
        }
        linearAlgebra.dgemm("N", "N", rows, cols, rank, 1.0, u, rows,
                vt, rank, 0.0, destination, rows);
    }

    /** Frees the scratch buffers. */
    @Override
    public void close() {
        buffers.close();
    }
}
