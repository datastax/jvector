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
 * FP64 PCA from a symmetric rank-k product. Avoids the unused tall left-singular
 * matrix. An uncertain retained subspace or a failed numerical check returns
 * null so the trainer can use its guarded direct SVD instead. No source is mutated.
 */
final class ASHCovariancePCA {
    private ASHCovariancePCA() {}

    /**
     * Returns the leading {@code latent} PCA directions, largest eigenvalue
     * first, as a column-major {@code [dims, latent]} matrix allocated from
     * {@code out}. The input is column-major {@code [rows, dims]} and remains
     * unchanged; scratch is freed before returning.
     *
     * <p>Returns {@code null} when direct SVD is needed: underdetermined input,
     * unresolved retained directions or cutoff, nonconvergence, or a failed
     * numerical check. Invalid input and native argument/workspace errors are
     * reported rather than hidden by the fallback.</p>
     */
    static LinearAlgebra.Doubles projection(LinearAlgebra linearAlgebra, LinearAlgebra.Buffers out,
                                            LinearAlgebra.Doubles x, int rows, int dims, int latent) {
        try (var blas = BlasThreads.singleUnlessLimited(); var scratch = linearAlgebra.buffers()) {
            return computeProjection(linearAlgebra, out, scratch, x, rows, dims, latent);
        }
    }

    private static LinearAlgebra.Doubles computeProjection(LinearAlgebra linearAlgebra, LinearAlgebra.Buffers out,
                                                           LinearAlgebra.Buffers scratch, LinearAlgebra.Doubles x,
                                                           int rows, int dims, int latent) {
        Objects.requireNonNull(x, "x");
        if (rows <= 0 || dims <= 0 || latent <= 0 || latent > dims
                || (long) rows * dims > Integer.MAX_VALUE || (long) dims * dims > Integer.MAX_VALUE
                || x.length() != rows * dims) {
            throw new IllegalArgumentException("Invalid PCA matrix dimensions");
        }
        double energy = ASHTraining.finiteEnergy(x, "Non-finite PCA input");
        if (!Double.isFinite(energy)) throw new IllegalArgumentException("PCA input energy overflows FP64");
        // Preserve direct SVD's full null-space basis for underdetermined inputs.
        if (rows < dims || energy == 0) return null;
        LinearAlgebra.Doubles covariance = scratch.doubles(dims * dims);
        linearAlgebra.dsyrk("U", "T", dims, rows, 1.0, x, rows, 0.0, covariance, dims);
        double trace = 0;
        for (int col = 0; col < dims; col++) {
            for (int row = 0; row <= col; row++) {
                if (!Double.isFinite(covariance.get(row + col * dims))) return null;
            }
            trace += covariance.get(col + col * dims);
        }
        double energyTolerance = 1e-8 * Math.max(1.0, energy);
        if (!Double.isFinite(trace) || Math.abs(trace - energy) > energyTolerance) return null;

        // Retain just the small covariance for independent eigenpair checks.
        // Workspace queries do not need another input copy.
        LinearAlgebra.Doubles eigenvectors = scratch.doubles(dims * dims);
        ASHTraining.copy(covariance, eigenvectors);
        LinearAlgebra.Doubles values = scratch.doubles(dims), query = scratch.doubles(1);
        LinearAlgebra.Ints integerQuery = scratch.ints(1);
        intW info = new intW(0);
        linearAlgebra.dsyevd("V", "U", dims, eigenvectors, dims, values, query, -1, integerQuery, -1, info);
        if (info.val != 0) throw new IllegalStateException("PCA eigen workspace query failed: " + info.val);
        double size = query.get(0);
        if (!Double.isFinite(size) || size < 1 || size > Integer.MAX_VALUE || integerQuery.get(0) < 1) {
            throw new IllegalStateException("Invalid PCA eigen workspace size");
        }
        LinearAlgebra.Doubles work = scratch.doubles((int) Math.ceil(size));
        LinearAlgebra.Ints integerWork = scratch.ints(integerQuery.get(0));
        info.val = 0;
        linearAlgebra.dsyevd("V", "U", dims, eigenvectors, dims, values, work, work.length(),
                integerWork, integerWork.length(), info);
        if (info.val < 0) throw new IllegalStateException("Invalid native PCA eigen argument: " + info.val);
        if (info.val > 0) return null;
        double sum = 0;
        double previous = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < dims; i++) {
            double value = values.get(i);
            if (!Double.isFinite(value)) return null;
            if (value < previous) return null;
            previous = value;
            sum += value;
        }
        if (Math.abs(sum - energy) > energyTolerance) return null;
        double largest = values.get(dims - 1);
        // Covariance squares conditioning. Reject a retained tail or boundary
        // gap at the scale of accumulated FP64 error, including rank deficiency.
        double uncertainty = 128.0 * dims * Math.ulp(1.0) * Math.max(1.0, largest);
        int cutoff = dims - latent;
        if (!(largest > 0) || values.get(0) < -uncertainty || values.get(cutoff) <= uncertainty
                || (cutoff > 0 && values.get(cutoff) - values.get(cutoff - 1) <= uncertainty)) {
            return null;
        }

        LinearAlgebra.Doubles vector = scratch.doubles(dims), product = scratch.doubles(dims);
        double[] column = new double[dims];
        int[] probes = {dims - 1, dims - 1 - latent / 2, cutoff};
        for (int p = 0; p < probes.length; p++) {
            int probe = probes[p];
            if ((p > 0 && probe == probes[0]) || (p > 1 && probe == probes[1])) continue;
            eigenvectors.get(probe * dims, column, 0, dims);
            vector.set(0, column, 0, dims);
            linearAlgebra.dsymv("U", dims, 1.0, covariance, dims, vector, 1, 0.0, product, 1);
            double residual = 0;
            for (int i = 0; i < dims; i++) {
                double difference = product.get(i) - values.get(probe) * column[i];
                residual += difference * difference;
            }
            if (!Double.isFinite(residual) || Math.sqrt(residual) > 1e-8 * Math.max(1.0, largest)) return null;
        }
        // Check every retained direction before allocating the basis, which outlives this call.
        for (int col = 0; col < latent; col++) {
            eigenvectors.get((dims - 1 - col) * dims, column, 0, dims);
            double norm = 0;
            for (int row = 0; row < dims; row++) {
                double value = column[row];
                if (!Double.isFinite(value)) return null;
                norm += value * value;
            }
            if (Math.abs(norm - 1.0) > 1e-8) return null;
        }
        LinearAlgebra.Doubles basis = out.doubles(dims * latent);
        for (int col = 0; col < latent; col++) {
            eigenvectors.get((dims - 1 - col) * dims, column, 0, dims);
            basis.set(col * dims, column, 0, dims);
        }
        return basis;
    }
}
